"""Sensor-only CaP adapter over upstream RoboLab tasks and termination managers.

Loaded only inside the Isaac Lab subprocess, after AppLauncher.
"""
from __future__ import annotations

from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path

import numpy as np

from cap_policy.robotics.observation import WRIST_SENSOR
from cap_policy.robotics.perception import CameraCalibration
from cap_policy.runtime.runtime_support import CONTROL_HZ
from skillfactory.environment import FrankaKinematics, WristCalibration, look_at, transform
from skillfactory.robolab.catalog import REVISION, benchmark_metadata, source_root, task_entry
from skillfactory.robolab.control import franka_ik_action_type, ik_action

GRASP_OFFSET_M = .1034
DISPLAY_CAMERA_SIZE = 1024
CONTROLLER = {'type': 'RoboLab Franka differential IK', 'control_hz': CONTROL_HZ,
              'physics_hz': 120, 'grasp_offset_m': GRASP_OFFSET_M}


def cpu(value):
    return value.detach().cpu().numpy().copy()


class GraspKinematics(FrankaKinematics):
    def forward(self, joints):
        position, orientation = self.solver.compute_forward_kinematics('panda_hand', np.asarray(joints))
        return position + orientation @ np.array([0., 0., GRASP_OFFSET_M]), orientation


class RoboLabSensors:
    def __init__(self, world):
        self.world = world

    def read_encoders(self):
        robot = self.world.robot
        return {'joint_positions': cpu(robot.data.joint_pos[0, self.world.arm_ids]),
                'joint_velocities': cpu(robot.data.joint_vel[0, self.world.arm_ids]),
                'gripper_positions': cpu(robot.data.joint_pos[0, self.world.finger_ids]),
                'gripper_velocities': cpu(robot.data.joint_vel[0, self.world.finger_ids])}

    def read_rgbd(self, calibration):
        self.world.ensure_camera_frame()
        name = 'wrist' if calibration.name == WRIST_SENSOR else calibration.name
        camera = self.world.cameras[name]
        rgb = cpu(camera.data.output['rgb'][0])[..., :3]
        depth = cpu(camera.data.output['distance_to_image_plane'][0]).squeeze(-1)
        if rgb.shape != (512, 512, 3) or depth.shape != (512, 512):
            raise RuntimeError(f'RoboLab camera {calibration.name}: invalid RGB-D shape')
        depth = depth.astype(np.float32)
        depth[(~np.isfinite(depth)) | (depth <= calibration.near_m) |
              (depth >= calibration.far_m)] = np.nan
        if not np.isfinite(depth).any():
            raise RuntimeError(f'RoboLab camera {calibration.name}: no metric depth')
        return np.ascontiguousarray(rgb, dtype=np.uint8), depth

    def read_wrist_rgb(self):
        self.world.ensure_camera_frame()
        return np.ascontiguousarray(cpu(self.world.cameras['wrist'].data.output['rgb'][0])[..., :3],
                                   dtype=np.uint8)

    def read_display_rgb(self, calibration):
        camera = (self.world.display_camera if calibration.name == 'agentview'
                  else self.world.cameras[calibration.name])
        return np.ascontiguousarray(cpu(camera.data.output['rgb'][0])[..., :3], dtype=np.uint8)


class RoboLabWorld:
    def __init__(self, specification, seed, output_dir, *, record_scene=True):
        import isaaclab.sim as sim_utils
        import torch
        from isaaclab.sensors import CameraCfg, TiledCameraCfg

        from skillfactory.runtime_profile import runtime_versions
        # The workbench runs one world. Sim 6 changed the tiled image buffer;
        # regular cameras preserve the same RGB-D contract without reshaping it.
        self._sim6 = runtime_versions()['isaacsim'] == '6.0.0.1'
        CameraConfig = CameraCfg if self._sim6 else TiledCameraCfg
        camera_options = {}
        if self._sim6:
            from skillfactory.robolab.camera import ready_camera_type

            camera_options['class_type'] = ready_camera_type()
        from isaaclab.utils import configclass
        from isaacsim.robot_motion.motion_generation import LulaKinematicsSolver
        from isaacsim.robot_motion.motion_generation.interface_config_loader import (
            load_supported_lula_kinematics_solver_config,
        )
        from robolab import constants
        from robolab.core.environments.config import parse_env_cfg
        from robolab.core.environments.factory import EnvFactory
        from robolab.core.environments.runtime import create_env
        from robolab.core.observations.observation_utils import (
            generate_image_obs_from_cameras,
            generate_obs_cfg,
        )
        from robolab.robots.franka_definitions import FrankaIKActionCfg, contact_gripper
        from robolab.robots.franka_high_pd import FrankaCfg
        from robolab.variations.backgrounds import HomeOfficeBackgroundCfg
        from robolab.variations.lighting import SphereLightCfg

        self.specification = dict(specification)
        self.entry = dict(task_entry(specification['task_class']))
        self.official_variation = specification.get('official_variation')
        if self.official_variation:
            from skillfactory.robolab.variations import validate
            validate('robolab_' + specification['task_class'], self.official_variation,
                     specification.get('source_root'))
            if self.official_variation['kind'] == 'initial_pose':
                self.entry.update({key: self.official_variation[key]
                                   for key in ('task_class', 'task_file')})
        self._camera_reset_poses = {}
        self._wrist_variation_mount = None
        if self.official_variation and self.official_variation['kind'] == 'camera':
            camera_options['update_latest_camera_pose'] = True
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        constants.RECORD_IMAGE_DATA = False
        constants.set_output_dir(str(output_dir))
        self.control_ticks = 0
        self.initialization_ticks = 0
        self.finalization_ticks = 0
        self.terminal = None

        @configclass
        class Cameras:
            agentview = CameraConfig(
                **camera_options,
                prim_path='{ENV_REGEX_NS}/agentview', height=512, width=512,
                data_types=['rgb', 'distance_to_image_plane'],
                spawn=sim_utils.PinholeCameraCfg(focal_length=18., horizontal_aperture=24.,
                                               clipping_range=(.01, 10.)),
                offset=CameraConfig.OffsetCfg(pos=(1.1, .65, .9),
                    rot=tuple(look_at([1.1, .65, .9], [.45, 0., .08])), convention='ros'))

        # Robot-attached sensors must be declared after the articulation.
        @configclass
        class CaPFrankaCfg(FrankaCfg):
            wrist = CameraConfig(
                **camera_options,
                prim_path='{ENV_REGEX_NS}/robot/panda_hand/wrist', height=512, width=512,
                data_types=['rgb', 'distance_to_image_plane'],
                spawn=sim_utils.PinholeCameraCfg(focal_length=18., horizontal_aperture=24.,
                                               clipping_range=(.01, 10.)),
                offset=CameraConfig.OffsetCfg(pos=(.05, 0., .02), rot=(1., 0., 0., 0.),
                                               convention='ros'))

        observations = generate_obs_cfg({'image_obs': generate_image_obs_from_cameras([Cameras])()})
        actions = FrankaIKActionCfg()
        # Public control is at the grasp center. IsaacLab receives absolute
        # root-frame poses in wxyz order, without upstream's default 0.5 scale.
        actions.arm_action.scale = 1.
        actions.arm_action.body_offset = None
        actions.arm_action.class_type = franka_ik_action_type()
        background, lighting = HomeOfficeBackgroundCfg, SphereLightCfg
        if self.official_variation:
            import importlib
            kind, preset = self.official_variation['kind'], self.official_variation['preset']
            if kind == 'background':
                background = getattr(importlib.import_module('robolab.variations.backgrounds'), preset)
            elif kind == 'lighting':
                lighting = getattr(importlib.import_module('robolab.variations.lighting'), preset)
        self.env_name = 'M3-' + self.entry['task_class']
        root = source_root(specification.get('source_root'))
        factory = EnvFactory(str(root / 'robolab/tasks'))
        factory.create_env_cfg(str(root / self.entry['task_file']), env_name=self.env_name,
            observations_cfg=observations(), actions_cfg=actions, robot_cfg=CaPFrankaCfg,
            camera_cfg=Cameras, background_cfg=background, lighting_cfg=lighting,
            contact_gripper={**contact_gripper,
                'm3_right_finger': '{ENV_REGEX_NS}/robot/panda_rightfinger'},
            dt=1 / 120, decimation=6, render_interval=6,
            seed=seed, num_envs=1, object_state_obs=False)
        # Resolve the upstream config before sensors initialize. Sim 6 contact
        # filters need literal paths to avoid matching nested same-named meshes.
        config = parse_env_cfg(self.env_name, seed=seed, num_envs=1,
            use_fabric=not self._sim6, device='cpu' if self._sim6 else 'cuda:0',
            env_spacing=None, eye=None, lookat=None)
        # Isaac Lab skips None terms when building the termination manager.
        # Keep the upstream episode length as metadata and preserve all task predicates.
        config.terminations.time_out = None
        if not record_scene:
            from isaaclab.managers import DatasetExportMode

            # Keep the official subtask state machine for scoring and checkpoint restores.
            recorders = config.recorders
            recorders.dataset_export_mode = DatasetExportMode.EXPORT_NONE
            for key in ('initial_state', 'states', 'actions', 'robot_root_pose', 'bbox', *config.ee_recorder_bodies):
                setattr(recorders, f'record_{key}', None)
        if self.official_variation and self.official_variation['kind'] == 'initial_pose':
            from skillfactory.robolab.variations import configure_initial_pose

            configure_initial_pose(config, self.official_variation)
        if self._sim6:
            from skillfactory.robolab.contact import resolve_single_world_contacts

            resolve_single_world_contacts(config.scene)
        # Add a display-only render product on the same prim, including pose variations.
        config.scene.agentview_display = config.scene.agentview.replace(
            spawn=None, height=DISPLAY_CAMERA_SIZE, width=DISPLAY_CAMERA_SIZE, data_types=['rgb'])
        config.sim.render.antialiasing_mode = 'DLAA'
        self.env, self.cfg = create_env(config, seed=seed, num_envs=1,
            instruction_type=specification.get('instruction_type', 'default'),
            policy='code_as_policy', rendering_mode='quality')
        self.robot = self.env.scene['robot']
        self.arm_ids, _ = self.robot.find_joints(['panda_joint[1-7]'], preserve_order=True)
        self.finger_ids, _ = self.robot.find_joints(['panda_finger_joint.*'], preserve_order=True)
        self.cameras = {name: self.env.scene[name] for name in ('agentview', 'wrist')}
        self.display_camera = self.env.scene['agentview_display']
        solver = LulaKinematicsSolver(**load_supported_lula_kinematics_solver_config('Franka'))
        # Fixed robot installation calibration, not an object-state observation.
        self.base = transform(self.cfg.scene.robot.init_state.pos, self.cfg.scene.robot.init_state.rot)
        solver.set_robot_base_pose(np.array(self.cfg.scene.robot.init_state.pos),
                                   np.array(self.cfg.scene.robot.init_state.rot))
        if self.official_variation and self.official_variation['kind'] == 'table':
            from skillfactory.robolab.variations import table_material
            table_material(self.official_variation, root)
        self.kinematics = GraspKinematics(solver)
        self.torch = torch
        self.reset()

    def ensure_camera_frame(self):
        # Normal steps already render once. On Sim 6 one more pass can still show the
        # previous pose. Both cameras share the same two additional RTX passes.
        if self.camera_tick != self.control_ticks:
            self.refresh_cameras(passes=2 if self._sim6 else 6)

    def refresh_cameras(self, *, reset_scene=False, passes=6):
        if self._sim6:
            # Publish tensor resets/rollback to the USD renderer without a
            # physics step, preserving benchmark time and the official state.
            import omni.physx

            self.env.sim.physics_sim_view.update_articulations_kinematic()
            omni.physx.get_physx_interface().update_transformations(True, True, True, False)
            if reset_scene:
                self._publish_reset_rigid_poses()
        # RTX has queued render results. Two frames can still expose the scene
        # from before reset, even though the encoder and physics state are new.
        for _ in range(passes):
            self.env.sim.render()
        for camera in (*self.cameras.values(), self.display_camera):
            camera.update(0., force_recompute=True)
        self.camera_tick = self.control_ticks

    def _publish_reset_rigid_poses(self):
        """Publish sleeping bodies omitted by PhysX's active-transform update."""
        from pxr import Gf, UsdGeom

        cache = UsdGeom.XformCache()
        for asset in self.env.scene.rigid_objects.values():
            for path, pose in zip(asset.root_physx_view.prim_paths,
                                  cpu(asset.root_physx_view.get_transforms()), strict=True):
                prim = self.env.sim.stage.GetPrimAtPath(path)
                desired = Gf.Matrix4d(1.)
                desired.SetRotate(Gf.Quatd(float(pose[6]), Gf.Vec3d(*map(float, pose[3:6]))))
                desired.SetTranslateOnly(Gf.Vec3d(*map(float, pose[:3])))
                local = Gf.Transform(desired * cache.GetParentToWorldTransform(prim).GetInverse())
                # Lab initializes rigid roots with translate/orient/scale ops.
                # Keep the authored mesh scale and all child transforms intact.
                prim.GetAttribute('xformOp:translate').Set(local.GetTranslation())
                orientation = prim.GetAttribute('xformOp:orient')
                quaternion = local.GetRotation().GetQuat()
                orientation.Set(Gf.Quatf(quaternion) if orientation.GetTypeName() == 'quatf'
                                else quaternion)

    def reset(self):
        self.env.reset_eval_state()
        self.env.reset(seed=self.seed)
        self.control_ticks = 0
        self.initialization_ticks = 0
        self.initializing_scene = False
        self.finalization_ticks = 0
        self.terminal = None
        if self.official_variation and self.official_variation['kind'] == 'camera':
            from robolab.core.events.reset_camera import reset_camera_pose_uniform
            # Restore nominal poses: upstream samples deltas from current poses.
            self.refresh_cameras()
            for name, ranges in self.official_variation['cameras'].items():
                camera = self.cameras[name]
                if name not in self._camera_reset_poses:
                    self._camera_reset_poses[name] = (camera.data.pos_w.clone(), camera.data.quat_w_ros.clone())
                positions, orientations = self._camera_reset_poses[name]
                camera.set_world_poses(positions, orientations, convention='ros')
                camera.update(0., force_recompute=True)
                reset_camera_pose_uniform(self.env, self.torch.tensor([0], device=self.env.device),
                                          ranges, name)
            self.refresh_cameras()
            if 'wrist' in self.official_variation['cameras']:
                position, orientation = self.kinematics.forward(cpu(self.robot.data.joint_pos[0, self.arm_ids]))
                tool = np.eye(4)
                tool[:3, 3], tool[:3, :3] = position, orientation
                camera = self.cameras['wrist']
                actual = transform(cpu(camera.data.pos_w[0]), cpu(camera.data.quat_w_ros[0]))
                self._wrist_variation_mount = np.linalg.inv(tool) @ actual
        variation = self.specification.get('reset_variation')
        if variation:
            allowed = {'banana_xy_m', 'banana_yaw_rad', 'bowl_xy_m'}
            if set(variation) - allowed or any(not np.isfinite(v) or v < 0 or v > .1
                                               for v in variation.values()):
                raise ValueError('Invalid RoboLab reset variation')
            from scipy.spatial.transform import Rotation
            rng = np.random.default_rng(self.seed)
            for name in ('banana', 'bowl'):
                asset = self.env.scene[name]
                pose = asset.data.root_state_w[:, :7].clone()
                delta = rng.uniform(-variation.get(name + '_xy_m', 0.),
                                    variation.get(name + '_xy_m', 0.), size=2)
                pose[0, :2] += self.torch.as_tensor(delta, device=self.env.device,
                                                  dtype=pose.dtype)
                yaw = variation.get(name + '_yaw_rad', 0.)
                if yaw:
                    q = cpu(pose[0, 3:7])[[1, 2, 3, 0]]
                    q = (Rotation.from_rotvec([0., 0., rng.uniform(-yaw, yaw)]) *
                         Rotation.from_quat(q)).as_quat()[[3, 0, 1, 2]]
                    pose[0, 3:7] = self.torch.as_tensor(q, device=self.env.device, dtype=pose.dtype)
                asset.write_root_pose_to_sim(pose)
            self.env.scene.write_data_to_sim()
            self.env.sim.forward()
            self.env.scene.update(self.env.physics_dt)
        self.refresh_cameras(reset_scene=True)
        self.calibrations = {name: self.camera_calibration(name) for name in self.cameras}
        self.wrist_model = WristCalibration(self.calibrations['wrist'],
            self.kinematics.forward(cpu(self.robot.data.joint_pos[0, self.arm_ids])))

    def camera_calibration(self, name):
        camera = self.cameras[name]
        if name == 'wrist':
            # TiledCamera caches its initialization pose by default, even after
            # reset changes the arm joints. Never derive the eye-in-hand mount
            # from that cache: use its configured ROS mount and encoder FK.
            offset = camera.cfg.offset
            if offset.convention != 'ros':
                raise ValueError('RoboLab wrist calibration requires a ROS optical mount')
            position, orientation = self.kinematics.forward(
                cpu(self.robot.data.joint_pos[0, self.arm_ids]))
            tool = np.eye(4)
            tool[:3, 3], tool[:3, :3] = position, orientation
            mount = transform(np.asarray(offset.pos) - [0., 0., GRASP_OFFSET_M], offset.rot)
            variation_mount = getattr(self, '_wrist_variation_mount', None)
            pose = tool @ (variation_mount if variation_mount is not None else mount)
        else:
            pose = transform(cpu(camera.data.pos_w[0]), cpu(camera.data.quat_w_ros[0]))
        sensor_name = WRIST_SENSOR if name == 'wrist' else name
        return CameraCalibration(sensor_name, 512, 512, cpu(camera.data.intrinsic_matrices[0]),
                                 pose, .01, 10.)

    @property
    def elapsed_episode_ticks(self):
        return self.control_ticks - self.initialization_ticks - self.finalization_ticks

    def step(self, action, *, finalizing=False):
        action = np.asarray(action, dtype=float)
        if action.shape != (7,) or not np.isfinite(action).all() or np.abs(action).max() > 1.000001:
            raise ValueError('RoboLab action must contain seven finite normalized values')
        if self.terminal is not None and not finalizing:
            return  # Task termination freezes the final scene.
        position, orientation = self.kinematics.forward(cpu(self.robot.data.joint_pos[0, self.arm_ids]))
        command = ik_action(action, position, orientation, self.base, grasp_offset_m=GRASP_OFFSET_M)
        with self.torch.inference_mode():
            command = self.torch.as_tensor(command, device=self.env.device,
                                          dtype=self.torch.float32).unsqueeze(0)
            if self.initializing_scene or finalizing:
                self._step_finalization(command)
            else:
                self.env.step(command)
        self.control_ticks += 1
        if self.initializing_scene:
            self.initialization_ticks += 1
            return
        if finalizing:
            self.finalization_ticks += 1
            return
        outcome = self.env.get_env_results()[0]
        if outcome['success'] is not None:
            self.terminal = bool(outcome['success'])

    def _step_finalization(self, command):
        """Advance real physics during setup or after official scoring.

        Use the same action manager and physics loop without evaluating task
        predicates, changing official episode counters, or resetting the scene.
        """
        env = self.env
        env.action_manager.process_action(command)
        batched = getattr(env, '_physics_handles_decimation', False)
        for _ in range(1 if batched else env.cfg.decimation):
            env._sim_step_counter += env.cfg.decimation if batched else 1
            env.action_manager.apply_action()
            env.scene.write_data_to_sim()
            env.sim.step(render=False)
            if env._sim_step_counter % env.cfg.sim.render_interval == 0:
                env.sim.render()
            env.scene.update(dt=env.step_dt if batched else env.physics_dt)

    def close(self):
        self.env.close()


class RoboLabEnvironment:
    id = 'robolab'
    camera_name = 'agentview'
    waypoint_camera_min_dimension = 512
    settle_steps = 0  # Task time starts at official reset; no hidden warmup actions.

    def __init__(self, specification, *, output_dir, record_scene=True):
        if specification.get('adapter') != 'robolab':
            raise ValueError('Expected RoboLab environment specification')
        self.entry = task_entry(specification['task_class'])
        self.specification = dict(specification)
        self.output_dir = Path(output_dir)
        self.record_scene = record_scene
        self.world = None

    def make_env(self, seed, max_steps, backend):
        self.world = RoboLabWorld(self.specification, seed, self.output_dir, record_scene=self.record_scene)
        return self.world, {'controller_configs': CONTROLLER, 'benchmark': benchmark_metadata(self.entry),
                            'num_envs': 1, 'seed': seed, 'revision': REVISION}

    def reset(self, env):
        env.reset()

    def primitive_options(self):
        world = self.world
        return {'kinematics': world.kinematics, 'camera_calibration': world.calibrations['agentview'],
                'wrist_camera_model': world.wrist_model,
                'workspace_low': np.array([-.3, -.8, -.25]) + world.base[:3, 3],
                'workspace_high': np.array([1., .8, 1.2]) + world.base[:3, 3]}

    def create_sensors(self, env):
        return RoboLabSensors(env)

    def step_action(self, env, action):
        env.step(action)

    @contextmanager
    def scene_preparation(self, env):
        objects = env.env.scene.rigid_objects
        reset_positions = {name: cpu(obj.data.root_state_w[0, :3]) for name, obj in objects.items()}

        def rigid_stability():
            max_linear_speed = max_angular_speed = 0.
            for name, obj in objects.items():
                state = cpu(obj.data.root_state_w[0])
                distance = np.linalg.norm(state[:3] - reset_positions[name])
                if not np.isfinite(state).all() or not np.isfinite(distance):
                    raise RuntimeError(f'Non-finite rigid body state during scene initialization: {name}')
                if distance > 2.:
                    raise RuntimeError(f'Rigid body left its reset area during scene initialization: '
                                       f'{name} moved {distance:.2f} m')
                max_linear_speed = max(max_linear_speed, float(np.linalg.norm(state[7:10])))
                max_angular_speed = max(max_angular_speed, float(np.linalg.norm(state[10:13])))
            return {'stable': max_linear_speed <= .02 and max_angular_speed <= .2,
                    'max_linear_speed_m_s': max_linear_speed, 'max_angular_speed_rad_s': max_angular_speed}

        env.initializing_scene = True
        try:
            yield rigid_stability
        finally:
            env.initializing_scene = False

    def step_finalization(self, env, action):
        env.step(action, finalizing=True)

    def render_frame(self, env):
        return np.ascontiguousarray(cpu(env.display_camera.data.output['rgb'][0])[::-1, :, :3])

    def evaluate(self, env):
        if getattr(env, 'initializing_scene', False):
            raise RuntimeError('RoboLab evaluation is disabled during scene initialization')
        # Read the named official success term, not terminated (= any failure
        # or success term). Never infer success from a timeout or policy return.
        manager = env.env.termination_manager
        outcomes = {name: bool(manager.get_term(name)[0].item())
                    for name in env.entry['success_terms']}
        success = any(outcomes.values())
        return {'task_success': success, 'source': 'robolab/official_success_termination',
                'policy_access': False, 'state_assisted': True, 'revision': REVISION,
                'success_terms': outcomes,
                'task_class': env.entry['task_class'], 'timed_out': bool(manager.time_outs[0].item()),
                'elapsed_sim_seconds': env.elapsed_episode_ticks / CONTROL_HZ,
                'episode_length_s': env.entry['episode_length_s'],
                'episode_time_limit_enabled': env.cfg.terminations.time_out is not None,
                'terminated': env.terminal is not None, 'robot': 'Franka Panda high PD'}

    def camera_capabilities(self, env):
        return {'wrist_rgb': {'supported': True}, 'wrist_rgbd': {'supported': True},
                'fixed_rgbd': {'supported': True}}

    def environment_metadata(self, env):
        return {'render_backend': 'Isaac RTX / Isaac Lab',
                'benchmark': benchmark_metadata(self.entry),
                'primitive_source': 'RoboLabRobotPrimitives → upstream Franka absolute differential IK (panda_hand)',
                'policy_observation_mode': 'sensor_only_rgbd_and_encoders',
                'robot': 'upstream franka_high_pd.FrankaCfg, Panda gripper',
                'control_hz': CONTROL_HZ, 'physics_hz': 120,
                'cameras': ['512x512 agentview RGB-D', '512x512 wrist RGB-D',
                            f'{DISPLAY_CAMERA_SIZE}x{DISPLAY_CAMERA_SIZE} agentview display RGB'],
                'checkpoint_semantics': 'scene, manager/predicate state, RNG; '
                    'PhysX solver contact warm-start is not serialized'}

    def version_info(self):
        return {name: version(name) for name in ('isaacsim', 'isaaclab', 'robolab', 'numpy', 'torch')}
