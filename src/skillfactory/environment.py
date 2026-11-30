"""Isaac Sim 5.1 Franka adapter. Simulator APIs load only after SimulationApp."""
from __future__ import annotations

from importlib.metadata import version

import numpy as np
from scipy.spatial.transform import Rotation

from cap_policy.robotics.perception import CameraCalibration
from cap_policy.robotics.primitives import RobotPrimitives
from cap_policy.runtime.runtime_support import CONTROL_HZ
from skillfactory.config import GraspScene, LiftMonitor


def transform(position, quaternion_wxyz):
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_quat(np.asarray(quaternion_wxyz)[[1, 2, 3, 0]]).as_matrix()
    matrix[:3, 3] = position
    return matrix


def look_at(position, target):
    """Camera ROS axes: +x right, +y down, +z toward target."""
    forward = np.asarray(target, float) - np.asarray(position, float)
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0., 0., 1.])
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    return Rotation.from_matrix(np.column_stack([right, down, forward])).as_quat()[[3, 0, 1, 2]]


class FrankaKinematics:
    """Lula FK consumes encoders only; the configured robot base is fixed."""
    def __init__(self, solver):
        self.solver = solver
        self.joint_limits = np.array([[-2.8973, 2.8973], [-1.7628, 1.7628],
                                     [-2.8973, 2.8973], [-3.0718, -0.0698],
                                     [-2.8973, 2.8973], [-0.0175, 3.7525],
                                     [-2.8973, 2.8973]])

    def forward(self, joints):
        return self.solver.compute_forward_kinematics('right_gripper', np.asarray(joints))


class WristCalibration:
    def __init__(self, calibration, initial_pose):
        self.calibration = calibration
        tool = np.eye(4)
        tool[:3, 3], tool[:3, :3] = initial_pose
        self.mount = np.linalg.inv(tool) @ calibration.camera_to_world

    def at_pose(self, position, orientation):
        tool = np.eye(4)
        tool[:3, 3], tool[:3, :3] = position, orientation
        c = self.calibration
        return CameraCalibration(c.name, c.width, c.height, c.intrinsics,
                                 tool @ self.mount, c.near_m, c.far_m)


class IsaacSensors:
    def __init__(self, env):
        self.env = env

    def read_encoders(self):
        q = self.env.robot.get_joint_positions()
        dq = self.env.robot.get_joint_velocities()
        return {'joint_positions': np.asarray(q[:7]).copy(),
                'joint_velocities': np.asarray(dq[:7]).copy(),
                'gripper_positions': np.asarray(q[7:9]).copy(),
                'gripper_velocities': np.asarray(dq[7:9]).copy()}

    def read_rgbd(self, calibration):
        camera = self.env.cameras[calibration.name]
        rgb = np.asarray(camera.get_rgba())
        depth = np.asarray(camera.get_depth(), dtype=np.float32).copy()
        if rgb.shape != (512, 512, 4) or depth.shape != (512, 512):
            raise RuntimeError(f'Isaac camera {calibration.name} has no aligned RGB-D frame')
        depth[(~np.isfinite(depth)) | (depth <= calibration.near_m) |
              (depth >= calibration.far_m)] = np.nan
        if not np.any(np.isfinite(depth)):
            raise RuntimeError(f'Isaac camera {calibration.name} has no valid metric depth')
        return np.ascontiguousarray(rgb[:, :, :3], dtype=np.uint8), depth

    def read_wrist_rgb(self):
        rgb = np.asarray(self.env.cameras['wrist'].get_rgba())
        if rgb.shape != (512, 512, 4):
            raise RuntimeError('Isaac wrist camera has no RGB frame')
        return np.ascontiguousarray(rgb[:, :, :3], dtype=np.uint8)


class IsaacRobot(RobotPrimitives):
    """Reuse the existing public API and evidence recording over Isaac control."""


class FrankaWorld:
    def __init__(self, scene, seed):
        from isaacsim.core.api import World
        from isaacsim.core.api.materials import PhysicsMaterial
        from isaacsim.core.api.objects import DynamicCuboid, FixedCuboid
        from isaacsim.robot.manipulators.examples.franka import Franka
        from isaacsim.robot.manipulators.examples.franka.kinematics_solver import KinematicsSolver
        from isaacsim.robot_motion.motion_generation import ArticulationMotionPolicy, RmpFlow
        from isaacsim.robot_motion.motion_generation.interface_config_loader import (
            load_supported_motion_policy_config,
        )
        from isaacsim.sensors.camera import Camera
        from pxr import UsdLux

        self.settings = scene
        self.rng = np.random.default_rng(seed)
        self.world = World(stage_units_in_meters=1.0, physics_dt=1 / 60,
                           rendering_dt=1 / 60, backend='numpy', device='cpu')
        self.world.scene.add_default_ground_plane()
        material = PhysicsMaterial('/World/ContactMaterial', static_friction=scene.friction,
                                   dynamic_friction=scene.friction, restitution=0.0)
        self.world.scene.add(FixedCuboid(
            '/World/Table', name='table', position=np.array([0.4, 0.0, scene.table_height - 0.025]),
            scale=np.array([1.1, 0.8, 0.05]), color=np.array([0.45, 0.48, 0.52]),
            physics_material=material))
        self.robot = self.world.scene.add(Franka(
            '/World/Franka', name='franka', usd_path=scene.franka_usd,
            position=np.array([0., 0., scene.table_height]),
            gripper_open_position=np.array([0.04, 0.04]),
            gripper_closed_position=np.array([0., 0.])))
        self.cube = self.world.scene.add(DynamicCuboid(
            '/World/Cube', name='cube',
            position=np.array([*scene.cube_xy, scene.table_height + scene.cube_size / 2 + 0.001]),
            scale=np.full(3, scene.cube_size), mass=scene.cube_mass,
            color=np.array([0.85, 0.03, 0.03]), physics_material=material))
        light = UsdLux.DomeLight.Define(self.world.stage, '/World/Light')
        light.CreateIntensityAttr(1000.)
        fixed_position = np.array([1.15, -0.8, 1.1])
        fixed = Camera('/World/AgentCamera', name='agentview', frequency=60,
                       resolution=(512, 512), position=fixed_position)
        fixed.set_world_pose(fixed_position,
                             look_at(fixed_position, [0.45, 0., scene.table_height + 0.08]),
                             camera_axes='ros')
        wrist = Camera('/World/Franka/panda_hand/WristCamera', name='wrist',
                       frequency=60, resolution=(512, 512))
        # In the Panda hand frame +z points toward the fingers. Put the camera
        # just outside the hand; ROS optical +z faces the manipulation area.
        wrist.set_local_pose(np.array([0.05, 0., 0.02]), np.array([1., 0., 0., 0.]),
                             camera_axes='ros')
        self.cameras = {'agentview': fixed, 'wrist': wrist}
        self.world.reset()
        self.initial_joints = np.array([0., -0.6, 0., -2.3, 0., 1.7, 0.7854, 0.04, 0.04])
        self.robot.set_joints_default_state(positions=self.initial_joints, velocities=np.zeros(9))
        self.robot.set_joint_positions(self.initial_joints)
        self.robot.set_joint_velocities(np.zeros(9))
        self.kinematics_solver = KinematicsSolver(self.robot)
        base_pose = self.robot.get_world_pose()
        self.kinematics_solver.get_kinematics_solver().set_robot_base_pose(*base_pose)
        self.kinematics = FrankaKinematics(self.kinematics_solver.get_kinematics_solver())
        self.rmp = RmpFlow(**load_supported_motion_policy_config('Franka', 'RMPflow'))
        self.rmp.set_robot_base_pose(*base_pose)
        self.motion_policy = ArticulationMotionPolicy(self.robot, self.rmp, 1 / 60)
        for camera in self.cameras.values():
            camera.initialize()
            camera.set_focal_length(18.)
            camera.set_horizontal_aperture(24.)
            camera.set_vertical_aperture(24.)
            camera.set_clipping_range(0.01, 10.)
            camera.add_distance_to_image_plane_to_frame()
        self.monitor = LiftMonitor(scene)
        self.control_ticks = 0
        self.reset()

    def reset(self):
        self.world.reset()
        self.robot.set_joint_positions(self.initial_joints)
        self.robot.set_joint_velocities(np.zeros(9))
        # World.reset restores USD drive parameters. Commission the gains after
        # every reset so gravity tracking error stays below the grasp tolerance.
        self.robot.get_articulation_controller().set_gains(
            kps=np.array([100000.] * 7 + [3000., 3000.]),
            kds=np.array([1000.] * 7 + [100., 100.]))
        self.rmp.reset()
        self.rmp.set_robot_base_pose(*self.robot.get_world_pose())
        self.monitor = LiftMonitor(self.settings)
        self.control_ticks = 0
        from isaacsim.core.utils.types import ArticulationAction
        self.robot.apply_action(ArticulationAction(joint_positions=self.initial_joints))
        for _ in range(8):
            self.world.step(render=True)
        self.calibrations = {name: self.camera_calibration(name) for name in self.cameras}
        self.wrist_model = WristCalibration(self.calibrations['wrist'],
                                           self.kinematics.forward(self.robot.get_joint_positions()[:7]))

    def camera_calibration(self, name):
        camera = self.cameras[name]
        return CameraCalibration(name, 512, 512, np.asarray(camera.get_intrinsics_matrix()),
                                 transform(*camera.get_world_pose(camera_axes='ros')), 0.01, 10.)

    def step(self, action):
        from isaacsim.core.utils.types import ArticulationAction
        action = np.asarray(action, float)
        if action.shape != (7,) or not np.isfinite(action).all() or np.max(np.abs(action)) > 1.000001:
            raise ValueError('Isaac control action must contain seven finite normalized values')
        position, orientation = self.kinematics.forward(self.robot.get_joint_positions()[:7])
        target_position = position + action[:3] * 0.05
        target_rotation = Rotation.from_rotvec(action[3:6] * 0.5).as_matrix() @ orientation
        quaternion = Rotation.from_matrix(target_rotation).as_quat()[[3, 0, 1, 2]]
        self.rmp.set_end_effector_target(target_position, quaternion)
        gripper = np.zeros(2) if action[6] > 0 else np.full(2, 0.04)
        for _ in range(3):
            self.robot.apply_action(self.motion_policy.get_next_articulation_action(1 / 60))
            self.robot.apply_action(ArticulationAction(joint_positions=gripper,
                                                     joint_indices=np.array([7, 8])))
            self.world.step(render=True)
        self.control_ticks += 1
        self.monitor.update(self.cube.get_world_pose()[0][2],
                            np.linalg.norm(self.cube.get_linear_velocity()))

    def close(self):
        from isaacsim.core.api import World
        self.world.clear()
        World.clear_instance()


class IsaacFrankaEnvironment:
    id = 'isaac_franka'
    camera_name = 'agentview'
    settle_steps = 20
    robot_class = IsaacRobot

    def __init__(self, specification):
        self.settings = GraspScene.from_dict(specification.get('scene'))
        self.env = None
        self.reset_metadata = {'reset_sequence': 'World reset, restore default joints, warm up cameras',
                               'layout_sampling': 'fixed configured scene in Step 1'}

    def make_env(self, seed, max_steps, backend):
        self.env = FrankaWorld(self.settings, seed)
        return self.env, {'controller_configs': {'type': 'Franka RMPflow', 'control_hz': CONTROL_HZ,
                                                 'physics_hz': 60},
                          'scene': self.settings.to_dict()}

    def reset(self, env):
        env.reset()

    def primitive_options(self):
        return {'kinematics': self.env.kinematics,
                'camera_calibration': self.env.calibrations['agentview'],
                'wrist_camera_model': self.env.wrist_model,
                'workspace_low': [0.1, -0.4, self.settings.table_height],
                'workspace_high': [0.8, 0.4, self.settings.table_height + 0.8]}

    def create_sensors(self, env):
        return IsaacSensors(env)

    def step_action(self, env, action):
        env.step(action)

    def render_frame(self, env):
        # RobotPrimitives expects the bottom-up renderer format; cameras and
        # their depth are otherwise kept top-down throughout this adapter.
        return np.ascontiguousarray(env.cameras['agentview'].get_rgba()[:, :, :3][::-1])

    def evaluate(self, env):
        return env.monitor.report()

    def camera_capabilities(self, env):
        return {'wrist_rgb': {'supported': True}, 'wrist_rgbd': {'supported': True},
                'fixed_rgbd': {'supported': True}}

    def version_info(self):
        import platform
        return {'python': platform.python_version(), 'isaacsim': version('isaacsim'),
                'numpy': version('numpy')}

    def environment_metadata(self, env):
        return {'render_backend': 'Isaac RTX',
                'primitive_source': 'project public wrappers over Isaac Franka RMPflow',
                'policy_observation_mode': 'sensor_only_rgbd_and_encoders',
                'sensor_assumptions': 'ideal optical-axis metric RGB-D; calibrated camera mounts',
                'scene_manifest': self.settings.to_dict(),
                'checkpoint_semantics': 'robot/object poses, velocities, controller reset, RNG; '
                                        'PhysX contact solver warm-start is not serialized'}
