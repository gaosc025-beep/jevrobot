"""Calibrated ARX-X5 measurements and native joint actions for Jev waypoints."""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from cap_policy.robotics.perception import CameraCalibration
from cap_policy.robotics.primitives import RobotPrimitives
from cap_policy.runtime.runtime_support import CONTROL_HZ, _check_stop, _jsonable
from jev_robot.client import JevError
from jev_robot.embodied_motion import DOWN, MotionRejected, joint_trajectory
from jev_robot.waypoint_rgbd import RGBDWaypointAdapter, measured_geometry
from jev_robot.waypoint_schema import ARM_SIDES
from jev_robot.waypoint_sensor_views import validate_capture
from jev_robot.waypoint_sensors import SensorWaypointRobot

HEAD = 'cam_head'
# Link6 extends along +X; the Jev tool extends along +Z, with jaws along +X.
LINK_TO_TOOL = np.eye(3)[:, [1, 2, 0]]
# The X5A inner finger face is 0.4 mm outward from each finger joint origin.
X5_INNER_FACE_OFFSET_M = 0.0004
TCP_PATH_TOLERANCE_M = 0.03


def _tcp_path_error(points, start, target):
    delta = target - start
    length_squared = delta @ delta
    if length_squared <= 1e-12:
        return np.linalg.norm(points - start, axis=-1)
    fraction = np.clip((points - start) @ delta / length_squared, 0.0, 1.0)
    return np.linalg.norm(points - (start + fraction[..., None] * delta), axis=-1)


class RoboDojoRobot(RobotPrimitives):
    def __init__(self, world, path, events, stop, *, video_writer=None, wrist_enabled=False):
        self.world = world
        self.manager = world.robot_manager
        self.arms = {arm.arm_name.split('_')[0]: arm for arm in self.manager.robot_list
                     if arm.type == 'target' and arm.robot_name == 'x5'}
        self.arm_side = 'right'
        self.arm_selection = None
        self.wrist_enabled = wrist_enabled
        self.gripper_commands = dict.fromkeys(self.arms, 'hold_position')
        self.hold_action = {}
        for arm in self.arms.values():
            low, high = arm.gripper_scale
            finger = self.manager.get_end_effector_real_val(arm, [0])[0][0]
            opening = float(np.clip((finger - low) / (high - low), 0, 1))
            if arm.gripper_move['sign'] != 1:
                opening = 1 - opening
            self.hold_action[self.manager.process_name(arm.arm_name)] = self.manager.get_joint(arm, [0])[0].tolist()
            self.hold_action[self.manager.process_name(arm.gripper_name)] = [opening]
        self._captures = {}
        self._capture_tick = -1
        calibration = CameraCalibration(**self._capture_view(HEAD, 0)['calibration'])
        super().__init__(self, path, events, stop, step_action=self._take_joint_action,
                         render_frame=lambda: self._capture_view(HEAD)['rgb'][::-1],
                         max_steps=None, realtime=False, kinematics=self,
                         camera_calibration=calibration, video_writer=video_writer)

    @property
    def arm(self):
        return self.arms[self.arm_side]

    @property
    def waypoint_arms(self):
        return ARM_SIDES if set(ARM_SIDES) <= self.arms.keys() else ()

    def select_arm(self, side):
        _check_stop(self.stop_event)
        if side not in self.waypoint_arms:
            raise ValueError(f'Unavailable RoboDojo arm: {side}')
        if side == self.arm_side:
            return False
        arm = self.arm
        joints = self.manager.get_joint(arm, [0])[0]
        self.hold_action[self.manager.process_name(arm.arm_name)] = joints.tolist()
        self.arm_side = side
        return True

    def _pose(self, arm=None):
        arm = self.arm if arm is None else arm
        pose = self.manager.get_real_endpose(arm, [0], is_relative=False)[0]
        link_rotation = Rotation.from_quat(np.roll(pose[3:], -1)).as_matrix()
        return pose[:3] + link_rotation[:, 0] * arm.gripper_bias, link_rotation @ LINK_TO_TOOL

    def get_robot_state(self):
        index = self.manager.robot_list.index(self.arm)
        data = self.manager.robot_key[index].data
        tool = self._tool_feedback(self.arm_side)
        arms = {side: tool if side == self.arm_side else self._tool_feedback(side)
                for side in self.waypoint_arms}
        native_hz = self.world.obs_manager.collect_freq
        return _jsonable({'control_steps': self.control_steps, 'eef_position': tool['tcp_position'],
            'eef_quaternion_xyzw': tool['tcp_orientation'], 'gripper_positions': tool['finger_positions'],
            'joint_positions': self.manager.get_joint(self.arm, [0])[0],
            'joint_velocities': data.joint_vel[0][self.arm.arm_joint_indices].cpu().numpy(),
            'gripper_command': tool['gripper_command'], 'arm': self.arm_side, 'arm_feedback': arms,
            'execution_budget_remaining_seconds': max(0, self.world.step_lim - self.world.take_action_cnt[0]) / native_hz,
            'robot_state_source': 'robodojo_robot_link_pose_and_joint_encoders', 'coordinate_frame': 'calibrated_world'})

    def _tool_feedback(self, side):
        arm = self.arms[side]
        position, rotation = self._pose(arm)
        fingers = self.manager.get_end_effector_real_val(arm, [0])[0]
        return {'tcp_position': position, 'tcp_orientation': Rotation.from_matrix(rotation).as_quat(),
                'finger_positions': fingers, 'gripper_aperture_m': float(np.abs(fingers).sum()),
                'gripper_command': self.gripper_commands[side]}

    def robot_tool_geometry(self):
        low, high = self.arm.gripper_scale
        full_open = high if self.arm.gripper_move['sign'] == 1 else low
        return {'source': 'robodojo_x5_gripper_calibration', 'frame': 'encoder_reported_tcp', 'units': 'm',
                'jaw_closing_axis_tcp': [1., 0., 0.],
                'full_open_inner_pad_gap_m': 2 * (full_open + X5_INNER_FACE_OFFSET_M)}

    def _capture_view(self, name, tick=None):
        tick = self.control_steps if tick is None else tick
        if tick != self._capture_tick:
            self.world.obs_manager.render_for_capture()
            self._captures = self.world.obs_manager.get_obs(env_idx_list=[0])[0]['vision']
            self._capture_tick = tick
        image = self._captures[name]
        rgb = np.ascontiguousarray(image['color'], dtype=np.uint8)
        depth = np.asarray(image['depth'], dtype=np.float32)
        cameras = self.world.camera_manager
        camera = cameras.cameras[0][cameras.camera_names[0].index(name)]
        position, quaternion = camera.get_world_pose(camera_axes='ros')
        transform = np.eye(4)
        transform[:3, :3] = Rotation.from_quat(np.roll(quaternion, -1)).as_matrix()
        transform[:3, 3] = position
        near, far = camera.get_clipping_range()
        calibration = CameraCalibration(name, rgb.shape[1], rgb.shape[0], camera.get_intrinsics_matrix(),
                                        transform, float(near), float(far))
        return {'rgb': rgb, 'depth_m': depth, 'calibration': calibration.to_dict(), 'control_steps': tick}

    def read_rgbd(self, calibration):
        frame = self._capture_view(calibration.name)
        validate_capture(frame)
        return frame['rgb'], frame['depth_m']

    def _take_joint_action(self, joints):
        self.hold_action[self.manager.process_name(self.arm.arm_name)] = joints.tolist()
        # Preserve the official 25 Hz action rate while Jev schedules 20 Hz ticks.
        hz = int(self.world.obs_manager.collect_freq)
        step = self.control_steps
        for _ in range((step + 1) * hz // CONTROL_HZ - step * hz // CONTROL_HZ):
            _check_stop(self.stop_event)
            if self.world.end_flag[0]:
                break
            self.world.take_action(self.hold_action)

    def _select_push_arm(self, frame, scene, tracker):
        if self.arm_selection is not None:
            return self.arm_selection
        roles = {entity.id: entity.measurement_role for entity in scene.entities}
        pairs = {(payload, pad) for goal in scene.goals for payload in goal.entity_ids
                 for pad in goal.entity_ids if roles[payload] == 'body' and roles[pad] == 'target_region'}
        if len(pairs) != 1 or self.control_steps != 0:
            return None
        payload, pad = next(iter(pairs))
        try:
            start, end = [np.asarray(measured_geometry(frame, tracker.masks[name], cloud=tracker.cloud,
                                                       detailed=False)['position']) for name in (payload, pad)]
        except JevError:
            return None

        # Sample a downward approach above the measured push corridor. Waypoint execution
        # still checks its own poses, which can differ from these reachability probes.
        probes = [point + [0., 0., 0.07] for point in (start, (start + end) / 2, end)]
        orientations = [Rotation.from_euler('z', yaw).as_matrix() @ DOWN for yaw in (0, np.pi / 2)]
        candidates = {}
        for side, arm in self.arms.items():
            tcp, _ = self._pose(arm)
            reachable = []
            for point in probes:
                _check_stop(self.stop_event)
                reachable.append(any(self._solve_pose(arm, point, orientation) is not None
                                     for orientation in orientations))
            candidates[side] = {'reachable_probes': reachable, 'distance_to_block_m': float(np.linalg.norm(tcp - start))}

        def rank(side):
            candidate = candidates[side]
            reachable = candidate['reachable_probes']
            return reachable[0], sum(reachable), -candidate['distance_to_block_m'], side == 'right'

        self.arm_side = max(candidates, key=rank)
        self.arm_selection = _jsonable({'selected_arm': self.arm_side, 'payload': payload, 'target_pad': pad,
                                        'probe_tcp_world_m': probes, 'candidates': candidates})
        return self.arm_selection

    def waypoint_facade(self, success, *, select_push_arm=False):
        adapter = RGBDWaypointAdapter(read_camera=self.read_camera, motion=self,
            read_wrist=(lambda: self._capture_view(f'cam_{self.arm_side}_wrist')) if self.wrist_enabled else None,
            preview_transit_ik=False,
            cameras_tied_to_control_step=True,
            arm_sides=self.waypoint_arms,
            select_active_arm=self._select_push_arm if select_push_arm else None)
        return SensorWaypointRobot(adapter, read_task_success=success, official_task_completion_only=True,
                                   relax_closed_jaw_invariants=True)

    def _solve_pose(self, arm, target, direction, *, reference=None):
        link_rot = direction @ LINK_TO_TOOL.T
        link_pos = target - link_rot[:, 0] * arm.gripper_bias
        native_pose = np.r_[link_pos, np.roll(Rotation.from_matrix(link_rot).as_quat(), 1)]
        if reference is None:
            reference = self.manager.get_joint(arm, [0])[0]
        planner = self.manager.ik_solver[arm.robot_name]
        ik = planner.solve_ik_to_joint(reference, native_pose.tolist(), arm.entity_origin_pose)
        goal = np.asarray(ik.get('joint_value'), dtype=float)
        limits = self.manager.robot_key[self.manager.robot_list.index(arm)].data.soft_joint_pos_limits
        limits = limits[0][arm.arm_joint_indices].cpu().numpy()
        if ik['status'] != 'Success' or goal.shape != limits.shape[:1] or not np.isfinite(goal).all():
            return None
        turn = 2 * np.pi
        first = np.ceil((limits[:, 0] - goal) / turn)
        last = np.floor((limits[:, 1] - goal) / turn)
        if np.any(first > last):
            return None
        return goal + turn * np.clip(np.rint((reference - goal) / turn), first, last)

    def _preview_tcp_path(self, arm, joints, start_tcp, start_rot):
        import torch

        planner = self.manager.ik_solver[arm.robot_name]
        # Anchor native link FK to the encoder pose, then apply the same TCP calibration as _pose.
        full_joints = np.stack([planner._build_cspace_joint_values(row) for row in joints])
        state = planner._build_joint_state(joints[0])
        state.position = torch.as_tensor(full_joints[None], device=state.position.device,
                                         dtype=state.position.dtype)
        link = planner.ik_solver.compute_kinematics(state).tool_poses.get_link_pose(planner.ee_link)
        positions = link.position.detach().cpu().numpy()
        rotations = Rotation.from_quat(np.roll(link.quaternion.detach().cpu().numpy(), -1, axis=-1)).as_matrix()
        local_tcp = positions + rotations[:, :, 0] * arm.gripper_bias
        rotations = rotations @ LINK_TO_TOOL
        world_from_model = start_rot @ rotations[0].T
        return start_tcp + (local_tcp - local_tcp[0]) @ world_from_model.T, world_from_model @ rotations

    def _joint_route(self, start, before_tcp, before_rot, target, direction, ramp):
        rotation_delta = Rotation.from_matrix(direction @ before_rot.T).as_rotvec()
        rejection = None
        # Subdivide the Cartesian reference if a single joint interpolation takes a detour.
        for segments in (1, 2, 4, 8):
            knots = [start]
            for index in range(1, segments + 1):
                fraction = index / segments
                point = before_tcp + fraction * (target - before_tcp)
                rotation = Rotation.from_rotvec(fraction * rotation_delta).as_matrix() @ before_rot
                best_candidate = None
                for _ in range(4):
                    _check_stop(self.stop_event)
                    goal = self._solve_pose(self.arm, point, rotation, reference=knots[-1])
                    if goal is None:
                        continue
                    probes = np.concatenate(([start], np.linspace(knots[-1], goal, 17)))
                    tcp, orientations = self._preview_tcp_path(self.arm, probes, before_tcp, before_rot)
                    position_error = float(np.linalg.norm(tcp[-1] - point))
                    rotation_error = float(Rotation.from_matrix(rotation @ orientations[-1].T).magnitude())
                    path_error = float(_tcp_path_error(tcp[1:], before_tcp, target).max())
                    if position_error <= .005 and rotation_error <= .05 and path_error <= TCP_PATH_TOLERANCE_M:
                        knots.append(goal)
                        break
                    error = max(position_error / .005, rotation_error / .05, path_error / TCP_PATH_TOLERANCE_M)
                    if best_candidate is None or error < best_candidate[0]:
                        best_candidate = (error, {'position_error_m': position_error,
                                                  'orientation_error_rad': rotation_error,
                                                  'path_error_m': path_error})
                else:
                    rejection = {'position_m': point.tolist(),
                                 'orientation_xyzw': Rotation.from_matrix(rotation).as_quat().tolist(),
                                 'reason': 'ik_no_solution' if best_candidate is None else 'fk_path_residual'}
                    if best_candidate is not None:
                        rejection.update(best_candidate[1])
                    break
            if len(knots) == segments + 1:
                times = np.linspace(0., 1., len(knots))
                progress = list(joint_trajectory(0., 1., ramp / CONTROL_HZ, 1 / CONTROL_HZ))
                samples = np.stack([np.interp(progress, times, joint) for joint in np.asarray(knots).T], axis=-1)
                return knots[-1], samples
        raise MotionRejected(f'RoboDojo could not follow the {self.arm_side}-arm TCP segment',
                             details={'backend': 'robodojo/curobo', 'arm': self.arm_side,
                                      'physics_advanced': False, 'target_tcp_m': target.tolist(),
                                      'target_orientation_xyzw': Rotation.from_matrix(direction).as_quat().tolist(),
                                      'rejected_sample': rejection,
                                      'path_tolerance_m': TCP_PATH_TOLERANCE_M})

    def execute(self, option):
        _check_stop(self.stop_event)
        target, direction = np.asarray(option.target, float), np.asarray(option.orientation, float)
        if (target.shape != (3,) or not np.isfinite(target).all() or direction.shape != (3, 3)
                or not np.allclose(direction.T @ direction, np.eye(3), atol=1e-5)
                or not np.isclose(np.linalg.det(direction), 1.0)
                or option.gripper not in {None, 'open', 'close'} or not 0 < option.seconds <= 10):
            raise MotionRejected('Invalid RoboDojo waypoint')
        before = self.get_robot_state()
        start = np.asarray(before['joint_positions'])
        before_tcp, before_rot = self._pose()
        steps = max(1, round(option.seconds * CONTROL_HZ))
        ramp = max(1, min(steps, round((option.trajectory_seconds or option.seconds) * CONTROL_HZ)))
        moving = np.linalg.norm(before_tcp - target) > 0.003 or not np.allclose(direction, before_rot, atol=0.01)
        if not moving:
            goal, samples = start, []
        else:
            goal, samples = self._joint_route(start, before_tcp, before_rot, target, direction, ramp)
        stop_reason = 'block_complete'

        def motion():
            nonlocal stop_reason
            if option.gripper is not None and not self.world.end_flag[0]:
                opening = option.gripper == 'open'
                self.gripper_commands[self.arm_side] = 'open' if opening else 'closed'
                self.hold_action[self.manager.process_name(self.arm.gripper_name)] = [float(opening)]
            for index in range(steps):
                if self.world.end_flag[0]:
                    stop_reason = 'physics_terminated'
                    break
                self._step(samples[index] if index < len(samples) else goal)
                if option.monitor is not None and (reason := option.monitor()) is not None:
                    stop_reason = reason
                    break
                if moving and _tcp_path_error(self._pose()[0], before_tcp, target) > TCP_PATH_TOLERANCE_M:
                    stop_reason = 'path_deviation'
                    break

        self._primitive('robodojo_joint_motion', motion)
        after = self.get_robot_state()
        actual, rotation = self._pose()
        elapsed = self.control_steps - before['control_steps']
        error = float(np.linalg.norm(actual - target))
        angle_error = float(Rotation.from_matrix(direction @ rotation.T).magnitude())
        target_reached = (error <= option.target_position_tolerance_m
                          and angle_error <= option.target_orientation_tolerance_rad)
        if moving and stop_reason == 'block_complete' and not target_reached:
            stop_reason = 'servo_timeout'
        return _jsonable({'method': 'robodojo/curobo_joint_motion', 'coordinate_frame': 'world', 'arm': self.arm_side,
            'requested_seconds': option.seconds, 'actual_seconds': elapsed / CONTROL_HZ,
            'physics_samples': elapsed, 'control_steps': elapsed, 'timing_complete': elapsed == steps,
            'stop_reason': stop_reason, 'before_tcp': before_tcp, 'target_tcp': target, 'actual_tcp': actual,
            'commanded_delta_m': target - before_tcp, 'actual_delta_m': actual - before_tcp,
            'commanded_rotation_delta_rad': Rotation.from_matrix(direction @ before_rot.T).as_rotvec(),
            'actual_rotation_delta_rad': Rotation.from_matrix(rotation @ before_rot.T).as_rotvec(),
            'target_error_m': error, 'orientation_error_rad': angle_error, 'target_joints': goal,
            'actual_joints': after['joint_positions'],
            'target_reached': target_reached})
