"""Sensor-only FK/IK and Cartesian references; no live scene geometry in IK."""
from __future__ import annotations

from dataclasses import replace
import itertools
import json

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from cap_policy.runtime.runtime_support import CONTROL_HZ, _check_stop
from jev_robot.embodied_motion import (
    DOWN, IK_ORIENTATION_TOLERANCE_RAD, IK_POSITION_TOLERANCE_M, JointMotion, KinematicIK, MujocoDriver,
    MotionRejected, ROBOSUITE_TCP_OFFSET, ROBOSUITE_TOOL_ROTATION, RoboLabDriver,
)
from jev_robot.waypoint_tactile import MujocoFingerContactSensor


def sensor_control_contract():
    from jev_robot.waypoint_control import action_space

    contract = {key: value for key, value in action_space().items() if not key.startswith("mujoco_")}
    return {**contract, "safety_policy": "sensor_driver",
        "safety_scope": "IK, calibrated joint limits and finite encoder values; no hidden collision/contact oracle",
        "project_workspace_bounds_enforced": False,
        "arm_surface_preflight_enforced": False,
        "ik_backend": "fixed_robot_calibration_and_joint_encoders",
        "ik_acceptance": "Sensor Cartesian samples use bounded IK solutions; pose residuals are diagnostic. Arrival uses measured TCP.",
        "cartesian_path_preview": "RoboLab mug transfers check encoder-seeded IK and wrist-to-support clearance "
                                  "through descent. Supported-push fitting may also sample IK.",
        "plan_preflight": "For measured RoboLab Panda pickups, reject observed finger or palm obstructions "
                          "in either RGB-D view from entry transit to first close. Unseen space remains unknown.",
        "trajectory_reference": "quintic TCP straight line and SO(3) interpolation, continuous per-tick joint IK",
        "trajectory_reference_ramp_fraction": SensorJointMotion.trajectory_reference_ramp_fraction,
        "scene_change_measurement": "matched RGB-D surface displacement; visible-surface median is not rigid-body pose",
        "scene_preparation": {"action": "read current RGB-D and encoders without a stability gate",
            "max_physics_seconds": 0.},
        "response_invalidation_on_sensor_change": False,
        "sensor_expiration_enforced": False,
        "visibility_preflight_enforced": False,
        "scene_change_invalidation_enforced": False,
        "failed_trajectory_replay_blocked": False}


class EncoderPoseIK(KinematicIK):
    """Numerical IK over the installed robot calibration, seeded by encoders."""

    def __init__(self, robot, native, *, robosuite_tool):
        self.robot, self.robosuite_tool = robot, robosuite_tool
        self.ranges = np.asarray(robot._kinematics.joint_limits, dtype=float)
        if self.ranges.shape != (7, 2) or not np.isfinite(self.ranges).all() or np.any(self.ranges[:, 0] >= self.ranges[:, 1]):
            raise MotionRejected("Sensor IK requires fixed calibrated arm joint limits")
        # The simulator actuator bridge still needs its device data. These
        # handles never participate in forward kinematics or numerical IK.
        for name in ("data", "arm_dof", "mujoco"):
            if hasattr(native, name):
                setattr(self, name, getattr(native, name))
        self.last_result = None

    def forward(self, joints):
        kinematics = self.robot._kinematics
        if hasattr(kinematics, "forward"):
            position, orientation = kinematics.forward(joints)
            if self.robosuite_tool:
                return position + orientation @ ROBOSUITE_TCP_OFFSET, orientation @ ROBOSUITE_TOOL_ROTATION
            return position, orientation
        return super().forward(joints)

    def solve_ik(self, target, desired_rotation=DOWN, *, seed=None, posture_reference=None):
        target, desired_rotation = np.asarray(target, float), np.asarray(desired_rotation, float)
        if (target.shape != (3,) or desired_rotation.shape != (3, 3)
                or not np.isfinite(target).all() or not np.isfinite(desired_rotation).all()
                or not np.allclose(desired_rotation @ desired_rotation.T, np.eye(3), atol=1e-5)
                or not np.isclose(np.linalg.det(desired_rotation), 1.)):
            raise MotionRejected("Sensor IK requires a finite proper target pose")
        seed = np.asarray(self.robot.get_robot_state()["joint_positions"] if seed is None else seed, float)
        if seed.shape != (7,) or not np.isfinite(seed).all():
            raise MotionRejected("Sensor IK requires seven finite joint encoder values")
        # Resolve redundant joint freedom near the last reference, not an arbitrary branch.
        posture_reference = np.asarray(seed if posture_reference is None else posture_reference, float)
        if posture_reference.shape != (7,) or not np.isfinite(posture_reference).all():
            raise MotionRejected("Sensor IK posture reference must contain seven finite angles")
        posture_reference = np.clip(posture_reference, *self.ranges.T)

        def residual(joints):
            _check_stop(self.robot.stop_event)
            position, rotation = self.forward(joints)
            error = np.r_[(position - target) / IK_POSITION_TOLERANCE_M,
                          Rotation.from_matrix(desired_rotation @ rotation.T).as_rotvec() / IK_ORIENTATION_TOLERANCE_RAD]
            return np.r_[error, .05 * (joints - posture_reference)]

        solution = least_squares(residual, np.clip(seed, *self.ranges.T), bounds=tuple(self.ranges.T),
            max_nfev=180, ftol=1e-10, xtol=1e-10, gtol=1e-10)
        position, rotation = self.forward(solution.x)
        error = float(np.linalg.norm(position - target))
        angle = float(Rotation.from_matrix(desired_rotation @ rotation.T).magnitude())
        self.last_result = {"backend": "fixed_robot_calibration/scipy_least_squares",
            "accepted": error <= IK_POSITION_TOLERANCE_M and angle <= IK_ORIENTATION_TOLERANCE_RAD,
            "position_error_m": error, "orientation_error_rad": angle,
            "requested_pose": {"position_m": target.tolist(),
                               "quaternion_xyzw": Rotation.from_matrix(desired_rotation).as_quat().tolist()},
            "fk_candidate_pose": {"position_m": position.tolist(),
                                  "quaternion_xyzw": Rotation.from_matrix(rotation).as_quat().tolist()},
            "joint_positions_rad": solution.x.tolist(), "physics_advanced": False,
            "candidate_is_not_task_evidence": True}
        return solution.x, error

    def nullspace_direction(self, joints):
        joints = np.asarray(joints, float)
        position, rotation = self.forward(joints)
        jacobian = np.empty((6, 7))
        for axis in range(7):
            delta = np.zeros(7)
            delta[axis] = 1e-5
            point, orientation = self.forward(joints + delta)
            jacobian[:, axis] = np.r_[(point - position) / delta[axis],
                Rotation.from_matrix(orientation @ rotation.T).as_rotvec() / delta[axis]]
        return np.linalg.svd(jacobian, full_matrices=True)[2][-1]


class EncoderMujocoDriver(MujocoDriver):
    """Reuse actuator streaming without constructing the full-scene IK copy."""

    def __init__(self, robot, env):
        import mujoco

        self.robot, self.env = robot, env
        self.dt = float(env.sim.model._model.opt.timestep)
        self.ik = EncoderPoseIK(robot, None, robosuite_tool=True)
        self.ik.data = env.sim.data._data
        self.ik.arm_dof = np.asarray(env.robots[0]._ref_joint_vel_indexes)
        self.ik.mujoco = mujoco


class SensorJointMotion(JointMotion):
    trajectory_reference_ramp_fraction = 1.
    enforce_workspace_bounds = False

    def __init__(self, robot, adapter, env):
        if adapter.id in {"libero", "panda_tabletop"}:
            self.robot, self.robosuite_tool = robot, True
            self.driver = EncoderMujocoDriver(robot, env)
            self.check_contacts = self.preflight_joint_path = None
            self.last_target = np.asarray(robot.get_robot_state()["joint_positions"], float)
        else:
            super().__init__(robot, adapter, env)
            self.driver.ik = EncoderPoseIK(robot, self.driver.ik, robosuite_tool=self.robosuite_tool)
        self.preserve_initial_gripper = True
        self.self_filter = None
        self.arm_surface_check = None
        self.finger_contact_sensor = MujocoFingerContactSensor(env) if self.robosuite_tool else None

    def robot_self_mask(self, frame, state):
        from cap_policy.robotics.kinematics import PandaKinematics
        from jev_robot.waypoint_sensor_self_filter import PandaSelfFilter

        if not self.robosuite_tool or not isinstance(self.robot._kinematics, PandaKinematics):
            return None
        if self.self_filter is None:
            self.self_filter = PandaSelfFilter(self.robot._kinematics._base)
        return self.self_filter.mask(frame, state)

    def close_self_filter(self):
        if self.self_filter is not None:
            self.self_filter.close()
            self.self_filter = None

    def robot_tool_geometry(self):
        from cap_policy import PACKAGE_ROOT

        if isinstance(self.driver, RoboLabDriver):
            return {"source": "robolab_panda_gripper_open_target", "frame": "encoder_reported_tcp", "units": "m",
                    "jaw_closing_axis_tcp": [0., 1., 0.],
                    "full_open_inner_pad_gap_m": 2 * self.driver.open_finger_position_m}
        if not self.robosuite_tool:
            return None
        profile = json.loads((PACKAGE_ROOT / "assets/panda_gripper_geometry.json").read_text())
        bounds = profile["collision_aabb_eef"]
        corners = np.array(list(itertools.product(*zip(bounds["minimum"], bounds["maximum"]))))
        corners = (corners - ROBOSUITE_TCP_OFFSET) @ ROBOSUITE_TOOL_ROTATION
        return {"source": "fixed_robot_CAD_and_deployment_TCP_calibration", "frame": "encoder_reported_tcp",
            "units": "m", "profile": profile["profile"],
            "collision_aabb_tcp": {"minimum": corners.min(axis=0).tolist(), "maximum": corners.max(axis=0).tolist(),
                "scope": "conservative hand/finger bounds over the jaw range; excludes arm and held objects"},
            "finger_extension_axis_tcp": (ROBOSUITE_TOOL_ROTATION.T @ np.array([0., 0., 1.])).tolist(),
            "jaw_closing_axis_tcp": (ROBOSUITE_TOOL_ROTATION.T @ np.array([1., 0., 0.])).tolist(),
            "contact_pad_midpoint_tcp": (ROBOSUITE_TOOL_ROTATION.T @ (
                np.array([0., 0., profile["contact_pad_center_z_eef"]]) - ROBOSUITE_TCP_OFFSET)).tolist(),
            "full_open_inner_pad_gap_m": profile["full_open_inner_pad_gap"],
            "semantics": "robot geometry only; not a measured object pose, contact or grasp-success proof"}

    def get_robot_state(self):
        state = super().get_robot_state()
        tactile = getattr(self, "finger_contact_sensor", None)
        if tactile is not None:
            state["finger_contacts"] = tactile.read()
        maximum = getattr(self.robot, "max_steps", None)
        if maximum is not None:
            state["execution_budget_remaining_seconds"] = max(0., (maximum - state["control_steps"]) / CONTROL_HZ)
        return state

    def execute(self, option):
        if option.trajectory_seconds is None:
            return super().execute(option)
        if (not np.isfinite([option.seconds, option.trajectory_seconds]).all()
                or not 0 < option.seconds <= 10 or option.trajectory_seconds <= 0):
            raise MotionRejected("Invalid sensor Cartesian trajectory duration")
        before = self.get_robot_state()
        references, _ = self._cartesian_references(option, before)
        return super().execute(replace(option, joint_reference_samples=references))

    def preview_path(self, poses, *, observed_arm_points=None):
        """Sample the numeric route and optionally check observed arm-link overlaps."""
        state = self.get_robot_state()
        joints = np.asarray(state["joint_positions"], dtype=float)
        initial_joints = joints
        arm_references, pose_indices = [], []
        start = np.asarray(state["eef_position"], dtype=float)
        rotation = Rotation.from_quat(state["eef_quaternion_xyzw"]).as_matrix()
        last_pose = {"position_m": start.tolist(), "quaternion_xyzw": state["eef_quaternion_xyzw"]}
        checked = 0
        limits = getattr(self.driver.ik, "ranges", None)
        margin = np.inf
        for index, pose in enumerate(poses):
            basis = np.asarray(pose["position_basis"])[:, pose["position_mask"]]
            delta = basis @ (basis.T @ (np.asarray(pose["position"]) - start))
            desired = np.asarray(pose["orientation"]) if pose["orientation_constrained"] else rotation
            turn = Rotation.from_matrix(desired @ rotation.T).as_rotvec()
            samples = min(8, max(1, int(np.ceil(max(np.linalg.norm(delta) / .04, np.linalg.norm(turn) / .25)))))
            for sample in range(1, samples + 1):
                fraction = sample / samples
                target = start + delta * fraction
                orientation = Rotation.from_rotvec(turn * fraction).as_matrix() @ rotation
                joints, _ = self.driver.ik.solve_ik(target, orientation, seed=joints)
                checked += 1
                if not self.driver.ik.last_result["accepted"]:
                    nearby = (np.flatnonzero(np.min(np.abs(limits - joints[:, None]), axis=1) < .035).tolist()
                              if limits is not None else [])
                    raise MotionRejected(f"Path preview could not solve IK toward pose {index} "
                        f"at {fraction:.0%} of its segment from the measured posture",
                        details={**self.driver.ik.last_result, "kind": "cartesian_path_preview", "pose_index": index,
                                 "segment_fraction": fraction, "last_reachable_pose": last_pose,
                                 "joint_limits_nearby": nearby, "physics_advanced": False})
                if limits is not None:
                    margin = min(margin, float(np.min(np.abs(limits - joints[:, None]))))
                last_pose = {"position_m": target.tolist(),
                             "quaternion_xyzw": Rotation.from_matrix(orientation).as_quat().tolist()}
                if observed_arm_points is not None:
                    arm_references.append(joints)
                    pose_indices.append(index)
            start, rotation = start + delta, desired
        result = {"checked_ik_samples": checked, "physics_advanced": False, "collision_checked": False}
        if np.isfinite(margin):
            result["minimum_joint_margin_rad"] = margin
        if arm_references and len(observed_arm_points):
            from cap_policy.robotics.kinematics import PandaKinematics
            from jev_robot.waypoint_sensor_arm import PandaArmSurfaceCheck

            if self.robosuite_tool and isinstance(self.robot._kinematics, PandaKinematics):
                if self.arm_surface_check is None:
                    self.arm_surface_check = PandaArmSurfaceCheck(self.robot._kinematics._base)
                conflict = self.arm_surface_check.path_conflict(observed_arm_points, arm_references, initial_joints,
                    check_stop=lambda: _check_stop(self.robot.stop_event))
                if conflict is not None:
                    index = pose_indices[conflict["trajectory_control_tick"] - 1]
                    raise MotionRejected(f"Observed surface enters {conflict['arm_body']} on the route to pose {index}. "
                        "Use a different exterior approach or contact patch.", details={**conflict, "pose_index": index})
                result["observed_arm_surface_checked"] = True
        return result

    def _cartesian_references(self, option, before, posture_offset=None):
        start = np.asarray(before["eef_position"])
        rotation = Rotation.from_quat(before["eef_quaternion_xyzw"])
        delta = Rotation.from_matrix(np.asarray(option.orientation) @ rotation.as_matrix().T).as_rotvec()
        lower, upper = self.driver.ik.ranges.T
        seed = np.asarray(before["joint_positions"], dtype=float)
        if seed.shape != lower.shape or not np.isfinite(seed).all():
            raise MotionRejected("Sensor IK requires seven finite joint encoder values")
        seed = np.clip(seed, lower, upper)
        trajectory_samples = round(min(option.trajectory_seconds, option.seconds) / self.driver.dt)
        total_samples = round(option.seconds / self.driver.dt)
        if trajectory_samples < 1:
            raise MotionRejected("Sensor Cartesian trajectory is shorter than one device tick")
        interval = max(1, round(1. / CONTROL_HZ / self.driver.dt))
        references = []
        for end in range(interval, trajectory_samples + interval, interval):
            end = min(end, trajectory_samples)
            fraction = end / trajectory_samples
            fraction = 10 * fraction ** 3 - 15 * fraction ** 4 + 6 * fraction ** 5
            point = start + (np.asarray(option.target) - start) * fraction
            desired = Rotation.from_rotvec(delta * fraction).as_matrix() @ rotation.as_matrix()
            kwargs = {} if posture_offset is None else {
                "posture_reference": np.asarray(before["joint_positions"]) + posture_offset * fraction}
            joints, _ = self.driver.ik.solve_ik(point, desired, seed=seed, **kwargs)
            joints = np.asarray(joints, dtype=float)
            if joints.shape != seed.shape or not np.isfinite(joints).all():
                joints = seed
            elif np.any(joints < lower - 1e-9) or np.any(joints > upper + 1e-9):
                joints = seed
            else:
                joints = np.clip(joints, lower, upper)
            count = end - len(references)
            references.extend(np.clip(np.linspace(seed, joints, count + 1)[1:], lower, upper))
            seed = joints
        references.extend(seed.copy() for _ in range(total_samples - len(references)))
        return references, interval
