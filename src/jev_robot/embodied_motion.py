"""EmbodiedJev joint-space motions, isolated from the legacy move_to servo.

MuJoCo uses robosuite's official differential IK on a private model/data copy.
Position-servo parameters and trajectories are ported from upstream physics.py
and assets/panda/panda.xml (MIT; see licenses/embodied-jev.txt). Native dataset
stepping still owns contacts, observations, episode accounting and rendering.
"""
from __future__ import annotations

import copy
from contextlib import contextmanager
from itertools import chain, repeat

import numpy as np
from scipy.spatial.transform import Rotation

from cap_policy.runtime.runtime_support import CONTROL_HZ, _check_stop

MOTION_VERSION = "embodied-joint-motion-v2"
DOWN = np.diag([1., -1., -1.])
KP = np.array([4500., 4500., 3500., 3500., 2000., 2000., 2000.])
KD = np.array([450., 450., 350., 350., 200., 200., 200.])
FORCE_LIMITS = np.array([87., 87., 87., 87., 12., 12., 12.])
ROBOSUITE_TOOL_ROTATION = Rotation.from_euler("z", np.pi / 2).as_matrix()
ROBOSUITE_TCP_OFFSET = np.array([0., 0., .1034 - .097])
IK_POSITION_TOLERANCE_M = .004
IK_ORIENTATION_TOLERANCE_RAD = .05
IK_MAX_ITERATIONS = 180
JOINT_TRAJECTORY_RAMP_FRACTION = .75
EARLY_ARRIVAL_MAX_JOINT_SPEED_RAD_S = .05


class MotionRejected(ValueError):
    """Selected motion failed admission; no motion was made."""

    def __init__(self, message, *, details=None):
        super().__init__(message)
        self.details = details


class MotionInterrupted(RuntimeError):
    """Native physics stopped before all trajectory samples were applied."""

    def __init__(self, execution):
        self.execution = execution
        super().__init__(f"Native physics stopped after {execution['actual_seconds']:.3f} of "
                         f"{execution['requested_seconds']:.3f} seconds; the motion is incomplete.")


class _MonitoredStop(Exception):
    """Internal opt-in waypoint checkpoint, not a legacy motion failure."""


def motion_contract():
    from jev_robot.waypoint_control import action_space

    return {"method": MOTION_VERSION, **action_space(), "tcp": "declared TaskSpec.tool",
            "coordinate_frame": "world", "units": {"position": "m", "rotation": "rad"},
            "target_rule": "measured pose plus Jev-selected declared channels toward one GPT objective",
            "orientation": "explicit measured/declared target; no implicit DOWN",
            "ik_acceptance": "FK position and SO(3) orientation residuals",
            "legacy_move_to": False}


def joint_trajectory(start, goal, seconds, dt):
    """Same 75%-ramp quintic samples as RobotWorld.motion, at native physics Hz."""
    count = max(1, round(seconds / dt))
    for i in range(1, count + 1):
        t = min(1., i / (count * JOINT_TRAJECTORY_RAMP_FRACTION))
        blend = t ** 3 * (10 - 15 * t + 6 * t * t)
        yield start + (goal - start) * blend


class MujocoIK:
    def __init__(self, env, *, check_stop=lambda: None):
        import mujoco
        from robosuite.utils.ik_utils import IKSolver

        self.mujoco = mujoco
        self.check_stop = check_stop
        self.model = copy.copy(env.sim.model._model)
        self.data = env.sim.data._data
        arm = env.robots[0]
        self.arm_q = np.asarray(arm._ref_joint_pos_indexes)
        self.arm_dof = np.asarray(arm._ref_joint_vel_indexes)
        joint_ids = np.asarray(arm._ref_joint_indexes)
        # robosuite 1.5.2 indexes qpos/DoFs by joint ID. Do not silently mis-map a free base.
        if not np.array_equal(joint_ids, self.arm_q) or not np.array_equal(joint_ids, self.arm_dof):
            raise MotionRejected("Official robosuite IK requires matching arm joint, qpos and DoF indexes")
        self.ranges = self.model.jnt_range[joint_ids].copy()
        self.rest_joints = np.clip(np.asarray(arm.init_qpos, float), *self.ranges.T)
        self.tcp = arm.eef_site_id["right"]
        # Native grip_site is rotated -90 degrees and sits 6.4 mm before the
        # upstream hand +Z TCP. Change only the IK copy, never the scene model.
        self.model.site_pos[self.tcp] += ROBOSUITE_TCP_OFFSET
        self.model.site_quat[self.tcp] = Rotation.from_matrix(ROBOSUITE_TOOL_ROTATION).as_quat()[[3, 0, 1, 2]]
        self.model.site_sameframe[self.tcp] = 0
        self.scratch = mujoco.MjData(self.model)
        self.solver = IKSolver(self.model, self.scratch, {
            "joint_names": [self.model.joint(int(i)).name for i in joint_ids],
            "end_effector_sites": [self.model.site(self.tcp).name],
            "nullspace_gains": np.ones(len(joint_ids)),
        }, damping=.05, integration_dt=.1, max_dq=4.,
            input_action_repr="absolute", input_rotation_repr="quat_wxyz", input_ref_frame="world")
        self.last_result = None

    def forward(self, joints):
        data = self.mujoco.MjData(self.model)
        data.qpos[:] = self.data.qpos
        data.qpos[self.arm_q] = joints
        self.mujoco.mj_forward(self.model, data)
        return data.site_xpos[self.tcp].copy(), data.site_xmat[self.tcp].reshape(3, 3).copy()

    def solve_ik(self, target, desired_rotation=DOWN):
        mujoco = self.mujoco
        d = self.scratch
        target = np.asarray(target, dtype=float)
        desired_rotation = np.asarray(desired_rotation, dtype=float)
        if target.shape != (3,) or not np.isfinite(target).all():
            raise MotionRejected("Target must contain three finite coordinates")
        if desired_rotation.shape != (3, 3) or not np.isfinite(desired_rotation).all():
            raise MotionRejected("Desired tool orientation must be a finite 3x3 rotation")
        current = self.data.qpos[self.arm_q].copy()
        action = np.r_[target, Rotation.from_matrix(desired_rotation).as_quat()[[3, 0, 1, 2]]]
        self.solver.q0 = current.copy()
        # Additional seeds change only the numerical search, never the requested pose or live joints.
        random = np.random.default_rng(0)
        seeds = [("measured", current), ("reset_posture", self.rest_joints),
                 ("joint_midpoints", self.ranges.mean(axis=1)),
                 *[(f"bounded_restart_{i + 1}", random.uniform(*self.ranges.T)) for i in range(4)]]
        best = None
        attempts = []
        for label, seed in seeds:
            self.check_stop()
            mujoco.mj_copyData(d, self.model, self.data)
            d.qpos[self.arm_q] = seed
            for iteration in range(IK_MAX_ITERATIONS):
                self.check_stop()
                mujoco.mj_forward(self.model, d)
                error = np.linalg.norm(target - d.site_xpos[self.tcp])
                angle = Rotation.from_matrix(desired_rotation @ d.site_xmat[self.tcp].reshape(3, 3).T).magnitude()
                if error < .0004 and angle < .004:
                    break
                joints = self.solver.solve(action)
                if not np.isfinite(joints).all():
                    break
                d.qpos[self.arm_q] = joints
            # Recompute FK after the final update; never return the preceding iteration's residual.
            mujoco.mj_forward(self.model, d)
            error = float(np.linalg.norm(target - d.site_xpos[self.tcp]))
            angle = float(Rotation.from_matrix(desired_rotation @ d.site_xmat[self.tcp].reshape(3, 3).T).magnitude())
            joints = d.qpos[self.arm_q].copy()
            accepted = bool(error <= IK_POSITION_TOLERANCE_M and angle <= IK_ORIENTATION_TOLERANCE_RAD)
            attempts.append({"seed": label, "iterations": iteration + 1,
                "position_error_m": error, "orientation_error_rad": angle, "accepted": accepted})
            score = max(error / IK_POSITION_TOLERANCE_M, angle / IK_ORIENTATION_TOLERANCE_RAD)
            if best is None or score < best[0]:
                best = (score, joints, error, angle, d.site_xpos[self.tcp].copy(),
                        d.site_xmat[self.tcp].reshape(3, 3).copy(), label)
            if accepted:
                break
        _, joints, error, angle, position, orientation, seed = best
        self.last_result = {"backend": "robosuite.utils.ik_utils.IKSolver", "attempts": attempts,
            "selected_seed": seed, "accepted": bool(error <= IK_POSITION_TOLERANCE_M and angle <= IK_ORIENTATION_TOLERANCE_RAD),
            "requested_pose": {"position_m": target.tolist(),
                               "quaternion_xyzw": Rotation.from_matrix(desired_rotation).as_quat().tolist()},
            "fk_candidate_pose": {"position_m": position.tolist(),
                                  "quaternion_xyzw": Rotation.from_matrix(orientation).as_quat().tolist()},
            "position_error_m": error, "orientation_error_rad": angle,
            "target_minus_fk_m": (target - position).tolist(), "joint_positions_rad": joints.tolist(),
            "joint_limits_rad": self.ranges.tolist(),
            "joints_at_limits": [int(i) for i, (q, bounds) in enumerate(zip(joints, self.ranges))
                                 if np.min(np.abs(bounds - q)) < .001],
            "position_tolerance_m": IK_POSITION_TOLERANCE_M,
            "orientation_tolerance_rad": IK_ORIENTATION_TOLERANCE_RAD,
            "physics_advanced": False, "candidate_is_not_task_evidence": True}
        return joints, error


class KinematicIK:
    """The same damped pose IK for native Isaac FK, without a MuJoCo scene copy."""

    def __init__(self, robot):
        self.robot = robot

    def forward(self, joints):
        position, orientation = self.robot._kinematics.solver.compute_forward_kinematics("panda_hand", joints)
        return position + orientation @ np.array([0., 0., .1034]), orientation

    def solve_ik(self, target, desired_rotation=DOWN):
        kinematics = self.robot._kinematics
        joints = np.asarray(self.robot.get_robot_state()["joint_positions"], float)
        limits = np.asarray(kinematics.joint_limits)
        desired_rotation = np.asarray(desired_rotation, dtype=float)
        if desired_rotation.shape != (3, 3) or not np.isfinite(desired_rotation).all():
            raise MotionRejected("Desired tool orientation must be a finite 3x3 rotation")
        for _ in range(180):
            position, orientation = self.forward(joints)
            error = target - position
            rotation = Rotation.from_matrix(desired_rotation @ orientation.T).as_rotvec()
            if np.linalg.norm(error) < .0004 and np.linalg.norm(rotation) < .004:
                break
            jac = np.empty((6, 7))
            for axis in range(7):
                delta = np.zeros(7)
                delta[axis] = 1e-5
                shifted_position, shifted_orientation = self.forward(joints + delta)
                jac[:3, axis] = (shifted_position - position) / 1e-5
                jac[3:, axis] = Rotation.from_matrix(shifted_orientation @ orientation.T).as_rotvec() / 1e-5
            delta = jac.T @ np.linalg.solve(jac @ jac.T + .002 * np.eye(6), np.r_[error, rotation])
            joints = np.clip(joints + np.clip(delta, -.15, .15), limits[:, 0], limits[:, 1])
        return joints, float(np.linalg.norm(error))


class MujocoDriver:
    def __init__(self, robot, env):
        self.robot, self.env = robot, env
        self.ik = MujocoIK(env, check_stop=lambda: _check_stop(robot.stop_event))
        self.dt = float(self.ik.model.opt.timestep)

    @contextmanager
    def stream(self, samples, command, *, finger_positions=None):
        """Use affine position actuators, not normalized OSC translation commands."""
        env, model, data = self.env, self.env.sim.model._model, self.ik.data
        arm = env.robots[0]
        ids = np.asarray(arm._ref_arm_joint_actuator_indexes)
        fields = ("actuator_gainprm", "actuator_biasprm", "actuator_gaintype", "actuator_biastype",
                  "actuator_ctrlrange", "actuator_ctrllimited", "actuator_forcerange", "actuator_forcelimited")
        saved = {key: getattr(model, key)[ids].copy() for key in fields}
        controls, forces = data.ctrl.copy(), data.qfrc_applied.copy()
        integrator = model.opt.integrator
        old_pre_action = env._pre_action
        gripper = arm.gripper["right"]
        finger_ids = np.asarray(arm._ref_joint_gripper_actuator_indexes["right"])
        finger_joints = model.actuator_trnid[finger_ids, 0]
        ranges = model.jnt_range[finger_joints]
        # robosuite has two opposing finger joints, rather than upstream's tendon.
        opened = np.where(np.abs(ranges[:, 0]) > np.abs(ranges[:, 1]), ranges[:, 0], ranges[:, 1])
        finger_targets = np.zeros(len(finger_ids)) if command > 0 else opened
        previous_gripper_action = gripper.current_action.copy()
        if finger_positions is not None:
            finger_targets = np.asarray(finger_positions, dtype=float).copy()
            if finger_targets.shape != (len(finger_ids),) or not np.isfinite(finger_targets).all():
                raise MotionRejected("Initial finger-position hold is unavailable")

        def apply(action, policy_step=False):
            _check_stop(self.robot.stop_event)
            joints = next(samples)
            data.ctrl[ids] = joints
            data.ctrl[finger_ids] = finger_targets
            data.qfrc_applied[self.ik.arm_dof] = data.qfrc_bias[self.ik.arm_dof]
            self.last_target = joints.copy()

        try:
            model.actuator_gainprm[ids] = 0
            model.actuator_gainprm[ids, 0] = KP
            model.actuator_biasprm[ids] = 0
            model.actuator_biasprm[ids, 1] = -KP
            model.actuator_biasprm[ids, 2] = -KD
            model.actuator_gaintype[ids] = 0  # mjGAIN_FIXED
            model.actuator_biastype[ids] = 1  # mjBIAS_AFFINE
            model.actuator_ctrlrange[ids] = self.ik.ranges
            if getattr(self, "preserve_model_limits", False):
                joint_ids = np.asarray(arm._ref_joint_indexes)
                model.actuator_ctrllimited[ids] = model.jnt_limited[joint_ids]
                # Torque-control bounds must remain force bounds when controls become joint positions.
                for offset, identifier in enumerate(ids):
                    if saved["actuator_ctrllimited"][offset]:
                        if saved["actuator_gaintype"][offset] != 0 or saved["actuator_biastype"][offset] != 0:
                            raise MotionRejected("Native actuator control limits cannot be mapped to torque limits")
                        bounds = np.sort(saved["actuator_ctrlrange"][offset] * saved["actuator_gainprm"][offset, 0])
                        if saved["actuator_forcelimited"][offset]:
                            bounds = np.array([max(bounds[0], saved["actuator_forcerange"][offset, 0]),
                                               min(bounds[1], saved["actuator_forcerange"][offset, 1])])
                        if bounds[0] >= bounds[1]:
                            raise MotionRejected("Native actuator force limits are inconsistent")
                        model.actuator_forcerange[identifier] = bounds
                        model.actuator_forcelimited[identifier] = True
            else:
                model.actuator_ctrllimited[ids] = True
                model.actuator_forcerange[ids] = np.column_stack([-FORCE_LIMITS, FORCE_LIMITS])
                model.actuator_forcelimited[ids] = True
            model.opt.integrator = self.ik.mujoco.mjtIntegrator.mjINT_IMPLICITFAST
            env._pre_action = apply
            yield
        finally:
            env._pre_action = old_pre_action
            for key, value in saved.items():
                getattr(model, key)[ids] = value
            data.ctrl[:] = controls
            data.qfrc_applied[:] = forces
            model.opt.integrator = integrator
            gripper.current_action = (previous_gripper_action if finger_positions is not None else
                np.full(len(finger_ids), -1. if command > 0 else 1.) * np.sign(opened))
            for controller in arm.part_controllers.values():
                controller.reset_goal()


class RoboLabDriver:
    open_finger_position_m = .04

    def __init__(self, robot, env):
        self.robot, self.env = robot, env
        self.post_success_motion = False
        self.ik = KinematicIK(robot)
        native = env.env
        self.dt = float(native.step_dt if getattr(native, "_physics_handles_decimation", False) else native.physics_dt)

    @contextmanager
    def stream(self, samples, command, *, finger_positions=None):
        world = self.env
        manager = world.env.action_manager
        original = manager.apply_action
        original_step = world.step
        servo = (("joint_stiffness", world.robot.write_joint_stiffness_to_sim, KP),
                 ("joint_damping", world.robot.write_joint_damping_to_sim, KD),
                 ("joint_effort_limits", world.robot.write_joint_effort_limit_to_sim, FORCE_LIMITS))
        saved = {name: getattr(world.robot.data, name)[:, world.arm_ids].clone() for name, _, _ in servo}

        def apply():
            _check_stop(self.robot.stop_event)
            joints = next(samples)
            dtype = world.robot.data.joint_pos.dtype
            values = world.torch.as_tensor(joints[None, :], dtype=dtype, device=world.env.device)
            fingers = world.torch.full((1, len(world.finger_ids)),
                                       0. if command > 0 else self.open_finger_position_m,
                                       dtype=dtype, device=world.env.device)
            if finger_positions is not None:
                fingers = world.torch.as_tensor(np.asarray(finger_positions)[None, :], dtype=dtype, device=world.env.device)
            world.robot.set_joint_position_target(values, joint_ids=world.arm_ids)
            world.robot.set_joint_position_target(fingers, joint_ids=world.finger_ids)
            for term in manager._terms.values():
                stationary = getattr(term, "stationary_targets", None)
                if stationary is not None:
                    stationary.apply()
            self.last_target = joints.copy()

        def step(action, *, finalizing=False):
            # Hierarchical release/withdraw can outlive official success, never a failure/timeout.
            return original_step(action, finalizing=finalizing or (
                self.post_success_motion and world.terminal is True))

        try:
            for _, write, values in servo:
                write(world.torch.as_tensor(values[None, :], dtype=world.robot.data.joint_pos.dtype,
                                           device=world.env.device), joint_ids=world.arm_ids)
            manager.apply_action = apply
            world.step = step
            yield
        finally:
            world.step = original_step
            manager.apply_action = original
            for name, write, _ in servo:
                write(saved[name], joint_ids=world.arm_ids)


class IsaacDriver:
    def __init__(self, robot, env):
        self.robot, self.env = robot, env
        self.ik = KinematicIK(robot)
        self.dt = 1 / 60

    @contextmanager
    def stream(self, samples, command):
        from isaacsim.core.utils.types import ArticulationAction

        policy = self.env.motion_policy
        original = policy.get_next_articulation_action
        controller = self.env.robot.get_articulation_controller()
        kp, kd = (value.copy() for value in controller.get_gains())
        efforts = controller.get_max_efforts().copy()
        view = self.env.robot._articulation_view
        gravity = view.get_body_disable_gravity().copy()

        def apply(dt):
            _check_stop(self.robot.stop_event)
            joints = next(samples)
            self.last_target = joints.copy()
            return ArticulationAction(joint_positions=joints, joint_indices=np.arange(7))

        try:
            controller.set_gains(kps=np.r_[KP, kp[7:]], kds=np.r_[KD, kd[7:]])
            controller.set_max_efforts(FORCE_LIMITS, joint_indices=np.arange(7))
            view.set_body_disable_gravity(np.ones_like(gravity))
            policy.get_next_articulation_action = apply
            yield
        finally:
            policy.get_next_articulation_action = original
            controller.set_gains(kps=kp, kds=kd)
            controller.set_max_efforts(efforts)
            view.set_body_disable_gravity(gravity)


class JointMotion:
    enforce_workspace_bounds = True

    def __init__(self, robot, adapter, env):
        self.robot = robot
        driver = {"libero": MujocoDriver, "panda_tabletop": MujocoDriver,
                  "robolab": RoboLabDriver, "isaac_franka": IsaacDriver,
                  "isaac_franka_pick_place": IsaacDriver}[adapter.id]
        self.driver = driver(robot, env)
        self.robosuite_tool = adapter.id in {"libero", "panda_tabletop"}
        self.check_contacts = None
        self.preflight_joint_path = None
        self.last_target = np.asarray(robot.get_robot_state()["joint_positions"], float)

    def get_robot_state(self):
        state = self.robot.get_robot_state()
        if self.robosuite_tool:
            native = Rotation.from_quat(state["eef_quaternion_xyzw"]).as_matrix()
            state["eef_position"] = (np.asarray(state["eef_position"]) + native @ ROBOSUITE_TCP_OFFSET).tolist()
            state["eef_quaternion_xyzw"] = Rotation.from_matrix(native @ ROBOSUITE_TOOL_ROTATION).as_quat().tolist()
        elif isinstance(self.driver.ik, KinematicIK):
            position, rotation = self.driver.ik.forward(np.asarray(state["joint_positions"]))
            state["eef_position"] = position.tolist()
            state["eef_quaternion_xyzw"] = Rotation.from_matrix(rotation).as_quat().tolist()
        state["tool_frame"] = "embodiedjev_hand_tcp_0.1034m"
        if not self.enforce_workspace_bounds:
            state["motion_limits"] = {key: value for key, value in state.get("motion_limits", {}).items()
                                      if key not in {"workspace_low", "workspace_high"}}
        if getattr(self, "preserve_initial_gripper", False) and not getattr(self, "waypoint_gripper_initialized", False):
            state["gripper_command"] = "hold_position"
        return state

    def execute(self, option):
        robot, driver = self.robot, self.driver
        target = np.asarray(option.target, float)
        desired_orientation = np.asarray(getattr(option, "orientation", DOWN), dtype=float)
        if target.shape != (3,) or not np.isfinite(target).all():
            raise MotionRejected("Target must contain three finite coordinates")
        if (desired_orientation.shape != (3, 3) or not np.isfinite(desired_orientation).all()
                or not np.allclose(desired_orientation @ desired_orientation.T, np.eye(3), atol=1e-5)
                or not np.isclose(np.linalg.det(desired_orientation), 1., atol=1e-5)):
            raise MotionRejected("Desired tool orientation must be a proper rotation matrix")
        if self.enforce_workspace_bounds and not getattr(self, "native_model_safety", False) and (
                np.any(target < robot.workspace_low) or np.any(target > robot.workspace_high)):
            raise MotionRejected("Target outside workspace; fixed increment was not clipped")
        if option.gripper not in {None, "open", "close"} or not np.isfinite(option.seconds) or not 0 < option.seconds <= 10:
            raise MotionRejected("Invalid gripper command or motion duration")
        trajectory_seconds = getattr(option, "trajectory_seconds", None)
        settle = trajectory_seconds is not None
        if settle:
            position_tolerance = option.target_position_tolerance_m
            orientation_tolerance = option.target_orientation_tolerance_rad
            if (not np.isfinite([trajectory_seconds, position_tolerance, orientation_tolerance]).all()
                    or min(trajectory_seconds, position_tolerance, orientation_tolerance) <= 0.):
                raise MotionRejected("Invalid trajectory duration or segment pose tolerances")
            trajectory_seconds = min(trajectory_seconds, option.seconds)
        else:
            trajectory_seconds = option.seconds
        _check_stop(robot.stop_event)
        measured_reference = getattr(option, "joint_reference_samples", None)
        if measured_reference is None:
            joints, error = (driver.ik.solve_ik(target) if np.allclose(desired_orientation, DOWN, atol=1e-8)
                             else driver.ik.solve_ik(target, desired_orientation))
            diagnostics = getattr(driver.ik, "last_result", None)
            if not np.isfinite(joints).all() or not np.isfinite(error) or error > IK_POSITION_TOLERANCE_M:
                raise MotionRejected(f"IK solve failed position tolerance ({error:.4f} m)", details=diagnostics)
            if diagnostics is not None and not diagnostics["accepted"]:
                raise MotionRejected("IK solve failed orientation tolerance "
                                     f"({diagnostics['orientation_error_rad']:.4f} rad)", details=diagnostics)
        else:
            # The continuous sensor reference may reach the endpoint on a different branch
            # than a single solve from the starting pose. Validate the branch we will stream.
            measured_reference = np.asarray(measured_reference, dtype=float)
            diagnostics = getattr(driver.ik, "last_result", None)
            limits = np.asarray(driver.ik.ranges)
            if (measured_reference.ndim != 2 or measured_reference.shape[1] != len(limits)
                    or not len(measured_reference) or not np.isfinite(measured_reference).all()
                    or np.any(measured_reference < limits[:, 0]) or np.any(measured_reference > limits[:, 1])):
                raise MotionRejected("Invalid calibrated Cartesian joint reference", details=diagnostics)
            joints = measured_reference[-1]
            position, orientation = driver.ik.forward(joints)
            error = float(np.linalg.norm(position - target))
            angle = Rotation.from_matrix(desired_orientation @ orientation.T).magnitude()
            if not np.isfinite([error, angle]).all():
                raise MotionRejected("Invalid calibrated Cartesian endpoint pose", details=diagnostics)
        if measured_reference is None and getattr(option, "require_orientation_check", False):
            fk_position, fk_orientation = driver.ik.forward(joints)
            angle = Rotation.from_matrix(desired_orientation @ fk_orientation.T).magnitude()
            if np.linalg.norm(fk_position - target) > IK_POSITION_TOLERANCE_M or angle > IK_ORIENTATION_TOLERANCE_RAD:
                raise MotionRejected(f"IK pose residual rejected (orientation {angle:.4f} rad)", details=diagnostics)
        command = robot._gripper if option.gripper is None else (1. if option.gripper == "close" else -1.)
        before_state = self.get_robot_state()
        hold_initial_fingers = (getattr(self, "preserve_initial_gripper", False)
                                and not getattr(self, "waypoint_gripper_initialized", False) and option.gripper is None)
        stream_arguments = {}
        if hold_initial_fingers:
            positions = before_state.get("gripper_positions")
            if positions is None or not np.isfinite(np.asarray(positions)).all():
                raise MotionRejected("Cannot preserve initial gripper state without measured finger positions")
            stream_arguments["finger_positions"] = positions
        # A feedback-bounded segment begins at the measured joints, including
        # after an earlier segment stopped with residual tracking error.
        start_joints = np.asarray(before_state["joint_positions"]) if settle else self.last_target
        trajectory_samples = max(1, round(trajectory_seconds / driver.dt))
        reference_motion_samples = (int(np.ceil(trajectory_samples * JOINT_TRAJECTORY_RAMP_FRACTION))
                                    if measured_reference is None else trajectory_samples)

        def reference_samples():
            if measured_reference is not None:
                yield from measured_reference
                return
            yield from joint_trajectory(start_joints, joints, trajectory_seconds, driver.dt)
            hold_samples = round(option.seconds / driver.dt) - round(trajectory_seconds / driver.dt)
            yield from repeat(joints, hold_samples)

        preflight = None
        if getattr(self, "preflight_joint_path", None) is not None:
            preflight = self.preflight_joint_path(chain(
                [np.asarray(before_state["joint_positions"]), start_joints], reference_samples()))
        before_tcp = np.asarray(before_state["eef_position"])
        hand_rotation = Rotation.from_quat(before_state["eef_quaternion_xyzw"]).as_matrix()
        native_rotation = Rotation.from_quat(robot.get_robot_state()["eef_quaternion_xyzw"]).as_matrix()
        sample_count = 0
        monitor = getattr(option, "monitor", None)
        stop_reason = None

        def target_reached(state):
            rotation = Rotation.from_quat(state["eef_quaternion_xyzw"]).as_matrix()
            return (np.linalg.norm(np.asarray(state["eef_position"]) - target) <= position_tolerance
                    and Rotation.from_matrix(desired_orientation @ rotation.T).magnitude() <= orientation_tolerance)

        def checkpoint():
            nonlocal stop_reason
            if monitor is not None:
                reason = monitor()
                if reason is not None:
                    stop_reason = reason
                    raise _MonitoredStop()
            if settle and sample_count >= reference_motion_samples:
                state = self.get_robot_state()
                # The stock reference already holds its endpoint after the
                # ramp. Skip that fixed hold only with measured low velocity.
                velocities = np.asarray(state.get("joint_velocities", []), float)
                stopped = (velocities.shape == (7,) and np.isfinite(velocities).all()
                           and np.max(np.abs(velocities)) <= EARLY_ARRIVAL_MAX_JOINT_SPEED_RAD_S)
                if (sample_count >= trajectory_samples or stopped) and target_reached(state):
                    stop_reason = "segment_target_reached"
                    raise _MonitoredStop()

        def samples():
            nonlocal sample_count
            for position in reference_samples():
                sample_count += 1
                yield position
                if getattr(option, "sample_monitor", False):
                    checkpoint()

        steps = round(option.seconds * CONTROL_HZ)
        control = np.r_[np.zeros(6), command]
        before = robot.control_steps

        def motion():
            robot._gripper = command
            if getattr(self, "preserve_initial_gripper", False) and option.gripper is not None:
                self.waypoint_gripper_initialized = True
            robot._initial_orientation = desired_orientation @ hand_rotation.T @ native_rotation
            with driver.stream(samples(), command, **stream_arguments):
                try:
                    for _ in range(steps):
                        previous_count = sample_count
                        robot._step(control)
                        if sample_count == previous_count:
                            break
                        if self.check_contacts is not None and self.check_contacts():
                            raise RuntimeError("Simulator reported forbidden robot contact during joint motion.")
                        checkpoint()
                except _MonitoredStop:
                    pass
                finally:
                    self.last_target = getattr(driver, "last_target", self.last_target).copy()

        robot._primitive("incremental_joint_motion", motion)
        actual = self.get_robot_state()
        actual_tcp = np.asarray(actual["eef_position"])
        actual_rotation_delta = Rotation.from_matrix(
            Rotation.from_quat(actual["eef_quaternion_xyzw"]).as_matrix() @ hand_rotation.T).as_rotvec()
        commanded_rotation_delta = Rotation.from_matrix(desired_orientation @ hand_rotation.T).as_rotvec()
        result = {"method": MOTION_VERSION, "coordinate_frame": "world", "units": "metres",
                "requested_seconds": option.seconds, "actual_seconds": sample_count * driver.dt,
                "timing_complete": sample_count == round(option.seconds / driver.dt),
                "physics_samples": sample_count,
                "before_tcp": before_tcp.tolist(), "target_tcp": target.tolist(), "actual_tcp": actual_tcp.tolist(),
                "commanded_delta_m": (target - before_tcp).tolist(),
                "actual_delta_m": (actual_tcp - before_tcp).tolist(),
                "commanded_rotation_delta_rad": commanded_rotation_delta.tolist(),
                "actual_rotation_delta_rad": actual_rotation_delta.tolist(),
                "target_error_m": float(np.linalg.norm(actual_tcp - target)),
                "physics_dt": driver.dt, "control_steps": robot.control_steps - before,
                "ik_error_m": error, "target_joints": joints.tolist(),
                "actual_joints": actual["joint_positions"],
                "orientation_error_rad": float(np.linalg.norm(
                    Rotation.from_matrix(desired_orientation @ Rotation.from_quat(
                        actual["eef_quaternion_xyzw"]).as_matrix().T).as_rotvec()))}
        if settle:
            result.update(trajectory_seconds=trajectory_seconds, target_reached=bool(target_reached(actual)),
                          target_position_tolerance_m=position_tolerance,
                          target_orientation_tolerance_rad=orientation_tolerance)
        if monitor is not None or settle:
            completed_reason = "servo_timeout" if settle else "block_complete"
            result["stop_reason"] = stop_reason or (completed_reason if result["timing_complete"] else "physics_terminated")
        if preflight is not None:
            result["collision_preflight"] = preflight
        if diagnostics is not None:
            result["ik"] = diagnostics
        if not result["timing_complete"] and monitor is None and stop_reason != "segment_target_reached":
            raise MotionInterrupted(result)
        return result
