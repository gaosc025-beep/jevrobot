"""Numeric admission and bounded motions, never task-stage or grasp planning."""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from cap_policy.runtime.runtime_support import CONTROL_HZ
from jev_robot.embodied_motion import EARLY_ARRIVAL_MAX_JOINT_SPEED_RAD_S, JOINT_TRAJECTORY_RAMP_FRACTION
from jev_robot.waypoint_conditions import (
    CompletionClock,
    all_true,
    evaluate,
    fact,
    pose_error,
    validate_condition,
)
from jev_robot.waypoint_prompts import PROMPT_VERSION, gripper_question, motor_question
from jev_robot.waypoint_schema import (
    ARM_SELECTION,
    AXES,
    MIN_ARRIVAL_ORIENTATION_TOLERANCE_RAD,
    MIN_ARRIVAL_POSITION_TOLERANCE_M,
    SENSOR_CONDITION_EXCLUSIONS,
    ObservationRequest,
    Temporal,
    condition_nodes,
)
from jev_robot.waypoint_task import NATIVE_MODEL_SAFETY
from jev_robot.waypoint_tactile import FINGER_CONTACT_METRICS

if TYPE_CHECKING:
    from jev_robot.waypoint_sensor_placement import FittedPayload

TRANSLATION_REFERENCE_PEAK_SPEED_M_S = .14
ROTATION_REFERENCE_PEAK_SPEED_RAD_S = .8
QUINTIC_PEAK_SPEED_FACTOR = 15. / 8.
BLOCK_SECONDS = .15
SETTLE_SECONDS = .35
MAX_MOTION_SECONDS = 10.
CLOSE_APERTURE_TOLERANCE_M = .020
GRASP_DESCENT_POSITION_TOLERANCE_M = .010
REFERENCE_HOLD_POSITION_LIMIT_M = .006
REFERENCE_HOLD_ORIENTATION_LIMIT_RAD = .06
LOCAL_STALL_ROUNDS = 6
LOCAL_STALL_SECONDS = .6
LOCAL_MOTION_RETRY_SECONDS = 3.
LOCAL_MOTION_RETRY_PROGRESS_RATIO = .1
LOCAL_POSITION_PROGRESS_M = .0002
LOCAL_ORIENTATION_PROGRESS_RAD = .001
LOCAL_APERTURE_PROGRESS_M = .00001
MAX_MOTOR_ANSWER_REJECTIONS = 5
SENSOR_PATH_STOP_DWELL = Temporal(mode="continuous", hold_seconds=.10)


class MotorAnswerRejected(ValueError):
    """A channel answer failed validation, not evidence of a bad physical plan."""


class PlanFieldError(ValueError):
    def __init__(self, path, error, *, kind="invalid_field"):
        super().__init__(f"{'.'.join(map(str, path))}: {error}")
        self.violations = [{"path": path, "type": kind, "message": str(error)}]


class PlanConditionError(PlanFieldError):
    def __init__(self, path, error, *, kind="invalid_condition"):
        super().__init__(path, error, kind=kind)


class UnexecutedActionError(ValueError):
    """Preserve the missing executable fields for a bounded protocol repair."""

    def __init__(self, action, *, executor):
        message = (f"Sensor objective claims physical action '{action}' without an executable "
                   f"{executor} subtask")
        super().__init__(message)
        self.violations = ([{
            "path": ["waypoint", "motion"], "type": "unexecuted_physical_action",
            "required_executor": executor,
            "message": "Cartesian movement requires kind=pose/path with a numeric reference; command text "
                       "does not move the robot. Choose and measure the reference, do not copy the rejected none.",
        }] if executor == "cartesian" else []) + [{
            "path": ["waypoint", "subtasks"], "type": "unexecuted_physical_action",
            "required_executor": executor,
            "message": ("Include translate/rotate/pose with motion_ref=motion and the required world axes. "
                        "A numeric reference without a motor subtask cannot execute the movement."
                        if executor == "cartesian" else
                        "Include mode=gripper with gripper_target=open/close for the intended jaw action. "
                        "A wait cannot operate the gripper."),
        }]


# A stationary waypoint may verify an effect, but it cannot perform an action
# that exists only in prose. Keep this deliberately high-signal: verification
# commands such as "observe the released object" remain valid.
_STATIONARY_MOTION_CLAIMS = re.compile(
    r"(?:^|[.!?;,]|\b(?:then|and)\b)\s*(?:now\s+)?"
    r"(descend|lower|raise|lift|approach|withdraw|move|shift|translate|rotate|reorient|ascend|test[- ]lift)\b",
    re.IGNORECASE | re.MULTILINE,
)
_STATIONARY_GRIPPER_CLAIMS = re.compile(
    r"(?:^|[.!?;,]|\b(?:then|and)\b)\s*(?:now\s+)?"
    r"((?:close|open)\s+(?:the\s+)?(?:jaws?|gripper|tool)\b|"
    r"(?:attempt|perform|test)\s+(?:a\s+)?(?:jaw|jaws|gripper)\s+closure\b)",
    re.IGNORECASE | re.MULTILINE,
)


def stationary_action_claim(motion_kind, commands, *, has_gripper=False):
    """Identify missing executors when there is no motor subtask."""
    text = "\n".join(commands)
    match = _STATIONARY_MOTION_CLAIMS.search(text)
    if match is not None:
        return match.group(1), "cartesian"
    if motion_kind in ("pose", "path"):
        return "numeric motion reference", "cartesian"
    if not has_gripper:
        match = _STATIONARY_GRIPPER_CLAIMS.search(text)
        if match is not None:
            return match.group(1), "gripper"
    return None


def action_space():
    return {"protocol": "gpt-waypoint-hierarchy-v2", "requests_per_motor_round": {"gpt": 0, "jev": 2},
        "planner_trigger": "initial objective, verified finish, or bounded explicit replan",
        "planner_objective": "one bounded local interaction graph; dependent motion/gripper/wait/verification stages share one GPT plan",
        "planner_boundary": "Plan transport from a fresh observation after the pickup lift. Replan when new geometry, an outcome or schema limits change the next action.",
        "planner_efficiency": "Group supported stages of the same local effect with dependent subtasks.",
        "planner_feedback": "Measurements and declared guards continue during local execution.",
        "planner_terminal_actions": "During placement, include the task-required descent and dependent release when the landing is grounded.",
        "shared_motion_reference": "All motor subtasks share one path cursor. Use end_pose_index on each "
            "motor subtask in an ordered after chain for stops at explicit path poses, e.g. before closing "
            "the jaws and before release. Motor done_when=pose_reached checks its stage pose; waypoint "
            "completion checks the final pose. With null indices the legacy final endpoint is shared.",
        "subtasks": ["translate", "rotate", "pose", "gripper", "wait"],
        "wait_done_when": "local_completion waits for the original effect and temporal policy; only wait.done_when may reference it",
        "wait_execution": "A selected until_done wait continues in guarded bounded blocks without repeated Jev requests while it is the only enabled subtask; each block still consumes subtask/task decision budgets and the task physics budget. Completion, alternatives, or exhausted budgets return control to Jev.",
        "sensor_waypoint_acceptance": "In sensor-only mode, an intermediate waypoint is accepted after the declared TCP endpoint position/orientation and required robot commands are reached under safety, trusted-constraint and path guards. Grasp coupling, visual goal labels and placement/stability evidence remain diagnostics; they do not gate the local waypoint. Official task success remains a separate terminal decision.",
        "controls": ["finish", "reobserve", "replan"], "motor_frame": "world",
        "reference_hold_correction": "Motor requests may include bounded Jev-selected corrections for constrained coordinates held fixed in the current segment, even when absent from the subtask's primary axes. They restore the frozen reference, never add a new target or relax arrival/path/safety guards.",
        "reference_hold_position_limit_m": REFERENCE_HOLD_POSITION_LIMIT_M,
        "reference_hold_orientation_limit_rad": REFERENCE_HOLD_ORIENTATION_LIMIT_RAD,
        "reference_hold_path_limit": "Recovery is also bounded by the declared path corridor; acceptance tolerances are unchanged.",
        "local_motion_stall": {"minimum_rounds": LOCAL_STALL_ROUNDS,
            "minimum_physics_seconds": LOCAL_STALL_SECONDS,
            "position_progress_m": LOCAL_POSITION_PROGRESS_M,
            "orientation_progress_rad": LOCAL_ORIENTATION_PROGRESS_RAD,
            "scope": "Cumulative measured error improvement within one subtask and path segment; completed subtasks do not stall."},
        "local_gripper_stall": {"minimum_rounds": LOCAL_STALL_ROUNDS,
            "minimum_physics_seconds": LOCAL_STALL_SECONDS,
            "aperture_progress_m": LOCAL_APERTURE_PROGRESS_M,
            "scope": "A measured aperture plateau returns control to planning without changing the declared threshold, "
                "inferring contact or marking a grasp complete."},
        "max_consecutive_motor_answer_rejections": MAX_MOTOR_ANSWER_REJECTIONS,
        "subtask_decision_accounting": "Only admitted physical execution attempts consume subtask decisions; rejected channel answers still consume task decisions and model requests.",
        "translation_norm_per_block_m": None,
        "translation_reference_peak_speed_m_s": TRANSLATION_REFERENCE_PEAK_SPEED_M_S,
        "translation_duration_rule": "distance-scaled reference timing; shorten target if time budget is insufficient",
        "rotation_norm_per_block_rad": None,
        "rotation_reference_peak_speed_rad_s": ROTATION_REFERENCE_PEAK_SPEED_RAD_S,
        "rotation_duration_rule": "angle-scaled reference timing; shorten target if time budget is insufficient",
        "trajectory_reference_ramp_fraction": JOINT_TRAJECTORY_RAMP_FRACTION,
        "trajectory_reference_peak_factor": QUINTIC_PEAK_SPEED_FACTOR,
        "block_seconds": BLOCK_SECONDS,
        "block_quantum_seconds": 1. / CONTROL_HZ,
        "motion_max_seconds": MAX_MOTION_SECONDS,
        "segment_position_tolerance_m": MIN_ARRIVAL_POSITION_TOLERANCE_M,
        "segment_orientation_tolerance_rad": MIN_ARRIVAL_ORIENTATION_TOLERANCE_RAD,
        "arrival_tolerance_policy": "Path, subtask and waypoint arrival use at least 0.005 m and 0.1 rad. "
                                    "Wider declared arrival tolerances are retained.",
        "motion_completion": "measured segment pose reached after the reference ramp with low encoder speed, or after nominal trajectory; bounded timeout and guards remain active",
        "max_local_path_length_m": None,
        "project_workspace_bounds_enforced": False,
        "mujoco_safety_policy": NATIVE_MODEL_SAFETY,
        "mujoco_project_workspace_bounds": None,
        "mujoco_project_path_deviation_limit_m": None,
        "mujoco_project_contact_filter": False,
        "servo_position_tolerance_m": MIN_ARRIVAL_POSITION_TOLERANCE_M,
        "servo_orientation_tolerance_rad": MIN_ARRIVAL_ORIENTATION_TOLERANCE_RAD,
        "scene_preparation": {"action": "bounded measured-pose/finger hold before planning",
                              "max_physics_seconds": 1.5, "position_stability_m": .0005,
                              "orientation_stability_rad": .01, "consecutive_stable_blocks": 3},
        "automatic_initialization": False, "automatic_cleanup": False}


def scene_stability(spec, before, after):
    maximum_position = maximum_rotation = 0.
    for name, entity in spec.entities.items():
        if name == "robot" or entity.kind == "joint":
            continue
        previous, current = (fact(item, name + ".position") for item in (before, after))
        old_q, new_q = (fact(item, name + ".orientation") for item in (before, after))
        if any(value is None for value in (previous, current, old_q, new_q)):
            return {"stable": False, "unavailable_entity_id": name}
        maximum_position = max(maximum_position, float(np.linalg.norm(np.asarray(current) - previous)))
        maximum_rotation = max(maximum_rotation, float((Rotation.from_quat(new_q) * Rotation.from_quat(old_q).inv()).magnitude()))
    return {"stable": maximum_position <= .0005 and maximum_rotation <= .01,
            "maximum_position_delta_m": maximum_position, "maximum_rotation_delta_rad": maximum_rotation}


def evidence_ids(spec):
    return (set(spec.entities) | set(spec.metrics) | set(spec.events) | set(spec.capabilities)
            | set(spec.contact_profiles) | spec.goal_ids())


def _requires_pose_in_every_branch(condition, completion_test=None):
    if condition.kind == "pose_reached":
        return True
    if condition.kind == "local_completion" and completion_test is not None:
        return _requires_pose_in_every_branch(completion_test)
    if condition.kind == "all":
        return any(_requires_pose_in_every_branch(child, completion_test) for child in condition.conditions)
    if condition.kind == "any":
        return all(_requires_pose_in_every_branch(child, completion_test) for child in condition.conditions)
    return False


def validate_answer(answer, spec, *, require_arm=False):
    if not set(answer.evidence_refs) <= evidence_ids(spec):
        raise ValueError("Planner cited unregistered evidence")
    if request := answer.observation_request:
        if request.query_id == "segment_surface" and request.query_id not in spec.capabilities:
            raise ValueError("Camera surface measurement is unavailable")
        if request.query_id == "snapshot" and not set(request.entity_ids) <= spec.entities.keys():
            raise ValueError("Observation request contains unknown entities")
    if answer.status != "waypoint":
        return
    plan = answer.waypoint
    if plan.arm is not None and (ARM_SELECTION not in spec.capabilities
                                 or plan.arm not in spec.tool.get("arm_sides", ())):
        raise PlanFieldError(["waypoint", "arm"], "Requested arm is unavailable")
    if require_arm and ARM_SELECTION in spec.capabilities and plan.arm is None:
        raise PlanFieldError(["waypoint", "arm"], "Choose left or right for this waypoint")
    if not set(plan.goal_links) <= spec.goal_ids():
        raise PlanFieldError(["waypoint", "goal_links"], "Unknown goal reference")
    if not set(plan.focus_entity_ids) <= spec.entities.keys():
        raise PlanFieldError(["waypoint", "focus_entity_ids"], "Unknown focus entity")
    if not set(plan.required_capabilities) <= set(spec.capabilities):
        raise PlanFieldError(["waypoint", "required_capabilities"], "Required capability is unsupported")
    motion = plan.motion
    sensor_driven = spec.source.startswith("robot_sensors/")
    if sensor_driven:
        if not any(task.motion_ref for task in plan.subtasks):
            action = stationary_action_claim(motion.kind, [plan.command, *(task.command for task in plan.subtasks)],
                has_gripper=any(task.mode == "gripper" for task in plan.subtasks))
            if action is not None:
                raise UnexecutedActionError(action[0], executor=action[1])
        if (motion.kind == "none" and all(task.mode == "wait" for task in plan.subtasks)
                and all(node.kind in {"all", "any", "not", "elapsed_time"}
                        for node in condition_nodes(plan.completion.test))):
            raise PlanConditionError(["waypoint", "completion", "test"], "Sensor wait-only objectives require a measured effect condition; elapsed time alone "
                             "cannot establish a manipulation effect. Supply an executable numeric motion or wait "
                             "for an actual registered sensor condition; do not substitute a timed hold for motion.")
    if motion.kind != "none":
        if motion.frame_id not in spec.frames or motion.anchor_policy != "freeze_at_activation":
            raise PlanFieldError(["waypoint", "motion"], "Unregistered frame or unsupported follow_frame")
        if motion.kind == "path" and "short_path" not in spec.capabilities:
            raise PlanFieldError(["waypoint", "motion"], "Path execution is unavailable")
        if (motion.kind == "path" and spec.tool.get("safety_policy") != NATIVE_MODEL_SAFETY
                and motion.max_deviation_m is None):
            raise PlanFieldError(["waypoint", "motion", "max_deviation_m"], "Non-native policy requires a path deviation limit")

    def check(condition, path, role="effect"):
        try:
            validate_condition(condition, spec, has_motion=motion.kind != "none", allow_local_completion=role == "wait",
                               disallowed_kinds=SENSOR_CONDITION_EXCLUSIONS[role] if sensor_driven else ())
        except ValueError as error:
            raise PlanConditionError(["waypoint", *path], error) from error

    check(plan.completion.test, ["completion", "test"])
    for index, condition in enumerate(plan.invariants):
        check(condition, ["invariants", index], "guard")
    if motion.kind == "path" and motion.stop_when is not None:
        path = ["waypoint", "motion", "stop_when"]
        if sensor_driven and any(
                node.kind in {"pose_reached", "elapsed_time"}
                or (node.kind == "fact_equals" and node.fact_ref == "robot.gripper_command")
                or (node.kind == "metric_compare" and node.metric_ref == "robot.gripper_aperture_m")
                for node in condition_nodes(motion.stop_when)):
            raise PlanConditionError(path, ValueError("Path stop_when is only for early aborts based on "
                "measured hazards, not arrival, timers or jaw progress. Put arrival and jaw completion in "
                "subtask.done_when. Use maintain to guard the jaw command; use null for normal paths."))
        check(motion.stop_when, path[1:], "guard")
    # Only stages shared by every route to the final pose can block that pose.
    stages = {task.id: task for task in plan.subtasks}

    def prerequisites(task):
        pending = list(task.after)
        required = set()
        while pending:
            parent = pending.pop()
            if parent not in required:
                required.add(parent)
                pending.extend(stages[parent].after)
        return required

    endpoint_motors = [task for task in plan.subtasks if task.motion_ref and
                       (task.end_pose_index is None or task.end_pose_index == len(motion.poses) - 1)]
    before_endpoint = set.intersection(*(prerequisites(task) for task in endpoint_motors)) if endpoint_motors else set()
    for index, task in enumerate(plan.subtasks):
        if sensor_driven and task.repeat_policy != "until_done":
            raise PlanFieldError(["waypoint", "subtasks", index, "repeat_policy"],
                                 "Sensor subtasks must remain repeatable until their measured done condition")
        path = ["subtasks", index]
        # A jaw/wait stage can legitimately hold a pose already reached by a
        # prior stage. A Cartesian stage cannot require its own arrival to move.
        guard_role = "guard" if task.motion_ref is not None or motion.kind == "none" else "effect"
        for guard_index, condition in enumerate(task.maintain):
            check(condition, [*path, "maintain", guard_index], guard_role)
        check(task.done_when, [*path, "done_when"], "wait" if task.mode == "wait" else "effect")
        if (task.id in before_endpoint and task.mode in {"gripper", "wait"}
                and _requires_pose_in_every_branch(task.done_when, plan.completion.test)):
            raise PlanConditionError(["waypoint", *path, "done_when"],
                f"{task.id} blocks the motion it needs: pose_reached resolves to the final path pose. "
                "Choose the jaw command for a jaw action, or wait on an intermediate measurement.",
                kind="stage_requires_final_pose")
        if task.entry_when is not None:
            check(task.entry_when, [*path, "entry_when"], guard_role)
        if task.contact_profile_ref is not None:
            profile = spec.contact_profiles.get(task.contact_profile_ref)
            if profile is None or not set(profile["entity_ids"]) <= set(plan.focus_entity_ids):
                raise PlanFieldError(["waypoint", *path, "contact_profile_ref"], "Unregistered or out-of-focus contact profile")
        if task.mode == "gripper" and "gripper_command" not in spec.capabilities:
            raise PlanFieldError(["waypoint", *path, "mode"], "Gripper control unavailable")
    if plan.completion.temporal.mode == "event_since_activation":
        def requires_positive_event(condition):
            if condition.kind == "event_observed":
                return True
            if condition.kind in {"all", "any"}:
                values = [requires_positive_event(child) for child in condition.conditions]
                return any(values) if condition.kind == "all" else all(values)
            return False

        if not requires_positive_event(plan.completion.test):
            raise PlanConditionError(["waypoint", "completion"], "Every successful branch of event completion must require a positive registered event")
    for index, effect in enumerate(plan.expected_effects):
        if effect.metric_ref not in spec.metrics:
            raise PlanFieldError(["waypoint", "expected_effects", index, "metric_ref"], "Expected effect references an unknown metric")
        if effect.trend in {"increase", "decrease"} and spec.metrics[effect.metric_ref].kind != "number":
            raise ValueError("Directional expected effects require scalar metrics")


def _resolve_pose(pose, frame, observation):
    current_p = np.asarray(fact(observation, "robot.tcp_position"), float)
    current_r = Rotation.from_quat(fact(observation, "robot.tcp_orientation")).as_matrix()
    basis = Rotation.from_quat(frame["quaternion_xyzw"]).as_matrix()
    origin = np.asarray(frame["position"])
    local = (current_p - origin) @ basis
    mask = [axis in pose.position.axes and pose.position.mode != "unconstrained" for axis in "xyz"]
    if pose.position.mode == "target":
        for index, axis in enumerate("xyz"):
            if axis in pose.position.axes:
                local[index] = pose.position.value_m[index]
    target_p = origin + basis @ local
    target_r = (basis @ Rotation.from_quat(pose.orientation.quaternion_xyzw).as_matrix()
                if pose.orientation.mode == "target" else current_r)
    return {"position": target_p.tolist(), "orientation": target_r.tolist(),
            "position_mask": mask, "position_basis": basis.tolist(),
            "orientation_constrained": pose.orientation.mode != "unconstrained"}


def _grasp_descent_stages(plan, poses, start_position):
    if not plan.staged_path or plan.motion.frame_id != "world":
        return frozenset()
    stages = set()
    for task, following in zip(plan.subtasks, plan.subtasks[1:]):
        end = task.end_pose_index
        if (end is None or end == len(poses) - 1 or task.mode != "translate" or task.axes != ["z"]
                or following.gripper_target != "close"):
            continue
        previous = poses[end - 1]["position"] if end else start_position
        if poses[end]["position"][2] < previous[2]:
            stages.add(task.id)
    return frozenset(stages)


def _arrival_tolerances(plan, grasp_descent_stages):
    def relax(condition, position_floor=MIN_ARRIVAL_POSITION_TOLERANCE_M):
        if condition.kind in {"all", "any"}:
            return condition.model_copy(update={"conditions": [relax(child, position_floor)
                                                               for child in condition.conditions]})
        if condition.kind == "not":
            return condition.model_copy(update={"condition": relax(condition.condition)})
        if condition.kind == "pose_reached":
            return condition.model_copy(update={
                "position_tolerance_m": max(condition.position_tolerance_m, position_floor),
                "orientation_tolerance_rad": max(condition.orientation_tolerance_rad,
                                                 MIN_ARRIVAL_ORIENTATION_TOLERANCE_RAD),
            })
        return condition

    motion = plan.motion
    if motion.kind == "path":
        motion = motion.model_copy(update={
            "segment_position_tolerance_m": max(motion.segment_position_tolerance_m,
                                                MIN_ARRIVAL_POSITION_TOLERANCE_M),
            "segment_orientation_tolerance_rad": max(motion.segment_orientation_tolerance_rad,
                                                     MIN_ARRIVAL_ORIENTATION_TOLERANCE_RAD),
        })
    return plan.model_copy(update={"motion": motion,
        "subtasks": [task.model_copy(update={"done_when": relax(task.done_when,
            GRASP_DESCENT_POSITION_TOLERANCE_M if task.id in grasp_descent_stages
            else MIN_ARRIVAL_POSITION_TOLERANCE_M)}) for task in plan.subtasks],
        "completion": plan.completion.model_copy(update={"test": relax(plan.completion.test)}),
    })


def _close_aperture_tolerance(plan, *, relax_invariants=False):
    adjusted = set()

    def relax(condition, *, completion=False):
        if condition.kind in {"all", "any"}:
            children = [relax(child, completion=completion) for child in condition.conditions]
            return condition.model_copy(update={"conditions": children})
        if (condition.kind == "metric_compare" and condition.metric_ref == "robot.gripper_aperture_m"
                and condition.unit == "m" and condition.op in {"lt", "le"}
                and 0. <= condition.value < CLOSE_APERTURE_TOLERANCE_M):
            original = (condition.op, condition.value)
            if not completion or original in adjusted:
                adjusted.add(original)
                return condition.model_copy(update={"op": "le", "value": CLOSE_APERTURE_TOLERANCE_M})
        return condition

    subtasks = [task.model_copy(update={"done_when": relax(task.done_when)})
                if task.gripper_target == "close" else task for task in plan.subtasks]
    if adjusted:
        completion = plan.completion.model_copy(update={"test": relax(plan.completion.test, completion=True)})
        plan = plan.model_copy(update={"subtasks": subtasks, "completion": completion})
    if relax_invariants:
        plan = plan.model_copy(update={"invariants": [relax(condition) for condition in plan.invariants]})
    return plan


@dataclass
class ActiveWaypoint:
    plan: object
    id: str
    revision: int
    episode_id: str
    task_spec_hash: str
    activation_observation_id: int
    activation_sequence: int
    activated_seconds: float
    frame_id: str
    poses: list[dict]
    frame_snapshot: dict
    start_pose: dict
    trusted_constraints: list
    scene_dependencies: dict
    allowed_change_entities: set
    sensor_effect_refs: set = field(default_factory=set)
    planner_request_id: int | None = None
    cursor: int = 0
    status: str = "active"
    running: str | None = None
    subtask_states: dict = field(default_factory=dict)
    decisions: dict = field(default_factory=dict)
    physics_seconds: dict = field(default_factory=dict)
    completion_clock: CompletionClock = field(default_factory=CompletionClock)
    path_stop_clock: CompletionClock = field(default_factory=CompletionClock)
    subtask_completion_clocks: dict = field(default_factory=dict)
    last_completion: bool | None = None
    native_model_safety: bool = False
    sensor_driven: bool = False
    trajectory_ramp_fraction: float = JOINT_TRAJECTORY_RAMP_FRACTION
    nominal_stage_positions: tuple = ()
    grasp_descent_stages: frozenset[str] = frozenset()
    fitted_drawer_payload: FittedPayload | None = None
    pickup_target: str | None = None
    # Local depth samples bound to this activation only. Never sent to the models.
    pickup_obstacles: dict[str, np.ndarray] | None = field(default=None, repr=False, compare=False)

    @property
    def pose(self):
        return self.poses[self.cursor] if self.poses else None

    @classmethod
    def activate(cls, answer, spec, observation, revision, *, relax_closed_jaw_invariants=False):
        validate_answer(answer, spec)
        ramp_fraction = spec.tool.get("trajectory_reference_ramp_fraction", JOINT_TRAJECTORY_RAMP_FRACTION)
        if (isinstance(ramp_fraction, bool) or not isinstance(ramp_fraction, (int, float))
                or not np.isfinite(ramp_fraction) or not 0 < ramp_fraction <= 1.):
            raise ValueError("Trajectory reference ramp fraction must be finite and in (0, 1]")
        plan = answer.waypoint
        motion = plan.motion
        if plan.arm is not None and fact(observation, "robot.active_arm") != plan.arm:
            raise PlanFieldError(["waypoint", "arm"], "Activation requires a fresh observation of the requested arm")
        if observation["task_spec_hash"] != spec.fingerprint:
            raise ValueError("TaskSpec changed before activation")
        frame, poses = {}, []
        if motion.kind != "none":
            frame = ({"position": [0., 0., 0.], "quaternion_xyzw": [0., 0., 0., 1.]}
                     if motion.frame_id == "world" else observation["frames"].get(motion.frame_id))
            if frame is None:
                raise ValueError("Reference frame is unavailable in activation snapshot")
            poses = [_resolve_pose(pose, frame, observation) for pose in
                     (motion.poses if motion.kind == "path" else [motion])]
            has_pose_test = any(node.kind == "pose_reached" for condition in
                [plan.completion.test, *[task.done_when for task in plan.subtasks]] for node in condition_nodes(condition))
            if has_pose_test and not any(any(pose["position_mask"]) or pose["orientation_constrained"] for pose in poses):
                raise ValueError("Fully unconstrained motion cannot prove pose completion")
        start_position = fact(observation, "robot.tcp_position")
        sensor_driven = spec.source.startswith("robot_sensors/")
        grasp_descent_stages = _grasp_descent_stages(plan, poses, start_position) if sensor_driven else frozenset()
        plan = _arrival_tolerances(plan, grasp_descent_stages)
        if sensor_driven:
            already_closed = fact(observation, "robot.gripper_command") == "closed"
            plan = _close_aperture_tolerance(plan, relax_invariants=relax_closed_jaw_invariants and already_closed)
        active = cls(plan, f"wp_{revision:04d}", revision, observation["episode_id"], spec.fingerprint,
            observation["observation_id"], max((event["sequence"] for event in observation["events"]), default=0),
            observation["sim_seconds"], motion.frame_id if motion.kind != "none" else "world", poses, frame,
            start_pose={"position": start_position,
                        "orientation": Rotation.from_quat(fact(observation, "robot.tcp_orientation")).as_matrix().tolist()},
            trusted_constraints=spec.constraints,
            sensor_effect_refs={name for name, definition in spec.metrics.items()
                                if definition.source.startswith(("sensor_verifier/", "sensor_fusion/", "rgbd/"))},
            native_model_safety=spec.tool.get("safety_policy") == NATIVE_MODEL_SAFETY,
            sensor_driven=sensor_driven,
            trajectory_ramp_fraction=float(ramp_fraction),
            nominal_stage_positions=tuple(pose["position"] for pose in poses) if plan.staged_path else (),
            grasp_descent_stages=grasp_descent_stages,
            scene_dependencies={name: {"position": fact(observation, name + ".position"),
                "orientation": fact(observation, name + ".orientation"),
                **({"visual_motion": observation.get("geometry", {}).get(name, {}).get("visual_motion")}
                   if spec.source.startswith("robot_sensors/") else {})} for name, entity in spec.entities.items()
                if name != "robot" and entity.kind != "joint"},
            allowed_change_entities={spec.metrics[effect.metric_ref].entity_id for effect in plan.expected_effects
                                     if effect.trend != "maintain"},
            subtask_states={task.id: "ready" for task in plan.subtasks},
            decisions={task.id: 0 for task in plan.subtasks}, physics_seconds={task.id: 0. for task in plan.subtasks})
        active.refresh(observation)
        # Joint-driven link motion is one declared mechanical change, not stale
        # geometry. Expand through trusted parent relationships, never names.
        for identifier in list(active.allowed_change_entities):
            parent = spec.entities[identifier].parent_id
            while parent is not None:
                active.allowed_change_entities.add(parent)
                parent = spec.entities[parent].parent_id
        changed = True
        while changed:
            previous = len(active.allowed_change_entities)
            active.allowed_change_entities.update(entity.id for entity in spec.entities.values()
                if entity.parent_id in active.allowed_change_entities)
            changed = previous != len(active.allowed_change_entities)
        return active

    def check_identity(self, observation):
        if observation["episode_id"] != self.episode_id or observation["task_spec_hash"] != self.task_spec_hash:
            raise ValueError("Episode reset or TaskSpec identity changed")
        if observation["observation_id"] < self.activation_observation_id:
            raise ValueError("Stale observation predates activation")

    def _is_sensor_effect_ref(self, reference):
        return (reference in self.sensor_effect_refs or reference.endswith(".motion_coupled")
                or reference == "task.success"
                or (reference.startswith("goal_") and reference.endswith(".satisfied")))

    def _is_sensor_effect_condition(self, condition):
        return any(
            (node.kind == "fact_equals" and self._is_sensor_effect_ref(node.fact_ref))
            or (node.kind == "metric_compare" and self._is_sensor_effect_ref(node.metric_ref))
            for node in condition_nodes(condition))

    def needs_visual_motion_samples(self, events):
        if any(ref in self.sensor_effect_refs for ref in events.values()):
            return True  # The event ledger needs the transition, even between decision frames.
        conditions = [*self.trusted_constraints, self.plan.completion.test,
                      getattr(self.plan.motion, "stop_when", None)]
        conditions.extend(task.done_when for task in self.plan.subtasks
                          if task.mode == "wait" and self.subtask_states[task.id] != "completed")
        return any(self._is_sensor_effect_condition(test) for test in conditions if test is not None)

    def _without_sensor_effects(self, condition, *, ignore_finger_touch=False):
        """Project diagnostic sensor feedback out of executable conditions."""
        if condition.kind in {"fact_equals", "metric_compare"}:
            reference = condition.fact_ref if condition.kind == "fact_equals" else condition.metric_ref
            return (None if self._is_sensor_effect_ref(reference)
                    or (ignore_finger_touch and reference in FINGER_CONTACT_METRICS) else condition)
        if condition.kind in {"all", "any"}:
            children = [filtered for child in condition.conditions
                        if (filtered := self._without_sensor_effects(
                            child, ignore_finger_touch=ignore_finger_touch)) is not None]
            if not children:
                return None
            return children[0] if len(children) == 1 else condition.model_copy(update={"conditions": children})
        if condition.kind == "not":
            child = self._without_sensor_effects(condition.condition, ignore_finger_touch=ignore_finger_touch)
            return None if child is None else condition.model_copy(update={"condition": child})
        return condition

    def _execution_conditions(self, conditions, *, ignore_sensor_effects, ignore_finger_touch=False):
        if not ignore_sensor_effects:
            return list(conditions)
        return [filtered for condition in conditions
                if (filtered := self._without_sensor_effects(
                    condition, ignore_finger_touch=ignore_finger_touch)) is not None]

    def _guard_conditions(self, task, *, ignore_sensor_effects):
        trusted = self._execution_conditions(self.trusted_constraints, ignore_sensor_effects=ignore_sensor_effects)
        # Anonymous touch remains measured feedback and grasp acceptance, not a
        # per-sample motion interlock. Explicit trusted constraints stay binding.
        local = self._execution_conditions([*self.plan.invariants, *(task.maintain if task else [])],
            ignore_sensor_effects=ignore_sensor_effects, ignore_finger_touch=ignore_sensor_effects)
        return [*trusted, *local]

    def guards(self, observation, task=None, *, ignore_sensor_effects=False):
        self.check_identity(observation)
        conditions = self._guard_conditions(task, ignore_sensor_effects=ignore_sensor_effects)
        return all_true([fact(observation, "safety.clear"),
                         *[evaluate(condition, observation, self) for condition in conditions]])

    def observe_path_stop(self, observation):
        motion = self.plan.motion
        if motion.kind != "path" or motion.stop_when is None:
            return None
        result = evaluate(motion.stop_when, observation, self)
        if self.sensor_driven:
            result = self.path_stop_clock.update(result, observation, SENSOR_PATH_STOP_DWELL,
                max_gap=observation["monitor_interval_seconds"] * 1.5)
        if result is not True:
            return None
        return {"condition": motion.stop_when.model_dump(), "observation_id": observation["observation_id"],
                "physics_step": observation["physics_step"],
                "confirmed_physics_seconds": observation["sim_seconds"] - self.path_stop_clock.since
                if self.sensor_driven else 0.}

    def refresh(self, observation, *, ignore_sensor_effects=False):
        self.check_identity(observation)
        expression = evaluate(self.plan.completion.test, observation, self, final_pose=True)
        self.last_completion = self.completion_clock.update(expression, observation,
            self.plan.completion.temporal, max_gap=observation["monitor_interval_seconds"] * 1.5)
        # A future stage cannot be completed by an initial fact before its
        # prerequisites. Iterate so dependency order need not match list order.
        for _ in self.plan.subtasks:
            changed = False
            for task in self.plan.subtasks:
                if self.subtask_states[task.id] not in {"ready", "running", "suspended"}:
                    continue
                if not all(self.subtask_states[parent] == "completed" for parent in task.after):
                    continue
                if self.subtask_states[task.id] != "running" and not self.gripper_handoff_ready(task, observation):
                    continue
                # A dormant conditional branch must survive its pre-trigger state.
                if self.subtask_states[task.id] == "ready" and task.entry_when is not None:
                    entry = (self._without_sensor_effects(task.entry_when)
                             if ignore_sensor_effects else task.entry_when)
                    if entry is not None and evaluate(entry, observation, self) is not True:
                        continue
                done = self.subtask_result(task, observation,
                    ignore_sensor_effects=ignore_sensor_effects, update_hold=True)
                if done is True:
                    self.subtask_states[task.id] = "completed"
                    changed = True
                    if self.running == task.id:
                        self.running = None
            if not changed:
                break
        return self.last_completion

    def subtask_result(self, task, observation, *, ignore_sensor_effects=False, update_hold=False):
        result = (self._command_subtask_result(task, observation, ignore_sensor_effects=True)
                  if ignore_sensor_effects and task.mode != "wait" else
                  evaluate(task.done_when, observation, self, final_pose=True, pose_index=task.end_pose_index))
        if task.done_hold_seconds == 0 or self.subtask_states[task.id] == "completed":
            return result
        clock = self.subtask_completion_clocks.setdefault(task.id, CompletionClock())
        if update_hold:
            # Only an executing subtask can earn its own continuous physical dwell.
            expression = all_true([result, self.subtask_states[task.id] == "running",
                self.guards(observation, task, ignore_sensor_effects=ignore_sensor_effects)])
            return clock.update(expression, observation,
                Temporal(mode="continuous", hold_seconds=task.done_hold_seconds),
                max_gap=observation["monitor_interval_seconds"] * 1.5)
        held = (clock.since is not None and clock.last_step == observation["physics_step"]
                and clock.last_time == observation["sim_seconds"]
                and observation["sim_seconds"] - clock.since + 1e-9 >= task.done_hold_seconds)
        return all_true([result, held])

    def _pose_result(self, condition, observation, *, pose_index=None):
        nodes = [node for node in condition_nodes(condition) if node.kind == "pose_reached"]
        return None if not nodes else all_true(evaluate(node, observation, self, final_pose=True,
                                                       pose_index=pose_index) for node in nodes)

    def _final_pose_result(self, observation):
        if not self.poses:
            return None
        if self.plan.motion.kind == "path" and self.cursor != len(self.poses) - 1:
            return False
        pose = self.poses[-1]
        error = pose_error(observation, pose)
        if error is None:
            return None
        dp, dr = error
        local = dp @ np.asarray(pose["position_basis"])
        if not any(pose["position_mask"]) and not pose["orientation_constrained"]:
            return False
        position = float(np.linalg.norm(local[pose["position_mask"]])) if any(pose["position_mask"]) else 0.
        angle = float(np.linalg.norm(dr)) if pose["orientation_constrained"] else 0.
        return bool(position <= MIN_ARRIVAL_POSITION_TOLERANCE_M and angle <= MIN_ARRIVAL_ORIENTATION_TOLERANCE_RAD)

    def _command_subtask_result(self, task, observation, *, ignore_sensor_effects=True):
        if task.mode == "wait":
            return True
        if task.mode == "gripper":
            command = fact(observation, "robot.gripper_command")
            target = "closed" if task.gripper_target == "close" else "open"
            command_result = None if command is None else command == target
            condition = (self._without_sensor_effects(task.done_when,
                             ignore_finger_touch=bool(self.poses) and self.subtask_states[task.id] == "completed")
                         if ignore_sensor_effects else task.done_when)
            return all_true([command_result, True if condition is None else
                             evaluate(condition, observation, self, final_pose=True)])
        if self._pose_result(task.done_when, observation, pose_index=task.end_pose_index) is None:
            return self._final_pose_result(observation)
        condition = (self._without_sensor_effects(task.done_when)
                     if ignore_sensor_effects else task.done_when)
        return False if condition is None else evaluate(condition, observation, self, final_pose=True,
                                                         pose_index=task.end_pose_index)

    def gripper_handoff_ready(self, task, observation):
        if task.mode != "gripper" or not self.plan.staged_path:
            return True
        # An earlier approach result is not permission to start jaw motion after TCP drift.
        preceding_motion = None
        for predecessor in self.plan.subtasks:
            if predecessor.id == task.id:
                break
            if predecessor.end_pose_index is not None:
                preceding_motion = predecessor
        return preceding_motion is None or evaluate(preceding_motion.done_when, observation, self,
            pose_index=preceding_motion.end_pose_index) is True

    def _previous_staged_motion(self, task):
        if task.end_pose_index is None:
            return None
        return next((item for item in reversed(self.plan.subtasks)
                     if item.end_pose_index is not None and item.end_pose_index < task.end_pose_index), None)

    def staged_motion_handoff_ready(self, task, observation):
        previous = self._previous_staged_motion(task)
        if previous is None or self.cursor > previous.end_pose_index:
            return True
        return (self.subtask_states[previous.id] == "completed"
                and evaluate(previous.done_when, observation, self, pose_index=previous.end_pose_index) is True)

    def _pending_subtask_hold(self, observation):
        return any(task.done_hold_seconds > 0 and self.subtask_states[task.id] != "completed"
            and (self.subtask_states[task.id] != "ready" or task.entry_when is None
                 or evaluate(task.entry_when, observation, self) is True)
            for task in self.plan.subtasks)

    def waypoint_arrival(self, observation):
        """Return geometric local acceptance without requiring visual outcome facts."""
        self.check_identity(observation)
        if self._pending_subtask_hold(observation):
            return False
        action_tasks = [task for task in self.plan.subtasks if task.mode != "wait"]
        tasks = {task.id: task for task in self.plan.subtasks}
        superseded_grippers = set()
        for task in action_tasks:
            if task.mode != "gripper":
                continue
            pending, visited = list(task.after), set()
            while pending:
                identifier = pending.pop()
                if identifier in visited:
                    continue
                visited.add(identifier)
                predecessor = tasks[identifier]
                if predecessor.mode == "gripper":
                    superseded_grippers.add(identifier)
                pending.extend(predecessor.after)
        # Earlier endpoints and superseded gripper commands are historical requirements.
        command_result = all_true(self.subtask_states[task.id] == "completed"
            if (task.id in superseded_grippers or
                task.end_pose_index is not None and task.end_pose_index < len(self.poses) - 1)
            else self._command_subtask_result(task, observation)
            for task in action_tasks)
        prerequisites_completed = all(self.subtask_states[parent] == "completed"
            for task in action_tasks for parent in task.after)
        condition = self._without_sensor_effects(self.plan.completion.test, ignore_finger_touch=bool(self.poses))
        measured_completion = (True if condition is None else
                               evaluate(condition, observation, self, final_pose=True))
        if not self.poses:
            # A gripper-only waypoint still needs its command. A wait-only
            # waypoint has no geometric endpoint, so retain its declared test.
            return (all_true([prerequisites_completed, command_result, measured_completion])
                    if action_tasks else self.last_completion)
        pose_result = self._pose_result(self.plan.completion.test, observation)
        if pose_result is None:
            pose_result = self._final_pose_result(observation)
        return all_true([prerequisites_completed, pose_result, command_result, measured_completion])

    def completion_result(self, observation, *, waypoint_only=False):
        """Use one acceptance basis for selection, sample stops and progress checks."""
        self.check_identity(observation)
        result = self.waypoint_arrival(observation) if waypoint_only else self.last_completion
        if self.plan.staged_path and any(task.mode != "wait" and self.subtask_states[task.id] != "completed"
                                        for task in self.plan.subtasks):
            return False
        if result is True and self._pending_subtask_hold(observation):
            return False
        return result

    def execution_evidence(self, observation, *, waypoint_only=False, ignore_sensor_effects=False):
        """Results follow the original condition order; no model-side arithmetic."""
        self.check_identity(observation)
        geometric_arrival = self.waypoint_arrival(observation)
        guard_result = self.guards(observation, ignore_sensor_effects=ignore_sensor_effects)
        completion_result = self.completion_result(observation, waypoint_only=waypoint_only)
        return {
            "local_completion": {
                "test_result": evaluate(self.plan.completion.test, observation, self, final_pose=True),
                "condition_results": [{"condition": node.model_dump(),
                    "result": evaluate(node, observation, self, final_pose=True)}
                    for node in condition_nodes(self.plan.completion.test)],
                "verified": self.last_completion,
                "continuous_since_sim_seconds": self.completion_clock.since,
                "observed_hold_seconds": (None if self.completion_clock.since is None else
                    max(0., observation["sim_seconds"] - self.completion_clock.since)),
            },
            "safety_clear": fact(observation, "safety.clear"),
            "trusted_constraints": [evaluate(node, observation, self) for node in self.trusted_constraints],
            "waypoint_invariants": [evaluate(node, observation, self) for node in self.plan.invariants],
            "waypoint_arrival": geometric_arrival,
            "acceptance_basis": ("measured_tcp_pose_and_robot_commands" if waypoint_only
                                  else "declared_local_completion"),
            "acceptance_result": completion_result,
            "finish_eligible": all_true([completion_result, guard_result]),
            "subtasks": {task.id: {
                "state": self.subtask_states[task.id],
                "entry_result": (True if task.entry_when is None else evaluate(task.entry_when, observation, self)),
                "entry_required_now": self.subtask_states[task.id] != "running",
                "maintenance_results": [evaluate(node, observation, self) for node in task.maintain],
                "done_result": self.subtask_result(task, observation, ignore_sensor_effects=ignore_sensor_effects),
                "decisions_remaining": max(0, task.limits.max_decisions - self.decisions[task.id]),
            } for task in self.plan.subtasks},
        }

    def enabled(self, observation, *, ignore_sensor_effects=False):
        result = []
        for task in self.plan.subtasks:
            state = self.subtask_states[task.id]
            if state in {"completed", "invalidated"}:
                continue
            if not all(self.subtask_states[parent] == "completed" for parent in task.after):
                continue
            if not (self.gripper_handoff_ready(task, observation)
                    and self.staged_motion_handoff_ready(task, observation)):
                continue
            if self.decisions[task.id] >= task.limits.max_decisions:
                continue
            if task.repeat_policy == "once" and self.decisions[task.id] > 0:
                continue
            entry_when = (self._without_sensor_effects(task.entry_when)
                          if ignore_sensor_effects and task.entry_when is not None else task.entry_when)
            if (state != "running" and entry_when is not None
                    and evaluate(entry_when, observation, self) is not True):
                continue
            # Contact permissions are selected per subtask in the worker, not inferred here.
            conditions = self._guard_conditions(task, ignore_sensor_effects=ignore_sensor_effects)
            if all_true(evaluate(c, observation, self)
                        for c in conditions) is not True:
                continue
            result.append(task)
        return result

    def select(self, task):
        if self.running and self.running != task.id:
            self.subtask_states[self.running] = "suspended"
        self.running = task.id
        self.subtask_states[task.id] = "running"
        self.decisions[task.id] += 1

    def advance_path(self, observation, task, *, ignore_sensor_effects=False):
        if self.plan.motion.kind != "path" or (self.plan.staged_path and task.end_pose_index is None):
            return
        end_index = len(self.poses) - 1 if task.end_pose_index is None else task.end_pose_index
        if self.cursor >= end_index:
            return
        previous = self._previous_staged_motion(task)
        if previous is not None and self.cursor <= previous.end_pose_index:
            # The previous stage already satisfied its own endpoint test. Do not
            # steer back to it with the next stage's channels and tighter segment test.
            if (self.staged_motion_handoff_ready(task, observation)
                    and self.guards(observation, task, ignore_sensor_effects=ignore_sensor_effects) is True):
                if self.sensor_driven and self.frame_id == "world":
                    self._hold_staged_position(task, observation, end_index)
                self.cursor += 1
            return
        motion = self.plan.motion
        error = pose_error(observation, self.pose)
        if error is None:
            return
        dp, dr = error
        local = dp @ np.asarray(self.pose["position_basis"])
        if (np.linalg.norm(local[self.pose["position_mask"]]) <= motion.segment_position_tolerance_m
                and (not self.pose["orientation_constrained"] or np.linalg.norm(dr) <= motion.segment_orientation_tolerance_rad)
                and self.guards(observation, task, ignore_sensor_effects=ignore_sensor_effects) is True):
            self.cursor += 1

    def _hold_staged_position(self, task, observation, end_index):
        # Only re-anchor unchanged, uncommanded world coordinates. Explicit
        # targets in other directions must still pass the original channel checks.
        poses = self.poses[self.cursor:end_index + 1]
        positions = np.asarray(self.nominal_stage_positions[self.cursor:end_index + 1])
        held = (np.all(np.asarray([pose["position_mask"] for pose in poses]), axis=0)
                & np.all(np.isclose(positions, positions[0], rtol=0., atol=1e-6), axis=0)
                & np.array([axis not in task.axes for axis in AXES[:3]]))
        if np.any(held):
            measured = fact(observation, "robot.tcp_position")
            for index in range(self.cursor + 1, end_index + 1):
                pose = self.poses[index]
                self.poses[index] = {**pose, "position": np.where(held, measured, pose["position"]).tolist()}

    def snapshot(self):
        return {"id": self.id, "revision": self.revision, "status": self.status,
            "planner_request_id": self.planner_request_id, "prompt_version": PROMPT_VERSION,
            "episode_id": self.episode_id, "task_spec_hash": self.task_spec_hash,
            "activation_observation_id": self.activation_observation_id,
            "activation_sequence": self.activation_sequence, "activated_seconds": self.activated_seconds,
            "frame_snapshot": self.frame_snapshot, "poses": self.poses, "cursor": self.cursor,
            "start_pose": self.start_pose,
            "native_model_safety": self.native_model_safety,
            "trajectory_reference_ramp_fraction": self.trajectory_ramp_fraction,
            "allowed_change_entities": sorted(self.allowed_change_entities),
            "plan": self.plan.model_dump(), "subtask_states": dict(self.subtask_states),
            "decisions": dict(self.decisions), "physics_seconds": dict(self.physics_seconds),
            "completion_result": self.last_completion}

    def unexpected_scene_change(self, observation):
        if self.native_model_safety or self.sensor_driven:
            return None
        for name, before in self.scene_dependencies.items():
            if name in self.allowed_change_entities:
                continue
            if before.get("visual_motion") is not None:
                previous = before["visual_motion"]
                motion = observation.get("geometry", {}).get(name, {}).get("visual_motion")
                if motion is None or motion["epoch"] != previous["epoch"]:
                    return {"entity_id": name, "kind": "visual_motion_reference_changed"}
                distance = np.linalg.norm(np.asarray(motion["translation_world_m"]) - previous["translation_world_m"])
                if distance > .01:
                    return {"entity_id": name, "kind": "unexpected_entity_translation", "distance_m": float(distance),
                            "source": motion.get("source", "rgbd/calibrated_surface_correspondences")}
                continue
            position, orientation = fact(observation, name + ".position"), fact(observation, name + ".orientation")
            if position is not None and before["position"] is not None:
                distance = np.linalg.norm(np.asarray(position) - before["position"])
                if distance > .01:
                    return {"entity_id": name, "kind": "unexpected_entity_translation", "distance_m": float(distance)}
            if orientation is not None and before["orientation"] is not None:
                angle = (Rotation.from_quat(orientation) * Rotation.from_quat(before["orientation"]).inv()).magnitude()
                if angle > .15:
                    return {"entity_id": name, "kind": "unexpected_entity_rotation", "angle_rad": float(angle)}
        return None


def physical_fingerprint(plan, resolved_poses=None):
    motion = plan.motion.model_dump() if resolved_poses is None else [{
        "position": np.round(pose["position"], 3).tolist(),
        "orientation": np.round(pose["orientation"], 3).tolist(),
        "position_mask": pose["position_mask"], "orientation_constrained": pose["orientation_constrained"]}
        for pose in resolved_poses]
    data = {"focus": sorted(plan.focus_entity_ids), "motion": motion,
            "subtasks": [{key: value for key, value in task.model_dump().items()
                          if key in {"mode", "axes", "gripper_target", "contact_profile_ref", "end_pose_index"}}
                         for task in plan.subtasks]}
    if plan.arm is not None:
        data["arm"] = plan.arm
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def tolerances(active, task):
    conditions = [task.done_when]
    if task.end_pose_index is None or task.end_pose_index == len(active.poses) - 1:
        conditions.append(active.plan.completion.test)
    positions, orientations = [], []
    for condition in conditions:
        for node in condition_nodes(condition):
            if node.kind == "pose_reached":
                positions.append(node.position_tolerance_m)
                orientations.append(node.orientation_tolerance_rad)
    if active.plan.motion.kind == "path":
        segment_position = active.plan.motion.segment_position_tolerance_m
        if task.id in active.grasp_descent_stages and active.cursor == task.end_pose_index:
            segment_position = max(segment_position, GRASP_DESCENT_POSITION_TOLERANCE_M)
        positions.append(segment_position)
        orientations.append(active.plan.motion.segment_orientation_tolerance_rad)
    return (max(MIN_ARRIVAL_POSITION_TOLERANCE_M, min(positions, default=0.)),
            max(MIN_ARRIVAL_ORIENTATION_TOLERANCE_RAD, min(orientations, default=0.)))


class GripperApertureProgress:
    """Report a physical plateau, not a grasp or an unreachable aperture."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.key = self.best_errors = self.last_seconds = None
        self.rounds = 0
        self.seconds = 0.

    def record(self, active, task, before, after, execution, *, waypoint_only=False):
        if (task.mode != "gripper"
                or active.subtask_states[task.id] in {"completed", "invalidated"}
                or execution.get("stop_reason") != "block_complete" or execution["actual_seconds"] <= 0
                or after["physics_step"] <= before["physics_step"]
                or after["sim_seconds"] <= before["sim_seconds"]
                or before["episode_id"] != after["episode_id"] or after["episode_id"] != active.episode_id
                or fact(after, "robot.gripper_command") != {"open": "open", "close": "closed"}[task.gripper_target]
                or active.completion_result(after, waypoint_only=waypoint_only) is True):
            self.reset()
            return None
        nodes = list(condition_nodes(task.done_when))
        requirements = []
        for node in nodes:
            if node.kind == "all":
                continue
            if node.kind in {"any", "not"}:
                self.reset()
                return None
            if node.kind == "metric_compare" and node.metric_ref == "robot.gripper_aperture_m":
                if node.unit != "m" or node.op == "ne":
                    self.reset()
                    return None
                requirements.append(node)
            elif evaluate(node, after, active) is not True:
                self.reset()
                return None
        previous, current = (fact(observation, "robot.gripper_aperture_m") for observation in (before, after))
        if (not requirements or previous is None or current is None
                or not np.isfinite([previous, current]).all()
                or evaluate(task.done_when, after, active) is not False):
            self.reset()
            return None

        def errors(aperture):
            return np.array([max(0., aperture - node.value) if node.op in {"lt", "le"} else
                             max(0., node.value - aperture) if node.op in {"gt", "ge"} else
                             abs(aperture - node.value) for node in requirements])

        key = (active.id, task.id, active.episode_id, active.cursor, task.gripper_target,
               tuple((node.op, node.value) for node in requirements))
        if key != self.key or self.last_seconds != before["sim_seconds"]:
            self.reset()
            self.key, self.best_errors = key, errors(previous)
        self.last_seconds = after["sim_seconds"]
        current_errors = errors(current)
        improvement = self.best_errors - current_errors
        if np.any(improvement >= LOCAL_APERTURE_PROGRESS_M - 1e-12):
            self.best_errors = np.minimum(self.best_errors, current_errors)
            self.rounds = 0
            self.seconds = 0.
            return None
        self.rounds += 1
        self.seconds += min(execution["actual_seconds"], after["sim_seconds"] - before["sim_seconds"])
        if self.rounds < LOCAL_STALL_ROUNDS or self.seconds + 1e-9 < LOCAL_STALL_SECONDS:
            return None
        return {"subtask": task.id, "gripper_target": task.gripper_target,
            "measured_aperture_m": float(current), "stalled_rounds": self.rounds,
            "no_progress_physics_seconds": self.seconds,
            "aperture_requirements": [node.model_dump() for node in requirements],
            "error_to_threshold_m": current_errors.tolist(), "original_conditions_unchanged": True,
            "completed": False, "diagnosis": "Repeated physical gripper blocks did not improve the measured aperture "
                "toward its declared condition. This is not contact, grasp or infeasibility proof. Reassess the current "
                "measurements and choose a supported continuation; do not relax the threshold or repeat an unchanged close."}


class LocalMotionProgress:
    """Bound genuine stalls without discarding slow cumulative convergence."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.key = self.best_errors = self.last_seconds = None
        self.rounds = 0
        self.seconds = 0.
        self.timeout_rounds = 0
        self.timeout_seconds = 0.
        self.best_timeout_error = None

    def record(self, active, task, before, after, execution, *, waypoint_only=False, stalled_timeout_limit=None):
        if (task.mode not in {"translate", "rotate", "pose"}
                or active.completion_result(after, waypoint_only=waypoint_only) is True
                or active.subtask_states[task.id] in {"completed", "invalidated"}
                or execution["actual_seconds"] <= 0 or after["physics_step"] <= before["physics_step"]
                or after["sim_seconds"] <= before["sim_seconds"]):
            self.reset()
            return None

        def errors(observation):
            error = pose_error(observation, active.pose)
            if error is None:
                return None
            dp, dr = error
            local = dp @ np.asarray(active.pose["position_basis"])
            return np.array([np.linalg.norm(local[active.pose["position_mask"]]),
                             np.linalg.norm(dr) if active.pose["orientation_constrained"] else 0.])

        previous, current = errors(before), errors(after)
        if previous is None or current is None or not np.isfinite([previous, current]).all():
            self.reset()
            return None
        key = (active.episode_id, active.id, task.id, active.cursor)
        if key != self.key or self.last_seconds != before["sim_seconds"]:
            self.reset()
            self.key, self.best_errors = key, previous
        self.last_seconds = after["sim_seconds"]
        seconds = min(execution["actual_seconds"], after["sim_seconds"] - before["sim_seconds"])
        # Repeated long timeouts can exhaust a local attempt despite tiny residual improvements.
        scale = np.asarray(tolerances(active, task))
        previous_error, current_error = np.max(previous / scale), np.max(current / scale)
        best = previous_error if self.best_timeout_error is None else min(previous_error, self.best_timeout_error)
        substantial_progress = current_error <= best * (1. - LOCAL_MOTION_RETRY_PROGRESS_RATIO)
        # Returning to a previously reached pose during consecutive timeouts is not new progress.
        self.best_timeout_error = min(best, current_error) if execution.get("stop_reason") == "servo_timeout" else None
        if execution.get("stop_reason") != "servo_timeout" or substantial_progress:
            self.timeout_rounds = 0
            self.timeout_seconds = 0.
        if execution.get("stop_reason") == "servo_timeout" and (not substantial_progress or stalled_timeout_limit is None):
            self.timeout_rounds += 1
            self.timeout_seconds += seconds
        self.rounds += 1
        self.seconds += seconds
        improvement = self.best_errors - current
        if np.any(improvement >= np.array([LOCAL_POSITION_PROGRESS_M, LOCAL_ORIENTATION_PROGRESS_RAD]) - 1e-12):
            self.best_errors = np.minimum(self.best_errors, current)
            self.rounds = 0
            self.seconds = 0.
        stalled = self.rounds >= LOCAL_STALL_ROUNDS and self.seconds + 1e-9 >= LOCAL_STALL_SECONDS
        time_exhausted = self.rounds >= 2 and self.seconds + 1e-9 >= LOCAL_MOTION_RETRY_SECONDS
        timeout_exhausted = (self.timeout_rounds >= 2
                             and self.timeout_seconds + 1e-9 >= LOCAL_MOTION_RETRY_SECONDS)
        timeout_exhausted |= stalled_timeout_limit is not None and self.timeout_rounds >= stalled_timeout_limit
        if not (stalled or time_exhausted or timeout_exhausted):
            return None
        result = {"stalled_rounds": self.rounds, "no_progress_physics_seconds": self.seconds,
                "position_error_m": float(current[0]), "orientation_error_rad": float(current[1]),
                "position_progress_m": float(improvement[0]),
                "orientation_progress_rad": float(improvement[1]), "cursor": active.cursor}
        if self.timeout_rounds:
            result.update(consecutive_servo_timeouts=self.timeout_rounds,
                          timeout_physics_seconds=self.timeout_seconds)
        if timeout_exhausted:
            result["cause"] = "servo_timeout_budget_exhausted"
        return result


def _reference_hold_axes(active, task, dp, dr, p_tol, r_tol):
    pose = active.pose
    start = active.start_pose if active.cursor == 0 else active.poses[active.cursor - 1]
    positions = active.nominal_stage_positions
    start_position = positions[active.cursor - 1] if positions and active.cursor else start["position"]
    end_position = positions[active.cursor] if positions else pose["position"]
    reference_delta = np.r_[np.asarray(end_position) - start_position,
        Rotation.from_matrix(np.asarray(pose["orientation"]) @ np.asarray(start["orientation"]).T).as_rotvec()]
    basis = np.asarray(pose["position_basis"])
    constrained = np.r_[np.isclose(np.sum(basis[:, pose["position_mask"]] ** 2, axis=1), 1.,
                                  rtol=0., atol=1e-9), [pose["orientation_constrained"]] * 3]
    errors = np.r_[dp, dr]
    deadbands = np.repeat([p_tol, r_tol], 3) / np.sqrt(3)
    # Restore only held coordinates, never synthesize an omitted planned move.
    eligible = (constrained & (np.abs(reference_delta) <= deadbands)
                & (np.abs(errors) > deadbands)
                & np.array([axis not in task.axes for axis in AXES]))
    position_limit = REFERENCE_HOLD_POSITION_LIMIT_M
    if (not active.native_model_safety and not active.sensor_driven and active.plan.motion.kind == "path"
            and active.plan.motion.max_deviation_m is not None):
        position_limit = min(position_limit, active.plan.motion.max_deviation_m)
    for group, limit in ((slice(0, 3), position_limit),
                         (slice(3, 6), REFERENCE_HOLD_ORIENTATION_LIMIT_RAD)):
        if not active.sensor_driven and np.linalg.norm(errors[group][eligible[group]]) > limit:
            eligible[group] = False
    return [axis for index, axis in enumerate(AXES) if eligible[index]]


def channels(active, task, observation):
    if task.mode == "gripper":
        return {"gripper": gripper_question(task)}, {}
    if task.mode == "wait":
        return {}, {}
    dp, dr = pose_error(observation, active.pose)
    pose = active.pose
    basis = np.asarray(pose["position_basis"])
    local = dp @ basis
    local[~np.array(pose["position_mask"])] = 0
    dp = basis @ local
    if not pose["orientation_constrained"]:
        dr[:] = 0
    p_tol, r_tol = tolerances(active, task)
    if np.linalg.norm(dp) <= p_tol:
        dp[:] = 0
    if np.linalg.norm(dr) <= r_tol:
        dr[:] = 0
    reference_hold_axes = _reference_hold_axes(active, task, dp, dr, p_tol, r_tol)
    details, questions = {}, {}
    for axis in [*task.axes, *reference_hold_axes]:
        index = AXES.index(axis)
        error = float(np.r_[dp, dr][index])
        tolerance = (p_tol if index < 3 else r_tol) / np.sqrt(3)
        classification = ("within_tolerance" if abs(error) <= tolerance else
                          "positive_beyond_tolerance" if error > 0 else "negative_beyond_tolerance")
        details[axis] = {"error": error, "tolerance": tolerance, "error_class": classification}
        if axis in reference_hold_axes:
            details[axis]["reference_hold"] = True
        if classification != "within_tolerance":
            questions[axis] = motor_question(axis, classification)
    return questions, details


def unactuated_reference_error(active, task, observation, details):
    """Reject a pose dead end without adding an undeclared motor direction."""
    if (task.mode not in {"translate", "rotate", "pose"}
            or task.done_when.kind != "pose_reached" or active.pose is None
            or any(item["error_class"] != "within_tolerance" for item in details.values())):
        return None
    error = pose_error(observation, active.pose)
    if error is None:
        return None
    dp, dr = error
    basis = np.asarray(active.pose["position_basis"])
    local = dp @ basis
    local[~np.asarray(active.pose["position_mask"], dtype=bool)] = 0.
    dp = basis @ local
    if not active.pose["orientation_constrained"]:
        dr[:] = 0.
    p_tol, r_tol = tolerances(active, task)
    if np.linalg.norm(dp) <= p_tol and np.linalg.norm(dr) <= r_tol:
        return None
    errors = np.r_[dp, dr]
    deadbands = np.repeat([p_tol, r_tol], 3) / np.sqrt(3.)
    missing = {axis: float(errors[index]) for index, axis in enumerate(AXES)
               if axis not in details and abs(errors[index]) > deadbands[index]}
    if not missing:
        return None
    return {"subtask": task.id, "cursor": active.cursor, "declared_axes": task.axes,
        "unactuated_error_world": missing, "channel_errors": details,
        "position_error_m": float(np.linalg.norm(dp)), "orientation_error_rad": float(np.linalg.norm(dr)),
        "no_motion_applied": True, "original_conditions_unchanged": True,
        "diagnosis": "All offered channels are within tolerance, but the numeric pose reference still requires "
            "an omitted direction. Correct the declared axes or the supported numeric reference; "
            "no direction was added and no hold block was executed."}


@dataclass
class WaypointMotion:
    id: str
    label: str
    target: list[float]
    orientation: np.ndarray
    gripper: str | None
    seconds: float
    phase: str = "waypoint-hierarchical"
    require_orientation_check: bool = True
    monitor: object = None
    sample_monitor: bool = False
    trajectory_seconds: float | None = None
    target_position_tolerance_m: float = MIN_ARRIVAL_POSITION_TOLERANCE_M
    target_orientation_tolerance_rad: float = MIN_ARRIVAL_ORIENTATION_TOLERANCE_RAD
    joint_reference_samples: object = None
    scene_change_entity_ids: tuple[str, ...] = ()


def local_pose_stop_ready(motion, before, observation, *, ramp_fraction):
    """Keep local pose stops consistent with the executor's reference timing."""
    if motion.trajectory_seconds is None:
        return True
    elapsed = observation["sim_seconds"] - before["sim_seconds"]
    if not np.isfinite(elapsed) or elapsed < 0:
        return False
    if elapsed + 1e-9 >= motion.trajectory_seconds:
        return True
    if elapsed + 1e-9 < motion.trajectory_seconds * ramp_fraction:
        return False
    velocities = np.asarray(observation.get("robot", {}).get("joint_velocities", []), dtype=float)
    return bool(velocities.shape == (7,) and np.isfinite(velocities).all()
                and np.max(np.abs(velocities)) <= EARLY_ARRIVAL_MAX_JOINT_SPEED_RAD_S)


def reference_duration(distance, angle, ramp_fraction):
    peak_factor = QUINTIC_PEAK_SPEED_FACTOR / ramp_fraction
    seconds = max(BLOCK_SECONDS, peak_factor * distance / TRANSLATION_REFERENCE_PEAK_SPEED_M_S,
                  peak_factor * angle / ROTATION_REFERENCE_PEAK_SPEED_RAD_S)
    return float(np.ceil(seconds * CONTROL_HZ - 1e-9) / CONTROL_HZ)


def staged_cartesian_steps(active):
    """Optimistic reference cost for a fully specified, fixed world path."""
    motion = active.plan.motion
    if (not active.plan.staged_path or motion.frame_id != "world" or motion.anchor_policy != "freeze_at_activation"
            or active.trajectory_ramp_fraction != 1.
            or any(not all(pose["position_mask"]) or not pose["orientation_constrained"] for pose in active.poses)):
        return {}
    start = active.start_pose
    start_pos_tol = start_rot_tol = 0.
    cursor, costs = 0, {}
    for task in active.plan.subtasks:
        if task.end_pose_index is None:
            continue
        steps = 0
        while cursor <= task.end_pose_index:
            end = active.poses[cursor]
            pos_tol = motion.segment_position_tolerance_m
            rot_tol = motion.segment_orientation_tolerance_rad
            if cursor == task.end_pose_index:
                pos_tol = max(pos_tol, task.done_when.position_tolerance_m)
                rot_tol = max(rot_tol, task.done_when.orientation_tolerance_rad)
            distance = np.linalg.norm(np.asarray(end["position"]) - start["position"])
            angle = (Rotation.from_matrix(end["orientation"]) * Rotation.from_matrix(start["orientation"]).inv()).magnitude()
            # Allow arrival at either tolerance boundary; exclude settling, jaw and wait time.
            distance = max(0., distance - start_pos_tol - pos_tol)
            angle = max(0., angle - start_rot_tol - rot_tol)
            if distance or angle:
                steps += round(reference_duration(distance, angle, active.trajectory_ramp_fraction) * CONTROL_HZ)
            start, start_pos_tol, start_rot_tol = end, pos_tol, rot_tol
            cursor += 1
        costs[task.id] = steps
    return costs


def assemble_motion(active, task, observation, answers, details):
    current_p = np.asarray(fact(observation, "robot.tcp_position"))
    current_r = Rotation.from_quat(fact(observation, "robot.tcp_orientation")).as_matrix()
    dp, dr, gripper = np.zeros(3), np.zeros(3), None
    if task.mode == "gripper":
        selected = answers["gripper"]["choice"]
        if selected not in {"hold", task.gripper_target}:
            raise MotorAnswerRejected("Jev selected an undeclared gripper command")
        gripper = None if selected == "hold" else selected
    elif task.mode != "wait":
        for axis, detail in details.items():
            if detail["error_class"] == "within_tolerance":
                continue  # No direction was offered. Leave this component at zero.
            choice = answers[axis]["choice"]
            expected = {"positive_beyond_tolerance": "positive",
                        "negative_beyond_tolerance": "negative"}[detail["error_class"]]
            if choice not in {"hold", expected}:
                raise MotorAnswerRejected(f"Jev direction contradicts measured {axis} error; not substituted")
            if choice != "hold":
                index = AXES.index(axis)
                (dp if index < 3 else dr)[index % 3] = detail["error"]
    motion = WaypointMotion(f"{active.id}:{task.id}", task.command, (current_p + dp).tolist(),
                            Rotation.from_rotvec(dr).as_matrix() @ current_r, gripper, BLOCK_SECONDS,
                            scene_change_entity_ids=tuple(sorted(active.allowed_change_entities)))
    if task.mode in {"gripper", "wait"} and task.done_hold_seconds > 0:
        motion.seconds = max(BLOCK_SECONDS, task.done_hold_seconds + BLOCK_SECONDS)
    if np.linalg.norm(dp) > 0. or np.linalg.norm(dr) > 0.:
        motion.target_position_tolerance_m, motion.target_orientation_tolerance_rad = tolerances(active, task)
        # The quintic's peak derivative is 15/8; only the stock joint
        # reference compresses that ramp into 75% of the nominal duration.
        motion.trajectory_seconds = reference_duration(np.linalg.norm(dp), np.linalg.norm(dr),
                                                       active.trajectory_ramp_fraction)
        motion.seconds = motion.trajectory_seconds + SETTLE_SECONDS
    if active.plan.motion.kind == "path":
        probe = {**observation, "facts": {**observation["facts"],
            "robot.tcp_position": {**observation["facts"]["robot.tcp_position"], "value": motion.target},
            "robot.tcp_orientation": {**observation["facts"]["robot.tcp_orientation"],
                                      "value": Rotation.from_matrix(motion.orientation).as_quat().tolist()}}}
        if path_deviation(active, probe) is not None:
            raise ValueError("Combined Jev channels violate the declared local path")
    return motion


def bound_motion_time(motion, observation, seconds):
    motion.seconds = float(np.floor(min(motion.seconds, seconds, MAX_MOTION_SECONDS) * CONTROL_HZ + 1e-9) / CONTROL_HZ)
    if motion.seconds <= 0:
        return
    if motion.trajectory_seconds is not None and motion.seconds < motion.trajectory_seconds:
        # Preserve reference timing instead of squeezing a long move into a short budget.
        fraction = motion.seconds / motion.trajectory_seconds
        position = np.asarray(fact(observation, "robot.tcp_position"))
        rotation = Rotation.from_quat(fact(observation, "robot.tcp_orientation")).as_matrix()
        motion.target = (position + (np.asarray(motion.target) - position) * fraction).tolist()
        delta = Rotation.from_matrix(motion.orientation @ rotation.T).as_rotvec()
        motion.orientation = Rotation.from_rotvec(delta * fraction).as_matrix() @ rotation
        motion.trajectory_seconds = motion.seconds


def path_deviation(active, observation):
    if active.native_model_safety or active.sensor_driven or active.plan.motion.kind != "path":
        return None
    start = active.start_pose if active.cursor == 0 else active.poses[active.cursor - 1]
    end = active.pose
    a, b = np.asarray(start["position"]), np.asarray(end["position"])
    point = np.asarray(fact(observation, "robot.tcp_position"))
    delta = b - a
    fraction = float(np.clip(np.dot(point - a, delta) / np.dot(delta, delta), 0, 1)) if np.dot(delta, delta) > 1e-12 else 1.
    distance = np.linalg.norm(point - (a + fraction * delta))
    if active.plan.motion.max_deviation_m is not None and distance > active.plan.motion.max_deviation_m:
        return {"kind": "path_position_deviation", "measured_m": float(distance), "cursor": active.cursor}
    # A rotation-only segment has no position-derived progress parameter. Its
    # angular progress is checked by measured segment arrival instead.
    if np.linalg.norm(delta) > .001 and end["orientation_constrained"]:
        expected = Slerp([0., 1.], Rotation.from_matrix([start["orientation"], end["orientation"]]))(fraction)
        angle = (expected * Rotation.from_quat(fact(observation, "robot.tcp_orientation")).inv()).magnitude()
        if angle > max(.1, active.plan.motion.segment_orientation_tolerance_rad):
            return {"kind": "path_orientation_deviation", "measured_rad": float(angle), "cursor": active.cursor}
    return None


def observation_request(active):
    return ObservationRequest(query_id="snapshot", entity_ids=active.plan.focus_entity_ids)
