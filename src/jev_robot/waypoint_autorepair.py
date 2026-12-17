"""Infer bounded repairs from actual grasp, wrist motion and reach failures.

Use the same structured evidence while replanning and when indexing a finished run.
Neither waypoint completion nor a subsequent move proves the object was placed.
"""
from collections import defaultdict
from functools import lru_cache

import numpy as np
from scipy.spatial.transform import Rotation

from cap_policy.robotics.kinematics import PandaKinematics
from jev_robot.waypoint_experience import _mapping, failure_signal
from jev_robot.waypoint_schema import MIN_ARRIVAL_ORIENTATION_TOLERANCE_RAD, MIN_ARRIVAL_POSITION_TOLERANCE_M
from jev_robot.waypoint_sensor_mug import mug_goals
from jev_robot.waypoint_task import container_placement_relations

_REASONS = {"joint_limit", "reach_rejected", "repeated_servo_stall", "ik_rejected"}
_TILT_COS = np.cos(2 * MIN_ARRIVAL_ORIENTATION_TOLERANCE_RAD)
_SCOPES = ("mug_reorientation", "placing", "turning", "manipulation")
_ACTIONS = {
    "change_approach": (
        "The pre-contact posture failed. Check a different wrist angle or reachable approach from current "
        "measurements, including a feasible exit. If none passes, reposition for a fresh view."),
    "stage_regrasp": (
        "A retained turn ran out of reach. Check the landing posture before turning. If the goal permits, "
        "choose a reachable intermediate support, verify support before release, withdraw and measure a new "
        "grasp for the remaining turn."),
}
_MUG_STAGE = (
    "For an inverted mug, use the handle only to stage it on its side at a reachable, clear support. "
    "Check support before opening, withdraw, then remeasure the rim. For a side-lying mug start at the rim. "
    "Use a checked rim grasp with a reachable upright landing. Verify the opening after release.")


def _single(values):
    if isinstance(values, list) and len(values) == 1 and isinstance(values[0], str):
        return values[0]


def _scope(record):
    skills = {skill.get("id") for request in record.get("requests", ())
              if request.get("provider") == "gpt" and request.get("status") == "succeeded"
              for skill in request.get("loaded_skills", ())}
    return next((scope for scope in _SCOPES if scope in skills), "manipulation")


def _value(facts, name):
    item = facts.get(name, {})
    if not isinstance(item, dict):
        return item
    if item.get("availability", "known") == "known":
        return item.get("value")


def _lift_gap(snapshot, tasks, close):
    """Bounds for a completed close followed by a guarded rise in the same waypoint."""
    poses = snapshot.get("poses", ())
    if not close or len(poses) < 2 or snapshot.get("completion_result") is False:
        return None
    grip, lift = tasks[close], tasks[-1]
    if (lift.get("mode") not in {"translate", "pose"} or "z" not in lift.get("axes", ())
            or any(snapshot.get("subtask_states", {}).get(t.get("id")) != "completed" for t in (grip, lift))):
        return None
    guards = {test.get("op"): test.get("value") for test in lift.get("maintain", ())
              if test.get("metric_ref") == "robot.gripper_aperture_m"}
    start = tasks[close - 1].get("end_pose_index")
    if not isinstance(start, int) or not 0 <= start < len(poses) - 1:
        return None
    if (0 < guards.get("ge", 0) < guards.get("le", 0)
            and poses[-1]["position"][2] - poses[start]["position"][2] > MIN_ARRIVAL_POSITION_TOLERANCE_M):
        return guards["ge"], guards["le"]


def _approach_axis(value):
    quat = np.asarray(value)
    if quat.shape == (4,) and quat.dtype.kind in "fiu" and np.isfinite(quat).all() and np.linalg.norm(quat):
        return Rotation.from_quat(quat).as_matrix()[:, 2]


def _axis(facts, snapshot, completed):
    value = _value(facts, "robot.tcp_orientation")
    if value is not None:
        return _approach_axis(value)
    if completed and (poses := snapshot.get("poses")):
        matrix = np.asarray(poses[-1].get("orientation"))
        if matrix.shape == (3, 3) and matrix.dtype.kind in "fiu" and poses[-1].get("orientation_constrained", True):
            return matrix[:, 2]


def _planned_tilt(plan, initial):
    if initial is None:
        return False
    motion = plan.get("motion") or {}
    for pose in motion.get("poses", [motion]):
        orientation = pose.get("orientation") or {}
        if orientation.get("mode") == "target":
            axis = _approach_axis(orientation.get("quaternion_xyzw"))
            if axis is not None and axis @ initial < _TILT_COS:
                return True
    return False


@lru_cache(maxsize=1)
def _limits():
    return PandaKinematics().joint_limits


def _constraint(execution):
    ik = execution.get("ik") or {}
    if ik.get("accepted") is False:
        return "ik_rejected"
    if ik.get("backend") == "fixed_robot_calibration/scipy_least_squares":
        joints = np.asarray(execution.get("actual_joints"))
        # Same angular proximity as SensorJointMotion's path preview. IK targets
        # alone are not encoder evidence of a joint at its travel limit.
        if (joints.shape == (7,) and joints.dtype.kind in "fiu" and np.isfinite(joints).all()
                and np.min(np.abs(joints[:, None] - _limits())) < .035):
            return "joint_limit"


def diagnose_repairs(records, *, history=()):
    """Return the strongest evidence per goal and intervention, in chronological order."""
    latest = {row["waypoint_id"]: row for row in history
              if row.get("waypoint_id") and row.get("execution")}
    repairs, approaches = {}, defaultdict(list)
    held = None
    for record in records:
        status, identifier = record.get("status"), record.get("id")
        if status not in {"completed", "invalidated", "rejected"} or not isinstance(identifier, str):
            continue
        failure = _mapping(record.get("failure"))
        details = _mapping(failure.get("details"))
        rejected = status == "rejected" and details.get("kind") in {"mug_joint_reach", "cartesian_path_preview"}
        if status == "rejected" and not rejected:
            continue
        snapshot = record.get("snapshot") or {}
        plan = snapshot.get("plan") or _mapping(details.get("proposed")).get("waypoint") or {}
        goal = _single(plan.get("goal_links") or details.get("goal_links"))
        focus = plan.get("focus_entity_ids") or []
        changed = [name for name in snapshot.get("allowed_change_entities", ()) if name != "robot"]
        target = details.get("target") or _single(changed) or _single(focus)
        tasks = plan.get("subtasks") or []
        closed = next((i for i, task in enumerate(tasks) if task.get("gripper_target") == "close"), None)
        row = latest.get(identifier, {})
        facts, execution = row.get("facts", {}), row.get("execution", {})
        command = _value(facts, "robot.gripper_command")
        gap = _value(facts, "robot.gripper_aperture_m")
        completed = status == "completed"
        released = any(t.get("gripper_target") == "open" and (
            completed or snapshot.get("subtask_states", {}).get(t.get("id")) == "completed") for t in tasks)
        if (released or command == "open" or failure_signal(failure) == "grip_loss"
                or (held and gap is not None and not held["gap"][0] <= gap <= held["gap"][1])
                or (closed is not None and not rejected)):
            held = None
        if not goal or plan.get("arm") is not None:
            continue
        if completed and closed is not None and command in {None, "closed"}:
            bounds = _lift_gap(snapshot, tasks, closed)
            if bounds is None or (gap is not None and not bounds[0] <= gap <= bounds[1]):
                continue
            held = {"goal": goal, "target": target, "scope": _scope(record), "pickup": identifier,
                    "axis": _axis(facts, snapshot, True), "turn": None, "stalls": [], "gap": bounds}
            approaches.pop((goal, target), None)
            continue
        stall = status == "invalidated" and failure_signal(failure) == "motion_stall" and (
            details.get("cause") == "servo_timeout_budget_exhausted" or execution.get("stop_reason") == "servo_timeout")
        reason = "reach_rejected" if rejected else _constraint(execution) if stall else None
        if closed is not None:
            # An unexecuted close after a blocked alignment is not a dropped payload.
            grip = snapshot.get("subtask_states", {}).get(tasks[closed].get("id"))
            if not rejected and not (stall and command in {None, "open"} and grip == "ready"):
                continue
            kind, scope, evidence = "change_approach", _scope(record), approaches[goal, target]
        elif held and held["goal"] == goal:
            if (held["target"] and ((target and target != held["target"])
                                    or (focus and held["target"] not in focus))):
                continue
            axis = _axis(facts, snapshot, completed)
            rotates = any(t.get("mode") == "rotate" or
                          (t.get("mode") == "pose" and {"rx", "ry", "rz"}.intersection(t.get("axes", ())))
                          for t in tasks)
            # A change in hand position or a spin about the jaw approach axis
            # does not establish that a suspended object was being tipped.
            if rotates and held["axis"] is not None and axis is not None and axis @ held["axis"] < _TILT_COS:
                held["turn"] = held["turn"] or identifier
            if not (held["turn"] or (rejected and _planned_tilt(plan, held["axis"]))) or not (stall or rejected):
                continue
            kind, target, scope = "stage_regrasp", held["target"] or target, held["scope"]
            evidence = held["stalls"]
        else:
            continue
        if identifier not in evidence:
            evidence.append(identifier)
        if not reason and len(evidence) < 2:
            continue
        key = (kind, goal, target)
        if key in repairs and (not reason or repairs[key]["reason"] != "repeated_servo_stall"):
            continue
        ids = [held["pickup"], held["turn"]] if kind == "stage_regrasp" else []
        repairs[key] = {"kind": kind, "scope": scope, "goal": goal, "target": target,
                        "reason": reason or "repeated_servo_stall",
                        "evidence": list(dict.fromkeys(x for x in ids + evidence[-2:] if x))}
    return list(repairs.values())


def repair_guidance(repairs, state, *, historical=False):
    """Resolve evidence to current goals. Never reuse previous IDs or text across resets."""
    if not repairs:
        return []
    spec = state.get("task_spec", {})
    if not spec.get("source", "").startswith("robot_sensors/"):
        return []
    from jev_robot.waypoint_skills import supports_turning

    facts = state.get("observation", {}).get("facts", {})
    facts = facts.get("values", facts)
    goals = {g["id"]: g for g in spec.get("goal_tree", {}).get("children", ()) if g.get("id")}
    completed = {key for key, goal in goals.items() if _value(facts, goal.get("fact_ref")) is True}
    pending = {key for key, goal in goals.items() if key not in completed and set(goal.get("after", ())) <= completed}
    eligible = {"mug_reorientation": {g["id"] for g in mug_goals(spec).values()},
                "placing": {rel.goal_id for rel in container_placement_relations(spec)},
                "turning": pending if supports_turning(spec) else set(), "manipulation": pending}
    result = []
    for repair in repairs:
        if not isinstance(repair, dict):
            continue
        kind, scope, reason = (repair.get(k) for k in ("kind", "scope", "reason"))
        if (not all(isinstance(value, str) for value in (kind, scope, reason))
                or kind not in _ACTIONS or scope not in eligible or reason not in _REASONS):
            continue
        applicable = pending & eligible[scope]
        if not applicable:
            continue
        action = _MUG_STAGE if kind == "stage_regrasp" and scope == "mug_reorientation" else _ACTIONS[kind]
        advice = {"kind": kind, "scope": scope, "reason": reason, "action": action}
        if not historical:
            goal, target = repair.get("goal"), repair.get("target")
            if not isinstance(goal, str) or goal not in applicable:
                continue
            names = goals[goal].get("entity_ids", [])
            target = target or _single(names)
            if target and (target not in names or target in state.get("planning_guidance", {}).get("leave_in_place", {})):
                continue
            advice.update(goal=goal, target=target)
        if advice not in result:
            result.append(advice)
    return result
