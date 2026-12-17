"""Optional, read-only diagnostics for a matching waypoint recovery skill."""

import math

import numpy as np
from scipy.spatial.transform import Rotation

from jev_robot.waypoint_experience import failure_signal
from jev_robot.waypoint_schema import AXES


def _pickup(state, routes, signal, details):
    guidance = state.get("planning_guidance", {})
    recovery = guidance.get("pickup_recovery", {})
    rejected = recovery.get("rejected_on_current_capture", [])
    kind = "pickup_descent_conflict" if signal == "pickup_clearance" else "pickup_aperture_below_minimum"
    hits = [row for row in rejected if row.get("kind") == kind]
    target = details.get("target") or details.get("payload_id")
    if not target:
        # A focus list also contains obstacles. Never infer identity from it,
        # a previous view or the fact that only one route is available.
        if not hits or hits[-1] is not rejected[-1] or len({hit.get("target") for hit in hits}) != 1:
            return None
        target = hits[-1].get("target")
    if not isinstance(target, str) or target not in state.get("task_spec", {}).get("entities", {}):
        return None
    checked = [key for key, (name, _, _) in routes.items() if name == target]
    evidence = {}
    matches = [hit for hit in hits if hit.get("target") == target]
    if signal == "grip_loss" and matches:
        hit = matches[-1]
        if "minimum_m" in hit and "aperture_m" in hit:
            evidence["aperture_shortfall_mm"] = round(1000 * (hit["minimum_m"] - hit["aperture_m"]), 2)
    if signal == "pickup_clearance":
        blocked = guidance.get("pickup_options", {}).get(target, {}).get("blocked_approach", {})
        checks = [*matches, details, blocked, *details.get("view_hits", {}).values()]
        parts = {item.get("part") for item in checks} & {"palm", "finger_plus_y", "finger_minus_y"}
        if parts:
            evidence["parts_in_blocked_approaches"] = sorted(parts)
    if checked or evidence:
        return {"target": target, "checked_route_ids": checked, **evidence}


def _stall(state, feedback, details):
    # Compare the last command with its measured endpoint, never with a
    # previous scene's trajectory or an older stage of the interrupted path.
    recent = state.get("recent_outcomes")
    if not recent:
        return None
    last = recent[-1]
    move = last.get("execution") or {}
    if (move.get("coordinate_frame") != "world" or not last.get("waypoint_id")
            or last["waypoint_id"] != (feedback.get("previous_waypoint") or {}).get("id")
            or not details.get("subtask") or last.get("selected_subtask") != details["subtask"]
            or last.get("observation_id") is None
            or last["observation_id"] != state.get("observation", {}).get("observation_id")):
        return None
    result = {}
    for axes, name, tolerance in ((AXES[:3], "delta_m", "target_position_tolerance_m"),
                                  (AXES[3:], "rotation_delta_rad", "target_orientation_tolerance_rad")):
        if not move.get(tolerance):
            continue
        commanded, actual = (np.asarray(move.get(prefix + name)) for prefix in ("commanded_", "actual_"))
        if (commanded.shape != (3,) or actual.shape != (3,)
                or commanded.dtype.kind not in "fiu" or actual.dtype.kind not in "fiu"
                or not np.isfinite([commanded, actual]).all()):
            continue
        error = (commanded - actual if name == "delta_m" else
                 (Rotation.from_rotvec(commanded) * Rotation.from_rotvec(actual).inv()).as_rotvec())
        if np.linalg.norm(error) > move[tolerance]:
            result.update({axis: round(float(value), 5) for axis, value in zip(axes, error)
                           if abs(value) > move[tolerance] / math.sqrt(3)})
    return {"last_command_residual_world_m_rad": result} if result else None


def recovery_review(state, routes, skills) -> dict | None:
    """Return additional current evidence only when this trial actually loaded its skill."""
    policy = state.get("evolution")
    if (not isinstance(policy, dict) or policy.get("mode") != "auto"
            or not isinstance(policy.get("modules"), dict)):
        return None
    feedback = state.get("feedback") or {}
    signal = failure_signal(feedback)
    enabled = policy["modules"].get("recovery_review")
    if (not signal or not isinstance(enabled, list) or signal not in enabled
            or not any(skill["id"] == "experience_" + signal for skill in skills)):
        return None
    details = feedback.get("details") or {}
    if signal in {"pickup_clearance", "grip_loss"}:
        review = _pickup(state, routes, signal, details)
    elif signal == "motion_stall":
        review = _stall(state, feedback, details)
    elif signal == "motion_axes" and details.get("unactuated_error_world"):
        required = set(details["unactuated_error_world"]) | set(details.get("declared_axes", ()))
        review = {"axes_if_reference_retained": [axis for axis in AXES if axis in required]}
    else:
        return None
    return {"signal": signal, **review} if review else None
