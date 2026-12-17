"""Retrieve bounded planning reminders from a run's pinned experience policy."""
from __future__ import annotations

from hashlib import sha256

from jev_robot.waypoint_experience import STATIC_SKILLS, failure_signal


# Policy records select local text only. Neither a past command nor a measured
# pose from another episode belongs in the system prompt.
_REMINDERS = {
    "pickup_clearance": (
        "Check the open fingers and palm along the entire approach. Prefer a currently checked route "
        "that avoids the obstructed sweep, including during the test lift."
    ),
    "grip_loss": (
        "Check measured aperture and payload rise during the test lift before carrying. If the jaws "
        "closed empty or the payload slipped, reassess the contact surfaces before retrying."
    ),
    "motion_stall": (
        "Compare the last measured motion with the intended effect. Check for an obstruction or "
        "unreachable pose before repeating the same move. Retain all safety limits."
    ),
    "motion_axes": (
        "Compare each stage's pose change with its enabled world axes. Include every required "
        "channel, including coupled rotation components, within the available capabilities."
    ),
    "placement": (
        "Check the current payload offset, support and clearance at the destination. Verify the "
        "settled payload before attempting another placement. Preserve satisfied goals."
    ),
    "protocol": (
        "Use the current reply schema and the reported violation paths to repair the proposal. "
        "Keep valid fields and reference only registered IDs."
    ),
    "preflight": (
        "Identify the rejected stage and revise it against the current scene and controller "
        "contract. Treat rejected motion as unexecuted and retain all required checks."
    ),
}

_STRATEGIES = {
    "inspect": "inspect from a fresh view if a missing measurement would change the next move",
    "regrasp": "choose another measured contact if the previous grasp was blocked, empty or lost",
    "release": "release only when the requested outcome and current support permit it",
    "turn": "turn with clearance and verify the object's orientation after the turn",
    "reposition": "reposition the hand along a clear path before another approach",
}


def _current_cues(state):
    """Offer a single preventive reminder only for a measured interaction."""
    guidance = state.get("planning_guidance") or {}
    if guidance.get("measured_top_entry_deposit"):
        return ("placement",)
    protected = guidance.get("leave_in_place", {})
    wrist = guidance.get("wrist_pickup_surface") or {}
    capture = state.get("observation", {}).get("sensor_capture_sha256")
    if (capture and wrist.get("status") == "measured" and wrist.get("capture_sha256") == capture
            and wrist.get("target") not in protected):
        return ("pickup_clearance", "grip_loss")
    for target, group in guidance.get("pickup_options", {}).items():
        if target not in protected and (group.get("ranked_local_approaches") or group.get("blocked_approach")
                                        or group.get("inspect_handle")):
            return ("pickup_clearance", "grip_loss")
    if any(row.get("payload_id") and row["payload_id"] not in protected
           for row in guidance.get("placement_centers_world", ())):
        return ("placement",)
    return ()


def _lesson(signal, strategy=None):
    content = _REMINDERS[signal]
    if strategy:
        content += (" If the current goal and evidence permit, consider a previous recovery strategy. "
                    + _STRATEGIES[strategy].capitalize() + ".")
    return {"id": "experience_" + signal, "sha256": sha256(content.encode()).hexdigest(), "content": content}


def learned_skills(state, skills, *, sensor_mode):
    """Return the current correction first, then at most one different preventive cue."""
    policy = state.get("evolution")
    if not sensor_mode or not isinstance(policy, dict) or policy.get("mode") != "auto":
        return []
    rules = policy.get("rules")
    if not isinstance(rules, list):
        return []
    scopes = STATIC_SKILLS.intersection(skill["id"] for skill in skills)
    selected = {}
    for rule in rules:
        if not isinstance(rule, dict):
            continue
        signal, scope, strategy = rule.get("signal"), rule.get("scope"), rule.get("strategy")
        if (not isinstance(signal, str) or signal not in _REMINDERS
                or not isinstance(scope, str) or (scope != "*" and scope not in scopes)
                or strategy is not None and (not isinstance(strategy, str) or strategy not in _STRATEGIES)):
            continue
        # Preserve the policy ranking among equally specific rules.
        if signal not in selected or (scope != "*" and selected[signal]["scope"] == "*"):
            selected[signal] = rule
    if not selected:
        return []
    current = failure_signal(state.get("feedback"))
    result = []
    if current in selected:
        result.append(_lesson(current, selected[current].get("strategy")))
    for signal in _current_cues(state):
        if signal != current and signal in selected:
            result.append(_lesson(signal))
            break
    return result
