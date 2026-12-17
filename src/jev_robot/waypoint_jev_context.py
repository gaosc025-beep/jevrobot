"""Local Jev decisions use checked waypoint conditions and current actuator feedback."""
from __future__ import annotations

from jev_robot.waypoint_conditions import evaluate, fact
from jev_robot.waypoint_schema import PROTOCOL, condition_nodes


def _gripper_facts(active, observation):
    refs = ["robot.gripper_command"]
    if active.sensor_driven:
        refs.extend(ref for ref in ("robot.active_arm", "robot.gripper_aperture_m", "robot.left_contact",
                                            "robot.right_contact", "robot.bilateral_contact") if ref in observation["facts"])
    for entity in active.plan.focus_entity_ids:
        for suffix in ("left_contact", "right_contact", "bilateral_contact", "held", "supported"):
            name = f"{entity}.{suffix}"
            if name in observation["facts"]:
                refs.append(name)
    # Use the same freshness check as the verifier, including for command feedback.
    return {ref: fact(observation, ref) for ref in refs}


def judgment_state(active, observation, offered, evidence, *, feedback=None, last_outcome=None):
    """Expose current local checks and their inputs, including references outside the focus set."""
    plan = active.plan
    facts = _gripper_facts(active, observation)
    # Completed and future stages affect the controller's dependency checks, not the current choice.
    enabled = [] if evidence["acceptance_result"] is True else list(offered)
    conditions = [*active.trusted_constraints, *plan.invariants]
    if not active.sensor_driven or any(task.mode == "wait" for task in enabled):
        conditions.append(plan.completion.test)
    if plan.motion.kind == "path" and plan.motion.stop_when is not None:
        conditions.append(plan.motion.stop_when)
    for task in enabled:
        if task.entry_when is not None:
            conditions.append(task.entry_when)
        conditions.extend([*task.maintain, task.done_when])
    events = {}
    for condition in conditions:
        for node in condition_nodes(condition):
            if node.kind in {"fact_equals", "metric_compare"}:
                ref = node.fact_ref if node.kind == "fact_equals" else node.metric_ref
                facts[ref] = fact(observation, ref)
            elif node.kind == "event_observed":
                events[node.event_ref] = evaluate(node, observation, active)
    if not active.sensor_driven:
        for effect in plan.expected_effects:
            facts[effect.metric_ref] = fact(observation, effect.metric_ref)
    else:
        # No earlier visual verdict or evaluator bit is an input to the next decision.
        facts = {ref: value for ref, value in facts.items() if ref != "task.success"
                 and not observation["facts"].get(ref, {}).get("source", "").startswith("sensor_verifier/")}
    state = {
        "protocol": PROTOCOL, "waypoint_id": active.id, "observation_id": observation["observation_id"],
        "objective": plan.command, "focus_entity_ids": plan.focus_entity_ids,
        "enabled_subtasks": [task.id for task in enabled],
        "facts": facts, "elapsed_seconds": observation["sim_seconds"] - active.activated_seconds,
        "acceptance_basis": evidence["acceptance_basis"],
        "local_completion_result": evidence["acceptance_result"],
        "finish_eligible": evidence["finish_eligible"],
        "execution_evidence": {
            "safety_clear": evidence["safety_clear"],
            "subtasks": {task.id: {key: evidence["subtasks"][task.id][key] for key in ("state", "done_result")}
                         for task in enabled},
        },
    }
    if not active.sensor_driven:
        completion = evidence["local_completion"]
        state["completion"] = plan.completion.model_dump()
        state["execution_evidence"].update(test_result=completion["test_result"],
            observed_hold_seconds=completion["observed_hold_seconds"],
            trusted_constraints=evidence["trusted_constraints"], waypoint_invariants=evidence["waypoint_invariants"])
    if events:
        state["events_since_activation"] = events
    if active.poses:
        facts["robot.tcp_position"] = fact(observation, "robot.tcp_position")
        facts["robot.tcp_orientation"] = fact(observation, "robot.tcp_orientation")
        state["segment"] = {"index": active.cursor, "pose_count": len(active.poses),
                            "target_world": active.pose}
    if feedback:
        state["feedback"] = {key: feedback[key] for key in (
            "kind", "subtask", "error", "no_physics_advanced", "consecutive_rejections") if key in feedback}
        if (feedback["kind"] == "actual_execution" and last_outcome
                and last_outcome["waypoint_id"] == active.id):
            execution = last_outcome["execution"]
            state["feedback"].update(subtask=last_outcome["selected_subtask"],
                **{key: execution[key] for key in ("stop_reason", "actual_seconds", "actual_delta_m",
                    "actual_rotation_delta_rad", "target_error_m") if key in execution})
    return state


def channel_state(active, task, observation, details):
    """The chosen channel needs either servo errors or jaw feedback, never the scene graph."""
    selected = {"id": task.id, "mode": task.mode}
    state = {"protocol": PROTOCOL, "waypoint_id": active.id, "observation_id": observation["observation_id"],
             "selected_subtask": selected}
    if task.mode == "gripper":
        selected["gripper_target"] = task.gripper_target
        state["facts"] = _gripper_facts(active, observation)
        if (positions := observation.get("robot", {}).get("gripper_positions")) is not None:
            state["gripper_positions"] = positions
    else:
        state.update(motor_frame="world", channel_errors={
            axis: item for axis, item in details.items() if item["error_class"] != "within_tolerance"})
    return state
