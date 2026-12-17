"""Decode planner replies and scoped corrections before normal waypoint admission."""
from __future__ import annotations

import copy
import json

from jev_robot.waypoint_control import evidence_ids
from jev_robot.waypoint_path_wire import expand_path_stages
from jev_robot.waypoint_schema import PlannerAnswer, Waypoint
from jev_robot.waypoint_sensor_wire import subtask_constants, wire_answer


def read_reply(text):
    if text.lstrip().startswith("```"):
        lines = text.strip().splitlines()
        if len(lines) >= 3 and lines[0].lower() in ("```json", "```") and lines[-1] == "```":
            text = "\n".join(lines[1:-1])
    return json.loads(text)


def unwrap_reply(reply, *, sensor):
    if isinstance(reply, dict):
        if reply.keys() == {"answer"}:
            return expand_path_stages(reply["answer"]) if sensor else reply["answer"]
        if sensor and reply.keys() == {"plan"}:
            return wire_answer(expand_path_stages(reply["plan"], compact=True), sensor=True, expand=True)
    if not sensor and isinstance(reply, dict) and "status" in reply and "summary" not in reply:
        return wire_answer(reply, sensor=False, expand=True)
    return reply


def _condition(node, metrics, changes, depth=0):
    if not isinstance(node, dict) or depth > 8:
        return node
    kind = node.get("kind")
    if kind in ("any", "all") and isinstance(node.get("conditions"), list):
        node["conditions"] = [_condition(child, metrics, changes, depth + 1) for child in node["conditions"]]
    elif kind == "not" and "condition" in node:
        node["condition"] = _condition(node["condition"], metrics, changes, depth + 1)
    elif kind == "fact_equals" and node.keys() == {"kind", "fact_ref", "value"}:
        ref, value = node["fact_ref"], node["value"]
        metric = metrics.get(ref) if isinstance(ref, str) else None
        if metric and metric.kind == "bool" and not isinstance(value, bool):
            if value in (0, 1, "true", "false"):
                node["value"] = value in (1, "true")
                changes.add("boolean_literal")
    elif kind == "metric_compare" and node.keys() == {"kind", "metric_ref", "op", "unit", "value"}:
        ref = node["metric_ref"]
        metric = metrics.get(ref) if isinstance(ref, str) else None
        if (metric and metric.kind == "bool" and node["unit"] == metric.unit == "1"
                and node["op"] in ("eq", "ne") and node["value"] in (0, 1)):
            changes.add("boolean_comparison")
            return {"kind": "fact_equals", "fact_ref": ref, "value": bool(node["value"]) != (node["op"] == "ne")}
    return node


def _guards(owner, field, metrics, changes):
    values = owner.get(field)
    if not isinstance(values, list):
        return
    values = [_condition(value, metrics, changes) for value in values]
    # Both guard lists are conjunctions. Grouping retains every predicate and its unknown state.
    if 16 < len(values) <= 256:
        values = [{"kind": "all", "conditions": values[i:i + 16]} for i in range(0, len(values), 16)]
        changes.add("grouped_guards")
    owner[field] = values


def parse_proposal(proposal, spec, changes):
    if not isinstance(proposal, dict):
        return PlannerAnswer.model_validate(proposal)
    data = copy.deepcopy(proposal)
    status = data.get("status")
    for field, active in (("waypoint", "waypoint"), ("observation_request", "need_observation"),
                          ("blocking_reason", "blocked")):
        if status != active:
            data.setdefault(field, None)
    if status == "need_observation" and isinstance(data.get("blocking_reason"), str):
        # Older replies explained the observation request in the blocked-only prose field.
        data["blocking_reason"] = None
        changes.add("observation_reason")
    if spec is None:
        return PlannerAnswer.model_validate(data)
    refs = data.get("evidence_refs")
    if isinstance(refs, list) and all(isinstance(ref, str) for ref in refs):
        registered = evidence_ids(spec)
        if any(ref not in registered for ref in refs):
            data["evidence_refs"] = [ref for ref in refs if ref in registered]
            changes.add("unregistered_citation")
    plan = data.get("waypoint")
    if isinstance(plan, dict):
        metrics = spec.metrics
        _guards(plan, "invariants", metrics, changes)
        for owner, field in ((plan.get("motion"), "stop_when"), (plan.get("completion"), "test")):
            if isinstance(owner, dict) and field in owner:
                owner[field] = _condition(owner[field], metrics, changes)
        tasks = plan.get("subtasks")
        if isinstance(tasks, list):
            for task in tasks:
                if not isinstance(task, dict):
                    continue
                if spec.source.startswith("robot_sensors/") and task.get("mode") in ("translate", "rotate", "pose", "wait", "gripper"):
                    for field, value in subtask_constants(task["mode"], sensor=True).items():
                        if field not in task:
                            task[field] = value
                            changes.add("fixed_subtask_field")
                _guards(task, "maintain", metrics, changes)
                for field in ("entry_when", "done_when"):
                    if field in task:
                        task[field] = _condition(task[field], metrics, changes)
        effects = plan.get("expected_effects")
        if isinstance(effects, list):
            for effect in effects:
                ref = effect.get("metric_ref") if isinstance(effect, dict) else None
                metric = metrics.get(ref) if isinstance(ref, str) else None
                if metric and metric.kind != "number" and effect.get("trend") in ("increase", "decrease"):
                    effect["trend"] = "change"
                    changes.add("nonscalar_effect_trend")
    return PlannerAnswer.model_validate(data)


def correction_schema(schema, details):
    """Emit only the changed waypoint sections, using the original wire constraints."""
    proposed = details.get("proposed")
    if not isinstance(proposed, dict) or proposed.get("status") != "waypoint":
        return None
    plan = proposed.get("waypoint")
    if not isinstance(plan, dict) or not isinstance(plan.get("motion"), dict):
        return None
    fields = set()
    issues = details.get("violations", [])
    executor = next((issue["required_executor"] for issue in issues if issue.get("required_executor")), None)
    for issue in issues:
        path = issue.get("path", [])
        if path == ["waypoint"] and executor:
            continue  # The model-level motion/subtask conflict is located by its companion violations.
        if len(path) < 2 or path[0] != "waypoint" or path[1] not in Waypoint.model_fields:
            return None
        fields.add(path[1])
    if not fields:
        return None
    if executor:
        fields.update(("subtasks", "completion", "expected_effects"))
    moving = executor == "cartesian" or plan["motion"].get("kind") in ("pose", "path")
    defs = schema["$defs"]
    branch = defs["MotionWaypoint" if moving else "StationaryWaypoint"]["properties"]
    properties = {key: value for key, value in branch.items() if key in fields}
    if (len(issues) == 1 and issues[0].get("type") == "stage_requires_final_pose"
            and "SensorNonPoseEffectCondition" in defs):
        stage = plan["subtasks"][issues[0]["path"][2]]
        targets = [stage["gripper_target"]] if stage["mode"] == "gripper" else ["open", "close", None]
        response = {"type": "object", "additionalProperties": False, "properties": {
            "gripper_target": {"enum": targets, "type": ["string", "null"] if None in targets else "string",
                "description": "Select open or close to operate the jaws; null only for a passive wait."},
            "done_when": defs["GripperSubtask"]["properties"]["done_when"],
        }, "required": ["gripper_target", "done_when"]}
        properties["subtasks"] = {"type": "object", "additionalProperties": False,
            "properties": {stage["id"]: response}, "required": [stage["id"]]}
    elif executor in ("cartesian", "gripper"):
        # A list schema alone could emit only waits again. Keep arbitrary ordering around one actual actuator.
        modes = ("Translate", "Rotate", "Pose") if executor == "cartesian" else ("Gripper",)
        prefix = "SensorStationary" if not moving and "SensorStationaryGripperSubtask" in defs else ""
        action = {"anyOf": [{"$ref": f"#/$defs/{prefix}{mode}Subtask"} for mode in modes]}
        side_items = branch["subtasks"]["items"]
        if executor == "gripper" and not moving:
            side_items = {"anyOf": [{"$ref": f"#/$defs/{prefix}{mode}Subtask"} for mode in ("Gripper", "Wait")]}
        side = {"type": "array", "items": side_items, "maxItems": 15}
        properties["subtasks"] = {"type": "object", "additionalProperties": False,
            "description": "Supply one required actuator stage and its ordered preceding and following stages. At most 16 stages total.",
            "properties": {"before": side, "action": action, "after": side}, "required": ["before", "action", "after"]}
    patch = {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}
    used = {}

    def collect(node):
        if isinstance(node, list):
            for child in node:
                collect(child)
        elif isinstance(node, dict):
            if "$ref" in node:
                name = node["$ref"].rsplit("/", 1)[-1]
                if name not in used:
                    used[name] = defs[name]
                    collect(used[name])
            else:
                for child in node.values():
                    collect(child)

    collect(patch)
    return {"type": "object", "properties": {"repair": patch}, "required": ["repair"],
            "additionalProperties": False, "$defs": used}


def apply_correction(reply, schema, proposed):
    fields = schema["properties"]["repair"]["properties"]
    if (not isinstance(reply, dict) or reply.keys() != {"repair"} or not isinstance(reply["repair"], dict)
            or reply["repair"].keys() != fields.keys()):
        raise ValueError("Correction must replace exactly the requested waypoint fields")
    patch = dict(reply["repair"])
    stage_schema = fields.get("subtasks", {})
    if stage_schema.get("type") == "object" and len(stage_schema["required"]) == 1:
        stage_id, = stage_schema["required"]
        stages = patch["subtasks"]
        if not isinstance(stages, dict) or stages.keys() != {stage_id}:
            raise ValueError(f"Correction must address only subtask {stage_id}")
        fixed = stages[stage_id]
        targets = stage_schema["properties"][stage_id]["properties"]["gripper_target"]["enum"]
        if (not isinstance(fixed, dict) or fixed.keys() != {"gripper_target", "done_when"}
                or fixed["gripper_target"] not in targets):
            raise ValueError(f"Correction must supply an allowed gripper_target and done_when for {stage_id}")
        patch["subtasks"] = [{**task, **fixed, "mode": "wait" if fixed["gripper_target"] is None else "gripper"}
                            if task["id"] == stage_id else task for task in proposed["waypoint"]["subtasks"]]
    elif stage_schema.get("type") == "object":
        stages = patch["subtasks"]
        if (not isinstance(stages, dict) or stages.keys() != {"before", "action", "after"}
                or not isinstance(stages["before"], list) or not isinstance(stages["after"], list)
                or not isinstance(stages["action"], dict)):
            raise ValueError("Correction needs an actuator stage with ordered before/after lists")
        patch["subtasks"] = [*stages["before"], stages["action"], *stages["after"]]
    return {**proposed, "waypoint": {**proposed["waypoint"], **patch}}
