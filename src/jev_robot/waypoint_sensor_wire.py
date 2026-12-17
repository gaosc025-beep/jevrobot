"""Compact GPT plans. Restore only fields with a single executable value."""
from __future__ import annotations

_PAYLOAD = {"waypoint": "waypoint", "need_observation": "observation_request", "task_complete": None,
            "blocked": "blocking_reason"}
_MODES = ("translate", "rotate", "pose", "gripper", "wait")
# Schema name, motion/condition kind, fixed fields. Keep the discriminants on the wire.
_CONSTANTS = {
    "PoseMotion": ("pose", {"anchor_policy": "freeze_at_activation"}),
    "PathMotion": ("path", {"anchor_policy": "freeze_at_activation", "interpolation": "linear_slerp"}),
    "PoseReached": ("pose_reached", {"motion_ref": "motion"}),
    "ElapsedTime": ("elapsed_time", {"since": "waypoint_activation"}),
    "EventObserved": ("event_observed", {"since": "waypoint_activation"}),
}
_BY_KIND = dict(_CONSTANTS.values())


def _answer_constants(status):
    return {name: None for name in ("waypoint", "observation_request", "blocking_reason") if name != _PAYLOAD[status]}


def subtask_constants(mode, *, sensor):
    fields = {"repeat_policy": "until_done"} if sensor else {}
    if mode in ("translate", "rotate", "pose"):
        return {**fields, "motion_ref": "motion", "gripper_target": None}
    return {**fields, "motion_ref": None, "axes": [], "end_pose_index": None,
            **({"gripper_target": None} if mode == "wait" else {})}


def _without_titles(node):
    # Generated titles restate the field/definition names. Keep descriptions and all constraints.
    if isinstance(node, dict):
        return {key: _without_titles(value) for key, value in node.items()
                if key != "title" or not isinstance(value, str)}
    if isinstance(node, list):
        return [_without_titles(value) for value in node]
    return node


def _omit(node, fields):
    node["properties"] = {key: value for key, value in node["properties"].items() if key not in fields}
    node["required"] = list(node["properties"])


def _compact_schema(schema, *, sensor, contact_profiles):
    result = _without_titles(schema)
    definitions = result["$defs"]
    for name, (_, fixed) in _CONSTANTS.items():
        if name in definitions:
            _omit(definitions[name], fixed)
    # An XYZ target and a quaternion already specify their modes. Retain the
    # explicit position object for constraints on only part of a frame.
    for name, field in (("Position", "value_m"), ("Orientation", "quaternion_xyzw")):
        component = definitions[name]
        fields = component["properties"]
        vector = next(v for v in fields[field]["anyOf"] if v["type"] == "array")
        alternatives = [vector, {"type": "string", "enum": ["hold_activation", "unconstrained"]}]
        if name == "Position":
            component["description"] = "Use only for selected axes. For all XYZ use the array or mode string."
            alternatives.append(component)
        definitions[name] = {"anyOf": alternatives}
    for mode in _MODES:
        fixed = set(subtask_constants(mode, sensor=sensor))
        if not contact_profiles:
            fixed.add("contact_profile_ref")
        for prefix in ("", "SensorStationary"):
            name = prefix + mode.title() + "Subtask"
            if name in definitions:
                _omit(definitions[name], fixed)
    return result


def sensor_wire_schema(schema, *, contact_profiles=False):
    result = _compact_schema(schema, sensor=True, contact_profiles=contact_profiles)
    definitions = result["$defs"]
    for status in _PAYLOAD:
        name = "Sensor" + "".join(part.title() for part in status.split("_")) + "Answer"
        if name in definitions:
            _omit(definitions[name], {*_answer_constants(status), "evidence_refs", "summary"})
    definitions.pop("SensorEvidenceRefs")
    definitions.pop("SensorUntilDone")
    if not contact_profiles:
        definitions.pop("SensorContactProfileRef")
    result["properties"] = {"plan": result["properties"]["answer"]}
    result["required"] = ["plan"]
    return result


def truth_wire_schema(schema, *, contact_profiles=True):
    result = _compact_schema(schema, sensor=False, contact_profiles=contact_profiles)
    _omit(result, {"summary", "evidence_refs"})
    return result


def _summary(answer):
    status = answer["status"]
    if status == "waypoint":
        return answer["waypoint"].get("command")
    if status == "need_observation":
        request = answer.get("observation_request")
        if isinstance(request, dict):
            return request.get("description") or request.get("query_id")
    if status == "blocked":
        reason = answer.get("blocking_reason")
        return reason[:1500] if isinstance(reason, str) else None
    return status


def _fixed_fields(node, fixed, expand):
    if any(key in node and node[key] != expected for key, expected in fixed.items()):
        raise ValueError("Planner field conflicts with its status, kind or subtask mode")
    if expand:
        return {**fixed, **node}
    return {k: v for k, v in node.items() if k not in fixed}


def _convert_kinds(value, expand):
    if isinstance(value, list):
        return [_convert_kinds(item, expand) for item in value]
    if not isinstance(value, dict):
        return value
    node = {k: _convert_kinds(v, expand) for k, v in value.items()}
    if "position" in node and "orientation" in node:
        for key, field in (("position", "value_m"), ("orientation", "quaternion_xyzw")):
            part = node[key]
            if expand:
                axes = {"axes": ["x", "y", "z"]} if key == "position" else {}
                if isinstance(part, list):
                    node[key] = {"mode": "target", field: part, **axes}
                elif part in ("hold_activation", "unconstrained"):
                    node[key] = {"mode": part, field: None, **axes}
            elif key != "position" or part["axes"] == ["x", "y", "z"]:
                node[key] = part[field] if part["mode"] == "target" else part["mode"]
    kind = node.get("kind")
    return _fixed_fields(node, _BY_KIND[kind], expand) if isinstance(kind, str) and kind in _BY_KIND else node


def wire_answer(answer, *, sensor, expand, contact_profiles=False):
    """Decode before normal validation. Encoding is also used for recorded-plan comparisons."""
    if not isinstance(answer, dict) or not isinstance(status := answer.get("status"), str) or status not in _PAYLOAD:
        raise ValueError("Unknown planner status")
    if status == "waypoint" and not isinstance(answer.get("waypoint"), dict):
        raise ValueError("Missing waypoint")
    result = _fixed_fields(answer, _answer_constants(status) if sensor else {}, expand)
    if expand:
        result.setdefault("evidence_refs", [])
        result.setdefault("summary", _summary(answer))
    else:
        result.pop("evidence_refs")
        result.pop("summary")
    if status == "waypoint":
        waypoint = _convert_kinds(result["waypoint"], expand)
        if not isinstance(waypoint.get("subtasks"), list):
            raise ValueError("Waypoint requires a subtask list")
        for index, task in enumerate(waypoint["subtasks"]):
            if not isinstance(task, dict) or (mode := task.get("mode")) not in _MODES:
                raise ValueError("Unknown subtask mode")
            fixed = subtask_constants(mode, sensor=sensor)
            if not expand and not contact_profiles and task.get("contact_profile_ref") is None:
                fixed["contact_profile_ref"] = None
            waypoint["subtasks"][index] = _fixed_fields(task, fixed, expand)
        result["waypoint"] = waypoint
    return result
