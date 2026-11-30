"""Lossless short form of the sensor planner's strict answer schema."""
from __future__ import annotations

from jev_robot.waypoint_schema import PlannerAnswer, Subtask

# These are the fields with one possible value in each canonical schema branch.
# Keep all discriminants and every choice about geometry, thresholds, guards and ordering.
_PAYLOAD = {"waypoint": "waypoint", "need_observation": "observation_request", "task_complete": None,
            "blocked": "blocking_reason"}
_MODES = ("translate", "rotate", "pose", "gripper", "wait")


def _answer_constants(status):
    return {name: None for name in ("waypoint", "observation_request", "blocking_reason") if name != _PAYLOAD[status]}


def sensor_subtask_constants(mode):
    fields = {"repeat_policy": "until_done"}
    if mode in {"translate", "rotate", "pose"}:
        return {**fields, "motion_ref": "motion", "gripper_target": None}
    return {**fields, "motion_ref": None, "axes": [], "end_pose_index": None,
            **({"gripper_target": None} if mode == "wait" else {})}


def sensor_wire_prompt(system):
    return system.replace('{"answer": ...}', '{"plan": ...}', 1) + (
        "\nSerialize as single-line JSON without indentation. The schema omits fields fixed by status or mode; "
        "the controller restores the required motion references and until_done repeat policy.")


def _without_titles(node):
    # Generated titles restate the field/definition names. Keep descriptions and all constraints.
    if isinstance(node, dict):
        return {key: _without_titles(value) for key, value in node.items()
                if key != "title" or not isinstance(value, str)}
    if isinstance(node, list):
        return [_without_titles(value) for value in node]
    return node


def sensor_wire_schema(schema):
    """Derive the on-wire schema without changing the canonical protocol or its repair branches."""
    definitions = dict(schema["$defs"])

    def omit(name, constants):
        node = definitions[name]
        properties = {key: value for key, value in node["properties"].items() if key not in constants}
        definitions[name] = {**node, "properties": properties, "required": list(properties)}

    for status in _PAYLOAD:
        name = "Sensor" + "".join(part.title() for part in status.split("_")) + "Answer"
        if name in definitions:
            omit(name, _answer_constants(status))
    for mode in _MODES:
        for prefix in ("", "SensorStationary"):
            name = prefix + mode.title() + "Subtask"
            if name in definitions:
                omit(name, sensor_subtask_constants(mode))
    definitions.pop("SensorUntilDone", None)  # The retry policy is implicit for every sensor subtask.
    return _without_titles({**schema, "$defs": definitions, "properties": {"plan": schema["properties"]["answer"]},
                            "required": ["plan"]})


def _convert_fields(data, constants, all_fields, *, expand):
    expected = set(all_fields) - (constants.keys() if expand else set())
    if data.keys() != expected:
        missing, extra = sorted(expected - data.keys()), sorted(data.keys() - expected)
        raise ValueError(f"Sensor plan has missing fields {missing} or unexpected fields {extra}")
    if expand:
        return {**data, **constants}
    if any(data[key] != value for key, value in constants.items()):
        raise ValueError("Sensor plan field conflicts with the fixed value for its status or subtask mode")
    return {key: value for key, value in data.items() if key not in constants}


def sensor_wire_answer(answer, *, expand):
    """Translate only schema-fixed fields; fail closed on mixed formats and unknown modes."""
    if not isinstance(answer, dict) or not isinstance(status := answer.get("status"), str) or status not in _PAYLOAD:
        raise ValueError("Unknown compact sensor plan status")
    result = _convert_fields(answer, _answer_constants(status), PlannerAnswer.model_fields, expand=expand)
    if status == "waypoint":
        waypoint = result["waypoint"]
        if not isinstance(waypoint, dict) or not isinstance(waypoint.get("subtasks"), list):
            raise ValueError("Sensor waypoint requires a subtask list")
        tasks = []
        for task in waypoint["subtasks"]:
            if not isinstance(task, dict) or (mode := task.get("mode")) not in _MODES:
                raise ValueError("Unknown compact sensor subtask mode")
            tasks.append(_convert_fields(task, sensor_subtask_constants(mode), Subtask.model_fields, expand=expand))
        result["waypoint"] = {**waypoint, "subtasks": tasks}
    return result
