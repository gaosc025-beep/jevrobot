"""Model-facing staged paths with each pose owned by its Cartesian subtask."""
from __future__ import annotations

import copy

from jev_robot.waypoint_sensor_wire import _without_titles, sensor_subtask_constants


def path_stage_schema(schema):
    """Add ordered stage-local paths while retaining the canonical execution schema."""
    result = _without_titles(schema)
    definitions = result["$defs"]
    motor_modes = ("Translate", "Rotate", "Pose")
    for mode in motor_modes:
        definitions[mode + "Subtask"]["properties"]["end_pose_index"] = {"type": "null"}
    definitions.pop("SensorStageEndpoint", None)

    waypoint = definitions["Waypoint"]
    motion_reference = {"$ref": "#/$defs/MotionWaypoint"}
    staged_reference = {"$ref": "#/$defs/StagedMotionWaypoint"}
    if waypoint == motion_reference:
        definitions["Waypoint"] = {"anyOf": [motion_reference, staged_reference]}
    elif motion_reference in waypoint.get("anyOf", []):
        waypoint["anyOf"].append(staged_reference)
    else:
        return result

    motion = copy.deepcopy(definitions["PathMotion"])
    motion["properties"]["kind"] = {"type": "string", "const": "staged_path"}
    poses = motion["properties"].pop("poses")
    poses["minItems"] = 1
    definitions["StagePoses"] = poses
    motion["required"].remove("poses")
    definitions["StagedPathMotion"] = motion

    stages = []
    for mode in (*motor_modes, "Gripper", "Wait"):
        stage = copy.deepcopy(definitions[mode + "Subtask"])
        stage.pop("description", None)
        properties = stage["properties"]
        properties.pop("after")
        for field in sensor_subtask_constants(mode.lower()):
            properties.pop(field, None)
        if mode in motor_modes:
            properties.pop("end_pose_index")
            command = properties.pop("command")
            properties["poses"] = {"$ref": "#/$defs/StagePoses"}
            properties["command"] = command
            properties["done_when"] = {"$ref": "#/$defs/PoseReached"}
        stage["required"] = list(properties)
        name = "Staged" + mode + "Subtask"
        definitions[name] = stage
        stages.append({"$ref": "#/$defs/" + name})
    definitions["StagedSubtask"] = {"anyOf": stages}

    staged = copy.deepcopy(definitions["MotionWaypoint"])
    staged["description"] = "Ordered stages; each motor owns its poses."
    properties = staged["properties"]
    properties["motion"] = {"$ref": "#/$defs/StagedPathMotion"}
    properties["subtasks"]["items"] = {"$ref": "#/$defs/StagedSubtask"}
    properties["subtasks"]["description"] = "Execute in list order."
    definitions["StagedMotionWaypoint"] = staged
    definitions["MotionWaypoint"]["properties"]["subtasks"]["description"] = (
        "Shared endpoint; use end_pose_index=null.")
    return result


def expand_path_stages(answer, *, compact=False):
    """Compile ordered stage-owned poses into the controller's shared path and after chain."""
    waypoint = answer.get("waypoint") if isinstance(answer, dict) else None
    motion = waypoint.get("motion") if isinstance(waypoint, dict) else None
    if not isinstance(motion, dict) or motion.get("kind") != "staged_path":
        return answer
    tasks = waypoint.get("subtasks")
    if "poses" in motion or not isinstance(tasks, list):
        raise ValueError("Staged path poses belong to their Cartesian subtasks")
    poses, stages = [], []
    for task in tasks:
        if not isinstance(task, dict) or "after" in task:
            raise ValueError("Staged subtasks use their list order for dependencies")
        mode = task.get("mode")
        if mode not in ("translate", "rotate", "pose", "gripper", "wait"):
            raise ValueError("Unknown staged subtask mode")
        constants = sensor_subtask_constants(mode)
        if constants.keys() & task.keys():
            raise ValueError("Staged subtasks omit fields fixed by their mode")
        stage = dict(task)
        if not compact:
            stage.update(constants)
        stage["after"] = [stages[-1].get("id")] if stages else []
        if task.get("mode") in ("translate", "rotate", "pose"):
            points = stage.pop("poses", None)
            if "end_pose_index" in stage or not isinstance(points, list) or not points:
                raise ValueError("Each Cartesian stage requires its own nonempty poses")
            poses.extend(points)
            stage["end_pose_index"] = len(poses) - 1
        elif "poses" in stage:
            raise ValueError("Only Cartesian stages have path poses")
        stages.append(stage)
    return {**answer, "waypoint": {**waypoint,
        "motion": {**motion, "kind": "path", "poses": poses}, "subtasks": stages}}


def path_stage_prompt(system):
    """Describe the generated representation without duplicating controller protocol guidance."""
    start = system.index("- Exactly one subtask is selected per motor round.")
    end = system.index("\n- Use stop_when", start)
    return system[:start] + """- Exactly one subtask is selected per motor round. In staged_path, list subtasks in execution order.
  Each motor owns poses (2-8 total); indices and after are derived. Jaw actions use mode=gripper,
  gripper_target=open/close and measured done_when. For ordinary pose/path use end_pose_index=null.
  Use until_done and 4 mm / 0.05 rad arrival tolerances.""" + system[end:]
