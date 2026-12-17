"""Before/after visual rotation judgments, separate from motor and task success."""
from __future__ import annotations

import copy

import numpy as np
from scipy.spatial.transform import Rotation

from cap_policy.robotics.perception import CameraCalibration
from jev_robot.waypoint_conditions import fact
from jev_robot.waypoint_context import model_entity
from jev_robot.waypoint_control import LOCAL_ORIENTATION_PROGRESS_RAD
from jev_robot.waypoint_sensor_prompts import rotation_effect_questions
from jev_robot.waypoint_sensor_views import image_board

ROTATION_HISTORY_SEMANTICS = (
    "Historical before/after net visual rotation judgments, not complete trajectories, current object poses, accumulated joint angles, "
    "secure grasps or task success. Positive/negative use each record's axis_world and reference_entity_id. "
    "Compare axes/references before comparing directions. Opening or regrasping does not erase an "
    "observed event, but later reverse rotation can undo progress. unknown is not no_observed_rotation. "
    "execution_feedback describes the TCP trial and anonymous touch, not part rotation. "
    "Contact loss or an official false alone is not evidence that the turning direction was wrong."
)


def _capture(observation, inputs, entity_ids):
    state = inputs.get("state", {})
    labels = state.get("image_order", [])
    views = state.get("views", [])
    camera = next((view for view in views if view.get("camera") == "fixed"), None)
    images = inputs.get("images", [])
    rgb = depth = None
    for label, image in zip(labels, images):
        if label == "fixed RGB":
            rgb = np.array(image, copy=True)
        elif label == "fixed metric depth":
            depth = np.array(image, copy=True)
    geometry = observation.get("geometry", {})
    snapshot = {key: observation[key] for key in (
        "episode_id", "observation_id", "physics_step", "sim_seconds")}
    snapshot["camera"] = copy.deepcopy(camera)
    snapshot["entities"] = {name: {key: copy.deepcopy(geometry.get(name, {}).get(key)) for key in (
        "mask_box_xyxy_pixels", "measurement_camera", "tracking_quality")}
        for name in entity_ids}
    return {"snapshot": snapshot, "rgb": rgb, "depth": depth}


def begin_rotation_comparison(spec, active, task, observation, read_inputs, orientation):
    """Capture only declared, closed-jaw rotational interactions, not open-jaw resets."""
    if task.mode not in {"pose", "rotate"} or fact(observation, "robot.gripper_command") != "closed":
        return None
    delta = (Rotation.from_matrix(orientation)
             * Rotation.from_quat(fact(observation, "robot.tcp_orientation")).inv()).as_rotvec()
    magnitude = float(np.linalg.norm(delta))
    if magnitude < LOCAL_ORIENTATION_PROGRESS_RAD:
        return None
    focus = [name for name in active.plan.focus_entity_ids
             if spec.entities[name].interactive and spec.entities[name].kind not in {"robot", "region"}]
    parents = {spec.entities[name].parent_id for name in focus}
    targets = [name for name in focus if name not in parents]
    if not targets:
        return None
    # Canonicalize the axis so reversing the motor command does not rename the visual directions.
    axis = delta / magnitude
    if axis[np.argmax(np.abs(axis))] < 0:
        axis = -axis
    references = {name: spec.entities[name].parent_id for name in targets}
    names = set(targets) | {name for name in references.values() if name is not None}
    return {"before": _capture(observation, read_inputs(), names), "axis_world": axis.tolist(),
        "commanded_rotation_delta_rad": delta.tolist(),
        "bilateral_contact_before": fact(observation, "robot.bilateral_contact"),
        "targets": references,
        "identities": {name: model_entity(spec.entities[name].model_dump()) for name in sorted(names)}}


def rotation_execution_feedback(before, execution, observation):
    """Keep motor response separate from the independent visual judgment."""
    actual = execution.get("actual_rotation_delta_rad")
    return {"commanded_tcp_rotation_rad": float(np.dot(
                before["commanded_rotation_delta_rad"], before["axis_world"])),
        "actual_tcp_rotation_rad": None if actual is None else float(np.dot(actual, before["axis_world"])),
        "bilateral_contact_before": before["bilateral_contact_before"],
        "bilateral_contact_after": fact(observation, "robot.bilateral_contact"),
        "requested_seconds": execution.get("requested_seconds"),
        "actual_seconds": execution.get("actual_seconds"),
        "stop_reason": execution.get("stop_reason")}


def _image_valid(image):
    return (isinstance(image, np.ndarray) and image.ndim == 3 and image.shape[2] == 3
            and min(image.shape[:2]) > 0 and image.dtype == np.uint8)


def _pair_unavailable(before, after):
    a, b = before["snapshot"], after["snapshot"]
    if a["episode_id"] != b["episode_id"]:
        return "episode_changed"
    if b["physics_step"] <= a["physics_step"]:
        return "no_new_physics_capture"
    if not all(_image_valid(item["rgb"]) for item in (before, after)):
        return "fixed_camera_unavailable"
    if before["rgb"].shape != after["rgb"].shape:
        return "fixed_camera_changed"
    if not a["camera"] or not b["camera"]:
        return "fixed_camera_calibration_unavailable"
    for item in (before, after):
        camera = item["snapshot"]["camera"]
        try:
            calibration = CameraCalibration(**camera.get("calibration", {}))
        except (TypeError, ValueError):
            return "fixed_camera_calibration_unavailable"
        if (camera.get("image_size_wh") != [calibration.width, calibration.height]
                or item["rgb"].shape[:2] != (calibration.height, calibration.width)):
            return "fixed_camera_calibration_unavailable"
    for key in ("image_size_wh", "calibration"):
        if a["camera"].get(key) != b["camera"].get(key):
            return "fixed_camera_changed"
    return None


def finish_rotation_comparison(before, observation, inputs):
    """Pair fixed overviews with same-pixel target crops and local parent context."""
    after = _capture(observation, inputs, before["identities"])
    state = {"evidence_scope": "Compare BEFORE with AFTER, not a plan or a previous model verdict. "
             "Only net visible relative rotation of the registered target is judged; endpoint images "
             "cannot establish an intervening turn-and-return trajectory. No motor command, "
             "finger contact verdict or official task-success signal is supplied.",
        "axis_world": before["axis_world"], "targets": before["targets"],
        "registered_identity_references": before["identities"],
        "before": before["before"]["snapshot"], "after": after["snapshot"]}
    reason = _pair_unavailable(before["before"], after)
    if reason:
        return state, {}, None, reason
    images = [before["before"]["rgb"], after["rgb"]]
    labels = ["BEFORE fixed RGB", "AFTER fixed RGB"]
    if all(_image_valid(item["depth"]) for item in (before["before"], after)):
        images += [before["before"]["depth"], after["depth"]]
        labels += ["BEFORE fixed depth", "AFTER fixed depth"]
    height, width = after["rgb"].shape[:2]
    for name in before["targets"]:
        boxes = []
        for snapshot in (state["before"], state["after"]):
            entity = snapshot["entities"][name]
            box = entity["mask_box_xyxy_pixels"]
            if (entity["measurement_camera"] in {None, "fixed"} and box is not None
                    and len(box) == 4 and np.isfinite(box).all()):
                boxes.append(box)
        if not boxes:
            continue
        boxes = np.asarray(boxes)
        low, high = boxes[:, :2].min(axis=0), boxes[:, 2:].max(axis=0)
        margin = np.maximum(24, .5 * (high - low))
        x0, y0 = np.maximum(0, np.floor(low - margin)).astype(int)
        x1, y1 = np.minimum([width, height], np.ceil(high + margin)).astype(int)
        if x1 > x0 and y1 > y0:
            images += [before["before"]["rgb"][y0:y1, x0:x1], after["rgb"][y0:y1, x0:x1]]
            labels += [f"BEFORE {name} + local context", f"AFTER {name} + local context"]
            state.setdefault("detail_source_boxes_xyxy_pixels", {})[name] = [int(x0), int(y0), int(x1), int(y1)]
    state["image_order"] = labels
    return state, rotation_effect_questions(before["targets"]), image_board(images, labels), None


def rotation_effect_records(state, answers, *, step, waypoint_id, subtask_id, image_ref=None, reason=None):
    """Validate the whole batch before publishing any historical judgment."""
    questions = rotation_effect_questions(state["targets"])
    if reason is None:
        if not isinstance(answers, dict) or set(answers) != set(questions):
            raise ValueError("Rotation evidence must answer exactly the compared entities")
        for name, question in questions.items():
            answer = answers[name]
            if not isinstance(answer, dict):
                raise ValueError("Invalid visual rotation answer")
            probabilities = answer.get("probabilities", {})
            if (answer.get("type") != "choice" or answer.get("choice") not in question["criteria"]
                    or not isinstance(probabilities, dict)
                    or set(probabilities) != set(question["criteria"])
                    or any(type(value) not in {int, float} or not np.isfinite(value) or not 0 <= value <= 1
                           for value in probabilities.values())
                    or not np.isclose(sum(probabilities.values()), 1., atol=.001, rtol=0)):
                raise ValueError("Invalid visual rotation distribution")
    records = []
    for name, reference in state["targets"].items():
        answer = answers[f"rotation_effect_{name}"] if reason is None else None
        records.append({"step": step, "waypoint_id": waypoint_id, "subtask_id": subtask_id,
            "episode_id": state["before"]["episode_id"], "entity_id": name,
            "reference_entity_id": reference, "axis_world": state["axis_world"],
            "before_observation_id": state["before"]["observation_id"],
            "after_observation_id": state["after"]["observation_id"],
            "before_physics_step": state["before"]["physics_step"],
            "after_physics_step": state["after"]["physics_step"],
            "direction": answer["choice"] if answer else "unknown",
            "probabilities": copy.deepcopy(answer["probabilities"]) if answer else None,
            "angle_rad": None, "assessment_unavailable_reason": reason,
            "image_ref": image_ref, "source": "visual_model/before_after_rotation"})
    return records
