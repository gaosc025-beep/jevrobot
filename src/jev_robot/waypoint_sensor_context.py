"""Current evidence for sensor judgments, without previous model verdicts."""
from __future__ import annotations

from itertools import combinations

import numpy as np

from jev_robot.waypoint_sensor_geometry import SURFACE_PLANE_INLIER_M, samples_over_observed_patch


def visible_surface_relations(geometry, *, entity_pairs=None):
    pairs = []
    for left, right in combinations(sorted(geometry), 2):
        if entity_pairs is not None and (left, right) not in entity_pairs:
            continue
        a, b = geometry[left], geometry[right]
        if not all("position" in item and "bounds_world_m" in item for item in (a, b)):
            continue
        low_a, high_a = a["bounds_world_m"]
        low_b, high_b = b["bounds_world_m"]
        pairs.append({"entity_a": left, "entity_b": right,
            "b_median_minus_a_world_m": [b["position"][axis] - a["position"][axis] for axis in range(3)],
            "a_lower_minus_b_upper_world_m": [low_a[axis] - high_b[axis] for axis in range(3)],
            "b_lower_minus_a_upper_world_m": [low_b[axis] - high_a[axis] for axis in range(3)],
            "b_within_a_visible_intervals_lower_margins_m": [low_b[axis] - low_a[axis] for axis in range(3)],
            "b_within_a_visible_intervals_upper_margins_m": [high_a[axis] - high_b[axis] for axis in range(3)]})
    plane_comparisons = []
    for name, shape in geometry.items():
        samples = np.asarray(shape.get("surface_samples_world_m", []), dtype=float)
        if samples.ndim != 2 or samples.shape[1] != 3 or not len(samples):
            continue
        for other, support in geometry.items():
            if name == other or (entity_pairs is not None and tuple(sorted((name, other))) not in entity_pairs):
                continue
            for index, plane in enumerate(support.get("surface_planes", [])):
                point, normal = np.asarray(plane["point_world_m"]), np.asarray(plane["normal_world"])
                distance = (samples - point) @ normal
                comparison = {"entity": name, "plane_entity": other, "plane_index": index,
                    "sample_signed_distance_range_m": [float(distance.min()), float(distance.max())]}
                if normal[2] >= .95:
                    lowest = samples[samples[:, 2].argmin()]
                    comparison["lowest_sample_above_plane_m"] = float((lowest - point) @ normal / normal[2])
                plane_comparisons.append(comparison)
    return {"source": "rgbd/derived_current_visible_interval_arithmetic", "pairs": pairs,
        "plane_comparisons": plane_comparisons,
        "semantics": "World [x,y,z] arithmetic from current measured visible-surface medians and 2/98-percentile "
            "bounds only. Positive lower-minus-upper separates those observed intervals on that axis. "
            "The intervals overlap/touch only when both directional lower-minus-upper differences are nonpositive. "
            "Interval margins are not full-body containment, contact or hidden geometry. "
            "Plane distances use current visible samples and fitted planes; extrapolation outside measured "
            "coverage is unknown. The lowest sample is not the unknown physical bottom, and zero gap is not support."}


def _support_observation(geometry, identities, facts, payload, support):
    points = np.asarray(geometry.get(payload, {}).get("surface_samples_world_m", []), dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or not len(points):
        return None
    planes = [plane for plane in geometry.get(support, {}).get("surface_planes", [])
              if "xy_observed_rows_y_low_to_high" in plane]
    if not planes:
        return None

    def label(name):
        semantic = identities[name].get("mechanics", {}).get("semantic_segmentation_label")
        return f"{name} ({semantic})" if semantic else name

    body, surface = label(payload), label(support)
    observations = []
    for plane in planes:
        covered = samples_over_observed_patch(points, plane)
        if not len(covered):
            continue
        offsets = (covered - plane["point_world_m"]) @ np.asarray(plane["normal_world"])
        band = SURFACE_PLANE_INLIER_M + plane["residual_p95_m"]
        lowest = offsets.min()
        if abs(lowest) <= band:
            observations.append(f"The lowest visible edge of {body} is level with the measured top of {surface} "
                                f"within the RGB-D resolution. The measured {surface} is directly under the lower body.")
        else:
            direction = "above" if lowest > band else "below"
            observations.append(f"The lowest visible edge of {body} is clearly {direction} "
                                f"the measured surface patch of {surface} at the same XY.")
    if not observations:
        observations.append(f"The tracked {body} has no visible samples vertically over the measured {surface}.")

    coupled = facts.get(payload + ".motion_coupled", {}).get("value")
    if coupled is True:
        observations.append(f"The tracked {body} follows the hand's motion.")
    elif coupled is False:
        observations.append(f"Current tracking shows no co-motion between {body} and the hand.")
    return " ".join(dict.fromkeys(observations))


def judgment_state(state):
    observation, spec = state["observation"], state["task_spec"]
    metrics = {name: definition for name, definition in spec["metrics"].items()
               if not definition["source"].startswith("sensor_verifier/")}
    facts = observation["facts"]
    views = {key: value for key, value in state["sensor_views"].items()
             if key not in {"observed_goal_events", "planning_only_wrist_gaze", "clearance_evidence",
                            "historical_local_scene_patches", "post_release_verification"}}
    views["image_order"] = views.get("jev_image_order", views["image_order"])
    result = {"protocol": state["protocol"],
        "evidence_scope": "Current measured camera capture, robot feedback and visible surfaces. "
            "Registration descriptions are identity references, not current spatial facts. "
            "No previous visual verdicts or official task predicates are supplied. "
            "control_progress contains numeric execution references and current code-evaluated results, not measured outcomes. "
            "The action question independently declares currently enabled guarded commands and finish eligibility.",
        "sensor_views": views,
        "registered_identity_references": {name: entity for name, entity in spec["entities"].items() if name != "robot"},
        "measured_metrics": metrics,
        "observation": {key: observation[key] for key in (
            "episode_id", "observation_id", "physics_step", "sim_seconds", "source", "geometry", "robot", "safety_violations")},
        "current_measured_facts": {"common_metadata": facts["common_metadata"],
            "definitions": "measured_metrics", "values": {name: value for name, value in facts["values"].items() if name in metrics}},
        "execution_states": None if state["active_waypoint"] is None else state["active_waypoint"]["subtask_states"],
        "budget": state["budget"]}
    active = state["active_waypoint"]
    if active is not None and active.get("poses"):
        poses, cursor = active["poses"], active["cursor"]
        evidence = state.get("execution_evidence") or {}
        result["control_progress"] = {"waypoint_id": active["id"], "frame_id": active["plan"]["motion"]["frame_id"],
            "motion_kind": active["plan"]["motion"]["kind"], "segment_index": cursor,
            "pose_count": len(poses), "current_segment_target": poses[cursor], "final_target": poses[-1],
            "activated_seconds": active["activated_seconds"],
            "physics_seconds_by_subtask": active["physics_seconds"],
            "current_evaluated_conditions": {key: evidence[key] for key in (
                "local_completion", "safety_clear", "trusted_constraints", "waypoint_invariants",
                "waypoint_arrival", "acceptance_basis", "acceptance_result",
                "finish_eligible", "subtasks") if key in evidence},
            "semantics": "Frozen numeric motion references, NOT current object poses. An intermediate segment or "
                "unfinished enabled subtask can require multiple bounded blocks; false completion alone is not failure."}
    return result


def channel_state(state):
    """Current inputs for classifying an already-selected numeric correction."""
    current = judgment_state(state)
    result = {key: current[key] for key in (
        "protocol", "measured_metrics", "current_measured_facts", "execution_states",
        "control_progress", "budget") if key in current}
    result["evidence_scope"] = (
        "Already-selected sensor motor subtask: classify the supplied current numeric error classes only. "
        "Robot feedback, measured facts and evaluated conditions remain current; numeric targets are references, "
        "not observed outcomes. Historical IK candidates, previous decisions and planning geometry are not "
        "inputs to this direction judgment. Numeric validity, robot feedback and explicit tactile/encoder "
        "conditions remain enforced; visual uncertainty does not block execution.")
    result["observation"] = {key: value for key, value in current["observation"].items() if key != "geometry"}
    result["sensor_views"] = {key: value for key, value in current["sensor_views"].items()
                              if key in {"image_order", "jev_board", "geometry_contract", "wrist_status"}}
    result.update({key: state[key] for key in (
        "selected_subtask", "channel_errors", "motor_frame", "channel_questions_are_independent")})
    return result


def visual_state(state, entity_ids, *, questions=None):
    if questions and all("placement_geometry" in question["instructions"] for question in questions.values()):
        # For containment, partially tracked medians and unrelated planes can dominate
        # the wrist image even though they describe only fragments of the payload.
        views = state["sensor_views"]
        goal_ids = {name.removeprefix("sensor_") for name in questions}
        wrist_details = [item for item in views["target_details"]
                         if item.get("goal_id") in goal_ids and item.get("source_camera") == "wrist"]
        return {"image_order": views["jev_image_order"],
            "opening_views": [{"goal_id": item["goal_id"], "camera": item["camera"]} for item in wrist_details],
            "registered_identity_references": {name: item for name, item in state["task_spec"]["entities"].items()
                                               if name in entity_ids},
            "post_release_placement_observations": {
                name: item for name, item in views.get("post_release_placement_observations", {}).items()
                if name in goal_ids}}
    current = judgment_state(state)
    current.pop("execution_states")
    current.pop("budget")
    current.pop("control_progress", None)
    current["evidence_scope"] = ("Current measured images and feedback only. Registration identity descriptions "
        "are references, not current locations. No previous goal decisions, planned actions, "
        "control choices or official success predicates are supplied.")
    current["registered_identity_references"] = {name: item for name, item in
        current["registered_identity_references"].items() if name in entity_ids}
    current["observation"]["geometry"] = {name: item for name, item in
        current["observation"]["geometry"].items() if name in entity_ids}
    metrics = {name: item for name, item in current["measured_metrics"].items()
               if item["entity_id"] in entity_ids or item["entity_id"] == "robot"}
    current["measured_metrics"] = metrics
    current["current_measured_facts"]["values"] = {name: item for name, item in
        current["current_measured_facts"]["values"].items() if name in metrics}
    current["sensor_views"].pop("surface_tcp_relations", None)
    current["sensor_views"]["post_release_placement_observations"] = {
        name: item for name, item in current["sensor_views"].get("post_release_placement_observations", {}).items()
        if questions and f"sensor_{name}" in questions}
    geometry = current["observation"]["geometry"]
    support_goals, other_pairs = {}, set()
    for name, question in (questions or {}).items():
        instruction = question["instructions"]
        if (support := instruction.get("support_geometry")) is not None:
            support_goals[name.removeprefix("sensor_")] = _support_observation(
                geometry, current["registered_identity_references"], current["current_measured_facts"]["values"],
                support["payload"], support["support_surface"])
        else:
            other_pairs.update(combinations(sorted(instruction["entity_ids"]), 2))
    if support_goals:
        current["support_observations"] = support_goals
    if not support_goals or other_pairs:
        current["current_visible_surface_relations"] = visible_surface_relations(
            geometry, entity_pairs=other_pairs if support_goals else None)
    return current
