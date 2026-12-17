"""Current evidence for sensor judgments, without previous model verdicts."""
from __future__ import annotations

from itertools import combinations

import numpy as np

from jev_robot.waypoint_conditions import fact
from jev_robot.waypoint_context import model_entity, sensor_facts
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

    coupled = facts.get(payload + ".motion_coupled")
    if coupled is True:
        observations.append(f"The tracked {body} follows the hand's motion.")
    elif coupled is False:
        observations.append(f"Current tracking shows no co-motion between {body} and the hand.")
    return " ".join(dict.fromkeys(observations))


def visual_state(spec, observation, views, questions):
    """Only the requested identities, current measurement and requested image panels."""
    goal_ids = {key.removeprefix("sensor_") for key in questions}
    identifiers = {name for q in questions.values() for name in q["instructions"]["entity_ids"]}
    identities = {name: model_entity(spec.entities[name].model_dump()) for name in sorted(identifiers)}
    result = {
        "requested_task": spec.instruction,
        "image_order": views.get("jev_image_order", views.get("image_order", [])),
        "registered_identity_references": identities,
        "scope": "Judge each criterion now from the same-capture panels. Descriptions identify objects, "
                 "not their current poses. Missing or ambiguous evidence is unknown.",
    }
    releases = {name: item for name, item in views.get("post_release_placement_observations", {}).items()
                if name in goal_ids}
    if releases:
        result["post_release_placement_observations"] = releases
    if all("placement_geometry" in q["instructions"] for q in questions.values()):
        # Partial medians of an occluded payload are unreliable for containment.
        return result

    geometry = {name: shape for name, shape in observation["geometry"].items() if name in identifiers}
    facts = {ref: fact(observation, ref) for ref, definition in spec.metrics.items()
             if (definition.entity_id in identifiers or definition.entity_id == "robot")
             and not definition.source.startswith("sensor_verifier/") and ref != "task.success"}
    result["measured_facts"] = sensor_facts(facts)
    result["visible_surfaces"] = {name: {key: shape[key] for key in (
        "position", "bounds_world_m", "measurement_camera", "mask_box_xyxy_pixels") if key in shape}
        for name, shape in geometry.items()}
    support_goals, other_pairs = {}, set()
    for name, question in questions.items():
        instruction = question["instructions"]
        if (support := instruction.get("support_geometry")) is not None:
            support_goals[name.removeprefix("sensor_")] = _support_observation(
                geometry, identities, facts, support["payload"], support["support_surface"])
        elif "placement_geometry" not in instruction:
            other_pairs.update(combinations(sorted(instruction["entity_ids"]), 2))
    if support_goals:
        result["support_observations"] = support_goals
    if other_pairs:
        result["current_visible_surface_relations"] = visible_surface_relations(geometry, entity_pairs=other_pairs)
    return result
