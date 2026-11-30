"""RGB/SAM/depth measurements for the EXISTING waypoint hierarchy.

Only camera pixels, camera calibration, robot encoders, optional anonymous finger
touch and robot motion enter this adapter. Dataset entities, native goal predicates
and scene poses do not.
"""
from __future__ import annotations

import hashlib
import json
import time
import uuid
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from typing import Annotated, Literal

import numpy as np
from pydantic import Field, ValidationError, model_validator
from pydantic.json_schema import SkipJsonSchema
from scipy.ndimage import maximum_filter
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from cap_policy.agents.agent_client import MODEL_REQUEST_ATTEMPTS
from cap_policy.robotics.perception import unproject_depth
from cap_policy.runtime.runtime_support import CONTROL_HZ, _jsonable, _write_json
from jev_robot.client import JevError
from jev_robot.understanding import TaskInterpreter
from jev_robot.waypoint_schema import ObservationRequest, StrictModel
from jev_robot.waypoint_sensor_placement import (
    POST_RELEASE_NEGATIVE_MARGIN, PlacementReleaseEvidence, PostReleaseViewReview, withdrew_after_release,
)
from jev_robot.waypoint_sensor_prompts import (
    GOAL_DISTRIBUTION_TOLERANCE, SCENE_CORRECTION_SYSTEM, SCENE_SYSTEM, goal_questions,
)
from jev_robot.waypoint_sensor_views import (
    capture_digest, image_board, registration_details, target_details, validate_capture, view_packet,
    wrist_opening_detail,
)
from jev_robot.waypoint_sensor_geometry import (
    coherent_depth_mask, mask_window, measured_surface_planes, spatial_surface_samples,
)
from jev_robot.waypoint_sensor_tool import PALM_PAYLOAD_EDGE_M, first_observed_palm_descent
from jev_robot.waypoint_sensors import (
    SENSOR_GEOMETRY_CONTRACT,
    RobotFeedback,
    SensorFact,
    SensorSample,
    VisibleBounds,
)
from jev_robot.waypoint_skills import OperationFamily, closure_goals, hinged_closure_target
from jev_robot.waypoint_task import Entity, Metric, TaskSpec, container_placement_relations
from jev_robot.waypoint_tactile import (
    FINGER_CONTACT_METRICS, FINGER_CONTACT_SEMANTICS, FINGER_CONTACT_SOURCE, finger_contact_values,
)


class SceneEntity(StrictModel):
    id: str = Field(pattern=r"^object_[1-9][0-9]*$")
    description: str = Field(min_length=1, max_length=500)
    semantic_label: str | None = Field(default=None, min_length=1, max_length=80)
    parent_id: str | None = Field(default=None, pattern=r"^object_[1-9][0-9]*$")
    measurement_role: Literal["body", "interaction_feature", "support_surface", "target_region"] = Field(
        default="body", description="Observed measurement role. interaction_feature requires a visible localized "
        "part, never inferred from an object category, task instruction or segmentation query. "
        "An unobserved part is unknown, not absent.")
    box_xyxy: list[Annotated[float, Field(ge=0, le=1)]] = Field(min_length=4, max_length=4)

    @model_validator(mode="after")
    def box(self):
        x0, y0, x1, y1 = self.box_xyxy
        if not 0 <= x0 < x1 <= 1 or not 0 <= y0 < y1 <= 1:
            raise ValueError("Scene boxes must be normalized original-image XYXY")
        return self


class VisualGoal(StrictModel):
    criterion: str = Field(min_length=1, max_length=1000)
    entity_ids: list[str] = Field(min_length=1, max_length=16)
    placement_relation: Literal["inside", "on", "relative", "none"] = Field(default="none", description=(
        "Requested placement: inside a receptacle, on a support, relative to a separate reference entity "
        "(near, beside, or on a specified side), or none. Include the reference ID for relative, even "
        "when the object also rests on a support. A pickup or initial location is none."))
    temporal: Literal["current", "achieved_once"] = "current"
    after: list[Annotated[int, Field(ge=0, le=15)]] = Field(default_factory=list, max_length=16,
        description="Indices of earlier achieved_once goals that must have been observed on earlier control ticks.")


class SensorScene(StrictModel):
    entities: list[SceneEntity] = Field(max_length=16)
    goals: list[VisualGoal] = Field(max_length=16)
    blocked_reason: str | None = Field(min_length=1, max_length=1000)

    @model_validator(mode="after")
    def bindings(self):
        names = {item.id for item in self.entities}
        duplicates = sorted(name for name, count in Counter(item.id for item in self.entities).items() if count > 1)
        unresolved = {index: sorted(set(goal.entity_ids) - names) for index, goal in enumerate(self.goals)
                      if not set(goal.entity_ids) <= names}
        if duplicates or unresolved:
            details = []
            if duplicates:
                details.append("duplicate entity IDs: " + ", ".join(duplicates))
            if unresolved:
                details.append("unresolved goal entity IDs: " + str(unresolved))
            raise ValueError("Scene contains duplicate or unresolved sensor identities (" + "; ".join(details) + ")")
        if not self.entities or not self.goals:
            raise ValueError("A grounded task requires visible entities and observable goals")
        parents = {item.id: item.parent_id for item in self.entities}
        for name in parents:
            seen, current = set(), name
            while current is not None:
                if current not in parents or current in seen:
                    raise ValueError("Visual parent relationships must resolve without cycles")
                seen.add(current)
                current = parents[current]
        for index, goal in enumerate(self.goals):
            if (len(set(goal.after)) != len(goal.after)
                    or any(previous >= index or self.goals[previous].temporal != "achieved_once"
                           for previous in goal.after)):
                raise ValueError("Goal ordering must reference distinct earlier achieved_once goals")
        if self.goals and not any(goal.temporal == "current" for goal in self.goals):
            raise ValueError("A task needs a current terminal outcome, not only historical events")
        return self


class PixelSceneEntity(StrictModel):
    id: str = Field(pattern=r"^object_[1-9][0-9]*$",
        description="Globally unique entity ID. Bodies, parts and surfaces must each use a different object_N.")
    description: str = Field(min_length=1, max_length=500)
    semantic_label: str | None = Field(default=None, min_length=1, max_length=80,
        description="Compact visible object category for semantic segmentation, e.g. bottle, basket, can, table. "
                    "Not an object ID, product name, sentence or action.")
    parent_id: str | None = Field(default=None, pattern=r"^object_[1-9][0-9]*$",
        description="ID of a different registered visible parent body, or null. Never reuse this entity's ID "
                    "or infer a hidden parent.")
    measurement_role: Literal["body", "interaction_feature", "support_surface", "target_region"] = Field(
        default="body", description="Observed measurement role. interaction_feature requires a visible localized "
        "part, never inferred from an object category, task instruction or segmentation query. "
        "An unobserved part is unknown, not absent.")
    box_xyxy_pixels: list[Annotated[float, Field(ge=0)]] = Field(min_length=4, max_length=4,
        description="Original-image pixel edges [left, top, right, bottom], NOT normalized. "
                    "0 <= left < right <= image width; 0 <= top < bottom <= image height.")


class PixelSensorScene(StrictModel):
    coordinate_space: Literal["original_image_pixels_xyxy"]
    entities: list[PixelSceneEntity] = Field(max_length=16)
    goals: list[VisualGoal] = Field(max_length=16)
    blocked_reason: str | None = Field(min_length=1, max_length=1000)
    operation_families: Annotated[list[OperationFamily], Field(max_length=1)] | SkipJsonSchema[None] = Field(
        default=None, description="Specialized skill hint only. Use turning for required object or control "
        "rotation/pivoting. Power state alone does not imply rotation. Omit incidental or negated actions "
        "and gripper orientation alone. Return [] for tasks without target rotation.")

    @classmethod
    def model_json_schema(cls, **kwargs):
        schema = super().model_json_schema(**kwargs)

        def strict(value):
            if isinstance(value, dict):
                value.pop("default", None)
                if "properties" in value:
                    value["required"] = list(value["properties"])
                for child in value.values():
                    strict(child)
            elif isinstance(value, list):
                for child in value:
                    strict(child)

        strict(schema)
        return schema

    def canonicalized(self):
        """Repair only explicit root/part ID reuse; never infer identities from text or boxes."""
        groups = {}
        for index, entity in enumerate(self.entities):
            groups.setdefault(entity.id, []).append(index)
        result = self.model_copy(deep=True)
        next_id = max((int(name.removeprefix("object_")) for name in groups), default=0) + 1
        referenced = {name for goal in self.goals for name in goal.entity_ids}
        referenced.update(entity.parent_id for entity in self.entities if entity.parent_id is not None)
        corrections, children = [], {}
        for name, indices in groups.items():
            if len(indices) < 2:
                continue
            roots = [index for index in indices if self.entities[index].measurement_role == "body"
                     and self.entities[index].parent_id is None]
            if len(roots) != 1 or any(
                    self.entities[index].measurement_role == "body" or self.entities[index].parent_id != name
                    for index in indices if index != roots[0]):
                continue  # Ambiguous duplicates remain invalid for the normal binding validator.
            children[name] = []
            for index in indices:
                if index == roots[0]:
                    continue
                while f"object_{next_id}" in referenced:
                    next_id += 1  # Never turn an unresolved original reference into a new binding.
                assigned = f"object_{next_id}"
                next_id += 1
                result.entities[index].id = assigned
                children[name].append(assigned)
                corrections.append({"entity_index": index, "original_id": name, "assigned_id": assigned,
                    "parent_id": name, "measurement_role": self.entities[index].measurement_role})
        for goal in result.goals:
            # Preserve the registered measurement evidence for each referenced family.
            goal.entity_ids = list(dict.fromkeys(name for original in goal.entity_ids
                for name in [original, *children.get(original, [])]))
        return result, corrections

    def normalized(self, width, height):
        # Units are declared by the wire protocol, never inferred from magnitudes.
        registration, _ = self.canonicalized()
        return SensorScene.model_validate({"entities": [{"id": item.id, "description": item.description,
            "semantic_label": item.semantic_label, "parent_id": item.parent_id,
            "measurement_role": item.measurement_role,
            "box_xyxy": [edge / scale for edge, scale in zip(item.box_xyxy_pixels, (width, height, width, height))]}
            for item in registration.entities], "goals": [goal.model_dump() for goal in registration.goals],
            "blocked_reason": registration.blocked_reason})


def measured_geometry(frame, mask, *, cloud=None, detailed=True):
    """Backproject an aligned mask into compact, explicitly visible geometry."""
    rgb, depth = np.asarray(frame["rgb"]), np.asarray(frame["depth_m"])
    calibration = validate_capture(frame)
    mask = np.asarray(mask)
    if mask.dtype != bool or rgb.shape[:2] != depth.shape or depth.shape != mask.shape:
        raise JevError("RGB, segmentation and depth must come from the same aligned capture")
    if cloud is None:
        cloud = unproject_depth(depth, calibration)
    window = mask_window(mask)
    mask, depth, cloud = mask[window], depth[window], cloud[window]
    rows, columns = np.nonzero(mask)
    mask_pixels = len(rows)
    masked_depth = depth[rows, columns]
    usable = (np.isfinite(cloud[rows, columns]).all(axis=1) & np.isfinite(masked_depth)
              & (masked_depth > calibration.near_m) & (masked_depth < calibration.far_m))
    valid = np.zeros(mask.shape, bool)
    valid[rows[usable], columns[usable]] = True
    valid, quality = coherent_depth_mask(valid, cloud)
    points = cloud[valid]
    if len(points) < 30:
        raise JevError("Visual target has fewer than 30 valid aligned depth pixels")
    position = np.median(points, axis=0)
    bounds = np.percentile(points, [2, 98], axis=0)
    result = {
        "position": position.tolist(),
        "bounds": bounds.tolist(),
        "coordinate_frame": "world",
        "mask_pixels": mask_pixels,
        "depth_points": int(len(points)),
        "depth_valid_ratio": float(len(points) / max(mask_pixels, 1)),
        "mask_box_xyxy_pixels": [window[1].start, window[0].start, window[1].stop, window[0].stop],
        "visible_extent_world_m": (bounds[1] - bounds[0]).tolist(),
        "depth_filter": quality,
        "geometry_detail": "planning" if detailed else "control_monitor",
    }
    if not detailed:
        return result
    eigenvalues, axes = np.linalg.eigh(np.cov(points, rowvar=False, ddof=0))
    return {**result,
        "visible_surface_mad_world_m": (1.4826 * np.median(np.abs(points - position), axis=0)).tolist(),
        "optical_depth_quantiles_m": np.percentile(depth[valid], [2, 50, 98]).tolist(),
        "surface_samples_world_m": spatial_surface_samples(points).tolist(),
        "surface_planes": measured_surface_planes(valid, cloud),
        "visible_principal_axes_world": axes.T.tolist(),
        "visible_axis_variances_m2": np.maximum(eigenvalues, 0.).tolist(),
    }


def _mask_iou(left, right):
    intersection = np.count_nonzero(left & right)
    return intersection / np.count_nonzero(left | right) if intersection else 0.


def _pixel_flow(source, target):
    """Estimate motion cheaply; return flow in the native camera's pixel units."""
    import cv2

    height, width = source.shape
    scale = min(1., 512 / max(height, width))
    flow_width, flow_height = round(width * scale), round(height * scale)
    if scale < 1:
        source = cv2.resize(source, (flow_width, flow_height), interpolation=cv2.INTER_AREA)
        target = cv2.resize(target, (flow_width, flow_height), interpolation=cv2.INTER_AREA)
    flow = cv2.calcOpticalFlowFarneback(source, target, None, .5, 3, 15, 3, 5, 1.2, 0)
    if scale < 1:
        flow = cv2.resize(flow, (width, height), interpolation=cv2.INTER_LINEAR)
        flow *= np.array([width / flow_width, height / flow_height], dtype=np.float32)
    return flow


def _tracking_window(masks, shape, padding=48):
    windows = [window for mask in masks.values() if (window := mask_window(mask))[0].stop > window[0].start]
    if not windows:
        return np.s_[:, :]
    return tuple(slice(max(0, min(window[axis].start for window in windows) - padding),
                       min(size, max(window[axis].stop for window in windows) + padding))
                 for axis, size in enumerate(shape))


class SceneMaskRegistrationError(JevError):
    """Measured registration failure that can be returned for visual correction."""


class SceneMaskConflict(SceneMaskRegistrationError):
    def __init__(self, masks):
        super().__init__("Distinct visual entities resolved to overlapping masks")
        self.masks = {name: mask.copy() for name, mask in masks.items()}
        observations = {}
        for name, mask in self.masks.items():
            rows, columns = np.nonzero(mask)
            observations[name] = {"area_pixels": int(mask.sum()), "box_xyxy_pixels": [
                int(columns.min()), int(rows.min()), int(columns.max()) + 1, int(rows.max()) + 1]}
        self.details = {"kind": "duplicate_visible_support", "mask_observations": observations,
                        "mask_iou": _mask_iou(*self.masks.values())}


class SceneFeatureMaskUnresolved(SceneMaskRegistrationError):
    def __init__(self, entity, box, attempts):
        super().__init__(f"Semantic grasp feature {entity.id} ({entity.semantic_label!r}) did not resolve "
                         "to exactly one SAM3 mask after text and localized box segmentation")
        self.masks = {}
        self.details = {"kind": "unresolved_interaction_feature", "entity_id": entity.id,
                        "semantic_label": entity.semantic_label, "box_xyxy_pixels": box,
                        "segmentation_attempts": attempts}


def _localized_feature_masks(instances, shape, box):
    candidates = []
    for instance in instances:
        candidate = np.asarray(instance.get("mask"))
        if candidate.dtype != bool or candidate.shape != shape or candidate.sum() < 30:
            continue
        rows, columns = np.nonzero(candidate)
        inside = ((columns + .5 >= box[0]) & (columns + .5 <= box[2])
                  & (rows + .5 >= box[1]) & (rows + .5 <= box[3]))
        if inside.mean() >= .5:
            candidates.append(candidate)
    return candidates


def _distinct_parent_part_masks(name, mask, other_name, other_mask, entities):
    """Allow measured containment only for an explicit, visibly smaller body part."""
    for child_id, child, parent_id, parent in ((name, mask, other_name, other_mask),
                                              (other_name, other_mask, name, mask)):
        entity = entities[child_id]
        if (entity.parent_id == parent_id and entity.measurement_role != "body"
                and entities[parent_id].measurement_role == "body"):
            # Equal/near-equal masks still mean that SAM did not resolve the part.
            return child.sum() <= .95 * parent.sum() and (child & parent).sum() >= .9 * child.sum()
    return False


class MaskTracker:
    """SAM keyframes plus OpenCV flow; no language model call at servo frequency."""

    def __init__(self):
        self.rgb = None
        self.masks = {}
        self.support_masks = {}
        self.cloud = self.depth = None
        self.calibration = None
        self.visual_motion = {}
        self.keyframes = {}
        self.tracking_quality = {}
        self.semantic_labels = {}
        self.reference_clouds = {}
        self.reference_rgbs = {}
        self.resegmentations = 0
        self.segmentation_calls = 0
        self.segmentation_seconds = 0.
        self.refresh_deferrals = 0
        self.failed_refreshes = {}
        self.identity_recovery_grace = {}
        self.alternate_surfaces = {}
        self.scene_entities = {}
        self.world_rays = None
        self.robot_self_mask = None
        self.surface_memories = {}
        self.identity_profiles = {}
        self.temporary_occlusions = {}
        self.registration_recoveries = []

    @staticmethod
    def _surface_appearance(colors):
        import cv2

        bins = cv2.cvtColor(colors[None], cv2.COLOR_RGB2LAB)[0] // 32
        counts = np.bincount(bins @ [64, 8, 1], minlength=512)
        return counts / len(colors)

    @staticmethod
    def _surface_span(points):
        lo, hi = np.quantile(points, [.02, .98], axis=0)
        return np.linalg.norm(hi - lo)

    def _reacquire_surface(self, name, instances, rgb, cloud, non_robot, *, minimum_pixels=30):
        """Reidentify one measured surface without treating its old mask as current depth."""
        appearance, span, _, registered_center = self.identity_profiles[name]
        points = self.reference_clouds[name][self.support_masks[name]]
        points = points[np.isfinite(points).all(axis=1)]
        # An eroded track can follow the background. Keep the registration as
        # a bounded search prior, never as a current measurement.
        centers = [registered_center]
        if len(points) >= 30:
            centers.append(np.median(points, axis=0))
        centers = np.asarray(centers)
        candidates = []
        for instance in instances:
            candidate = np.asarray(instance["mask"])
            if candidate.dtype != bool or candidate.shape != rgb.shape[:2]:
                continue
            candidate, depth = coherent_depth_mask(candidate & non_robot, cloud)
            if depth["status"] != "coherent" or candidate.sum() < minimum_pixels or any(
                    _mask_iou(candidate, other) > .5 for key, other in self.masks.items() if key != name):
                continue
            measured = cloud[candidate]
            if (not .3 * span <= self._surface_span(measured) <= 1.5 * span
                    or np.linalg.norm(centers - np.median(measured, axis=0), axis=1).min() > 1.5 * span):
                continue
            similarity = np.minimum(appearance, self._surface_appearance(rgb[candidate])).sum()
            if similarity >= .65:
                candidates.append(candidate)
        return candidates[0] if len(candidates) == 1 else None

    def _remember_surface(self, name, points, colors):
        if len(points) < 30:
            return
        reference = (np.array(points, dtype=np.float32, copy=True), np.array(colors, copy=True))
        memories = self.surface_memories.get(name, [])
        richest = max([reference, *memories], key=lambda item: len(item[0]))
        self.surface_memories[name] = [reference] if richest is reference else [richest, reference]

    def _advance_surface_memories(self, name, displacement, *, rotation=None):
        # These are correspondence search priors, never current measurements.
        for points, _ in self.surface_memories.get(name, []):
            if rotation is not None:
                points[:] = points @ np.asarray(rotation).T
            points += np.asarray(displacement, dtype=np.float32)

    def _entity_depth(self, name):
        depth = 0
        entity = self.scene_entities.get(name)
        while entity is not None and entity.parent_id is not None:
            depth += 1
            entity = self.scene_entities.get(entity.parent_id)
        return depth

    @staticmethod
    def _correspondence_transform(previous, current):
        # This constrains associated pixels; it is not a hidden object pose.
        if len(previous) < 30:
            return None
        indices = np.linspace(0, len(previous) - 1, min(2048, len(previous))).astype(int)
        previous, current = previous[indices].astype(float), current[indices].astype(float)
        for _ in range(2):
            origin, target = previous.mean(axis=0), current.mean(axis=0)
            centered = previous - origin
            if np.linalg.svd(centered, compute_uv=False)[1] <= 1e-6:
                return None
            rotation = Rotation.align_vectors(current - target, centered)[0].as_matrix()
            translation = target - rotation @ origin
            residual = np.linalg.norm(previous @ rotation.T + translation - current, axis=1)
            valid = residual <= .01
            if valid.all():
                return rotation, translation
            if valid.sum() < 30:
                return None
            previous, current = previous[valid], current[valid]
        return rotation, translation

    def _temporary_feature_occlusion(self, name, steps, masks, alternate_surfaces):
        entity = self.scene_entities.get(name)
        parent = None if entity is None else self.scene_entities.get(entity.parent_id)
        if (steps is None or entity is None or entity.measurement_role != "interaction_feature"
                or parent is None or parent.measurement_role != "body"
                or not self.surface_memories.get(name)):
            return None
        parent_pixels = int(masks.get(parent.id, np.empty(0, bool)).sum())
        parent_pixels += alternate_surfaces.get(parent.id, {}).get("depth_points", 0)
        if parent_pixels < 30:
            return None
        started = self.temporary_occlusions.get(name, {}).get("control_steps", steps)
        self.temporary_occlusions[name] = {"control_steps": started}
        return {"source": "rgbd/temporarily_occluded_interaction_feature",
            "temporary_occlusion": True, "occlusion_parent_id": parent.id,
            "occlusion_started_control_steps": started,
            "visible_pixels": 0, "matched_pixels": 0, "motion_reference_continuous": False,
            "keyframe_refreshed": False, "old_coordinates_used_as_current_measurement": False}

    def _unobserved(self, name, steps, reason):
        started = self.temporary_occlusions.get(name, {}).get("control_steps", steps)
        self.temporary_occlusions[name] = {"control_steps": started}
        return {"source": "rgbd/unobserved_target", "temporary_occlusion": True,
            "tracking_unavailable_reason": reason, "occlusion_started_control_steps": started,
            "visible_pixels": 0, "matched_pixels": 0, "motion_reference_continuous": False,
            "keyframe_refreshed": False, "old_coordinates_used_as_current_measurement": False}

    def _segment(self, frame, skills, prompt, *, semantic=False, cache):
        key = ("text", prompt) if semantic else ("box", tuple(prompt))
        if key not in cache:
            started = time.monotonic()
            self.segmentation_calls += 1
            try:
                method = skills.segment_object_text if semantic else skills.segment_object
                cache[key] = method(frame, prompt)["instances"]
            finally:
                self.segmentation_seconds += time.monotonic() - started
        return cache[key]

    def initialize(self, frame, scene, skills):
        if not callable(getattr(skills, "segment_object", None)):
            raise JevError("Sensor waypoint requires the configured SAM3 box-segmentation skill")
        height, width = frame["rgb"].shape[:2]
        calibration = validate_capture(frame)
        cloud = unproject_depth(frame["depth_m"], calibration)
        masks = {}
        measurements = {}
        segmentations = {}
        self.registration_recoveries = []
        entities = {entity.id: entity for entity in scene.entities}
        for entity in scene.entities:
            box = [edge * scale for edge, scale in zip(entity.box_xyxy, (width, height, width, height))]
            semantic = entity.measurement_role == "interaction_feature" and entity.semantic_label
            if semantic and callable(getattr(skills, "segment_object_text", None)):
                instances = self._segment(frame, skills, entity.semantic_label, semantic=True, cache=segmentations)
                candidates = _localized_feature_masks(instances, (height, width), box)
                if len(candidates) != 1:
                    attempts = [{"prompt_type": "text", "instance_count": len(instances),
                                 "localized_candidate_count": len(candidates)}]
                    # The feature was independently registered from RGB, not inferred from this mask.
                    instances = self._segment(frame, skills, box, cache=segmentations)
                    candidates = _localized_feature_masks(instances, (height, width), box)
                    attempts.append({"prompt_type": "box", "instance_count": len(instances),
                                     "localized_candidate_count": len(candidates)})
                    if len(candidates) != 1:
                        raise SceneFeatureMaskUnresolved(entity, box, attempts)
                    self.registration_recoveries.append({"entity_id": entity.id,
                        "semantic_label": entity.semantic_label, "box_xyxy_pixels": box,
                        "segmentation_attempts": attempts, "source": "rgb_localized_sam3_box"})
                mask = candidates[0]
            else:
                instances = self._segment(frame, skills, box, cache=segmentations)
                if len(instances) != 1:
                    raise JevError("Each visual entity must resolve to exactly one SAM3 mask")
                mask = np.asarray(instances[0]["mask"])
            if mask.dtype != bool or mask.shape != (height, width) or mask.sum() < 30:
                raise JevError("SAM3 mask is empty or not aligned with the current RGB")
            rows, columns = np.nonzero(mask)
            inside = ((columns + .5 >= box[0]) & (columns + .5 <= box[2])
                      & (rows + .5 >= box[1]) & (rows + .5 <= box[3]))
            if inside.mean() < .5:
                raise JevError("SAM3 mask does not correspond to its visual localization box")
            if frame.get("robot_self_mask") is not None:
                mask = mask & ~frame["robot_self_mask"]
                if mask.sum() < 30:
                    raise JevError("Registered target has insufficient visible non-robot surface: " + entity.id)
            measurements[entity.id] = measured_geometry(frame, mask, cloud=cloud)
            mask, _ = coherent_depth_mask(mask, cloud)
            for previous_id, previous in masks.items():
                if (_mask_iou(mask, previous) > .5 and not _distinct_parent_part_masks(
                        entity.id, mask, previous_id, previous, entities)):
                    raise SceneMaskConflict({previous_id: previous, entity.id: mask})
            masks[entity.id] = mask.copy()
        self.rgb, self.masks = np.array(frame["rgb"], copy=True), masks
        self.support_masks = {name: mask.copy() for name, mask in masks.items()}
        self.cloud, self.depth = cloud, np.array(frame["depth_m"], copy=True)
        self.reference_clouds = {name: cloud.astype(np.float32) for name in masks}
        self.reference_rgbs = {name: self.rgb.copy() for name in masks}
        self.calibration = calibration
        rows, columns = np.indices(frame["depth_m"].shape, dtype=float)
        rays = np.stack((columns + .5, rows + .5, np.ones_like(rows)), axis=-1)
        self.world_rays = rays @ np.linalg.inv(calibration.intrinsics).T @ calibration.camera_to_world[:3, :3].T
        self.robot_self_mask = frame.get("robot_self_mask")
        if self.robot_self_mask is not None:
            self.robot_self_mask = self.robot_self_mask.copy()
        self.tracking_quality = {name: {
            "source": "rgbd/sam3_keyframe",
            "visible_pixels": int(measurements[name]["depth_points"]),
            "mask_pixels": int(measurements[name]["mask_pixels"]),
            "depth_valid_ratio": float(measurements[name]["depth_valid_ratio"]),
            "depth_filter": measurements[name]["depth_filter"],
            "motion_reference_continuous": False,
            "keyframe_initialized": True,
            "keyframe_refreshed": False,
        } for name in masks}
        self.visual_motion = {name: {"epoch": 0, "translation_world_m": [0., 0., 0.],
            "rotation_world_from_reference": np.eye(3).tolist(),
            "source": "rgbd/flow_correspondences", "semantics": "accumulated median matched-surface displacement, not object pose"}
            for name in masks}
        self.keyframes = {name: {"control_steps": frame.get("control_steps"), "area": int(mask.sum()),
            "surface_median": np.asarray(measurements[name]["position"])}
            for name, mask in masks.items()}
        self.semantic_labels = {entity.id: entity.semantic_label for entity in scene.entities}
        self.scene_entities = entities
        self.failed_refreshes.clear()
        self.identity_recovery_grace.clear()
        self.surface_memories.clear()
        self.identity_profiles.clear()
        self.temporary_occlusions.clear()
        labels = Counter(label.casefold().strip() for label in self.semantic_labels.values() if label)
        for name, mask in masks.items():
            self._remember_surface(name, cloud[mask], self.rgb[mask])
            # Category alone cannot recover an identity shared by multiple registered entities.
            entity = entities[name]
            if (entity.measurement_role == "body" and entity.parent_id is None
                    and entity.semantic_label and labels[entity.semantic_label.casefold().strip()] == 1):
                self.identity_profiles[name] = (self._surface_appearance(self.rgb[mask]),
                    self._surface_span(cloud[mask]), int(mask.sum()), self.keyframes[name]["surface_median"])

    def update(self, frame, skills, *, alternate=None, force_refresh_entity_ids=()):
        import cv2

        requested = set(force_refresh_entity_ids)
        if requested - self.masks.keys():
            raise ValueError("Mask refresh requires registered visual entities")
        rgb = np.asarray(frame["rgb"])
        if self.rgb is None or rgb.shape != self.rgb.shape:
            raise JevError("Visual tracker has no compatible RGB keyframe")
        calibration = validate_capture(frame)
        if (not np.array_equal(calibration.intrinsics, self.calibration.intrinsics)
                or not np.array_equal(calibration.camera_to_world, self.calibration.camera_to_world)):
            raise JevError("Fixed-camera calibration changed; visual registration must be renewed")
        same_frame = (np.array_equal(rgb, self.rgb)
            and np.array_equal(frame["depth_m"], self.depth, equal_nan=True)
            and np.array_equal(frame.get("robot_self_mask"), self.robot_self_mask))
        if not requested and not self.alternate_surfaces and not self.temporary_occlusions and same_frame:
            return self.masks
        refreshing_same_frame = bool(requested and same_frame)
        depth = np.asarray(frame["depth_m"])
        usable = np.isfinite(depth) & (depth > calibration.near_m) & (depth < calibration.far_m)
        cloud = self.world_rays * np.where(usable, depth, np.nan)[..., None] + calibration.camera_to_world[:3, 3]
        window = _tracking_window(self.support_masks, rgb.shape[:2])
        old_gray = cv2.cvtColor(self.rgb, cv2.COLOR_RGB2GRAY)
        new_gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        # Background pixels outside every tracked support do not need optical flow.
        previous, current = old_gray[window], new_gray[window]
        forward = np.zeros((*old_gray.shape, 2), np.float32)
        if refreshing_same_frame:
            backward = np.zeros((*current.shape, 2), np.float32)
        else:
            # OpenCV releases the GIL; the two original flow fields read only
            # their input images and join before any correspondence checks.
            with ThreadPoolExecutor(max_workers=1) as worker:
                pending = worker.submit(_pixel_flow, current, previous)
                forward[window] = _pixel_flow(previous, current)
                backward = pending.result()
        map_y, map_x = np.indices(old_gray.shape, dtype=np.float32)
        map_x[window] += backward[..., 0]
        map_y[window] += backward[..., 1]
        # Every entity samples the same nearest-neighbor coordinates. Keep the
        # floating maps for bilinear samples, which use fractional pixels.
        nearest, _ = cv2.convertMaps(map_x, map_y, cv2.CV_16SC2, nninterpolation=True)
        paired = cv2.remap(forward, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        previous_cloud = (cloud if refreshing_same_frame else
            cv2.remap(self.cloud.astype(np.float32), nearest, None, cv2.INTER_NEAREST))
        consistent = np.zeros(old_gray.shape, bool)
        consistent[window] = np.linalg.norm(backward + paired[window], axis=2) <= 1.5
        pixel_agrees = consistent & (np.abs(
            cv2.remap(old_gray, map_x, map_y, cv2.INTER_LINEAR).astype(np.int16) - new_gray) <= 35)
        masks, supports, visual_motion, reference_clouds, reference_rgbs = {}, {}, {}, {}, {}
        alternate_surfaces = {}
        if refreshing_same_frame:
            # Remeasure only the requested masks; one capture contributes motion once.
            masks, supports = dict(self.masks), dict(self.support_masks)
            visual_motion = dict(self.visual_motion)
            reference_clouds, reference_rgbs = dict(self.reference_clouds), dict(self.reference_rgbs)
            alternate_surfaces = dict(self.alternate_surfaces)
        surface_transforms = {}
        segmentations = {}
        non_robot = ~frame["robot_self_mask"] if frame.get("robot_self_mask") is not None else True
        text_segmentation = callable(getattr(skills, "segment_object_text", None))
        for name in sorted(self.support_masks, key=self._entity_depth):
            if refreshing_same_frame:
                if name not in requested:
                    continue
                if self.masks[name].sum() < 30 and (name not in self.identity_profiles
                        or not text_segmentation or name in alternate_surfaces):
                    self.tracking_quality[name] = {**self.tracking_quality.get(name, {}),
                        "keyframe_refresh_requested": True,
                        "keyframe_refreshed": False,
                        "keyframe_refresh_unavailable": "no_current_fixed_surface"}
                    continue
            mask = self.support_masks[name]
            was_occluded = name in self.temporary_occlusions
            warped = cv2.remap(mask.view(np.uint8), nearest, None, cv2.INTER_NEAREST).view(bool)
            roi = mask_window(warped)
            active_support = warped[roi]
            reference_rgb = cv2.remap(self.reference_rgbs[name], nearest, None, cv2.INTER_NEAREST)
            # Only warped support can contribute a correspondence. Remap from
            # full source images so pixels moving across this crop are retained.
            previous_visible = np.zeros_like(active_support)
            candidates = np.zeros_like(active_support)
            if active_support.size:
                previous_visible = cv2.remap(self.masks[name].view(np.uint8), nearest[roi], None,
                                             cv2.INTER_NEAREST).view(bool)
                appearance = cv2.inRange(cv2.absdiff(reference_rgb[roi], rgb[roi]), (0, 0, 0), (35, 35, 35))
                candidates = active_support & pixel_agrees[roi] & (appearance != 0)
                if non_robot is not True:
                    candidates &= non_robot[roi]
            # A stationary occluder cannot become a previous object measurement.
            measured = candidates & previous_visible
            current_points, previous_points = cloud[roi], previous_cloud[roi]
            current_finite = np.isfinite(current_points).all(axis=2)
            pairs = measured & current_finite & np.isfinite(previous_points).all(axis=2)
            entity = self.scene_entities.get(name)
            parent_transform = None if entity is None else surface_transforms.get(entity.parent_id)
            parent_rejected = 0
            if entity is not None and entity.measurement_role == "interaction_feature" and parent_transform is not None:
                rotation, translation = parent_transform
                parent_consistent = np.zeros_like(pairs)
                parent_consistent[pairs] = np.linalg.norm(
                    previous_points[pairs] @ rotation.T + translation - current_points[pairs], axis=1) <= .01
                parent_rejected = int(np.count_nonzero(pairs & ~parent_consistent))
                measured = pairs = parent_consistent
            if np.count_nonzero(pairs) >= 30:
                differences = current_points[pairs] - previous_points[pairs]
                displacement = np.median(differences, axis=0)
                # RGB alone can match an occluding surface of a similar color.
                # Keep only depth correspondences consistent with local motion.
                depth_consistent = np.zeros_like(pairs)
                depth_consistent[pairs] = np.linalg.norm(differences - displacement, axis=1) <= .01
                measured = pairs = depth_consistent
            visible_pixels = np.count_nonzero(measured)
            previous_motion = self.visual_motion[name]
            parent_prior_updated = False
            if (visible_pixels < 30 and entity is not None and entity.measurement_role == "interaction_feature"
                    and parent_transform is not None and self.surface_memories.get(name)):
                # A missing part has no measured pose. Parent correspondences may
                # move only its search priors; recovery still needs current RGB-D.
                rotation, translation = parent_transform
                reference = self.reference_clouds[name].copy()
                measured_prior = mask & np.isfinite(reference).all(axis=2)
                reference[measured_prior] = reference[measured_prior] @ rotation.T + translation
                self.reference_clouds[name] = reference
                self._advance_surface_memories(name, translation, rotation=rotation)
                parent_prior_updated = True
            if visible_pixels < 30 and alternate is not None and not refreshing_same_frame:
                recovered = alternate(name, self.reference_clouds[name], self.reference_rgbs[name], mask)
                memory_used = False
                if recovered is None:
                    for points, colors in self.surface_memories.get(name, []):
                        recovered = alternate(name, points[:, None, :], colors[:, None, :],
                                              np.ones((len(points), 1), bool))
                        if recovered is not None:
                            memory_used = True
                            break
                if recovered is not None:
                    displacement = np.asarray(recovered["translation_world_m"])
                    self._advance_surface_memories(name, displacement)
                    visual_motion[name] = {**previous_motion,
                        "source": "rgbd/calibrated_surface_correspondences",
                        "rotation_world_from_reference": None,
                        "translation_world_m": ([0., 0., 0.] if was_occluded else
                            (np.asarray(previous_motion["translation_world_m"]) + displacement).tolist())}
                    fixed = recovered["camera"] == "fixed"
                    masks[name] = recovered["mask"] if fixed else np.zeros(mask.shape, bool)
                    supports[name] = (mask | recovered["mask"]) if fixed else mask.copy()
                    reference_clouds[name] = self.reference_clouds[name] + displacement.astype(np.float32)
                    reference_rgbs[name] = self.reference_rgbs[name].copy()
                    if fixed:
                        reference_clouds[name][masks[name]] = cloud[masks[name]]
                        reference_rgbs[name][masks[name]] = rgb[masks[name]]
                    else:
                        alternate_surfaces[name] = recovered["geometry"]
                    if was_occluded:
                        self.surface_memories.pop(name, None)
                    self.temporary_occlusions.pop(name, None)
                    if "surface_reference" in recovered:
                        reference = recovered["surface_reference"]
                        self._remember_surface(name, reference["points"], reference["rgb"])
                    self.tracking_quality[name] = {"source": "rgbd/calibrated_surface_correspondences",
                        "measurement_camera": recovered["camera"], "matched_pixels": recovered["matched_pixels"],
                        "visible_pixels": recovered["matched_pixels"],
                        "motion_reference_continuous": not was_occluded,
                        "surface_memory_used": memory_used,
                        "parent_motion_rejected_pixels": parent_rejected,
                        "parent_motion_search_prior_updated": parent_prior_updated,
                        "keyframe_refreshed": False, "old_coordinates_used_as_current_measurement": False}
                    if name in requested:
                        self.tracking_quality[name]["keyframe_refresh_requested"] = True
                    continue
            motion = dict(previous_motion)
            reference_cloud = cv2.remap(self.reference_clouds[name], nearest, None, cv2.INTER_NEAREST)
            returning_pixels = 0
            matched_pixels = np.count_nonzero(pairs)
            if matched_pixels >= 30:
                old_points, new_points = previous_points[pairs], current_points[pairs]
                displacement = (np.zeros(3) if refreshing_same_frame else
                    np.median(new_points - old_points, axis=0))
                transform = ((np.eye(3), displacement) if refreshing_same_frame else
                    self._correspondence_transform(old_points, new_points))
                if transform is not None:
                    surface_transforms[name] = transform
                previous_rotation = previous_motion.get("rotation_world_from_reference")
                motion["rotation_world_from_reference"] = (None if transform is None or previous_rotation is None
                    else (transform[0] @ np.asarray(previous_rotation)).tolist())
                motion["translation_world_m"] = (np.asarray(previous_motion["translation_world_m"]) + displacement).tolist()
                reference_cloud[window] += displacement.astype(np.float32)
                # Recover only against the last trusted surface, never the
                # previous frame's occluder. Recovered pixels do not estimate motion.
                recoverable = candidates & ~previous_visible & current_finite
                returning = np.linalg.norm(current_points[recoverable] - reference_cloud[roi][recoverable],
                                           axis=1) <= .01
                measured = measured.copy()
                measured[recoverable] = returning
                returning_pixels = np.count_nonzero(returning)
            else:
                # A fresh plan may use the remeasured surface, but an active
                # reference cannot silently bridge lost RGB-D correspondences.
                motion.update(epoch=previous_motion["epoch"] + 1, translation_world_m=[0., 0., 0.],
                              rotation_world_from_reference=np.eye(3).tolist())
            keyframe = self.keyframes[name]
            steps = frame.get("control_steps")
            valid = np.zeros_like(warped)
            valid[roi] = measured
            visible_pixels += returning_pixels
            support_pixels = np.count_nonzero(mask)
            previous_pixels = np.count_nonzero(self.masks[name])
            profile = self.identity_profiles.get(name) if text_segmentation else None
            # Compare to registration: later keyframes may already have eroded.
            recovery_pixels = max(30, int(.2 * profile[2])) if profile is not None else 30
            shrunken = 30 <= visible_pixels < recovery_pixels
            fragmented = False
            if shrunken:
                valid, depth_quality = coherent_depth_mask(valid, cloud)
                fragmented = (depth_quality["status"] == "fragmented_unresolved"
                              and depth_quality["substantial_components"] == 0)
            area_change = abs(np.count_nonzero(active_support) - keyframe["area"]) > .2 * keyframe["area"]
            refresh = (name in requested or visible_pixels < 30 or visible_pixels < .8 * support_pixels
                       or area_change or fragmented)
            previous_failure = self.failed_refreshes.get(name, {})
            previous_fragment = previous_failure.get("fragmented_support", False)
            fragmented_loss = fragmented or (was_occluded and previous_fragment and visible_pixels < 30)
            # Try immediately on a new loss; do not repeat the same failed identity search every tick.
            deferred = bool(refresh and name not in requested
                and steps is not None and previous_failure.get("control_steps") is not None
                and 0 <= steps - previous_failure["control_steps"] < CONTROL_HZ * .5
                and (previous_fragment if fragmented_loss else
                     visible_pixels >= 30 and visible_pixels >= .8 * previous_failure["visible_pixels"]))
            if deferred:
                self.refresh_deferrals += 1
            quality = {"source": "rgbd/forward_backward_correspondences", "visible_pixels": visible_pixels,
                       "matched_pixels": matched_pixels, "previous_support_pixels": support_pixels,
                       "previous_measured_pixels": previous_pixels,
                       "reacquired_pixels": returning_pixels,
                       "motion_reference_continuous": matched_pixels >= 30, "keyframe_refreshed": False,
                       "keyframe_refresh_deferred": deferred,
                       "parent_motion_search_prior_updated": parent_prior_updated}
            if name in requested:
                quality["keyframe_refresh_requested"] = True
            if parent_transform is not None:
                quality["parent_motion_rejected_pixels"] = parent_rejected
                quality["parent_motion_source"] = "rgbd/current_measured_rigid_correspondences"
            if refresh and not deferred:
                rows, columns = np.nonzero(valid if visible_pixels >= 30 else warped)
                if not len(rows):
                    rows, columns = np.nonzero(mask)
                height, width = rgb.shape[:2]
                box = ([max(0, int(columns.min()) - 12), max(0, int(rows.min()) - 12),
                        min(width, int(columns.max()) + 13), min(height, int(rows.max()) + 13)]
                       if len(rows) else None)
                label = self.semantic_labels[name]
                semantic = bool(label and text_segmentation)
                quality["semantic_label"] = label if semantic else None
                support_rows, support_columns = np.nonzero(warped)
                support_center = (np.array([support_columns.mean(), support_rows.mean()])
                                  if len(support_rows) else None)
                support_extent = (max(np.ptp(support_columns), np.ptp(support_rows), 1)
                                  if len(support_rows) else 1)
                identity_anchors = valid
                valid_pixels = np.count_nonzero(valid)
                warped_pixels = np.count_nonzero(warped)
                if valid_pixels < 8:
                    # A semantic refresh may recover changed appearance, but its
                    # depth still has to agree with the last measured surface.
                    identity_anchors = np.zeros_like(warped)
                    identity_anchors[roi] = active_support & current_finite & (
                        np.linalg.norm(current_points - reference_cloud[roi], axis=2) <= .01)
                    identity_anchors &= non_robot

                def anchored_candidate(candidate):
                    measured, depth_quality = coherent_depth_mask(candidate, cloud, anchors=identity_anchors)
                    quality.setdefault("sam_candidate_depth_filters", []).append(depth_quality)
                    return measured

                def collect_candidates(instances):
                    candidates, partial_recoveries = [], []
                    for instance in instances:
                        candidate = np.asarray(instance["mask"])
                        if (candidate.dtype != bool or candidate.shape != mask.shape
                                or np.count_nonzero(candidate) < 30):
                            continue
                        candidate = candidate & non_robot
                        if np.count_nonzero(candidate) < 30:
                            continue
                        overlap = _mask_iou(candidate, warped)
                        if overlap >= .5:
                            candidate = anchored_candidate(candidate)
                            if np.count_nonzero(candidate) >= 30:
                                candidates.append(candidate)
                            continue
                        # Semantic prompts can return a large mask with several
                        # disconnected regions. When only a small visible subset
                        # remains, retain only the connected component that agrees
                        # with the trusted RGB-D correspondences. Never promote the
                        # full ambiguous SAM response to the tracked identity.
                        if valid_pixels < 30 and support_center is not None:
                            components, component_labels, _, _ = cv2.connectedComponentsWithStats(
                                candidate.astype(np.uint8), connectivity=8)
                            minimum_visible_overlap = max(8, int(np.ceil(.5 * valid_pixels)))
                            minimum_support_overlap = max(8, int(np.ceil(.25 * warped_pixels)))
                            for component in range(1, components):
                                component_mask = anchored_candidate((component_labels == component) & non_robot)
                                if np.count_nonzero(component_mask) < 30:
                                    continue
                                support_overlap = np.count_nonzero(component_mask & warped)
                                visible_overlap = np.count_nonzero(component_mask & valid)
                                complete_correspondences = (quality["matched_pixels"] >= 8
                                    and visible_overlap >= quality["matched_pixels"]
                                    and np.count_nonzero(component_mask[roi] & pairs) == quality["matched_pixels"])
                                # Occluded historical support can distort under flow.
                                # A unique component covering every surviving RGB-D
                                # match can reanchor without covering that old area.
                                if (visible_overlap < minimum_visible_overlap
                                        or (support_overlap < minimum_support_overlap
                                            and not complete_correspondences)):
                                    continue
                                component_rows, component_columns = np.nonzero(component_mask)
                                component_center = np.array([component_columns.mean(), component_rows.mean()])
                                center_distance = float(np.linalg.norm(component_center - support_center))
                                if center_distance > max(48., 2. * support_extent + 16.):
                                    continue
                                partial_recoveries.append({
                                    # The trusted support may already be eroded to
                                    # a few pixels. Once a local SAM component has
                                    # passed the temporal and spatial gates, retain
                                    # its full measured component for reanchoring.
                                    "mask": component_mask,
                                    "support_overlap": support_overlap,
                                    "visible_overlap": visible_overlap,
                                    "visible_coverage": visible_overlap / max(1, valid_pixels),
                                    "support_coverage": support_overlap / max(1, warped_pixels),
                                    "center_distance": center_distance,
                                    "identity_basis": ("temporal_support" if support_overlap >= minimum_support_overlap
                                                       else "all_current_correspondences"),
                                })
                    return candidates, partial_recoveries

                def select_partial_recovery(partial_recoveries):
                    if valid_pixels >= 30 or not partial_recoveries:
                        return None
                    ranked = sorted(partial_recoveries, key=lambda item: (
                        item["visible_coverage"], item["support_coverage"],
                        -item["center_distance"]), reverse=True)
                    best = ranked[0]
                    second = ranked[1] if len(ranked) > 1 else None
                    clearly_best = second is None or (
                        best["visible_coverage"] > second["visible_coverage"] + .1
                        or best["support_coverage"] > second["support_coverage"] + .1)
                    if best["identity_basis"] == "all_current_correspondences" and second is not None:
                        clearly_best = best["visible_coverage"] > second["visible_coverage"] + .1
                    return best if clearly_best and np.count_nonzero(best["mask"]) >= 30 else None

                instances = (self._segment(frame, skills, label if semantic else box,
                                           semantic=semantic, cache=segmentations) if semantic or box else [])
                candidates, partial_recoveries = collect_candidates(instances)
                recovery = select_partial_recovery(partial_recoveries)
                reidentified = None
                if (semantic and profile is not None and not candidates and recovery is None
                        and (shrunken or (was_occluded and valid_pixels < 30))):
                    reidentified = self._reacquire_surface(name, instances, rgb, cloud, non_robot,
                        minimum_pixels=recovery_pixels if shrunken or fragmented_loss else 30)
                    if reidentified is not None:
                        candidates = [reidentified]
                box_fallback = False
                if semantic and box and len(candidates) != 1 and recovery is None:
                    quality["sam3_box_fallback"] = True
                    box_instances = self._segment(frame, skills, box, semantic=False, cache=segmentations)
                    box_candidates, box_partial_recoveries = collect_candidates(box_instances)
                    box_recovery = select_partial_recovery(box_partial_recoveries)
                    # Only usable identity evidence can resolve category ambiguity.
                    if len(box_candidates) == 1 or box_recovery is not None:
                        candidates, recovery = box_candidates, box_recovery
                        box_fallback = True
                if len(candidates) != 1:
                    if recovery is not None:
                        valid = recovery["mask"]
                        reference_rgb[valid] = rgb[valid]
                        self.failed_refreshes.pop(name, None)
                        quality.update(
                            source="rgbd/sam3_partial_identity_recovery",
                            partial_identity_recovered=True,
                            sam_candidate_overlap_pixels=recovery["support_overlap"],
                            sam_candidate_visible_overlap_pixels=recovery["visible_overlap"],
                            sam_candidate_support_coverage=recovery["support_coverage"],
                            sam_candidate_visible_coverage=recovery["visible_coverage"],
                            sam_candidate_identity_basis=recovery["identity_basis"],
                        )
                        self.identity_recovery_grace[name] = {"control_steps": steps}
                    elif valid_pixels < 30 and not fragmented_loss:
                        grace = self.identity_recovery_grace.get(name)
                        grace_steps = None if grace is None else grace.get("control_steps")
                        within_grace = bool(
                            steps is not None and grace_steps is not None
                            and 0 <= steps - grace_steps <= CONTROL_HZ * .5)
                        if within_grace:
                            depth_consistent = np.zeros_like(warped)
                            depth_consistent[roi] = active_support & current_finite & (
                                np.linalg.norm(current_points - reference_cloud[roi], axis=2) <= .015)
                            depth_consistent &= non_robot
                            if depth_consistent.sum() >= 30:
                                valid = depth_consistent
                                quality.update(
                                    source="rgbd/recent_identity_depth_recovery",
                                    identity_recovery_grace=True,
                                    depth_recovery_pixels=int(depth_consistent.sum()),
                                )
                        if valid.sum() < 30:
                            occlusion = self._temporary_feature_occlusion(name, steps, masks, alternate_surfaces)
                            if occlusion is None:
                                occlusion = self._unobserved(name, steps, "visual_identity_unresolved")
                            valid = np.zeros(mask.shape, bool)
                            quality.update(occlusion)
                    elif not fragmented_loss:
                        # Do not adopt an ambiguous new segmentation. The surviving
                        # RGB-D correspondences still measure this visible subset.
                        quality["source"] = "rgbd/partial_visible_correspondences; SAM identity not adopted"
                        self.failed_refreshes[name] = {"control_steps": steps, "visible_pixels": visible_pixels}
                else:
                    self.failed_refreshes.pop(name, None)
                    self.identity_recovery_grace.pop(name, None)
                    valid = candidates[0]
                    source = ("rgbd/sam3_rgbd_reacquisition" if reidentified is not None else
                              "rgbd/sam3_box_keyframe" if box_fallback else
                              "rgbd/sam3_semantic_keyframe" if semantic else "rgbd/sam3_keyframe")
                    quality.update(source=source,
                                   keyframe_refreshed=True)
                    if reidentified is not None:
                        # A semantic identity match does not measure motion across the lost reference.
                        motion.update(epoch=previous_motion["epoch"] + int(not was_occluded),
                                      translation_world_m=[0., 0., 0.], rotation_world_from_reference=np.eye(3).tolist())
                        quality.update(motion_reference_continuous=False, matched_pixels=0, reacquired_pixels=0)
                        surface_transforms.pop(name, None)
                        self.surface_memories.pop(name, None)
                    self.resegmentations += 1
                    warped = valid
                    reference_cloud = cloud.astype(np.float32)
                    reference_rgb = rgb.copy()
                    measured = measured_geometry(frame, valid, cloud=cloud, detailed=False)
                    self.keyframes[name] = {"control_steps": steps, "area": int(valid.sum()),
                                           "surface_median": np.asarray(measured["position"])}
            if fragmented_loss and not (quality["keyframe_refreshed"] or quality.get("partial_identity_recovered")):
                valid = np.zeros_like(valid)
                quality.update(self._unobserved(name, steps, "fragmented_identity_support"))
                surface_transforms.pop(name, None)
                if not deferred:
                    self.failed_refreshes[name] = {"control_steps": steps, "visible_pixels": visible_pixels,
                                                   "fragmented_support": True}
            valid, quality["depth_filter"] = coherent_depth_mask(valid, cloud)
            if quality.get("temporary_occlusion"):
                # Keep identity search support, not occluder flow or a measured pose.
                warped = mask.copy()
                reference_cloud = self.reference_clouds[name].copy()
                reference_rgb = self.reference_rgbs[name].copy()
                motion.update(epoch=previous_motion["epoch"] + int(not was_occluded),
                              translation_world_m=[0., 0., 0.], rotation_world_from_reference=None)
            elif motion["epoch"] != previous_motion["epoch"]:
                self.surface_memories.pop(name, None)
                if was_occluded:
                    # The epoch changed when visibility was lost; do not bridge that gap.
                    motion["epoch"] = previous_motion["epoch"]
            elif quality["motion_reference_continuous"]:
                self._advance_surface_memories(name, displacement)
            visible_count = np.count_nonzero(valid)
            if visible_count >= 30:
                self.temporary_occlusions.pop(name, None)
            # A refresh can expand the original tracking window. Use the final
            # measured support so newly recovered pixels remain in the reference.
            final_roi = mask_window(valid)
            local_valid = valid[final_roi]
            observed = cloud[final_roi][local_valid]
            self._remember_surface(name, observed, rgb[final_roi][local_valid])
            quality["visible_pixels"] = visible_count
            self.tracking_quality[name] = quality
            masks[name] = valid
            # Low-quality pixels are not measurements, but must not permanently
            # erode the object's identity support on each subsequent frame.
            supports[name] = (valid if quality.get("partial_identity_recovered")
                              or quality.get("identity_recovery_grace") else warped)
            visual_motion[name] = motion
            reference_cloud[final_roi][local_valid] = observed
            reference_clouds[name], reference_rgbs[name] = reference_cloud, reference_rgb
        for index, (name, mask) in enumerate(list(masks.items())):
            if any(_mask_iou(mask, other) > .5 and not _distinct_parent_part_masks(
                    name, mask, other_name, other, self.scene_entities)
                   for other_name, other in list(masks.items())[:index]):
                masks[name] = np.zeros(mask.shape, bool)
                self.tracking_quality[name].update(self._unobserved(name, frame.get("control_steps"),
                                                                  "overlapping_entity_masks"))
        self.rgb, self.masks, self.support_masks = rgb.copy(), masks, supports
        self.cloud, self.depth, self.visual_motion = cloud, np.array(frame["depth_m"], copy=True), visual_motion
        self.reference_clouds, self.reference_rgbs = reference_clouds, reference_rgbs
        self.alternate_surfaces = alternate_surfaces
        self.robot_self_mask = frame.get("robot_self_mask")
        if self.robot_self_mask is not None:
            self.robot_self_mask = self.robot_self_mask.copy()
        return masks


class VisualMotionCoupling:
    """Recent correspondence motion, not an indefinitely integrated grasp pose."""

    window_seconds = 1.
    translation_tolerance_m = .015

    def __init__(self):
        self.samples = deque()
        self.epoch = None
        self.result = False
        self.last_confirmed_seconds = None
        self.measurement = {}

    def update(self, *, tcp, translation, epoch, closed, seconds,
               orientation=None, surface_radius=None):
        rotation = None
        if orientation is not None or surface_radius is not None:
            quaternion = np.asarray(orientation, float)
            if (quaternion.shape != (4,) or not np.isfinite(quaternion).all()
                    or not np.isclose(np.linalg.norm(quaternion), 1., atol=.01)
                    or surface_radius is None or not np.isfinite(surface_radius) or surface_radius < 0):
                raise ValueError("Coupling rotation diagnostic requires encoder orientation and measured surface radius")
            rotation = Rotation.from_quat(quaternion)
        if not closed or epoch != self.epoch or (self.samples and seconds < self.samples[-1][0]):
            self.samples.clear()
            self.result = False
            self.last_confirmed_seconds = None
        self.epoch = epoch
        if not closed:
            self.measurement = {"window_seconds": self.window_seconds, "last_confirmed_seconds": None}
            return False
        sample = (seconds, np.asarray(tcp).copy(), np.asarray(translation).copy(), rotation, surface_radius)
        if self.samples and seconds == self.samples[-1][0]:
            self.samples[-1] = sample
        else:
            self.samples.append(sample)
        while len(self.samples) > 2 and self.samples[1][0] <= seconds - self.window_seconds:
            self.samples.popleft()
        _, initial_tcp, initial_translation, _, _ = self.samples[0]
        tcp_delta, object_delta = sample[1] - initial_tcp, sample[2] - initial_translation
        error = float(np.linalg.norm(tcp_delta - object_delta))
        rotation_displacement = 0.
        rotation_observed = all(item[3] is not None for item in self.samples)
        if rotation_observed:
            # Median matched-surface displacement is not TCP displacement during
            # rotation. Bound this ambiguity without assuming a rigid grasp.
            for previous, current in zip(self.samples, list(self.samples)[1:]):
                angle = float((current[3] * previous[3].inv()).magnitude())
                rotation_displacement += 2 * max(previous[4], current[4]) * np.sin(angle / 2)
        translation_comparable = bool(rotation_displacement <= self.translation_tolerance_m)
        if not translation_comparable:
            self.result = None
        elif error > self.translation_tolerance_m:
            self.result = False
        elif np.linalg.norm(tcp_delta) >= .01 and np.linalg.norm(object_delta) >= .008:
            self.result = True
            self.last_confirmed_seconds = seconds
        self.measurement = {"window_seconds": self.window_seconds,
            "observed_window_seconds": seconds - self.samples[0][0],
            "tcp_delta_world_m": tcp_delta.tolist(), "object_delta_world_m": object_delta.tolist(),
            "translation_residual_m": error, "last_confirmed_seconds": self.last_confirmed_seconds,
            "rotation_observed": rotation_observed,
            "observed_surface_rotation_displacement_bound_m": float(rotation_displacement),
            "translation_comparison_available": translation_comparable,
            "unavailable_reason": None if translation_comparable else "rotation_ambiguous_translation_comparison",
            "semantics": "recent observed translational co-motion; substantial off-axis rotation is unknown, not slip "
                "or confirmed rotational coupling; stationary holds retain the last result; not secure-grasp proof"}
        return self.result


class RGBDWaypointAdapter:
    """Simulation sensor harness; the perception code has no environment reference."""

    def __init__(self, *, read_camera, motion, read_wrist=None, clock=time.monotonic, preview_transit_ik=True,
                 cameras_tied_to_control_step=False):
        from jev_robot.waypoint_sensor_memory import ScenePatchMemory

        self.camera_reader, self.motion, self.clock = read_camera, motion, clock
        self.wrist_reader = read_wrist
        self.cameras_tied_to_control_step = cameras_tied_to_control_step
        self.preview_transit_ik = preview_transit_ik
        self.tracker = MaskTracker()
        self.scene_patch_memory = ScenePatchMemory()
        self.episode = uuid.uuid4().hex
        self.sequence = 0
        self.scene = self.spec = self.frame = self.grounder = None
        self.operation_families = None
        self.frame_digest = None
        self.snapshot_entities = set()
        self.goal_evidence = {}
        self.goal_history = {}
        self.goal_digest = None
        self.request_digest = None
        self.request_goal_indices = []
        self.request_placement_checks = {}
        self.placement_relations = {}
        self.hinged_closures = {}
        self.ordered_closure_predecessors = set()
        self.release_tracker = PlacementReleaseEvidence()
        self.placement_observations = {}
        self.placement_view_reviews = {}
        self.coupling = {}
        self.origin_control_steps = None
        self.packet = None
        self.views = None
        self.perception_seconds = 0.
        self.wrist_frame = None
        self.capture_robot_state = None
        self.wrist_status = "not_configured"
        self.geometry_digest = None
        self.geometry_detailed = False
        self.surfaces = {}
        self.surface_radii = {}
        self.grounding_seconds = 0.
        self.self_mask_steps = None
        self.self_mask = None
        self.wrist_cloud = None
        self.alternate_fixed_cloud = None
        self.wrist_masks = {}
        self.wrist_self_mask_key = None
        self.wrist_self_mask = None
        self.local_timings = {name: 0. for name in (
            "initialization_seconds", "capture_seconds", "tracking_seconds", "geometry_seconds",
            "model_inputs_seconds")}
        self.observation_reads = self.monitor_reads = 0
        self.encoder_monitor_reads = 0

    def configure(self, *, skills, options, archive, emit, check_stop):
        from jev_robot.waypoint_planner import planner_config

        self.skills, self.options, self.emit, self.check_stop = skills, options, emit, check_stop
        if not callable(getattr(skills, "segment_object", None)):
            raise JevError("Sensor waypoint needs the installed SAM3 segmentation skill before any model request")
        if options["max_gpt_calls"] < 2:
            raise JevError("Sensor mode needs a GPT scene-grounding request and at least one waypoint request")
        config = planner_config(model=options.get("gpt_model"), reasoning_effort=options.get("gpt_reasoning_effort"),
                                require_images=True)
        if not config.supports_images:
            raise JevError("Sensor waypoint requires an image-capable GPT model")
        self.grounding_last_failure = None

        def grounding_event(kind, message, data):
            if kind == "understanding_request":
                status = data.get("status")
                if status == "started":
                    self.grounding_last_failure = None
                elif status == "failed":
                    self.grounding_last_failure = data.get("response", {})
            emit(kind, message, data)

        self.grounder = TaskInterpreter(provider="gpt", archive=archive / "sensor-perception", emit=grounding_event,
            check_stop=check_stop, max_calls=min(MODEL_REQUEST_ATTEMPTS, options["max_gpt_calls"] - 1),
            timeout=None, config=config)
        self.grounding_archive = archive / "sensor-perception"

    def bind_task(self, *, instruction, _correction=None):
        self.check_stop()
        self.operation_families = None
        state = self.motion.get_robot_state()
        steps = state["control_steps"]
        self.frame = self._fixed_capture(steps, state=state)
        validate_capture(self.frame)
        height, width = self.frame["rgb"].shape[:2]
        self._capture_wrist(steps)
        captures = [("fixed", self.frame)]
        if self.wrist_frame is not None:
            captures.append(("wrist", self.wrist_frame))
        views, images, labels = [], [], []
        for name, frame in captures:
            metadata, pair = view_packet(frame, name, include_metric_samples=False)
            views.append(metadata)
            images.extend(pair)
            labels.extend([name + " RGB", name + " metric depth"])
        details, detail_images, detail_labels = registration_details(self.frame)
        images.extend(detail_images)
        labels.extend(detail_labels)
        registration_state = {"instruction": instruction, "image_size_wh": [width, height],
            "sensor_views": {"views": views, "image_order": labels, "registration_details": details,
                "localization_camera": "fixed", "wrist_status": self.wrist_status}}
        system = SCENE_SYSTEM
        if _correction is not None:
            registration_state["registration_feedback"] = _correction["feedback"]
            images.append(_correction["image"])
            labels.append(_correction.get("image_label", "prior fixed RGB: actual conflicting SAM mask bounds"))
            system += "\n" + SCENE_CORRECTION_SYSTEM
        started = time.monotonic()
        try:
            registration = self.grounder._ask(system, registration_state,
                PixelSensorScene, "waypoint_sensor_scene", rgb=images[0], additional_images=images[1:])
            registration, identity_corrections = registration.canonicalized()
            self.scene = registration.normalized(width, height)
        except (JevError, ValidationError) as exc:
            validation = exc if isinstance(exc, ValidationError) else exc.__cause__
            if not isinstance(validation, ValidationError):
                if self.grounder.calls >= self.grounder.max_calls and self.grounding_last_failure:
                    failure = self.grounding_last_failure
                    detail = (failure.get("error_type") or failure.get("http_status")
                              or failure.get("finish_reason") or "upstream request failed")
                    raise JevError(f"Sensor scene registration failed after {self.grounder.calls} requests "
                        f"({detail}); retry budget exhausted; no fallback or task motion was used.") from exc
                raise
            violations = [{"path": list(error["loc"]), "type": error["type"], "message": error["msg"]}
                for error in validation.errors(include_url=False, include_input=False)]
            detail = "; ".join((".".join(map(str, item["path"])) or "scene") + ": " + item["message"]
                for item in violations[:3])
            message = "Invalid sensor scene registration: " + detail + "; no fallback or task motion was used."
            diagnostics = {"phase": "waypoint_sensor_scene", "error": message, "violations": violations,
                "image_size_wh": [width, height], "output_not_activated": True}
            _write_json(self.grounding_archive / "scene-error.json", diagnostics)
            self.emit("waypoint_sensor_grounding_rejected", message, diagnostics)
            raise JevError(message) from exc
        finally:
            self.grounding_seconds += time.monotonic() - started
        if identity_corrections:
            diagnostics = {"reason": "explicit_parent_part_id_reuse", "corrections": identity_corrections,
                "additional_gpt_calls": 0, "scene": self.scene.model_dump()}
            _write_json(self.grounding_archive / "scene-identity-normalization.json", diagnostics)
            self.emit("waypoint_sensor_identities_normalized",
                "Assigned distinct IDs to explicitly registered parent and part measurements", diagnostics)
        # SAM localizes registered entities; a prompted mask cannot prove a new part exists.
        _write_json(self.grounding_archive / "scene-normalized.json", {
            "input_coordinate_space": registration.coordinate_space, "image_size_wh": [width, height],
            "scene": self.scene.model_dump(), "operation_families": registration.operation_families})
        if self.scene.blocked_reason:
            self.emit("waypoint_sensor_grounding_note", "Continue with registered targets despite grounding uncertainty",
                      {"reason": self.scene.blocked_reason})
        started = time.monotonic()
        conflict = None
        try:
            self.tracker.initialize(self.frame, self.scene, self.skills)
        except SceneMaskRegistrationError as exc:
            conflict = exc
        finally:
            elapsed = time.monotonic() - started
            self.local_timings["initialization_seconds"] += elapsed
            self.perception_seconds += elapsed
        if conflict is not None:
            unresolved = isinstance(conflict, SceneFeatureMaskUnresolved)
            correction = {**conflict.details, "proposed_scene": self.scene.model_dump(),
                "capture_sha256": capture_digest(self.frame), "output_not_activated": True,
                "instruction": ("SAM text and localized box prompts could not uniquely measure the registered "
                    "interaction feature. Reinspect its visible identity and localization. A missing SAM mask "
                    "does not prove the part is absent. Do not substitute the parent body for the feature. "
                    "Correct the registration from camera evidence while preserving the full instruction, "
                    "qualifiers and goal semantics." if unresolved else
                    "SAM resolved these IDs to substantially the same visible support. "
                    "Correct the visual registration, not the task. Represent an interaction feature "
                    "within one visible entity when its body cannot be localized separately, or supply "
                    "distinct supported regions. Preserve the full instruction, qualifiers and goal semantics. "
                    "Do not invent a hidden center or silently accept two labels for the same surface.")}
            _write_json(self.grounding_archive / f"scene-conflict-{self.grounder.calls:02d}.json", correction)
            self.emit("waypoint_sensor_grounding_conflict", "SAM support conflict; no task motion was activated", correction)
            self.scene = None
            if _correction is not None or self.grounder.calls >= getattr(self.grounder, "max_calls", self.options["max_gpt_calls"] - 1):
                raise JevError(str(conflict) + "; bounded visual correction budget exhausted; no fallback or task motion was used.")
            _, annotated = view_packet(self.frame, "prior_fixed_conflict", masks=conflict.masks)
            correction_input = {"feedback": correction, "image": annotated[0]}
            if unresolved:
                correction_input["image_label"] = "prior fixed RGB: unresolved SAM interaction feature"
            return self.bind_task(instruction=instruction, _correction=correction_input)
        if self.tracker.registration_recoveries:
            diagnostics = {"recoveries": self.tracker.registration_recoveries,
                           "capture_sha256": capture_digest(self.frame)}
            _write_json(self.grounding_archive / "scene-mask-recovery.json", diagnostics)
            self.emit("waypoint_sensor_mask_recovery", "Localized SAM box resolved registered visual features",
                      diagnostics)
        entities = {item.id: Entity(id=item.id,
            kind="region" if item.measurement_role in {"support_surface", "target_region"} else (
                "link" if item.parent_id else "rigid_body"),
            interactive=item.measurement_role not in {"support_surface", "target_region"}, parent_id=item.parent_id,
            mechanics={"visual_description": item.description, "identity_source": "RGB localization and SAM3 mask",
                       "description_scope": "initial registration appearance reference, not a current spatial fact",
                       "semantic_segmentation_label": item.semantic_label,
                       "measurement_role": item.measurement_role,
                       "interaction_feature": (item.semantic_label
                           if item.measurement_role == "interaction_feature" else None),
                       "geometry_scope": "visible_surface; not a full collision model"}) for item in self.scene.entities}
        entities["robot"] = Entity(id="robot", kind="robot", interactive=False)
        metrics = {"robot.tcp_position": Metric(entity_id="robot", kind="vector", unit="m", source="encoder/fk"),
            "robot.tcp_orientation": Metric(entity_id="robot", kind="quaternion", unit="1", source="encoder/fk"),
            "robot.gripper_command": Metric(entity_id="robot", kind="str", unit="1", source="encoder/gripper_command"),
            "robot.gripper_aperture_m": Metric(entity_id="robot", kind="number", unit="m", source="encoder/fingers"),
            "safety.clear": Metric(entity_id="robot", kind="bool", unit="1", source="device_io/robot_guard"),
            "task.success": Metric(entity_id="robot", kind="bool", unit="1", source="sensor_verifier/visual_goals")}
        tactile_available = bool(finger_contact_values(state.get("finger_contacts")))
        if tactile_available:
            metrics.update({name: Metric(entity_id="robot", kind="bool", unit="1", source=FINGER_CONTACT_SOURCE)
                for name in FINGER_CONTACT_METRICS})
        for item in self.scene.entities:
            for suffix, kind, unit in (("position", "vector", "m"), ("x_m", "number", "m"),
                    ("y_m", "number", "m"), ("z_m", "number", "m"), ("visible", "bool", "1"),
                    ("visible_min_z_m", "number", "m"), ("visible_max_z_m", "number", "m"),
                    ("visible_extent_m", "vector", "m"), ("depth_valid_ratio", "number", "1"),
                    ("motion_coupled", "bool", "1")):
                metrics[item.id + "." + suffix] = Metric(entity_id=item.id, kind=kind, unit=unit,
                    source="sensor_fusion/visual_encoder_coupling" if suffix == "motion_coupled" else "rgbd/sam3_surface")
        goals = []
        for index, goal in enumerate(self.scene.goals):
            reference = f"goal_{index}.satisfied"
            goals.append({"id": f"goal_{index}", "kind": "sensor_visual_criterion", "criterion": goal.criterion,
                           "entity_ids": goal.entity_ids, "placement_relation": goal.placement_relation,
                           "fact_ref": reference, "temporal": goal.temporal,
                          "after": [f"goal_{previous}" for previous in goal.after]})
            metrics[reference] = Metric(entity_id="robot", kind="bool", unit="1", source=(
                "sensor_verifier/recorded_visual_event" if goal.temporal == "achieved_once"
                else "sensor_verifier/current_rgb_and_feedback"))
        self.spec = TaskSpec(task_id="sensor_task:" + hashlib.sha256(instruction.encode()).hexdigest()[:16],
            instruction=instruction, source="robot_sensors/rgbd_and_encoders", entities=entities,
            role_bindings={f"goal_{index}.entities": goal.entity_ids for index, goal in enumerate(self.scene.goals)},
            goal_tree={"id": "task_goal", "kind": "all", "children": goals},
            terminal_policy={"verifier": "robot_sensors", "automatic_cleanup": False,
                "semantics": "current visual evidence; a model judgment, not official task truth"},
            capabilities=["cartesian_increment", "world_rotation_increment", "coupled_pose_increment",
                          "gripper_command", "bounded_wait", "frozen_reference", "short_path", "snapshot"],
            unsupported=["force_control", "compliance", "follow_frame", "free_axis_optimization",
                         "continuous_collision_guarantee", "hidden_object_pose", "full_object_orientation",
                         "tactile_contact", "hidden_articulation_state"], metrics=metrics, frames=["world"],
            tool={"id": "encoder_reported_tcp", "quaternion_order": "xyzw", "motor_frame": "world",
                  "units": {"position": "m", "angle": "rad"}, "safety_policy": "sensor_driver",
                  "project_workspace_bounds_enforced": False,
                  "arm_surface_preflight_enforced": False,
                  "visibility_preflight_enforced": False,
                  "scene_change_invalidation_enforced": False,
                  "gripper_command_contract": {"feedback_values": ["open", "closed", "hold_position"],
                      "semantics": "last command only; finger aperture is measured separately; neither proves grasp"},
                  "safety_scope": "experimental simulation sensor harness: IK, calibrated joint limits and finite encoder values; "
                                  "no hidden scene collision or contact oracle; not hardware validated"})
        spec_data = self.spec.model_dump()
        relations = list(container_placement_relations(spec_data))
        self.placement_relations = {relation.goal_id: relation for relation in relations
                                    if sum(other.goal_id == relation.goal_id for other in relations) == 1}
        self.hinged_closures = {goal["id"]: target for goal in goals
                                if (target := hinged_closure_target(goal, spec_data["entities"]))}
        self.ordered_closure_predecessors = {parent for goal in closure_goals(spec_data).values()
                                            for parent in goal["after"]}
        ramp_fraction = getattr(self.motion, "trajectory_reference_ramp_fraction", None)
        if tactile_available:
            self.spec.source = "robot_sensors/rgbd_encoders_and_finger_touch"
            self.spec.capabilities.append("finger_contact_sensing")
            self.spec.unsupported.remove("tactile_contact")
            self.spec.tool["finger_contact_sensor"] = {"source": FINGER_CONTACT_SOURCE,
                "metrics": list(FINGER_CONTACT_METRICS), "semantics": FINGER_CONTACT_SEMANTICS}
        if ramp_fraction is not None:
            self.spec.tool["trajectory_reference_ramp_fraction"] = ramp_fraction
        if callable(getattr(self.motion, "robot_tool_geometry", None)):
            geometry = self.motion.robot_tool_geometry()
            if geometry is not None:
                self.spec.tool["geometry"] = geometry
        self.operation_families = registration.operation_families
        self.emit("waypoint_sensor_grounded", "Visual entities and goals registered without simulator metadata",
                  {"scene": self.scene.model_dump(), "perception_gpt": self.grounder.summary()})
        return self.spec.model_dump()

    def prepare_observation(self):
        """Capture the current scene without a mandatory settling hold."""
        self.check_stop()
        state = self.motion.get_robot_state()
        self.origin_control_steps = state["control_steps"]
        validate_capture(self.camera_reader())
        result = {"kind": "current_rgbd_and_encoders", "status": "ready", "actual_seconds": 0.,
                  "task_actions": False, "source": "rgbd_and_encoders"}
        self.emit("waypoint_scene_ready", "Current scene available for planning", result)
        return result

    def read_monitor(self):
        return self.read(detailed=False)

    def query(self, request):
        request = ObservationRequest.model_validate(request)
        if self.spec is None or set(request.entity_ids) - self.spec.entities.keys():
            raise ValueError("Snapshot requires registered sensor entities")
        self.read(detailed=False)
        requested = set(request.entity_ids) - {"robot"}
        if not requested:
            return
        refresh = requested - self.snapshot_entities
        started = time.monotonic()
        before_calls = self.tracker.segmentation_calls
        steps = self.capture_control_steps
        if refresh:
            self.packet = self.geometry_digest = self.goal_digest = None
            self.goal_evidence.clear()
            for name in refresh:
                if self.tracker.masks[name].sum() >= 30:
                    self.wrist_masks.pop(name, None)
            try:
                self.tracker.update(self.frame, self.skills, force_refresh_entity_ids=refresh)
            finally:
                elapsed = time.monotonic() - started
                self.local_timings["tracking_seconds"] += elapsed
                self.perception_seconds += elapsed
            self.snapshot_entities.update(refresh)
        self.emit("waypoint_sensor_mask_refresh", "Read-only current fixed-view mask refresh", {
            "requested_entity_ids": sorted(requested),
            "refreshed_entity_ids": sorted(name for name in refresh
                if self.tracker.tracking_quality[name].get("keyframe_refreshed")),
            "sam_calls": self.tracker.segmentation_calls - before_calls,
            "control_steps": steps, "physics_advanced": False})

    def _visual_capture(self, state):
        if (self.cameras_tied_to_control_step and self.frame_digest is not None
                and self.capture_robot_state == state and (self.wrist_reader is None or self.wrist_frame is not None)):
            return self.frame, self.frame_digest
        frame = self._fixed_capture(state["control_steps"], state=state)
        self.frame = frame
        wrist_digest = self._capture_wrist(state["control_steps"], state=state)
        fixed_digest = capture_digest(frame)
        digest = hashlib.sha256((fixed_digest + wrist_digest + json.dumps(_jsonable({key: state.get(key) for key in (
            "joint_positions", "joint_velocities", "gripper_positions", "gripper_velocities", "gripper_command",
            "eef_position", "eef_quaternion_xyzw", "motion_limits", "control_steps")}),
            sort_keys=True)).encode())
        for capture in (frame, self.wrist_frame):
            mask = None if capture is None else capture.get("robot_self_mask")
            digest.update(b"none" if mask is None else np.ascontiguousarray(mask).tobytes())
        return frame, digest.hexdigest()

    def read(self, *, detailed=True, state=None):
        self.check_stop()
        started = time.monotonic()
        self.observation_reads += 1
        self.monitor_reads += not detailed
        state = self.motion.get_robot_state() if state is None else state
        steps = state["control_steps"]
        frame, digest = self._visual_capture(state)
        tracking_started = time.monotonic()
        self.local_timings["capture_seconds"] += tracking_started - started
        if digest != self.frame_digest:
            self.wrist_masks = {}
            self.snapshot_entities.clear()
            masks = self.tracker.update(frame, self.skills,
                alternate=self._alternate_observation if self.wrist_frame is not None else None)
        else:
            # One capture contributes motion once, including wrist/occluded tracks.
            masks = self.tracker.masks
        geometry_started = time.monotonic()
        self.local_timings["tracking_seconds"] += geometry_started - tracking_started
        now = self.clock()
        self.sequence += 1
        if self.origin_control_steps is None:
            self.origin_control_steps = steps
        self.frame = frame
        self.capture_control_steps = steps
        self.capture_robot_state = state
        if digest != self.frame_digest:
            self.packet = None
        self.frame_digest = digest
        values = self._robot_values(state)
        fingers = state.get("gripper_positions")
        tcp = np.asarray(state["eef_position"])
        geometry = {}
        if digest != self.geometry_digest or (detailed and not self.geometry_detailed):
            self.packet = None  # A same-capture upgrade from monitor to detailed geometry also changes model inputs.
            cloud = self.tracker.cloud
            self.surfaces = {name: self.tracker.alternate_surfaces[name] if name in self.tracker.alternate_surfaces else
                {**measured_geometry(frame, mask, cloud=cloud, detailed=detailed), "measurement_camera": "fixed"}
                for name, mask in masks.items() if name not in self.tracker.temporary_occlusions}
            self.surface_radii = {}
            for name, measured in self.surfaces.items():
                if measured.get("measurement_camera") == "wrist":
                    if self.wrist_cloud is None:
                        self.wrist_cloud = unproject_depth(self.wrist_frame["depth_m"], validate_capture(self.wrist_frame))
                    measured_points = self.wrist_cloud[self.wrist_masks[name]]
                else:
                    measured_points = cloud[masks[name]]
                measured_points = measured_points[np.isfinite(measured_points).all(axis=1)]
                self.surface_radii[name] = float(np.max(np.linalg.norm(measured_points - tcp, axis=1), initial=0.))
            self.geometry_digest = digest
            self.geometry_detailed = detailed
        for name, mask in masks.items():
            if name in self.tracker.temporary_occlusions:
                self.coupling.pop(name, None)
                values[name + ".visible"] = False
                continue
            measured = self.surfaces[name]
            point = np.asarray(measured["position"])
            visual_motion = self.tracker.visual_motion[name]
            coupled = self.coupling.setdefault(name, VisualMotionCoupling())
            values[name + ".motion_coupled"] = coupled.update(tcp=tcp,
                translation=visual_motion["translation_world_m"], epoch=visual_motion["epoch"],
                closed=state["gripper_command"] == "closed", seconds=float(steps) / CONTROL_HZ,
                orientation=state["eef_quaternion_xyzw"], surface_radius=self.surface_radii[name])
            values[name + ".position"], values[name + ".visible"] = point.tolist(), True
            values.update({f"{name}.{axis}_m": float(point[index]) for index, axis in enumerate("xyz")})
            visible_bounds = np.asarray(measured["bounds"])
            values[name + ".visible_min_z_m"] = float(visible_bounds[0, 2])
            values[name + ".visible_max_z_m"] = float(visible_bounds[1, 2])
            values[name + ".visible_extent_m"] = measured["visible_extent_world_m"]
            values[name + ".depth_valid_ratio"] = float(measured["depth_valid_ratio"])
            geometry[name] = VisibleBounds(bounds_world_m=measured["bounds"], source="rgbd/sam3_surface",
                                           captured_at=now, expires_at=now + 300,
                                           measurements={**{key: value for key, value in measured.items() if key != "bounds"},
                                               "visual_motion": self.tracker.visual_motion[name],
                                               "tracking_quality": self.tracker.tracking_quality.get(name, {}),
                                               "motion_coupling": coupled.measurement})
        self.placement_observations = self.release_tracker.update(
            steps, values, self.placement_relations, self.tracker.visual_motion, geometry)
        goal_values = []
        for index, goal in enumerate(self.scene.goals):
            reference = f"goal_{index}.satisfied"
            value = (True if reference in self.goal_history else
                self.goal_evidence.get(reference) if self.goal_digest == digest else None)
            values[reference] = value
            goal_values.append(value)
        values["task.success"] = True if all(value is True for value in goal_values) else (
            False if any(value is False for value in goal_values) else None)
        facts = {name: SensorFact(value=value, availability="unknown" if value is None else "known",
            source=self.spec.metrics[name].source, captured_at=now, expires_at=now + 300) for name, value in values.items()}
        finished = time.monotonic()
        self.local_timings["geometry_seconds"] += finished - geometry_started
        self.perception_seconds += finished - started
        return SensorSample(episode_id=self.episode, sequence=self.sequence,
            elapsed_seconds=float(steps - self.origin_control_steps) / CONTROL_HZ, captured_at=now,
            expires_at=now + 300, monitor_interval_seconds=1. / CONTROL_HZ, facts=facts, geometry=geometry,
            robot=RobotFeedback(joint_positions=state["joint_positions"], joint_velocities=state.get("joint_velocities"),
                gripper_positions=fingers, gripper_velocities=state.get("gripper_velocities"),
                execution_budget_remaining_seconds=state.get("execution_budget_remaining_seconds")))

    @staticmethod
    def _robot_values(state):
        tcp = np.asarray(state["eef_position"])
        fingers = state.get("gripper_positions")
        return {"robot.tcp_position": state["eef_position"], "robot.tcp_orientation": state["eef_quaternion_xyzw"],
            "robot.gripper_command": state["gripper_command"],
            "robot.gripper_aperture_m": float(np.abs(fingers).sum()) if fingers is not None else None,
            "safety.clear": bool(np.isfinite(state["joint_positions"]).all() and np.isfinite(tcp).all()),
            **finger_contact_values(state.get("finger_contacts"))}

    def read_terminal(self):
        """After official success, refresh robot safety only; do not reacquire objects."""
        self.check_stop()
        return self._encoder_sample(self.motion.get_robot_state())

    def read_motion_feedback(self):
        self.check_stop()
        state = self.motion.get_robot_state()
        if (self.placement_relations and self.release_tracker.previous_command == "closed"
                and state["gripper_command"] == "open"):
            # Record payload and container surfaces at release for the later withdrawal comparison.
            return self.read(detailed=False, state=state)
        self.encoder_monitor_reads += 1
        return self._encoder_sample(state)

    def _encoder_sample(self, state):
        now = self.clock()
        self.sequence += 1
        if self.origin_control_steps is None:
            self.origin_control_steps = state["control_steps"]
        values = self._robot_values(state)
        facts = {name: SensorFact(value=value, availability="unknown" if value is None else "known",
            source=self.spec.metrics[name].source, captured_at=now, expires_at=now + 300)
            for name, value in values.items()}
        return SensorSample(episode_id=self.episode, sequence=self.sequence,
            elapsed_seconds=(state["control_steps"] - self.origin_control_steps) / CONTROL_HZ,
            captured_at=now, expires_at=now + 300, monitor_interval_seconds=1. / CONTROL_HZ, facts=facts,
            robot=RobotFeedback(joint_positions=state["joint_positions"], joint_velocities=state.get("joint_velocities"),
                gripper_positions=state.get("gripper_positions"), gripper_velocities=state.get("gripper_velocities"),
                execution_budget_remaining_seconds=state.get("execution_budget_remaining_seconds")))

    def _fixed_capture(self, steps, *, state=None):
        frame = self.camera_reader()
        self.alternate_fixed_cloud = None
        capture_steps = frame.get("control_steps", frame.get("camera", {}).get("control_steps"))
        if capture_steps is not None and capture_steps != steps:
            raise JevError("Fixed RGB-D capture is not from the same encoder/control tick")
        frame = {**frame, "control_steps": steps}
        self_filter = getattr(self.motion, "robot_self_mask", None)
        if callable(self_filter):
            if self.self_mask_steps != steps:
                state = self.motion.get_robot_state() if state is None else state
                self.self_mask = self_filter(frame, state)
                self.self_mask_steps = steps
                if hasattr(self, "grounding_archive"):
                    _write_json(self.grounding_archive / "encoder-samples" / f"{steps:06d}.json", state)
            if self.self_mask is not None:
                mask = np.asarray(self.self_mask)
                if mask.dtype != bool or mask.shape != frame["rgb"].shape[:2]:
                    raise JevError("Robot-only CAD self-filter is not aligned with the measured RGB-D")
                frame["robot_self_mask"] = mask
        return frame

    def _capture_wrist(self, steps, *, state=None):
        previous = self.wrist_status
        self.wrist_frame = None
        self.wrist_cloud = None
        if self.wrist_reader is None:
            self.wrist_status = "not_configured"
            return self.wrist_status
        try:
            wrist = self.wrist_reader()
            digest = capture_digest(wrist)
            wrist_step = wrist.get("control_steps", wrist.get("camera", {}).get("control_steps"))
            if wrist_step is not None and wrist_step != steps:
                raise ValueError("Wrist capture is not from the same encoder/control tick")
            self_filter = getattr(self.motion, "robot_self_mask", None)
            if callable(self_filter):
                state = self.motion.get_robot_state() if state is None else state
                fingers = state.get("gripper_positions")
                key = (digest, tuple(state["joint_positions"]), None if fingers is None else tuple(fingers))
                if key != self.wrist_self_mask_key:
                    self.wrist_self_mask = self_filter(wrist, state)
                    self.wrist_self_mask_key = key
                mask = self.wrist_self_mask
                if mask is not None:
                    mask = np.asarray(mask)
                    if mask.dtype != bool or mask.shape != wrist["rgb"].shape[:2]:
                        raise ValueError("Wrist robot-only CAD self-filter is not aligned with the measured RGB-D")
                    wrist = {**wrist, "robot_self_mask": mask}
            self.wrist_frame, self.wrist_status = wrist, "available"
            return digest
        except (RuntimeError, ValueError, KeyError) as exc:
            self.wrist_status = "unavailable"
            if previous != self.wrist_status:
                self.emit("waypoint_sensor_wrist_unavailable", "Continue with calibrated fixed RGB-D",
                          {"error_type": type(exc).__name__})
            return self.wrist_status

    def _alternate_observation(self, name, source_cloud, source_rgb, support):
        from jev_robot.waypoint_sensor_multiview import surface_correspondences

        if self.wrist_cloud is None:
            self.wrist_cloud = unproject_depth(self.wrist_frame["depth_m"], validate_capture(self.wrist_frame))
        if self.alternate_fixed_cloud is None:
            self.alternate_fixed_cloud = unproject_depth(self.frame["depth_m"], validate_capture(self.frame))
        for camera, frame, cloud in (("fixed", self.frame, self.alternate_fixed_cloud),
                                     ("wrist", self.wrist_frame, self.wrist_cloud)):
            result = surface_correspondences(source_cloud, source_rgb, support, frame, target_cloud=cloud)
            if result is not None:
                if camera == "wrist":
                    self.wrist_masks[name] = result["mask"]
                return {**result, "camera": camera, "surface_reference": {
                    "points": cloud[result["mask"]], "rgb": frame["rgb"][result["mask"]]}, "geometry": {
                    **measured_geometry(frame, result["mask"], cloud=cloud), "measurement_camera": camera}}
        return None

    def model_inputs(self):
        if self.packet is None:
            started = time.monotonic()
            from jev_robot.waypoint_sensor_multiview import nearby_surface_patches

            captures = [("fixed", self.frame, self.tracker.masks)]
            if self.wrist_frame is not None:
                captures.append(("wrist", self.wrist_frame, self.wrist_masks))
            region_parents = {item.parent_id for item in self.scene.entities
                              if item.measurement_role in {"target_region", "support_surface"}}
            neighborhoods = {item.id: self.surfaces[item.id] for item in self.scene.entities
                if item.id in self.surfaces and item.measurement_role != "interaction_feature"
                and item.id not in region_parents}
            views, images, labels = [], [], []
            local_patches = {}
            for name, frame, masks in captures:
                metadata, pair = view_packet(frame, name, masks=masks)
                views.append(metadata)
                images.extend(pair)
                labels.extend([name + " RGB", name + " metric depth"])
                local_patches[name] = nearby_surface_patches(frame, neighborhoods)
            unresolved = [(f"goal_{index}", self.scene.goals[index].entity_ids)
                          for index in self._eligible_goal_indices()]
            wrist_details = []
            if self.wrist_frame is not None:
                for goal_id, ids in unresolved:
                    relation = self.placement_relations.get(goal_id)
                    if relation is None:
                        continue
                    samples = self.surfaces.get(relation.region, {}).get("surface_samples_world_m", [])
                    detail = wrist_opening_detail(self.wrist_frame, goal_id, ids, samples)
                    if detail is not None:
                        wrist_details.append(detail)
                    if len(wrist_details) == 2:
                        break
            wrist_goal_ids = {item[0]["goal_id"] for item in wrist_details}
            details, detail_images, detail_labels = target_details(
                self.frame, self.tracker.masks, [], entity_groups=[group for group in unresolved
                                                                  if group[0] not in wrist_goal_ids],
                limit=4 - len(wrist_details))
            for metadata, pair, names in wrist_details:
                details.append(metadata)
                detail_images.extend(pair)
                detail_labels.extend(names)
            images.extend(detail_images)
            labels.extend(detail_labels)
            self.packet = {"state": {"views": views, "image_order": labels, "wrist_status": self.wrist_status,
                "jev_image_order": labels,
                "jev_image_scope": "all current views",
                "target_details": details,
                "post_release_placement_observations": self.placement_observations,
                "post_release_verification": self._post_release_verification(),
                "current_local_scene_patches": {
                    "views": local_patches,
                    "source": "current_calibrated_non_robot_RGBD",
                    "scope": "Unassigned measured patches near current visible-surface bounds. "
                             "A neighborhood key is a spatial query, not patch identity or attachment. "
                             "Independent views can expose complementary surfaces; patches are not "
                             "complete support, hidden geometry, contact or free-space certificates."},
                "historical_local_scene_patches": self.scene_patch_memory.observe(
                    episode=self.episode, control_steps=self.capture_control_steps,
                    views=local_patches, captures={name: frame for name, frame, _ in captures},
                    motions=self.tracker.visual_motion,
                    parents={entity.id: entity.parent_id for entity in self.scene.entities},
                    visible_ids=set(self.surfaces) - set(self.tracker.temporary_occlusions)),
                "surface_measurement_cameras": {name: surface.get("measurement_camera", "fixed")
                    for name, surface in self.surfaces.items()},
                "temporarily_occluded_entities": {name: self.tracker.tracking_quality[name]
                    for name in self.tracker.temporary_occlusions},
                "robot_self_filter": {"available": self.self_mask is not None,
                    "source": "isolated_fixed_robot_CAD_and_same_tick_arm_finger_encoders",
                    "excluded_pixels": None if self.self_mask is None else int(self.self_mask.sum()),
                    "depth_match_tolerance_m": .002, "task_scene_model_access": False},
                "observed_goal_events": self.goal_history.copy(),
                "geometry_scope": "measured visible surfaces, not hidden object centers or full collision meshes",
                "geometry_contract": SENSOR_GEOMETRY_CONTRACT.copy(),
                "jev_board": "row-major adjacent RGB/depth pairs; two columns up to six panels, otherwise four; "
                             "each panel aspect-preserved within the 1568-pixel image limit"},
                "images": images, "rgb": image_board(images, labels)}
            if self.wrist_frame is not None and self.capture_robot_state is not None:
                from jev_robot.waypoint_sensor_multiview import surface_correspondences
                from jev_robot.waypoint_sensor_views import wrist_gaze_guidance

                co_moving = {}
                for name, coupling in self.coupling.items():
                    if coupling.result is not True or name not in self.surfaces:
                        continue
                    support = self.wrist_masks.get(name)
                    if support is None and name in self.tracker.masks:
                        match = surface_correspondences(self.tracker.cloud, self.frame["rgb"],
                            self.tracker.masks[name], self.wrist_frame, target_cloud=self.wrist_cloud)
                        support = None if match is None else match["mask"]
                    co_moving[name] = (np.zeros(self.wrist_frame["depth_m"].shape, bool)
                                       if support is None else support)
                self.packet["state"]["planning_only_wrist_gaze"] = wrist_gaze_guidance(
                    self.wrist_frame, self.capture_robot_state, self.surfaces, co_moving_supports=co_moving)
            elapsed = time.monotonic() - started
            self.local_timings["model_inputs_seconds"] += elapsed
            self.perception_seconds += elapsed
        return self.packet

    def _eligible_goal_indices(self):
        return [index for index, goal in enumerate(self.scene.goals)
                if f"goal_{index}.satisfied" not in self.goal_history and all(
                    f"goal_{previous}.satisfied" in self.goal_history
                    and self.goal_history[f"goal_{previous}.satisfied"]["control_steps"] < self.capture_control_steps
                    for previous in goal.after)]

    def _post_release_checks(self):
        releases = {goal_id: release for goal_id, release in self.placement_observations.items()
                    if goal_id in self.ordered_closure_predecessors and goal_id + ".satisfied" not in self.goal_history}
        if not releases:
            return {}
        view = (None if self.wrist_frame is None else
                validate_capture(self.wrist_frame).camera_to_world)
        checks = {}
        for goal_id, release in releases.items():
            step = release.get("open_command_observed_at_control_step")
            review = self.placement_view_reviews.get(goal_id)
            if review is None or review.release_step != step:
                review = PostReleaseViewReview(step)
            checks[goal_id] = release, view, review
        return checks

    def _post_release_verification(self):
        result = {}
        for goal_id, (release, _, review) in self._post_release_checks().items():
            if not withdrew_after_release(release):
                result[goal_id] = "withdraw_without_touching_payload"
            elif review.tried_views and not review.confirmed_miss:
                result[goal_id] = "different_view_before_payload_correction"
        return result

    def evidence_questions(self):
        if self.goal_digest == self.frame_digest:
            return {}
        self.request_digest = self.frame_digest
        self.request_control_steps = self.capture_control_steps
        self.request_placement_checks = self._post_release_checks()
        self.request_goal_indices = []
        for index in self._eligible_goal_indices():
            check = self.request_placement_checks.get(f"goal_{index}")
            if check is not None and check[1] is not None:
                release, view, review = check
                if not withdrew_after_release(release):
                    continue
                if not review.confirmed_miss and not review.new_view(view):
                    continue
            self.request_goal_indices.append(index)
        return {name: question for name, question in goal_questions(self.scene.goals,
                    entities=self.spec.entities, placement_relations=self.placement_relations,
                    hinged_closures=self.hinged_closures,
                    placement_handoffs=self.ordered_closure_predecessors, task_instruction=self.spec.instruction).items()
                if int(name.removeprefix("sensor_goal_")) in self.request_goal_indices}

    def apply_evidence(self, answers):
        expected = {f"sensor_goal_{index}" for index in self.request_goal_indices}
        if set(answers) != expected:
            raise ValueError("Visual evidence must answer exactly the currently eligible goals")
        observed, deferred_negatives = {}, {}
        reviews = self.placement_view_reviews.copy()
        for index in self.request_goal_indices:
            reference = f"goal_{index}.satisfied"
            answer = answers[f"sensor_goal_{index}"]
            choice, probabilities = answer.get("choice"), answer.get("probabilities", {})
            if (set(probabilities) != {"satisfied", "not_satisfied", "unknown"}
                    or any(type(value) not in {float, int} or not np.isfinite(value) or not 0 <= value <= 1
                           for value in probabilities.values())
                    or not np.isclose(sum(probabilities.values()), 1., atol=GOAL_DISTRIBUTION_TOLERANCE)):
                raise ValueError("Invalid visual-goal probability distribution")
            if choice not in probabilities:
                raise ValueError("Invalid visual-goal choice")
            observed[reference] = choice == "satisfied" if choice != "unknown" else None
            goal_id = f"goal_{index}"
            check = self.request_placement_checks.get(goal_id)
            if check is None or choice == "satisfied":
                continue
            release, view, review = check
            strong_negative = (choice == "not_satisfied"
                and probabilities[choice] - max(probabilities["satisfied"], probabilities["unknown"])
                    >= POST_RELEASE_NEGATIVE_MARGIN)
            if choice == "not_satisfied" and not withdrew_after_release(release):
                deferred_negatives[reference] = "awaiting_withdrawal"
            elif choice == "not_satisfied" and not strong_negative:
                deferred_negatives[reference] = "ambiguous_after_withdrawal"
            elif strong_negative and view is not None and not review.confirmed_miss and (
                    not review.tried_views or not review.new_view(view)):
                deferred_negatives[reference] = "requires_distinct_view_after_withdrawal"
            if (view is not None and withdrew_after_release(release) and not review.confirmed_miss
                    and review.new_view(view)):
                reviews[goal_id] = PostReleaseViewReview(review.release_step, (*review.tried_views, view.copy()),
                    strong_negative and reference not in deferred_negatives)
            if reference in deferred_negatives:
                observed[reference] = None
        evidence, events = {}, {}
        for index, goal in enumerate(self.scene.goals):
            reference = f"goal_{index}.satisfied"
            if reference in self.goal_history:
                continue
            predecessors_observed = all(
                f"goal_{previous}.satisfied" in self.goal_history
                and self.goal_history[f"goal_{previous}.satisfied"]["control_steps"] < self.request_control_steps
                for previous in goal.after)
            value = observed.get(reference)
            evidence[reference] = value if predecessors_observed or value is not True else None
            if goal.temporal == "achieved_once" and evidence[reference] is True:
                events[reference] = {"control_steps": self.request_control_steps,
                    "capture_sha256": self.request_digest, "captured_at": self.clock(),
                    "source": "sensor_verifier/recorded_visual_event",
                    "judgment": answers[f"sensor_goal_{index}"]}
        # Commit only after every distribution validates. Ordering cannot be
        # manufactured by repeated judgments of the same physical frame.
        self.goal_evidence = evidence
        # Current verdicts feed observation facts, but do not appear in the image
        # packet. Only new goal events (including crop eligibility) and changed
        # post-release reviews require rebuilding it for the same capture.
        if events or any(review is not self.placement_view_reviews.get(key) for key, review in reviews.items()):
            self.packet = None
        self.goal_history.update(events)
        self.placement_view_reviews = reviews
        self.goal_digest = self.request_digest
        self.emit("waypoint_sensor_visual_evidence", "Image judgments, not simulator success predicates",
                  {"answers": {name: value for name, value in answers.items() if name.startswith("sensor_goal_")},
                   "new_observed_events": events,
                   "deferred_post_release_negatives": deferred_negatives,
                   "evidence_kind": "visual_model_judgment_not_official_truth"})

    def perception_summary(self):
        summary = self.grounder.summary() if self.grounder is not None else {"calls": 0}
        return {**summary, "requests": getattr(self.grounder, "requests", summary.get("calls", 0)),
                "total_seconds": self.grounding_seconds, "local_perception_seconds": self.perception_seconds,
                "local_timings": self.local_timings.copy(),
                "observation_reads": self.observation_reads + self.encoder_monitor_reads,
                "monitor_reads": self.monitor_reads + self.encoder_monitor_reads,
                "visual_monitor_reads": self.monitor_reads, "encoder_monitor_reads": self.encoder_monitor_reads,
                "sam_calls": self.tracker.segmentation_calls, "sam_seconds": self.tracker.segmentation_seconds,
                "sam_refresh_deferrals": self.tracker.refresh_deferrals,
                "sam_resegmentations": self.tracker.resegmentations,
                "segmentation_policy": "registration_tracking_loss_or_explicit_snapshot; no periodic SAM"}

    def set_contact_profile(self, reference):
        if reference is not None:
            raise JevError("This RGB-D harness has no tactile target association or contact permission profiles")

    def execute_motion(self, motion):
        if (self.capture_robot_state is not None
                and motion.target[2] < self.capture_robot_state["eef_position"][2] - .002):
            self._record_palm_descent([{"position": motion.target, "position_mask": [True] * 3,
                "position_basis": np.eye(3), "orientation": motion.orientation, "orientation_constrained": True}],
                stage="execution")
        return self.motion.execute(motion)

    def preview_path(self, poses, *, sample_ik=True, **kwargs):
        advisory = self._record_palm_descent(poses, stage="preflight")
        preview = getattr(self.motion, "preview_path", None)
        result = preview(poses, **kwargs) if sample_ik and preview is not None else None
        if advisory is not None:
            return {**(result or {}), "palm_descent_advisory": advisory}
        return result

    def preview_transit_path(self, poses):
        return self.preview_path(poses, sample_ik=self.preview_transit_ik)

    def scene_points(self, bounds_world_m, payload_id):
        """Sample external surfaces inside the requested box from the current fixed camera."""
        cloud = self.tracker.cloud
        robot_mask = None if self.frame is None else self.frame.get("robot_self_mask")
        if cloud is None or robot_mask is None:
            return None
        low, high = bounds_world_m
        sparse = cloud[::4, ::4]
        excluded = maximum_filter(robot_mask, size=3)
        payload_mask = self.tracker.masks.get(payload_id)
        keep = ~excluded[::4, ::4] & ((sparse >= low) & (sparse <= high)).all(axis=2)
        if payload_mask is None:
            return sparse[keep]
        keep &= ~payload_mask[::4, ::4]
        points = sparse[keep]
        reference = cloud[payload_mask & ~excluded]
        reference = reference[np.isfinite(reference).all(axis=1)]
        if not len(reference) or not len(points):
            return points
        # Compare measured depths so a mask's edge does not hide an obstacle behind the payload.
        separate = ~np.isfinite(cKDTree(reference).query(points, distance_upper_bound=PALM_PAYLOAD_EDGE_M)[0])
        for name, mask in self.tracker.masks.items():
            if name != payload_id:
                separate |= mask[::4, ::4][keep]
        return points[separate]

    def preview_sliding_path(self, poses):
        cloud = self.tracker.cloud
        mask = None if self.frame is None else self.frame.get("robot_self_mask")
        if cloud is None or mask is None:
            return self.preview_path(poses)
        return self.preview_path(poses, observed_arm_points=cloud[~maximum_filter(mask, size=3)])

    def _record_palm_descent(self, poses, *, stage):
        emit = getattr(self, "emit", None)
        if emit is None or self.frame is None or self.capture_robot_state is None or self.spec is None:
            return
        profile = self.spec.tool.get("geometry", {}).get("profile")
        carried, separate = self._palm_surface_masks()
        conflict = first_observed_palm_descent(self.tracker.cloud, self.frame.get("robot_self_mask"),
            profile, self.capture_robot_state, poses, carried_mask=carried, separate_mask=separate)
        if conflict is not None:
            advisory = {**conflict, "stage": stage, "blocking": False}
            emit("waypoint_palm_descent_diagnostic", "Observed RGB-D surface overlaps the descending palm (advisory)", advisory)
            return advisory

    def _palm_surface_masks(self):
        state = self.capture_robot_state
        if (state.get("gripper_command") != "closed"
                or finger_contact_values(state.get("finger_contacts")).get("robot.bilateral_contact") is not True):
            return None, None
        seconds = state["control_steps"] / CONTROL_HZ
        carried = {}
        for name, coupling in self.coupling.items():
            entity = self.tracker.scene_entities.get(name)
            if (entity is None or entity.measurement_role not in {"body", "interaction_feature"}
                    or name not in self.tracker.masks or name in self.tracker.temporary_occlusions):
                continue
            # A brief rotation makes translation comparison ambiguous, not negative.
            confirmed = coupling.last_confirmed_seconds
            if coupling.result is True or (coupling.result is None and confirmed is not None
                    and seconds - confirmed <= coupling.window_seconds):
                carried[name] = self.tracker.masks[name]
        if not carried:
            return None, None
        separate = [mask for name, mask in self.tracker.masks.items()
                    if name not in carried and name not in self.tracker.temporary_occlusions
                    and self.tracker.scene_entities[name].parent_id not in carried]
        separate_mask = np.logical_or.reduce(separate) if separate else None
        return np.logical_or.reduce(tuple(carried.values())), separate_mask

    def visibility_diagnostics(self, references, state):
        """Optional view prediction; never used to admit or reject motion."""
        diagnostics = []
        static = {name: mask for name, mask in self.tracker.masks.items()
                  if name not in self.tracker.temporary_occlusions
                  and not self.coupling.get(name, VisualMotionCoupling()).result}
        for index, joints in enumerate(references):
            self.check_stop()
            prediction = self.motion.self_filter.predicted_depth(
                self.frame["calibration"], joints, state["gripper_positions"])
            occluded = np.isfinite(prediction) & (prediction < self.frame["depth_m"] - .002)
            for name, mask in static.items():
                entity = self.tracker.scene_entities.get(name)
                parent_mask = (None if entity is None else
                               self.tracker.masks.get(entity.parent_id))
                if (int(mask.sum()) < 30 and entity is not None
                        and entity.measurement_role == "interaction_feature"
                        and parent_mask is not None
                        and int(parent_mask.sum()) >= 30
                        and self.coupling.get(entity.parent_id, VisualMotionCoupling()).result):
                    # A co-moving parent remains the measured identity anchor while
                    # the hand can transiently hide its interaction feature. The
                    # feature tracker will reacquire it from current RGB-D; do not
                    # turn an already empty feature mask into a permanent path gate.
                    continue
                remaining = int((mask & ~occluded).sum())
                if remaining < 30:
                    wrist = self._predicted_wrist_visibility(name, mask, joints, state)
                    if wrist.get("predicted_visible_pixels", 0) >= 30:
                        continue
                    diagnose = getattr(self.motion.self_filter, "occlusion_parts", None)
                    parts = {} if diagnose is None else {"occluding_robot_parts":
                        diagnose(self.frame, joints, state["gripper_positions"], mask)}
                    diagnostics.append({"kind": "predicted_robot_self_occlusion", "entity_id": name,
                            "current_visible_pixels": int(mask.sum()), "predicted_visible_pixels": remaining,
                            "minimum_required_pixels": 30, "trajectory_control_tick": index + 1,
                            "candidate_joint_positions_rad": np.asarray(joints).tolist(),
                            "wrist_visibility": wrist,
                            **parts,
                            "source": "current_RGBD_surface_and_fixed_robot_CAD_encoder_trajectory",
                            "physics_advanced": False,
                            "scope": "optional visibility diagnostic; does not restrict motion"})
        return diagnostics

    def _predicted_wrist_visibility(self, name, mask, joints, state):
        from jev_robot.waypoint_sensor_multiview import predicted_visible_pixels, wrist_calibration_at_pose

        wrist = getattr(self, "wrist_frame", None)
        forward = getattr(getattr(getattr(self.motion, "driver", None), "ik", None), "forward", None)
        if wrist is None or forward is None:
            return {"status": "unavailable", "predicted_visible_pixels": 0}
        if self.capture_control_steps != state["control_steps"]:
            raise JevError("Wrist visibility admission requires the current encoder/control tick")
        if self.wrist_cloud is None:
            self.wrist_cloud = unproject_depth(wrist["depth_m"], validate_capture(wrist))
        if mask.sum() >= 30:
            points = self.tracker.cloud[mask]
        else:
            wrist_mask = self.wrist_masks.get(name)
            if wrist_mask is None:
                return {"status": "no_current_measured_surface", "predicted_visible_pixels": 0}
            points = self.wrist_cloud[wrist_mask]
        calibration = wrist_calibration_at_pose(wrist, state, *forward(joints))
        robot_depth = self.motion.self_filter.predicted_depth(
            calibration.to_dict(), joints, state["gripper_positions"])
        scene = np.concatenate((self.tracker.cloud.reshape(-1, 3), self.wrist_cloud.reshape(-1, 3)))
        pixels = predicted_visible_pixels(points, scene, calibration, robot_depth)
        return {"status": "predicted_from_current_measured_surfaces", "predicted_visible_pixels": pixels,
            "source": "current_RGBD_and_encoder_FK_hand_eye_calibration_and_robot_CAD",
            "requires_live_RGBD_correspondences_during_execution": True, "task_scene_truth_access": False}

    def hold(self, reason):
        # The simulation has no background stepper; do not release, retreat or
        # initialize a pose. A hardware adapter must implement its own safe hold.
        self.motion.last_target = np.asarray(self.motion.get_robot_state()["joint_positions"])

    def read_camera(self):
        return self.camera_reader()

    def waypoint_visual_capture(self):
        """Return the latest same-capture RGB and tracked masks for display only."""
        if self.frame is None or not self.tracker.masks:
            return None
        return {
            "frame": {**self.frame, "rgb": np.array(self.frame["rgb"], copy=True)},
            "masks": {name: np.array(mask, copy=True) for name, mask in self.tracker.masks.items()},
        }

    def close(self):
        if self.grounder is not None:
            self.grounder.close()
        if callable(getattr(self.motion, "close_self_filter", None)):
            self.motion.close_self_filter()
