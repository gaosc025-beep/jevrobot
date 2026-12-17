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
from collections import Counter, defaultdict, deque
from functools import cached_property
from typing import Annotated, Literal

import numpy as np
from pydantic import Field, ValidationError, model_validator
from scipy.ndimage import maximum_filter
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from cap_policy.agents.agent_client import MODEL_REQUEST_ATTEMPTS
from cap_policy.robotics.perception import unproject_depth
from cap_policy.runtime.runtime_support import CONTROL_HZ, _jsonable, _write_json
from jev_robot.client import JevError
from jev_robot.understanding import TaskInterpreter
from jev_robot.waypoint_context import match_pickup_description
from jev_robot.waypoint_schema import ARM_SELECTION, ObservationRequest, StrictModel
from jev_robot.waypoint_sensor_placement import (
    MEASUREMENT_TOLERANCE_M, POST_RELEASE_NEGATIVE_MARGIN, PlacementReleaseEvidence, PostReleaseViewReview,
    visible_placement_gap, withdrew_after_release,
)
from jev_robot.waypoint_sensor_prompts import (
    GOAL_DISTRIBUTION_TOLERANCE, SCENE_CORRECTION_SYSTEM, SCENE_SYSTEM, goal_questions,
)
from jev_robot.waypoint_sensor_views import (
    capture_digest, goal_details, image_board, projected_depth_support, validate_capture, view_packet,
)
from jev_robot.waypoint_sensor_geometry import (
    coherent_depth_mask, mask_window, measured_surface_planes, points_in_bounds, spatial_surface_samples,
    tracked_depth_support,
)
from jev_robot.waypoint_sensor_tool import (
    PALM_PAYLOAD_EDGE_M, panda_hand_overlap, panda_pickup_self_mask, pickup_segments, pickup_target, robolab_pickup_conflict,
)
from jev_robot.waypoint_sensor_pickup import checked_pickup_routes, pickup_context, pickup_depth_floor, pickup_obstacles
from jev_robot.waypoint_sensor_mug import mug_goal
from jev_robot.waypoint_sensors import (
    RobotFeedback,
    SensorFact,
    SensorSample,
    VisibleBounds,
)
from jev_robot.waypoint_skills import closure_goals, hinged_closure_target
from jev_robot.waypoint_task import Entity, Metric, TaskSpec, container_placement_relations
from jev_robot.waypoint_tactile import (
    FINGER_CONTACT_METRICS, FINGER_CONTACT_SEMANTICS, FINGER_CONTACT_SOURCE, finger_contact_values,
)
from skillfactory.tools.segmentation import ToolError, validate_box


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

    @cached_property
    def planning_entities(self):
        """Goal surfaces and their mechanical references need detailed geometry."""
        names = {name for goal in self.goals for name in goal.entity_ids}
        parents = {item.id: item.parent_id for item in self.entities}
        for name in tuple(names):
            while parent := parents[name]:
                names.add(parent)
                name = parent
        return names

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
    calibration = validate_capture(frame)
    depth = np.asarray(frame["depth_m"])
    mask = np.asarray(mask)
    if mask.dtype != bool or depth.shape != mask.shape:
        raise JevError("RGB, segmentation and depth must come from the same aligned capture")
    if cloud is None:
        cloud = unproject_depth(depth, calibration)
    return _measure_surface(depth, cloud, mask, calibration, detailed)


def _measure_surface(depth, cloud, mask, calibration, detailed):
    window = mask_window(mask)
    mask, depth, cloud = mask[window], depth[window], cloud[window]
    valid = mask & (depth > calibration.near_m) & (depth < calibration.far_m)
    valid, quality = coherent_depth_mask(valid, cloud)
    return _surface_stats(cloud, valid, cloud[valid], window, int(np.count_nonzero(mask)), quality, detailed)


def _surface_stats(cloud, valid, points, window, mask_pixels, quality, detailed):
    """Use one filtered support for measurement, quality and visible geometry."""
    if len(points) < 30:
        raise JevError("Visual target has fewer than 30 valid aligned depth pixels")
    low, position, high = np.percentile(points, [2, 50, 98], axis=0)
    result = {
        "position": position.tolist(),
        "bounds": [low.tolist(), high.tolist()],
        "coordinate_frame": "world",
        "mask_pixels": mask_pixels,
        "depth_points": int(len(points)),
        "depth_valid_ratio": len(points) / mask_pixels,
        "mask_box_xyxy_pixels": [window[1].start, window[0].start, window[1].stop, window[0].stop],
        "visible_extent_world_m": (high - low).tolist(),
        "depth_filter": quality,
        "geometry_detail": "planning" if detailed else "control_monitor",
    }
    if not detailed:
        return result
    eigenvalues, axes = np.linalg.eigh(np.cov(points, rowvar=False, ddof=0))
    return {**result,
        "surface_samples_world_m": spatial_surface_samples(points).tolist(),
        "surface_planes": measured_surface_planes(valid, cloud),
        "visible_principal_axes_world": axes.T.tolist(),
        "visible_axis_variances_m2": np.maximum(eigenvalues, 0.).tolist(),
    }


def _mask_iou(left, right):
    intersection = np.count_nonzero(left & right)
    return intersection / np.count_nonzero(left | right) if intersection else 0.


def _surface_matches(previous, previous_rgb, current, current_rgb):
    """Match measured 3-D points for motion evidence, never for mask propagation."""
    if min(len(previous), len(current)) < 30:
        return previous[:0], current[:0]

    def sample(points, colors):
        take = np.linspace(0, len(points) - 1, min(1536, len(points)), dtype=int)
        return points[take], colors[take].astype(float) * (.01 / 35)

    previous, colors_before = sample(previous, previous_rgb)
    current, colors_now = sample(current, current_rgb)
    old_features, new_features = np.c_[previous, colors_before], np.c_[current, colors_now]
    old_tree, new_tree = cKDTree(old_features), cKDTree(new_features)
    best_before, best_now, best_cost = previous[:0], current[:0], np.inf
    # Try stationary alignment first; a centroid can move when a mask is partially occluded.
    for translated in (False, True):
        if translated and best_cost <= .001:
            break
        shift = np.median(current, axis=0) - np.median(previous, axis=0) if translated else np.zeros(3)
        if translated and not shift.any():
            break
        offset = np.r_[shift, [0.] * 3]
        distances, nearest = new_tree.query(old_features + offset, distance_upper_bound=.01)
        _, reverse = old_tree.query(new_features - offset, distance_upper_bound=.01)
        source = np.flatnonzero(np.isfinite(distances))
        source = source[reverse[nearest[source]] == source]
        if len(source) < max(30, .2 * min(len(previous), len(current))):
            continue
        # Mutual matches enforce unique support in both captures. Penalize missing
        # support and prefer stationary alignment for nearly indistinguishable fits.
        cost = float(np.median(distances[source])) + .01 * (
            1 - len(source) / min(len(previous), len(current))) + .001 * bool(shift.any())
        if cost < best_cost:
            best_before, best_now, best_cost = previous[source], current[nearest[source]], cost
    return best_before, best_now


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
                         "to exactly one SAM3.1 mask after text and localized box segmentation")
        self.masks = {}
        self.details = {"kind": "unresolved_interaction_feature", "entity_id": entity.id,
                        "semantic_label": entity.semantic_label, "box_xyxy_pixels": box,
                        "segmentation_attempts": attempts}


class SceneEntityMaskUnresolved(SceneMaskRegistrationError):
    def __init__(self, entity, box, attempts):
        last = attempts[-1]
        super().__init__(f"Visual entity {entity.id} ({entity.description}) did not resolve to exactly one "
                         f"SAM3.1 mask: {last['localized_candidate_count']} localized candidates from "
                         f"{last['instance_count']} masks after {last['prompt_type']} segmentation")
        self.masks = {}
        self.details = {"kind": "unresolved_visual_entity", "entity_id": entity.id,
                        "semantic_label": entity.semantic_label, "measurement_role": entity.measurement_role,
                        "box_xyxy_pixels": box, "segmentation_attempts": attempts}


def _localized_masks(instances, shape, box):
    candidates = []
    for instance in instances:
        candidate = np.asarray(instance.get("mask"))
        if candidate.dtype != bool or candidate.shape != shape:
            continue
        rows, columns = np.nonzero(candidate)
        if len(rows) < 30:
            continue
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
    """Fixed-camera SAM3.1 video masks with independent RGB-D measurements."""

    def __init__(self):
        self.rgb = None
        self.masks = {}
        self.support_masks = {}
        self.depth = None
        self.calibration = None
        self.visual_motion = {}
        self.tracking_quality = {}
        self.segmentation_calls = 0
        self.segmentation_seconds = 0.
        self.tracking_frames = 0
        self.stage_seconds = Counter()
        self.session = None
        self.tracking_error = None
        self.predictions = {}
        self.alternate_surfaces = {}
        self.scene_entities = {}
        self.world_rays = None
        self.robot_self_mask = None
        self.surface_memories = {}
        self.temporary_occlusions = {}
        self.registration_recoveries = []

    def _remember_surface(self, name, points, colors):
        if len(points) < 30:
            return
        take = np.linspace(0, len(points) - 1, min(4096, len(points)), dtype=int)
        self.surface_memories[name] = (points[take].astype(np.float32), colors[take].copy())

    @staticmethod
    def _fixed_cloud(depth, calibration, world_rays):
        usable = (depth > calibration.near_m) & (depth < calibration.far_m)
        return world_rays * np.where(usable, depth, np.nan)[..., None] + calibration.camera_to_world[:3, 3]

    @cached_property
    def cloud(self):
        if self.depth is not None:
            return self._fixed_cloud(self.depth, self.calibration, self.world_rays)
        return None

    def surface_window(self, mask):
        window = mask_window(mask)
        cloud = self._fixed_cloud(self.depth[window], self.calibration, self.world_rays[window])
        return window, cloud

    def close(self):
        if self.session is not None:
            self.session.close()
            self.session = None

    def _entity_depth(self, name):
        depth = 0
        entity = self.scene_entities.get(name)
        while entity is not None and entity.parent_id is not None:
            depth += 1
            entity = self.scene_entities.get(entity.parent_id)
        return depth

    @staticmethod
    def _correspondence_transform(previous, current):
        # This constrains measured surface pairs; it is not a hidden object pose.
        if len(previous) < 30:
            return None
        required = max(30, .6 * len(previous))
        for _ in range(3):
            origin, target = previous.mean(axis=0), current.mean(axis=0)
            centered, target_centered = previous - origin, current - target
            if min(np.linalg.svd(points, compute_uv=False)[1]
                   for points in (centered, target_centered)) <= 1e-6:
                return None
            rotation = Rotation.align_vectors(target_centered, centered)[0].as_matrix()
            translation = target - rotation @ origin
            residual = np.linalg.norm(previous @ rotation.T + translation - current, axis=1)
            valid = residual <= .01
            if valid.all():
                return rotation, translation, previous, current
            if valid.sum() < required:
                return None
            previous, current = previous[valid], current[valid]
        return None

    def _temporary_feature_occlusion(self, name, steps, masks, alternate_surfaces):
        entity = self.scene_entities.get(name)
        parent = None if entity is None else self.scene_entities.get(entity.parent_id)
        if (steps is None or entity is None or entity.measurement_role != "interaction_feature"
                or parent is None or parent.measurement_role != "body"
                or name not in self.surface_memories):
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

    def _segment(self, frame, skills, prompt, *, semantic=False, crop=None, cache):
        key = ("text", prompt) if semantic else ("box", tuple(prompt), crop)
        if key not in cache:
            started = time.monotonic()
            self.segmentation_calls += 1
            try:
                method = skills.segment_object_text if semantic else skills.segment_object
                cache[key] = method(frame, prompt)["instances"]
            finally:
                self.segmentation_seconds += time.monotonic() - started
        return cache[key]

    def _segment_region_crop(self, frame, skills, box, cache):
        height, width = frame["rgb"].shape[:2]
        left, top, right, bottom = box
        padding = .5 * max(right - left, bottom - top)
        x0, y0 = max(0, int(np.floor(left - padding))), max(0, int(np.floor(top - padding)))
        x1, y1 = min(width, int(np.ceil(right + padding))), min(height, int(np.ceil(bottom + padding)))
        crop = (x0, y0, x1, y1)
        if crop == (0, 0, width, height):
            return [], None
        local_box = [left - x0, top - y0, right - x0, bottom - y0]
        crop_frame = {"rgb": frame["rgb"][y0:y1, x0:x1].copy(),
                      "camera": {"name": frame.get("camera", {}).get("name", "fixed"),
                                 "crop_xyxy_pixels": list(crop)}}
        instances = self._segment(crop_frame, skills, local_box, crop=crop, cache=cache)
        candidates = _localized_masks(instances, (y1 - y0, x1 - x0), local_box)
        attempt = {"prompt_type": "cropped_box", "instance_count": len(instances),
                   "localized_candidate_count": len(candidates), "crop_xyxy_pixels": list(crop)}
        return [np.pad(mask, ((y0, height - y1), (x0, width - x1))) for mask in candidates], attempt

    def initialize(self, frame, scene, skills):
        if not callable(getattr(skills, "segment_object", None)):
            raise JevError("Sensor waypoint requires the configured SAM3.1 box-segmentation skill")
        height, width = frame["rgb"].shape[:2]
        calibration = validate_capture(frame)
        depth = np.asarray(frame["depth_m"])
        rows, columns = np.indices(depth.shape, dtype=float)
        rays = np.stack((columns + .5, rows + .5, np.ones_like(rows)), axis=-1)
        world_rays = rays @ np.linalg.inv(calibration.intrinsics).T @ calibration.camera_to_world[:3, :3].T
        cloud = self._fixed_cloud(depth, calibration, world_rays)
        masks = {}
        support = {}
        segmentations = {}
        self.registration_recoveries = []
        entities = {entity.id: entity for entity in scene.entities}
        for entity in scene.entities:
            box = [edge * scale for edge, scale in zip(entity.box_xyxy, (width, height, width, height))]
            semantic = entity.measurement_role == "interaction_feature" and entity.semantic_label
            if semantic and callable(getattr(skills, "segment_object_text", None)):
                instances = self._segment(frame, skills, entity.semantic_label, semantic=True, cache=segmentations)
                candidates = _localized_masks(instances, (height, width), box)
                if len(candidates) != 1:
                    attempts = [{"prompt_type": "text", "instance_count": len(instances),
                                 "localized_candidate_count": len(candidates)}]
                    # The feature was independently registered from RGB, not inferred from this mask.
                    instances = self._segment(frame, skills, box, cache=segmentations)
                    candidates = _localized_masks(instances, (height, width), box)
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
                candidates = _localized_masks(instances, (height, width), box)
                if len(instances) != 1 or len(candidates) != 1:
                    attempts = [{"prompt_type": "box", "instance_count": len(instances),
                                 "localized_candidate_count": len(candidates)}]
                    candidates = []
                    if entity.measurement_role == "target_region":
                        candidates, attempt = self._segment_region_crop(frame, skills, box, segmentations)
                        if attempt is not None:
                            attempts.append(attempt)
                    if len(candidates) != 1:
                        raise SceneEntityMaskUnresolved(entity, box, attempts)
                    self.registration_recoveries.append({"entity_id": entity.id,
                        "semantic_label": entity.semantic_label, "box_xyxy_pixels": box,
                        "segmentation_attempts": attempts, "source": "rgb_localized_sam3_crop"})
                mask = candidates[0]
            if frame.get("robot_self_mask") is not None:
                mask = mask & ~frame["robot_self_mask"]
                if mask.sum() < 30:
                    raise JevError("Registered target has insufficient visible non-robot surface: " + entity.id)
            mask, support[entity.id] = tracked_depth_support(mask, cloud)
            if support[entity.id]["visible_pixels"] < 30:
                raise JevError("Visual target has fewer than 30 valid aligned depth pixels")
            for previous_id, previous in masks.items():
                if (_mask_iou(mask, previous) > .5 and not _distinct_parent_part_masks(
                        entity.id, mask, previous_id, previous, entities)):
                    raise SceneMaskConflict({previous_id: previous, entity.id: mask})
            masks[entity.id] = mask
        self.close()
        start = getattr(skills, "start_video_tracking", None)
        if masks and callable(start):
            try:
                self.session = start(frame["rgb"], masks)
            except (ToolError, ValueError) as exc:
                raise JevError(f"Cannot initialize SAM3.1 video tracking: {exc}") from exc
        self.tracking_error = None
        self.rgb, self.masks = np.array(frame["rgb"], copy=True), masks
        self.predictions = {name: {"mask": mask, "score": None} for name, mask in masks.items()}
        self.support_masks = dict(masks)
        self.cloud, self.depth = cloud, depth.copy()
        self.calibration = calibration
        self.world_rays = world_rays
        self.robot_self_mask = frame.get("robot_self_mask")
        if self.robot_self_mask is not None:
            self.robot_self_mask = self.robot_self_mask.copy()
        self.tracking_quality = {name: {
            "source": "rgbd/sam31_registration",
            **support[name],
            "motion_reference_continuous": False,
            "keyframe_initialized": True,
            "keyframe_refreshed": False,
        } for name in masks}
        self.visual_motion = {name: {"epoch": 0, "translation_world_m": [0., 0., 0.],
            "rotation_world_from_reference": np.eye(3).tolist(),
            "source": "rgbd/calibrated_surface_correspondences",
            "semantics": "accumulated median matched-surface displacement, not object pose"}
            for name in masks}
        self.scene_entities = entities
        self.surface_memories.clear()
        self.temporary_occlusions.clear()
        self.alternate_surfaces.clear()
        for name, mask in masks.items():
            self._remember_surface(name, cloud[mask], self.rgb[mask])

    def update(self, frame, skills, *, alternate=None, on_hand=None):
        rgb, depth = np.asarray(frame["rgb"]), np.asarray(frame["depth_m"])
        if self.rgb is None or rgb.shape != self.rgb.shape:
            raise JevError("Visual tracker has no compatible SAM3.1 registration")
        if self.tracking_error is not None:
            raise JevError(self.tracking_error)
        calibration = validate_capture(frame)
        if (not np.array_equal(calibration.intrinsics, self.calibration.intrinsics)
                or not np.array_equal(calibration.camera_to_world, self.calibration.camera_to_world)
                or calibration.near_m != self.calibration.near_m or calibration.far_m != self.calibration.far_m):
            raise JevError("Fixed-camera calibration changed; visual registration must be renewed")
        robot_mask = frame.get("robot_self_mask")
        same_rgb = np.array_equal(rgb, self.rgb)
        same_frame = (same_rgb and np.array_equal(depth, self.depth, equal_nan=True)
                      and np.array_equal(robot_mask, self.robot_self_mask))
        if same_frame and not (self.alternate_surfaces or self.temporary_occlusions):
            return self.masks

        if not same_rgb and self.masks:
            if self.session is None:
                raise JevError("SAM3.1 video tracking requires a live session from scene registration")
            started = time.monotonic()
            try:
                self.predictions = self.session.update(rgb)
            except (ToolError, ValueError) as exc:
                self.close()
                self.tracking_error = f"SAM3.1 video tracking unavailable; re-register the scene: {exc}"
                raise JevError(self.tracking_error) from exc
            finally:
                self.stage_seconds["sam_video"] += time.monotonic() - started
            self.tracking_frames += 1

        empty = np.zeros(depth.shape, dtype=bool)
        non_robot = ~robot_mask if robot_mask is not None else True
        steps = frame.get("control_steps")
        masks, alternate_surfaces, transforms = {}, {}, {}
        for name in sorted(self.masks, key=self._entity_depth):
            prediction = self.predictions.get(name)
            candidate = empty if prediction is None else prediction["mask"] & non_robot
            started = time.monotonic()
            window = mask_window(candidate)
            cloud = self._fixed_cloud(depth[window], calibration, self.world_rays[window])
            local_valid, support = tracked_depth_support(candidate[window], cloud)
            valid = empty.copy()
            valid[window] = local_valid
            self.stage_seconds["depth_filter"] += time.monotonic() - started
            pixels, depth_filter = support["visible_pixels"], support["depth_filter"]
            quality = {"source": "rgbd/sam31_video_tracking", "measurement_camera": "fixed",
                "sam31_presence_score": None if prediction is None else prediction["score"],
                "sam31_frame_index": None if self.session is None else self.session.frame_index,
                **support,
                "motion_reference_continuous": False, "matched_pixels": 0,
                "keyframe_refreshed": False, "old_coordinates_used_as_current_measurement": False}
            reason = None
            if prediction is None:
                reason = "no_current_sam31_mask"
            elif pixels < 30:
                reason = "insufficient_current_depth_support"
            elif depth_filter["status"] == "fragmented_unresolved" and not depth_filter["substantial_components"]:
                reason = "fragmented_current_depth_support"
            else:
                for other_name, other in masks.items():
                    # IoU > 1/2 iff 3 * intersection > area(A) + area(B).
                    other_pixels = self.tracking_quality[other_name]["visible_pixels"]
                    if (3 * np.count_nonzero(local_valid & other[window]) > pixels + other_pixels
                            and not _distinct_parent_part_masks(name, valid, other_name, other, self.scene_entities)):
                        reason = "overlapping_entity_masks"
                        break

            previous_motion = self.visual_motion[name]
            motion = dict(previous_motion)
            was_occluded = name in self.temporary_occlusions
            previous_mask = self.masks[name]
            prior = self.surface_memories.get(name)
            entity = self.scene_entities[name]
            parent_transform = transforms.get(entity.parent_id)
            search_prior = prior
            if (reason is not None and prior is not None and parent_transform is not None
                    and entity.measurement_role == "interaction_feature"):
                # Parent motion moves a wrist search prior, not a measured part.
                rotation, translation = parent_transform
                search_prior = (prior[0] @ rotation.T + translation, prior[1])
                self.surface_memories[name] = search_prior

            recovered = None
            if reason is not None and search_prior is not None and alternate is not None:
                points, colors = search_prior
                recovered = alternate(name, points[:, None, :], colors[:, None, :],
                                      np.ones((len(points), 1), dtype=bool))
            if reason is None:
                points = cloud[local_valid]
                # A grasped feature such as a handle can lie inside the finger
                # envelope even while its parent is independently visible.
                if on_hand is not None and entity.measurement_role == "body" and on_hand(points):
                    reason = "tracked_robot_hand"
            if recovered is not None:
                alternate_surfaces[name] = recovered["geometry"]
                reference = recovered["surface_reference"]
                points, colors = reference["points"], reference["rgb"]
                valid = empty.copy()
                quality.update(source="rgbd/calibrated_wrist_correspondences", measurement_camera="wrist",
                               visible_pixels=recovered["matched_pixels"], fixed_view_unavailable_reason=reason)
            elif reason is None:
                colors = rgb[window][local_valid]
                self.support_masks[name] = valid
            else:
                points = colors = None
                valid = empty.copy()
                unavailable = (self._temporary_feature_occlusion(name, steps, masks, alternate_surfaces)
                               or self._unobserved(name, steps, reason))
                quality.update(unavailable, tracking_unavailable_reason=reason)

            transform = None
            started = time.monotonic()
            if points is not None and not was_occluded:
                if recovered is None and previous_mask.any():
                    if same_frame:
                        # Only the other camera changed; don't integrate fixed motion twice.
                        transform = (np.eye(3), np.zeros(3), points, points)
                    else:
                        previous_window, previous_cloud = self.surface_window(previous_mask)
                        previous_valid = previous_mask[previous_window]
                        before, after = _surface_matches(previous_cloud[previous_valid],
                            self.rgb[previous_window][previous_valid], points, colors)
                        transform = self._correspondence_transform(before, after)
                elif recovered is not None and name in self.alternate_surfaces and prior is not None:
                    before, after = _surface_matches(*prior, points, colors)
                    transform = self._correspondence_transform(before, after)
            self.stage_seconds["surface_match"] += time.monotonic() - started
            if transform is not None:
                rotation, translation, before, after = transform
                transforms[name] = rotation, translation
                displacement = np.median(after - before, axis=0)
                previous_rotation = previous_motion["rotation_world_from_reference"]
                motion.update(translation_world_m=(np.asarray(previous_motion["translation_world_m"])
                                                    + displacement).tolist(),
                    rotation_world_from_reference=(None if previous_rotation is None
                                                   else (rotation @ np.asarray(previous_rotation)).tolist()))
                quality.update(motion_reference_continuous=True, matched_pixels=len(before))
            else:
                # Loss, a view switch, or an ambiguous match ends the motion epoch.
                motion.update(epoch=previous_motion["epoch"] + int(not was_occluded),
                    translation_world_m=[0., 0., 0.],
                    rotation_world_from_reference=None if points is None else np.eye(3).tolist())
            if points is not None:
                self.temporary_occlusions.pop(name, None)
                self._remember_surface(name, points, colors)
            masks[name] = valid
            self.visual_motion[name] = motion
            self.tracking_quality[name] = quality
        self.rgb, self.masks = rgb.copy(), masks
        self.depth = depth.copy()
        self.__dict__.pop("cloud", None)
        self.alternate_surfaces = alternate_surfaces
        self.robot_self_mask = None if robot_mask is None else robot_mask.copy()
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
                 cameras_tied_to_control_step=False, arm_sides=(), select_active_arm=None):
        self.camera_reader, self.motion, self.clock = read_camera, motion, clock
        self.wrist_reader = read_wrist
        self.cameras_tied_to_control_step = cameras_tied_to_control_step
        self.arm_sides = tuple(arm_sides)
        self.select_active_arm = select_active_arm
        self.preview_transit_ik = preview_transit_ik
        self.tracker = MaskTracker()
        self.episode = uuid.uuid4().hex
        self.sequence = 0
        self.scene = self.spec = self.frame = self.grounder = None
        self.frame_digest = None
        self.goal_evidence = {}
        self.goal_history = {}
        self.goal_digest = None
        self.request_digest = None
        self.request_goal_indices = []
        self.request_placement_checks = {}
        self.placement_relations = {}
        self.sorting_fragment = None
        self.sorting_search_hints = {}
        self.hinged_closures = {}
        self.ordered_closure_predecessors = set()
        self.release_tracker = PlacementReleaseEvidence()
        self.placement_observations = {}
        self.placement_view_reviews = {}
        self.coupling = defaultdict(VisualMotionCoupling)
        self.origin_control_steps = None
        self.packet = None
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
        self.wrist_masks = {}
        self.pickup_contact_views = {}
        self.pickup_self_masks = {}
        self.pickup_surface_masks = {}
        self.pickup_options = None
        self.pickup_sorting_targets = None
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
        if not all(callable(getattr(skills, name, None)) for name in ("segment_object", "start_video_tracking")):
            raise JevError("Sensor waypoint needs the SAM3.1 segmentation and video-tracking service")
        if options["max_gpt_calls"] < 2:
            raise JevError("Sensor mode needs a VLM scene-grounding request and at least one waypoint request")
        provider = options.get("vlm_provider", "gpt")
        config = planner_config(provider=provider, model=options.get("gpt_model"),
                                reasoning_effort=options.get("gpt_reasoning_effort"),
                                require_images=True)
        if not config.supports_images:
            raise JevError("Sensor waypoint requires an image-capable VLM model")
        self.grounding_last_failure = None

        def grounding_event(kind, message, data):
            if kind == "understanding_request":
                status = data.get("status")
                if status == "started":
                    self.grounding_last_failure = None
                elif status == "failed":
                    self.grounding_last_failure = data.get("response", {})
            emit(kind, message, data)

        self.grounder = TaskInterpreter(provider=provider, archive=archive / "sensor-perception", emit=grounding_event,
            check_stop=check_stop, max_calls=min(MODEL_REQUEST_ATTEMPTS, options["max_gpt_calls"] - 1),
            timeout=None, config=config)
        self.grounding_archive = archive / "sensor-perception"

    def bind_task(self, *, instruction, _correction=None):
        self.check_stop()
        state = self.motion.get_robot_state()
        self.frame, self.frame_digest = self._visual_capture(state)
        self.capture_robot_state = state
        height, width = self.frame["rgb"].shape[:2]
        views, images, labels = self._camera_views()
        registration_state = {"instruction": instruction, "image_size_wh": [width, height],
            "sensor_views": {"views": views, "image_order": labels,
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
            "scene": self.scene.model_dump()})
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
            if isinstance(conflict, SceneFeatureMaskUnresolved):
                guidance = ("SAM text and localized box prompts could not uniquely measure the registered "
                            "interaction feature. Reinspect its visible identity and localization. A missing SAM mask "
                            "does not prove the part is absent. Do not substitute the parent body for the feature.")
                image_label = "prior fixed RGB: unresolved SAM interaction feature"
            elif isinstance(conflict, SceneEntityMaskUnresolved):
                guidance = ("SAM could not uniquely measure the registered entity. Reinspect the proposed box "
                            "and register a distinct visible area. For a destination, use a visibly localized "
                            "interior region with measurable depth and keep it linked to the container.")
                image_label = "prior fixed RGB: unresolved SAM visual entity"
            else:
                guidance = ("SAM resolved these IDs to substantially the same visible support. Represent an "
                            "interaction feature within one visible entity when its body cannot be localized "
                            "separately. For a destination, localize distinct visible interior pixels instead "
                            "of restating the container boundary. Do not invent a hidden center "
                            "or silently accept two labels for the same surface.")
                image_label = "prior fixed RGB: actual conflicting SAM mask bounds"
            correction = {**conflict.details, "proposed_scene": self.scene.model_dump(),
                "capture_sha256": capture_digest(self.frame), "output_not_activated": True,
                "instruction": guidance + " Correct the registration from camera evidence while preserving "
                    "the full instruction, qualifiers and goal semantics."}
            _write_json(self.grounding_archive / f"scene-conflict-{self.grounder.calls:02d}.json", correction)
            self.emit("waypoint_sensor_grounding_conflict", "SAM support conflict; no task motion was activated", correction)
            self.scene = None
            if _correction is not None or self.grounder.calls >= getattr(self.grounder, "max_calls", self.options["max_gpt_calls"] - 1):
                raise JevError(str(conflict) + "; bounded visual correction budget exhausted; no fallback or task motion was used.")
            _, annotated = view_packet(self.frame, "prior_fixed_conflict", masks=conflict.masks)
            correction_input = {"feedback": correction, "image": annotated[0], "image_label": image_label}
            return self.bind_task(instruction=instruction, _correction=correction_input)
        if self.tracker.registration_recoveries:
            diagnostics = {"recoveries": self.tracker.registration_recoveries,
                           "capture_sha256": capture_digest(self.frame)}
            _write_json(self.grounding_archive / "scene-mask-recovery.json", diagnostics)
            self.emit("waypoint_sensor_mask_recovery", "Localized SAM box resolved registered visual entities",
                      diagnostics)
        entities = {item.id: Entity(id=item.id,
            kind="region" if item.measurement_role in {"support_surface", "target_region"} else (
                "link" if item.parent_id else "rigid_body"),
            interactive=item.measurement_role not in {"support_surface", "target_region"}, parent_id=item.parent_id,
            mechanics={"visual_description": item.description, "identity_source": "RGB localization and SAM3.1 mask",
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
        if self.arm_sides:
            metrics["robot.active_arm"] = Metric(entity_id="robot", kind="str", unit="1", source="device_io/arm_selection")
            for side in self.arm_sides:
                for field in ("tcp_position", "tcp_orientation", "gripper_command", "gripper_aperture_m"):
                    metrics[f"robot.{side}.{field}"] = metrics[f"robot.{field}"].model_copy()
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
                    source="sensor_fusion/visual_encoder_coupling" if suffix == "motion_coupled" else "rgbd/sam31_surface")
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
                          "gripper_command", "bounded_wait", "frozen_reference", "short_path", "snapshot",
                          "segment_surface"],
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
        if self.arm_sides:
            self.spec.capabilities.append(ARM_SELECTION)
            self.spec.tool["arm_sides"] = list(self.arm_sides)
        if self.select_active_arm is not None:
            selection = self.select_active_arm(self.frame, self.scene, self.tracker)
            if selection is not None:
                self.spec.tool["suggested_initial_arm"] = selection["selected_arm"]
                self.emit("waypoint_arm_hint", "Initial arm suggestion from RGB-D and IK probes", selection)
        self.emit("waypoint_sensor_grounded", "Visual entities and goals registered without simulator metadata",
                  {"scene": self.scene.model_dump(), "perception_gpt": self.grounder.summary()})
        return self.spec.model_dump()

    def prepare_observation(self):
        """Capture the current scene without a mandatory settling hold."""
        self.check_stop()
        state = self.motion.get_robot_state()
        self.origin_control_steps = state["control_steps"]
        # Registration and the first observation can share this exact capture on a paused robot.
        self.frame, self.frame_digest = self._visual_capture(state)
        self.capture_robot_state = state
        result = {"kind": "current_rgbd_and_encoders", "status": "ready", "actual_seconds": 0.,
                  "task_actions": False, "source": "rgbd_and_encoders"}
        self.emit("waypoint_scene_ready", "Current scene available for planning", result)
        return result

    def read_monitor(self):
        return self.read(detailed=False)

    def _reorient_mug(self, target):
        entity = getattr(self.spec, "entities", {}).get(target)
        return bool(entity and entity.kind == "rigid_body"
                    and self.spec.tool.get("geometry", {}).get("source") == "robolab_panda_gripper_open_target"
                    and mug_goal(target, entity.mechanics, self.spec.goal_tree))

    def measure_wrist_pickup(self, target, capture):
        frame = self.wrist_frame
        if frame is None or capture is None or capture != self.frame_digest:
            return {"status": "view_unavailable"}
        surface = self.surfaces.get(target, {})
        samples = np.asarray(surface.get("surface_samples_world_m", []), float).reshape(-1, 3)
        # The sparse planner samples include extrema on occluded side faces.
        # Use the same-frame registered depth before falling back to a text
        # search that may return every instance of a repeated object.
        fixed = self.tracker.masks.get(target)
        if (self.tracker.cloud is not None and fixed is not None and "bounds" in surface
                and surface.get("measurement_camera", "fixed") == "fixed"
                and target not in self.tracker.temporary_occlusions):
            low, high = np.asarray(surface["bounds"])
            points = self.tracker.cloud[fixed]
            points = points[points_in_bounds(points, low - .01, high + .01)]
            if len(points) > len(samples):
                samples = points[::max(1, (len(points) + 2047) // 2048)]
        selected, consistent, *_ = projected_depth_support(frame, validate_capture(frame), samples)
        pixels = np.unique(selected[consistent], axis=0)
        if len(pixels) >= 30:
            box = [*pixels.min(axis=0).tolist(), *(pixels.max(axis=0) + 1).tolist()]

            def matching(prompt, semantic=False):
                instances = self.tracker._segment(frame, self.skills, prompt, semantic=semantic, cache={})
                return [mask for mask in _localized_masks(instances, frame["depth_m"].shape, box)
                        if mask[pixels[:, 1], pixels[:, 0]].mean() > .5]

            # A fixed camera may only see the circular base. Its projected box
            # crops off a newly visible handle. Keep the same depth identity test.
            masks = []
            if self._reorient_mug(target) and callable(getattr(self.skills, "segment_object_text", None)):
                label = self.spec.entities[target].mechanics.get("semantic_segmentation_label") or "mug"
                masks = matching(label, semantic=True)
            if len(masks) != 1:
                masks = matching(box)
        else:
            entity = self.spec.entities.get(target)
            label = (entity.mechanics.get("semantic_segmentation_label") or entity.mechanics.get("visual_description")
                     or target) if entity else target
            instances = self.tracker._segment(frame, self.skills, label, semantic=True, cache={})
            height, width = frame["depth_m"].shape
            masks = _localized_masks(instances, (height, width), [0, 0, width, height])
        return self._masked_surface(frame, masks, capture, "wrist", target)

    def measure_surface(self, request, capture):
        frame = self.wrist_frame if request.camera == "wrist" else self.frame
        if capture is None or capture != self.frame_digest or frame is None:
            return {"status": "view_unavailable"}
        box = validate_box(request.box_xyxy_pixels, frame["rgb"].shape)
        instances = self.tracker._segment(frame, self.skills, box, cache={})
        masks = _localized_masks(instances, frame["depth_m"].shape, box)
        return self._masked_surface(frame, masks, capture, request.camera, request.description)

    def _masked_surface(self, frame, masks, capture, camera, target=None):
        if len(masks) != 1:
            return {"status": "unresolved_mask", "localized_instances": len(masks)}
        mask = masks[0]
        if frame.get("robot_self_mask") is not None:
            mask = mask & ~frame["robot_self_mask"]
        depth = frame["depth_m"]
        calibration = validate_capture(frame)
        if np.count_nonzero(mask & (depth > calibration.near_m) & (depth < calibration.far_m)) < 30:
            return {"status": "unresolved_depth"}
        cloud = self._pickup_cloud(camera, frame)
        geometry = _measure_surface(depth, cloud, mask, calibration, True)
        target = match_pickup_description(target, geometry["bounds"], getattr(self.spec, "entities", {}), self.surfaces)
        # Keep the actual segment_surface pixels for admission, including
        # unregistered wrist targets. They never become tracking identities.
        self.pickup_surface_masks[camera, tuple(geometry["mask_box_xyxy_pixels"])] = mask
        low, high = np.asarray(geometry["bounds"])
        tool = self.spec.tool.get("geometry", {}) if self.spec is not None else {}
        margin = max(.25 * np.linalg.norm(high - low), tool.get("full_open_inner_pad_gap_m") or 0.)
        nearby = points_in_bounds(cloud, low - margin, high + margin)
        nearby &= ~mask & (depth > calibration.near_m) & (depth < calibration.far_m)
        if frame.get("robot_self_mask") is not None:
            nearby &= ~frame["robot_self_mask"]
        views = self._pickup_views(camera, cloud, mask, target)
        planning = pickup_context(geometry, camera, views, tool, self.capture_robot_state,
                                  sorting_fragment=self.sorting_fragment, measured_outline=True,
                                  reorient_mug=self._reorient_mug(target))
        if planning.get("ranked_local_approaches"):
            planning["ranked_local_approaches"] = checked_pickup_routes(
                planning["ranked_local_approaches"], geometry, views, tool, self.capture_robot_state, evidence=planning,
                supports=self._pickup_supports())
        return {"status": "measured", "capture_sha256": capture, "measurement_camera": camera,
                "source": "sam_mask_and_same_frame_depth",
                "pickup_planning": planning,
                "geometry": geometry, "surroundings": {
                    "query_bounds_world_m": [(low - margin).tolist(), (high + margin).tolist()],
                    "surface_samples_world_m": spatial_surface_samples(cloud[nearby]).tolist(),
                    "scope": "Visible depth outside the target mask, including support and nearby objects; "
                             "unsampled space is unknown."}}

    def _pickup_supports(self):
        return [self.surfaces[e.id]["position"][2] for e in getattr(self.scene, "entities", ())
                if e.measurement_role == "support_surface" and "position" in self.surfaces.get(e.id, {})]

    def _pickup_views(self, primary, cloud, mask, target=None):
        views = {}
        for camera, frame in (("fixed", self.frame), ("wrist", self.wrist_frame)):
            if frame is None:
                continue
            if camera == primary:
                points, support = cloud, mask
            else:
                points = self._pickup_cloud(camera, frame)
                support = (self.tracker.masks if camera == "fixed" else self.wrist_masks).get(target)
            robot_mask = frame.get("robot_self_mask")
            if (robot_mask is None and self.spec is not None
                    and self.spec.tool.get("geometry", {}).get("source") == "robolab_panda_gripper_open_target"):
                if camera not in self.pickup_self_masks:
                    self.pickup_self_masks[camera] = panda_pickup_self_mask(points, self.capture_robot_state)
                robot_mask = self.pickup_self_masks[camera]
            views[camera] = points, robot_mask, support if support is not None and support.any() else None
        return views

    def _pickup_cloud(self, camera, frame):
        points = self.tracker.cloud if camera == "fixed" else self.wrist_cloud
        if points is None:
            calibration = validate_capture(frame)
            points = unproject_depth(frame["depth_m"], calibration)
            points[frame["depth_m"] <= calibration.near_m] = np.nan
            if camera == "wrist":
                self.wrist_cloud = points
        return points

    def sorting_search(self, container):
        from jev_robot.waypoint_sensor_multiview import occluded_sorting_view

        if self.wrist_frame is None or container not in self.surfaces:
            return None
        supports = [self.surfaces[e.id] for e in self.scene.entities
                    if e.measurement_role == "support_surface" and e.id in self.surfaces]
        if not supports:
            return None
        support = max(supports, key=lambda item: np.prod(item["visible_extent_world_m"][:2]))
        cue = occluded_sorting_view(self.frame, self.wrist_frame, self.surfaces[container],
                                    support, self.sorting_fragment)
        if cue and "wrist_fragment_xyxy_pixels" in cue:
            self.sorting_fragment = cue["inspect_world_m"]
            self.sorting_search_hints.pop((container, "previous_wrist_fragment_recheck_only"), None)
        elif not cue or cue["evidence"] != "previous_wrist_fragment_recheck_only":
            self.sorting_fragment = None
        if cue and "wrist_fragment_xyxy_pixels" not in cue and self.frame_digest:
            # A predicted shadow is a fallback, not a new detection every
            # time the wrist moves. Rim samples jitter with occlusion, so
            # compare the destination, not the extrapolated camera aim.
            key = (container, cue["evidence"])
            center = np.mean(self.surfaces[container]["bounds"], axis=0)
            prior = self.sorting_search_hints.get(key)
            if prior and prior[0] != self.frame_digest and np.linalg.norm(center - prior[1]) < .05:
                return None
            self.sorting_search_hints[key] = (self.frame_digest, center)
        return cue

    def pickup_planning(self, *, sorting_targets=None):
        from jev_robot.waypoint_sensor_multiview import surface_correspondences

        if self.pickup_options is not None and self.pickup_sorting_targets == sorting_targets:
            return self.pickup_options
        if (self.capture_robot_state and self.capture_robot_state["gripper_command"] == "closed"
                and any(c.result is True for c in self.coupling.values())):
            return {}
        tool = self.spec.tool.get("geometry", {})
        goals = getattr(self.scene, "goals", ())
        targets = set()
        if sorting_targets is not None:
            # The independent placement checklist is already protected.
            # Only compute fresh geometry for the remaining outside bodies.
            targets.update(sorting_targets)
        elif goals:
            for index in self._eligible_goal_indices():
                ref = f"goal_{index}"
                if self.goal_digest == self.frame_digest and self.goal_evidence.get(ref + ".satisfied") is True:
                    continue
                relation = self.placement_relations.get(ref)
                ids = set(goals[index].entity_ids)
                if relation:
                    ids.difference_update((relation.container, relation.region))
                targets.update(ids)
        result = {}
        wrist_calibration = validate_capture(self.wrist_frame) if self.wrist_frame is not None else None
        for entity in self.scene.entities:
            name = entity.id
            if (goals or sorting_targets is not None) and name not in targets:
                continue
            surface = self.surfaces.get(name)
            if (not surface or entity.measurement_role not in {"body", "interaction_feature"}
                    or name in self.tracker.temporary_occlusions):
                continue
            primary = surface.get("measurement_camera", "fixed")
            frame = self.frame if primary == "fixed" else self.wrist_frame
            mask = (self.tracker.masks if primary == "fixed" else self.wrist_masks).get(name)
            if frame is None or mask is None or not mask.any():
                continue
            cloud = self._pickup_cloud(primary, frame)
            views = self._pickup_views(primary, cloud, mask, name)
            registered_views = views.copy()
            # A sparse cross-view correspondence is not a whole mouth or handle.
            mug = self._reorient_mug(name)
            if not mug and primary == "fixed" and "wrist" in views:
                wrist_cloud, wrist_self, _ = views["wrist"]
                match = surface_correspondences(cloud, frame["rgb"], mask, self.wrist_frame,
                                                target_cloud=wrist_cloud, calibration=wrist_calibration)
                if match is not None:
                    wrist_mask = match["mask"]
                    views["wrist"] = wrist_cloud, wrist_self, wrist_mask
                    fixed_depth = np.median(frame['depth_m'][mask])
                    wrist_depth = np.median(self.wrist_frame['depth_m'][wrist_mask])
                    fixed_pitch = fixed_depth / frame["calibration"]["intrinsics"][0][0]
                    wrist_pitch = wrist_depth / wrist_calibration.intrinsics[0, 0]
                    threshold = 1.15 if self.pickup_contact_views.get(name) == 'wrist' else .8
                    sample_pixels, consistent, *_ = projected_depth_support(self.wrist_frame,
                        wrist_calibration, np.asarray(surface.get('surface_samples_world_m', [])).reshape(-1, 3))
                    sample_count = len(surface.get('surface_samples_world_m', []))
                    if (sample_count and len(np.unique(sample_pixels[consistent], axis=0)) >= .7 * sample_count
                            and wrist_pitch < threshold * fixed_pitch):
                        primary = 'wrist'
                        surface = _measure_surface(self.wrist_frame['depth_m'], wrist_cloud, wrist_mask, wrist_calibration, True)
            self.pickup_contact_views[name] = primary
            # A cross-view match can have a finer pitch but sample only a few
            # edges. Preserve a dense registered face for rectangular grasps.
            registered = self.surfaces[name]
            planes = registered.get("surface_planes", ())
            flat = (tool.get("source") == "robolab_panda_gripper_open_target" and planes
                    and abs(planes[0]["normal_world"][2]) >= .985)
            if flat and surface is not registered:
                result[name] = pickup_context(registered, "fixed", registered_views, tool, self.capture_robot_state)
            if mug:
                result[name] = pickup_context(surface, primary, views, tool, self.capture_robot_state, reorient_mug=True)
            elif not result.get(name, {}).get("ranked_local_approaches"):
                result[name] = pickup_context(surface, primary, views, tool, self.capture_robot_state)
            if wrist_calibration is not None and (hint := result[name].get("inspect_handle")):
                # Center the wrist camera, accounting for its measured offset from the TCP.
                state = self.capture_robot_state
                rotation = Rotation.from_quat(state["eef_quaternion_xyzw"]).as_matrix()
                camera = wrist_calibration.camera_to_world
                offset = rotation.T @ (camera[:3, 3] - state["eef_position"])
                down = np.diag([1., -1., -1.]) @ camera[:3, :3].T @ rotation
                view = hint["base_center_world_m"] + np.array([0., 0., .215]) - down @ offset
                hint.update(view_tcp_world_m=view.round(4).tolist(),
                            quaternion_xyzw=Rotation.from_matrix(down).as_quat().round(6).tolist())
            if result[name].get("ranked_local_approaches"):
                result[name]["ranked_local_approaches"] = checked_pickup_routes(
                    result[name]["ranked_local_approaches"], registered, registered_views, tool,
                    self.capture_robot_state, evidence=result[name], supports=self._pickup_supports())
            if sorting_targets is not None and not any(
                    option.get("open_path_checked") and option.get("test_lift_m")
                    for option in result[name].get("ranked_local_approaches", ())):
                del result[name]
                continue
            # A finer contact view can differ from the registered geometry.
            if surface is not registered and result[name].get("contact_measurement_camera") == primary:
                result[name]["contact_surface_samples_world_m"] = surface.get("surface_samples_world_m", [])
        if self.geometry_digest is not None:
            self.pickup_options = result
            self.pickup_sorting_targets = sorting_targets
        return result

    def query(self, request):
        request = ObservationRequest.model_validate(request)
        if self.spec is None or set(request.entity_ids) - self.spec.entities.keys():
            raise ValueError("Snapshot requires registered sensor entities")
        self.read(detailed=False)
        requested = set(request.entity_ids) - {"robot"}
        if not requested:
            return
        self.emit("waypoint_sensor_snapshot", "Read-only snapshot of current SAM3.1 tracking", {
            "requested_entity_ids": sorted(requested),
            "visible_entity_ids": sorted(requested & self.surfaces.keys()),
            "control_steps": self.capture_control_steps, "physics_advanced": False})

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
            "eef_position", "eef_quaternion_xyzw", "arm", "arm_feedback", "motion_limits", "control_steps")}),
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
            self.pickup_self_masks.clear()
            self.pickup_surface_masks.clear()
            panda = self.spec.tool.get("geometry", {}).get("source") == "robolab_panda_gripper_open_target"
            masks = self.tracker.update(frame, self.skills,
                on_hand=panda_hand_overlap(state) if panda and state.get("gripper_positions") is not None else None,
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
        tcp = np.asarray(state["eef_position"])
        closed = state["gripper_command"] == "closed"
        geometry = {}
        if digest != self.geometry_digest or (detailed and not self.geometry_detailed):
            self.pickup_options = None
            self.packet = None  # A same-capture upgrade from monitor to detailed geometry also changes model inputs.
            self.surfaces = {}
            self.surface_radii = {}
            for name, mask in masks.items():
                if name in self.tracker.temporary_occlusions:
                    continue
                if name in self.tracker.alternate_surfaces:
                    self.surfaces[name] = self.tracker.alternate_surfaces[name]
                    if not closed:
                        continue
                    if self.wrist_cloud is None:
                        self.wrist_cloud = unproject_depth(self.wrist_frame["depth_m"], validate_capture(self.wrist_frame))
                    measured_points = self.wrist_cloud[self.wrist_masks[name]]
                    measured_points = measured_points[np.isfinite(measured_points).all(axis=1)]
                else:
                    window, cloud = self.tracker.surface_window(mask)
                    local = mask[window]
                    measured_points = cloud[local]
                    support = self.tracker.tracking_quality[name]
                    self.surfaces[name] = {**_surface_stats(cloud, local, measured_points, window,
                        support["mask_pixels"], support["depth_filter"], detailed and name in self.scene.planning_entities),
                        "measurement_camera": "fixed"}
                if closed:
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
            coupled = self.coupling[name]
            values[name + ".motion_coupled"] = coupled.update(tcp=tcp,
                translation=visual_motion["translation_world_m"], epoch=visual_motion["epoch"],
                closed=closed, seconds=float(steps) / CONTROL_HZ,
                orientation=state["eef_quaternion_xyzw"] if closed else None, surface_radius=self.surface_radii.get(name))
            values[name + ".position"], values[name + ".visible"] = point.tolist(), True
            values.update({f"{name}.{axis}_m": float(point[index]) for index, axis in enumerate("xyz")})
            visible_bounds = np.asarray(measured["bounds"])
            values[name + ".visible_min_z_m"] = float(visible_bounds[0, 2])
            values[name + ".visible_max_z_m"] = float(visible_bounds[1, 2])
            values[name + ".visible_extent_m"] = measured["visible_extent_world_m"]
            values[name + ".depth_valid_ratio"] = float(measured["depth_valid_ratio"])
            geometry[name] = VisibleBounds(bounds_world_m=measured["bounds"], source="rgbd/sam31_surface",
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
        sample = self._sensor_sample(state, values, now, geometry)
        finished = time.monotonic()
        self.local_timings["geometry_seconds"] += finished - geometry_started
        self.perception_seconds += finished - started
        return sample

    def _robot_values(self, state):
        tcp = np.asarray(state["eef_position"])
        fingers = state.get("gripper_positions")
        values = {"robot.tcp_position": state["eef_position"], "robot.tcp_orientation": state["eef_quaternion_xyzw"],
            "robot.gripper_command": state["gripper_command"],
            "robot.gripper_aperture_m": float(np.abs(fingers).sum()) if fingers is not None else None,
            "safety.clear": bool(np.isfinite(state["joint_positions"]).all() and np.isfinite(tcp).all()),
            **finger_contact_values(state.get("finger_contacts"))}
        if self.arm_sides:
            values["robot.active_arm"] = state["arm"]
            for side in self.arm_sides:
                feedback = state["arm_feedback"][side]
                for field in ("tcp_position", "tcp_orientation", "gripper_command", "gripper_aperture_m"):
                    values[f"robot.{side}.{field}"] = feedback[field]
        return values

    def select_arm(self, side):
        self.check_stop()
        if side not in self.arm_sides:
            raise ValueError(f"Unavailable waypoint arm: {side}")
        if not self.motion.select_arm(side):
            return False
        # These estimators compare the selected tool across observations.
        self.coupling.clear()
        self.pickup_contact_views.clear()
        self.pickup_self_masks.clear()
        self.pickup_surface_masks.clear()
        self.release_tracker = PlacementReleaseEvidence()
        self.placement_observations = {}
        self.placement_view_reviews.clear()
        self.packet = self.pickup_options = self.geometry_digest = self.capture_robot_state = None
        return True

    def read_terminal(self):
        """After official success, refresh robot safety only; do not reacquire objects."""
        self.check_stop()
        return self._encoder_sample(self.motion.get_robot_state())

    def read_motion_feedback(self):
        self.check_stop()
        state = self.motion.get_robot_state()
        previous = self.capture_robot_state
        if previous is None or (self.placement_relations and self.release_tracker.previous_command == "closed"
                                and state["gripper_command"] == "open"):
            return self.read(detailed=False, state=state)
        fingers = state.get("gripper_positions")
        if (fingers is not None and previous.get("gripper_positions") is not None
                and np.linalg.norm(np.subtract(fingers, previous["gripper_positions"])) > .002):
            return self.read(detailed=False, state=state)
        # Bound open-hand frame gaps so a released part is not tracked across a long reach
        # as if still attached to the fingers. Closed-hand co-motion needs finer samples.
        travel = np.linalg.norm(np.subtract(state["eef_position"], previous["eef_position"]))
        if travel >= .05:
            return self.read(detailed=False, state=state)
        if state["gripper_command"] == "closed":
            angle = (Rotation.from_quat(state["eef_quaternion_xyzw"])
                     * Rotation.from_quat(previous["eef_quaternion_xyzw"]).inv()).magnitude()
            if previous["gripper_command"] != "closed" or travel >= .01 or angle >= .1:
                return self.read(detailed=False, state=state)
        self.encoder_monitor_reads += 1
        return self._encoder_sample(state)

    def _encoder_sample(self, state):
        now = self.clock()
        self.sequence += 1
        if self.origin_control_steps is None:
            self.origin_control_steps = state["control_steps"]
        return self._sensor_sample(state, self._robot_values(state), now, {})

    def _sensor_sample(self, state, values, now, geometry):
        facts = {name: SensorFact(value=value, availability="unknown" if value is None else "known",
            source=self.spec.metrics[name].source, captured_at=now, expires_at=now + 300)
            for name, value in values.items()}
        return SensorSample(episode_id=self.episode, sequence=self.sequence,
            elapsed_seconds=(state["control_steps"] - self.origin_control_steps) / CONTROL_HZ,
            captured_at=now, expires_at=now + 300, monitor_interval_seconds=1. / CONTROL_HZ, facts=facts, geometry=geometry,
            robot=RobotFeedback(joint_positions=state["joint_positions"], joint_velocities=state.get("joint_velocities"),
                gripper_positions=state.get("gripper_positions"), gripper_velocities=state.get("gripper_velocities"),
                execution_budget_remaining_seconds=state.get("execution_budget_remaining_seconds")))

    def _fixed_capture(self, steps, *, state=None):
        frame = self.camera_reader()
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
        frame, cloud = self.wrist_frame, self.wrist_cloud
        result = surface_correspondences(source_cloud, source_rgb, support, frame, target_cloud=cloud)
        if result is None:
            return None
        mask = self.wrist_masks[name] = result["mask"]
        return {**result, "surface_reference": {"points": cloud[mask], "rgb": frame["rgb"][mask]},
                "geometry": {**measured_geometry(frame, mask, cloud=cloud), "measurement_camera": "wrist"}}

    def _camera_views(self, *, annotate=False):
        captures = [("fixed", self.frame, self.tracker.masks)]
        if self.wrist_frame is not None:
            captures.append(("wrist", self.wrist_frame, self.wrist_masks))
        views, images, labels = [], [], []
        for name, frame, masks in captures:
            metadata, pair = view_packet(frame, name, masks=masks if annotate else None)
            views.append(metadata)
            images.extend(pair)
            labels.extend([name + " RGB", name + " metric depth"])
        return views, images, labels

    def model_inputs(self):
        """One calibrated RGB/depth pair per camera, shared within the current capture."""
        if self.packet is None:
            started = time.monotonic()
            views, images, labels = self._camera_views(annotate=True)
            self.packet = {"state": {"views": views, "image_order": labels, "wrist_status": self.wrist_status,
                "post_release_placement_observations": self.placement_observations,
                "post_release_verification": self._post_release_verification(),
                "temporarily_occluded_entities": sorted(self.tracker.temporary_occlusions),
                "observed_goal_events": self.goal_history.copy()}, "images": images}
            elapsed = time.monotonic() - started
            self.local_timings["model_inputs_seconds"] += elapsed
            self.perception_seconds += elapsed
        return self.packet

    def visual_inputs(self):
        """Only independent goal verification needs a labelled board and goal-specific crops."""
        packet = self.model_inputs()
        started = time.monotonic()
        images = list(packet["images"])
        labels = list(packet["state"]["image_order"])
        unresolved = [(f"goal_{index}", self.scene.goals[index].entity_ids)
                      for index in self.request_goal_indices]
        openings = {}
        for goal_id, _ in unresolved:
            if relation := self.placement_relations.get(goal_id):
                openings.setdefault(relation.region, []).append(goal_id)
        for label, pair in goal_details(self.frame, self.tracker.masks, self.wrist_frame,
                                        unresolved, openings, self.surfaces):
            images.extend(pair)
            labels.extend([label + " RGB", label + " metric depth"])
            if len(images) >= 12:
                break
        board = image_board(images, labels)
        elapsed = time.monotonic() - started
        self.local_timings["model_inputs_seconds"] += elapsed
        self.perception_seconds += elapsed
        return {"state": {**packet["state"], "image_order": labels}, "rgb": board}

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

    def evidence_questions(self, *, placement_only=False):
        if self.goal_digest == self.frame_digest:
            return {}
        self.request_digest = self.frame_digest
        self.request_control_steps = self.capture_control_steps
        self.request_placement_checks = self._post_release_checks()
        self.request_goal_indices = []
        for index in self._eligible_goal_indices():
            if placement_only and f"goal_{index}" not in self.placement_relations:
                continue
            check = self.request_placement_checks.get(f"goal_{index}")
            if check is not None and check[1] is not None:
                release, view, review = check
                if not withdrew_after_release(release):
                    continue
                if not review.confirmed_miss and not review.new_view(view):
                    continue
            self.request_goal_indices.append(index)
        questions = goal_questions(self.scene.goals, indices=self.request_goal_indices,
            entities=self.spec.entities, placement_relations=self.placement_relations,
            hinged_closures=self.hinged_closures, placement_handoffs=self.ordered_closure_predecessors)
        for index in self.request_goal_indices:
            relation = self.placement_relations.get(f"goal_{index}")
            if relation and (gap := visible_placement_gap(self.surfaces, relation)) is not None:
                coupling = self.coupling.get(relation.payload)
                questions[f"sensor_goal_{index}"]["instructions"]["current_rgbd"] = {
                    "visible_horizontal_gap_to_container_and_opening_m": round(gap, 4),
                    "payload_follows_hand": coupling.result if coupling else None}
        return questions

    def apply_evidence(self, answers):
        expected = {f"sensor_goal_{index}" for index in self.request_goal_indices}
        if set(answers) != expected:
            raise ValueError("Visual evidence must answer exactly the currently eligible goals")
        observed, deferred_negatives = {}, {}
        reviews = self.placement_view_reviews.copy()
        contradicted = {}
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
            relation = self.placement_relations.get(goal_id)
            if (choice == "satisfied" and relation and self.request_digest == self.frame_digest
                    and (self.capture_robot_state or {}).get("gripper_command") == "closed"
                    and (coupling := self.coupling.get(relation.payload)) and coupling.result is True):
                gap = visible_placement_gap(self.surfaces, relation)
                if gap is not None and gap > 2 * MEASUREMENT_TOLERANCE_M:
                    observed[reference] = False
                    contradicted[goal_id] = {"co_moving_payload": relation.payload, "horizontal_gap_m": gap}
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
        self.pickup_options = None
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
                   "contradicted_deposits": contradicted,
                   "deferred_post_release_negatives": deferred_negatives,
                   "evidence_kind": "visual_model_judgment_not_official_truth"})

    def perception_summary(self):
        summary = self.grounder.summary() if self.grounder is not None else {"calls": 0}
        return {**summary, "requests": getattr(self.grounder, "requests", summary.get("calls", 0)),
                "total_seconds": self.grounding_seconds, "local_perception_seconds": self.perception_seconds,
                "local_timings": self.local_timings.copy(),
                "observation_reads": self.observation_reads + self.encoder_monitor_reads,
                "monitor_reads": self.monitor_reads + self.encoder_monitor_reads,
                "tracking_stage_seconds": dict(self.tracker.stage_seconds),
                "visual_monitor_reads": self.monitor_reads, "encoder_monitor_reads": self.encoder_monitor_reads,
                "sam_calls": self.tracker.segmentation_calls, "sam_seconds": self.tracker.segmentation_seconds,
                "sam31_tracking_frames": self.tracker.tracking_frames,
                "segmentation_policy": "SAM3.1 mask registration and stateful video propagation"}

    def set_contact_profile(self, reference):
        if reference is not None:
            raise JevError("This RGB-D harness has no tactile target association or contact permission profiles")

    def execute_motion(self, motion):
        return self.motion.execute(motion)

    def preview_path(self, poses, *, sample_ik=True, **kwargs):
        preview = getattr(self.motion, "preview_path", None)
        if sample_ik and preview is not None:
            return preview(poses, **kwargs)

    def preview_transit_path(self, poses):
        return self.preview_path(poses, sample_ik=self.preview_transit_ik)

    def pickup_descent_conflict(self, active, measurement=None):
        """Bind the pre-contact scene to this waypoint for checking selected motor commands."""
        active.pickup_obstacles = None
        tool = self.spec.tool.get("geometry", {})
        if (tool.get("source") != "robolab_panda_gripper_open_target" or not active.poses
                or not any(t.gripper_target == "close" for t in active.plan.subtasks)):
            return None
        gaps = (self.capture_robot_state or {}).get("gripper_positions")
        if gaps is None:
            return None
        segments = list(pickup_segments(active, np.abs(gaps).sum(), tool["full_open_inner_pad_gap_m"]))
        if not segments:
            return None
        targets = {r.payload for r in self.placement_relations.values() if r.goal_id in active.plan.goal_links}
        target = getattr(active, "pickup_target", None) or pickup_target(active, self.spec, self.surfaces)
        if not target and len(targets) == 1:
            target = next(iter(targets))
        active.pickup_target = target
        camera = mask = cloud = None
        if (measurement and self.frame_digest and measurement.get("capture_sha256") == self.frame_digest
                and "geometry" in measurement and (measurement.get("target") == target or (not targets and not target))):
            surface = measurement["geometry"]
            target = measurement.get("target")
            camera = measurement.get("measurement_camera")
            mask = self.pickup_surface_masks.get((camera, tuple(surface.get("mask_box_xyxy_pixels", ()))))
            if mask is None:
                camera = None
            else:
                cloud = self._pickup_cloud(camera, self.frame if camera == "fixed" else self.wrist_frame)
        else:
            surface = self.surfaces.get(target)
        # If two tracked bodies overlap at the pinch, do not arbitrarily
        # remove one of them or skip the check. Keep both as measured depth.
        focused = set(getattr(active.plan, "focus_entity_ids", ()))
        ambiguous = not target and len(focused & self.surfaces.keys()) > 1
        if not surface and not ambiguous:
            return None
        views = self._pickup_views(camera, cloud, mask, target)
        # Use the support level, not the target's highest pixel. A shorter
        # object beside a tilted payload can block a finger just as easily.
        path = np.array([segments[0].start, *(segment.end for segment in segments)])
        low, high = path.min(axis=0) - .18, path.max(axis=0) + .18
        low[2] = max(low[2], pickup_depth_floor(surface, self._pickup_supports()))
        obstacles = dict(pickup_obstacles(views, surface, low, high))
        if hit := robolab_pickup_conflict(obstacles, segments, suggest_transit=True):
            return hit
        active.pickup_obstacles = obstacles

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

    def hold(self, reason):
        # The simulation has no background stepper; do not release, retreat or
        # initialize a pose. A hardware adapter must implement its own safe hold.
        self.motion.last_target = np.asarray(self.motion.get_robot_state()["joint_positions"])

    def read_camera(self):
        return self.camera_reader()

    def waypoint_visual_capture(self, camera="fixed"):
        """Return the latest same-capture RGB and tracked masks for display only."""
        frame = self.wrist_frame if camera == "wrist" else self.frame
        if frame is None:
            return None
        masks = self.wrist_masks if camera == "wrist" else self.tracker.masks
        return {
            "camera": camera, "frame": {**frame, "rgb": np.array(frame["rgb"], copy=True)},
            "masks": {name: np.array(mask, copy=True) for name, mask in masks.items()}
                     if self.tracker.tracking_error is None else {},
        }

    def close(self):
        self.tracker.close()
        if self.grounder is not None:
            self.grounder.close()
        if callable(getattr(self.motion, "close_self_filter", None)):
            self.motion.close_self_filter()
