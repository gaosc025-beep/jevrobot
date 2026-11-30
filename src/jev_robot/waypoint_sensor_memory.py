"""Bounded historical RGB-D patches for planning, never current sensor facts."""
from __future__ import annotations

import copy

import numpy as np
from scipy.spatial.transform import Rotation

from cap_policy.runtime.runtime_support import CONTROL_HZ
from jev_robot.waypoint_sensor_views import capture_digest, validate_capture


def _reference(motion):
    if not isinstance(motion, dict):
        return None
    translation = np.asarray(motion.get("translation_world_m", []), float)
    rotation = np.asarray(motion.get("rotation_world_from_reference", []), float)
    epoch = motion.get("epoch")
    if (type(epoch) is not int or translation.shape != (3,) or rotation.shape != (3, 3)
            or not np.isfinite(translation).all() or not np.isfinite(rotation).all()
            or not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(rotation), 1.)):
        return None
    return {"epoch": epoch, "translation_world_m": translation.tolist(),
            "rotation_world_from_reference": rotation.tolist()}


def _unchanged(before, after):
    return (after is not None and before["epoch"] == after["epoch"]
        and np.linalg.norm(np.subtract(before["translation_world_m"], after["translation_world_m"])) <= .003
        and Rotation.from_matrix(np.asarray(after["rotation_world_from_reference"])
            @ np.asarray(before["rotation_world_from_reference"]).T).magnitude() <= .02)


def _same_patch(left, right):
    normal, other = np.asarray(left["normal_world"]), np.asarray(right["normal_world"])
    low, high = np.asarray(left["bounds_world_m"])
    other_low, other_high = np.asarray(right["bounds_world_m"])
    return (abs(normal @ other) >= np.cos(np.deg2rad(2.))
        and abs(normal @ (np.asarray(right["point_world_m"]) - left["point_world_m"])) <= .002
        and np.all(np.maximum(low, other_low) <= np.minimum(high, other_high) + .002))


def _coverage(patch):
    bounds = np.asarray(patch["bounds_plane_m"])
    rows = patch["observed_rows_v_low_to_high"]
    return float(np.prod(bounds[1] - bounds[0])) * sum(row.count("1") for row in rows) / sum(map(len, rows))


class ScenePatchMemory:
    """Retain exact finite measurements without merging, moving or filling them."""

    def __init__(self, *, maximum=48, maximum_per_region=12, max_age_seconds=30.):
        if (type(maximum) is not int or type(maximum_per_region) is not int
                or min(maximum, maximum_per_region) < 1
                or not np.isfinite(max_age_seconds) or max_age_seconds <= 0):
            raise ValueError("Historical patch retention must be finite, positive and bounded")
        self.maximum, self.maximum_per_region = maximum, maximum_per_region
        self.max_age_seconds = max_age_seconds
        self.episode = self.step = None
        self.records = []

    def observe(self, *, episode, control_steps, views, captures, motions, parents, visible_ids):
        if self.episode != episode or (self.step is not None and control_steps < self.step):
            self.records.clear()
        self.episode, self.step = episode, control_steps
        references = {name: _reference(motion) for name, motion in motions.items() if name in visible_ids}
        self.records = [record for record in self.records
            if 0 <= (control_steps - record["control_steps"]) / CONTROL_HZ <= self.max_age_seconds
            and all(_unchanged(reference, references.get(name))
                    for name, reference in record["reference_motion"].items())]
        for view, regions in views.items():
            capture = captures[view]
            calibration = validate_capture(capture)
            provenance = {"capture_sha256": capture_digest(capture), "camera": view,
                "calibration": {"intrinsics": np.asarray(calibration.intrinsics).tolist(),
                    "camera_to_world": np.asarray(calibration.camera_to_world).tolist(),
                    "width": calibration.width, "height": calibration.height}}
            for name, region in regions.items():
                names, identifier = [], name
                while identifier is not None and identifier not in names:
                    names.append(identifier)
                    identifier = parents.get(identifier)
                if any(references.get(identifier) is None for identifier in names):
                    continue
                for patch in region["surface_planes"]:
                    previous = next((record for record in self.records
                        if record["query_region_id"] == name and _same_patch(record["surface_plane"], patch)), None)
                    if previous is not None:
                        if _coverage(patch) < .9 * _coverage(previous["surface_plane"]):
                            continue
                        self.records.remove(previous)
                    self.records.append({"query_region_id": name, "control_steps": control_steps,
                        "provenance": copy.deepcopy(provenance), "surface_plane": copy.deepcopy(patch),
                        "query_bounds_world_m": copy.deepcopy(region["query_bounds_world_m"]),
                        "reference_motion": {identifier: copy.deepcopy(references[identifier]) for identifier in names}})
                    matching = [record for record in self.records if record["query_region_id"] == name]
                    if len(matching) > self.maximum_per_region:
                        self.records.remove(min(matching, key=lambda record: record["control_steps"]))
        self.records = sorted(self.records, key=lambda record: record["control_steps"])[-self.maximum:]
        historical = []
        provenance = {}
        for record in self.records:
            current = [patch for regions in views.values()
                for patch in regions.get(record["query_region_id"], {}).get("surface_planes", [])]
            if record["control_steps"] >= control_steps or any(_same_patch(record["surface_plane"], patch) for patch in current):
                continue
            source = record["provenance"]
            capture_id = source["capture_sha256"] + ":" + source["camera"]
            provenance[capture_id] = copy.deepcopy(source)
            historical.append({key: copy.deepcopy(value) for key, value in record.items() if key != "provenance"})
            historical[-1].update(capture_ref=capture_id,
                age_physics_seconds=(control_steps - record["control_steps"]) / CONTROL_HZ,
                current_measurement=False, static_patch_assumption_verified=False)
        return {"episode_id": episode, "records": historical, "captures": provenance,
            "scope": "Historical finite RGB-D patches, not current observations or object geometry. "
                "Query-region membership is not patch identity/attachment. No matched reference translation, "
                "rotation or identity change was detected within retention bounds; this does not prove the "
                "unassigned patch stayed static. These are conditional planning evidence only: no hidden "
                "extent, filled holes, current visibility/contact/support, free-space certificate or goal proof. "
                "Current entry, maintenance, safety and completion conditions still require current facts."}
