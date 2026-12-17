"""Calibrated correspondences from measured surfaces only."""
from __future__ import annotations

import numpy as np

from cap_policy.robotics.perception import (
    project_world_points,
    unproject_depth,
)
from jev_robot.waypoint_sensor_views import validate_capture


def project_surface(points, calibration):
    return project_world_points(np.asarray(points, float).reshape(-1, 3), calibration)


def surface_correspondences(source_cloud, source_rgb, support, target, *, target_cloud=None, calibration=None):
    """Remeasure an identified patch; never fill target depth with old coordinates."""
    calibration = calibration or validate_capture(target)
    if target_cloud is None:
        target_cloud = unproject_depth(target["depth_m"], calibration)
    points = source_cloud[support]
    colors = source_rgb[support]
    indices, xy, _ = project_surface(points, calibration)
    if len(indices) < 30:
        return None
    measured = target_cloud[xy[:, 1], xy[:, 0]]
    matches = np.isfinite(measured).all(axis=1)
    matches &= np.linalg.norm(measured - points[indices], axis=1) <= .01
    matches &= np.max(np.abs(target["rgb"][xy[:, 1], xy[:, 0]].astype(int)
                             - colors[indices].astype(int)), axis=1) <= 35
    if target.get("robot_self_mask") is not None:
        matches &= ~target["robot_self_mask"][xy[:, 1], xy[:, 0]]
    pixels, source = xy[matches], points[indices[matches]]
    if len(pixels) < 30:
        return None
    _, unique = np.unique(pixels[:, 0] * calibration.height + pixels[:, 1], return_index=True)
    pixels, source = pixels[unique], source[unique]
    if len(pixels) < 30:
        return None
    displacement = np.median(target_cloud[pixels[:, 1], pixels[:, 0]] - source, axis=0)
    mask = np.zeros(target["depth_m"].shape, bool)
    mask[pixels[:, 1], pixels[:, 0]] = True
    return {"mask": mask, "translation_world_m": displacement.tolist(), "matched_pixels": len(pixels)}


def occluded_sorting_view(fixed, wrist, container, support, previous=None):
    """Locate wrist surfaces hidden by the destination. Return view cues only, never grasp points."""
    from scipy.ndimage import find_objects, label
    from scipy.spatial import ConvexHull, QhullError

    outline = np.asarray(container.get("surface_samples_world_m", []), float)
    if len(outline) < 4 or not np.isfinite(outline).all():
        return None
    try:
        hull = ConvexHull(outline[:, :2]).equations
    except QhullError:
        return None
    table_z = support["position"][2]
    rim_z = container["bounds"][1][2]
    if rim_z - table_z < .03:
        return None
    fixed_cal, wrist_cal = validate_capture(fixed), validate_capture(wrist)

    def outside(points):
        return (points[:, :2] @ hull[:, :2].T + hull[:, 2]).max(axis=1)

    # Sample low raised surfaces near the outside of the bin, excluding fingers.
    stride = max(1, min(wrist["depth_m"].shape) // 256)
    rows, cols = np.mgrid[0:wrist_cal.height:stride, 0:wrist_cal.width:stride]
    cloud = unproject_depth(wrist["depth_m"], wrist_cal, pixels_rc=(rows, cols))
    raised = (cloud[..., 2] > table_z + .01) & (cloud[..., 2] < rim_z - .01)
    if wrist.get("robot_self_mask") is not None:
        raised &= ~wrist["robot_self_mask"][rows, cols]
    y, x = np.nonzero(raised)
    gap = outside(cloud[y, x])
    near = (gap > .012) & (gap < .16)
    y, x = y[near], x[near]
    ids, pixels, depth = project_surface(cloud[y, x], fixed_cal)
    u, v = pixels.T
    front = unproject_depth(fixed["depth_m"], fixed_cal, pixels_rc=(v, u))
    hidden = ((fixed["depth_m"][v, u] < depth - .015) & (outside(front) < .015)
              & (front[:, 2] <= rim_z + .01) & (front[:, 2] >= table_z))
    if fixed.get("robot_self_mask") is not None:
        hidden &= ~fixed["robot_self_mask"][v, u]
    mask = np.zeros_like(raised)
    mask[y[ids[hidden]], x[ids[hidden]]] = True
    components, count = label(mask, np.ones((3, 3)))
    if count:
        largest = np.bincount(components.ravel())[1:].argmax() + 1
        points = cloud[components == largest]
        if len(points) >= 30 and np.linalg.norm(np.ptp(points[:, :2], axis=0)) > .02:
            sy, sx = find_objects(components)[largest - 1]
            return {"evidence": "raised_surface_outside_container_occluded_in_fixed_view",
                    "wrist_fragment_xyxy_pixels": [sx.start * stride, sy.start * stride,
                        min(sx.stop * stride, wrist_cal.width), min(sy.stop * stride, wrist_cal.height)],
                    "inspect_world_m": np.median(points, axis=0).round(4).tolist()}

    if previous is not None:
        # A different pickup can temporarily take the fragment out of view.
        # Retire the old cue once that location is back near the optical axis.
        _, pixels, _ = project_surface([previous], wrist_cal)
        size = np.array([wrist_cal.width, wrist_cal.height])
        if not len(pixels) or np.any(np.abs(pixels[0] / size - .5) > .25):
            return {"evidence": "previous_wrist_fragment_recheck_only", "inspect_world_m": previous}

    # Continue sight lines through the far rim toward the support. The shadow
    # is a search area, not evidence of an object at the estimated location.
    eye = fixed_cal.camera_to_world[:3, 3]
    rim = outline[(outline[:, 2] >= rim_z - .01) & (outline[:, 2] < eye[2] - .01)]
    shadow = rim + (rim - eye) * ((rim[:, 2:] - table_z) / (eye[2] - rim[:, 2:])) * .5
    low, high = np.asarray(support["bounds"])
    shadow = shadow[(outside(shadow) > .02) & (shadow[:, :2] >= low[:2]).all(axis=1)
                    & (shadow[:, :2] <= high[:2]).all(axis=1)]
    if len(shadow):
        return {"evidence": "possible_blind_area_behind_container",
                "inspect_world_m": shadow.mean(axis=0).round(4).tolist()}
