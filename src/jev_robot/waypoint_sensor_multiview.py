"""Calibrated correspondences and visibility predictions from measured surfaces only."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy.spatial.transform import Rotation

from cap_policy.robotics.perception import (
    CameraCalibration,
    project_world_points,
    unproject_depth,
)
from jev_robot.waypoint_sensor_views import validate_capture
from jev_robot.waypoint_sensor_geometry import measured_surface_planes


def nearby_surface_patches(frame, geometry):
    """Measure unassigned scene patches near current registered surfaces.

    These are independent same-tick observations, not new object masks. In
    particular a second view can contribute a new patch even while the first
    view still tracks the entity. Neighborhood membership is not identity.
    """
    calibration = validate_capture(frame)
    cloud = unproject_depth(frame["depth_m"], calibration)
    depth = np.asarray(frame["depth_m"])
    valid = (np.isfinite(cloud).all(axis=2) & np.isfinite(depth)
             & (depth > calibration.near_m) & (depth < calibration.far_m))
    if frame.get("robot_self_mask") is not None:
        valid &= ~frame["robot_self_mask"]
    result = {}
    for name, measured in geometry.items():
        bounds = np.asarray(measured.get("bounds", []), float)
        if (bounds.shape != (2, 3) or not np.isfinite(bounds).all()
                or np.any(bounds[0] > bounds[1])):
            continue
        margin = max(.01, .25 * float(np.linalg.norm(bounds[1] - bounds[0])))
        low, high = bounds[0] - margin, bounds[1] + margin
        local = valid & np.all((cloud >= low) & (cloud <= high), axis=2)
        patches = measured_surface_planes(local, cloud, maximum=12)
        if patches:
            result[name] = {"query_bounds_world_m": [low.tolist(), high.tolist()],
                            "surface_planes": patches}
    return result


def project_surface(points, calibration):
    return project_world_points(np.asarray(points, float).reshape(-1, 3), calibration)


def surface_correspondences(source_cloud, source_rgb, support, target, *, target_cloud=None):
    """Remeasure an identified patch; never fill target depth with old coordinates."""
    calibration = validate_capture(target)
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
    _, unique = np.unique(pixels, axis=0, return_index=True)
    pixels, source = pixels[unique], source[unique]
    if len(pixels) < 30:
        return None
    displacement = np.median(target_cloud[pixels[:, 1], pixels[:, 0]] - source, axis=0)
    mask = np.zeros(target["depth_m"].shape, bool)
    mask[pixels[:, 1], pixels[:, 0]] = True
    return {"mask": mask, "translation_world_m": displacement.tolist(), "matched_pixels": len(pixels)}


def wrist_calibration_at_pose(frame, state, position, orientation):
    """Move the same-tick hand-eye calibration using robot FK, not scene state."""
    calibration = validate_capture(frame)
    current = np.eye(4)
    current[:3, :3] = Rotation.from_quat(state["eef_quaternion_xyzw"]).as_matrix()
    current[:3, 3] = state["eef_position"]
    candidate = np.eye(4)
    candidate[:3, :3], candidate[:3, 3] = orientation, position
    return replace(calibration, camera_to_world=candidate @ np.linalg.solve(current, calibration.camera_to_world))


def predicted_visible_pixels(points, scene_points, calibration, robot_depth):
    """A visibility admission hypothesis; execution must still remeasure the patch."""
    if not isinstance(calibration, CameraCalibration):
        calibration = CameraCalibration(**calibration)
    _, scene_xy, scene_z = project_surface(scene_points, calibration)
    depth = np.full((calibration.height, calibration.width), np.inf)
    np.minimum.at(depth, (scene_xy[:, 1], scene_xy[:, 0]), scene_z)
    _, xy, z = project_surface(points, calibration)
    if not len(xy):
        return 0
    visible = z <= depth[xy[:, 1], xy[:, 0]] + .01
    predicted_robot = robot_depth[xy[:, 1], xy[:, 0]]
    visible &= ~np.isfinite(predicted_robot) | (predicted_robot >= z - .002)
    return len(np.unique(xy[visible], axis=0))
