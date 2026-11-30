"""Measured multi-view inputs, with explicit metric depth and pixel conventions."""
from __future__ import annotations

import hashlib
from dataclasses import replace

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from cap_policy.robotics.perception import (
    CameraCalibration,
    project_world_points,
    unproject_depth,
    world_to_camera,
)
from jev_robot.client import JevError


def sensor_camera_options(options, *, min_dimension=1024):
    """Request actual higher-resolution RGB-D, preserving calibrated optical rays."""
    if min_dimension is None or min_dimension < 1:
        raise ValueError("Minimum waypoint camera dimension must be positive")
    calibration = options.get("camera_calibration")
    if calibration is None or max(calibration.width, calibration.height) >= min_dimension:
        return options
    scale = min_dimension / max(calibration.width, calibration.height)
    width, height = round(calibration.width * scale), round(calibration.height * scale)
    intrinsics = np.diag([width / calibration.width, height / calibration.height, 1.]) @ calibration.intrinsics
    return {**options, "camera_calibration": replace(calibration, width=width, height=height, intrinsics=intrinsics)}


def validate_capture(frame):
    rgb, depth = np.asarray(frame["rgb"]), np.asarray(frame["depth_m"])
    calibration = CameraCalibration(**frame["calibration"])
    if (rgb.dtype != np.uint8 or rgb.shape != (calibration.height, calibration.width, 3)
            or depth.shape != rgb.shape[:2] or not np.issubdtype(depth.dtype, np.number)):
        raise JevError("RGB-D capture and same-tick calibration are not aligned")
    if not np.any(np.isfinite(depth) & (depth > 0) & (depth < calibration.far_m)):
        raise JevError("RGB-D camera returned no usable metric depth")
    return calibration


def capture_digest(frame):
    return _capture_digest(frame, validate_capture(frame))


def _capture_digest(frame, calibration):
    digest = hashlib.sha256()
    for value in (frame["rgb"], frame["depth_m"], calibration.intrinsics, calibration.camera_to_world):
        digest.update(np.ascontiguousarray(value))
    return digest.hexdigest()


def view_packet(frame, name, *, masks=None, include_metric_samples=True):
    calibration = validate_capture(frame)
    rgb, depth = np.asarray(frame["rgb"]), np.asarray(frame["depth_m"])
    # The preview uses optical depth at every pixel. Only the 9x9 sample grid
    # needs world coordinates; detail crops have no such grid.
    z = np.asarray(depth, dtype=np.float64)
    valid = np.isfinite(z) & (z > 0) & (z < calibration.far_m)
    near, far = np.percentile(depth[valid], [2, 98])
    far = max(float(far), float(near) + 1e-6)
    gray = np.zeros(depth.shape, np.uint8)
    gray[valid] = (32 + 223 * np.clip((far - depth[valid]) / (far - near), 0, 1)).astype(np.uint8)
    samples = None
    if include_metric_samples:
        rows, cols = np.meshgrid(np.linspace(0, calibration.height - 1, 9).round().astype(int),
                                 np.linspace(0, calibration.width - 1, 9).round().astype(int), indexing="ij")
        points = unproject_depth(depth, calibration, pixels_rc=(rows, cols))
        keep = np.isfinite(points).all(axis=2)
        samples = [{"pixel_xy": [int(c), int(r)], "depth_m": float(depth[r, c]), "world_m": point.tolist()}
                   for r, c, point in zip(rows[keep], cols[keep], points[keep])]
    image = Image.fromarray(rgb)
    if masks:
        draw = ImageDraw.Draw(image)
        for identifier, mask in masks.items():
            rows, columns = np.nonzero(mask)
            if len(rows):
                box = [int(columns.min()), int(rows.min()), int(columns.max()), int(rows.max())]
                draw.rectangle(box, outline=(255, 55, 70), width=2)
                draw.text((box[0], max(0, box[1] - 12)), identifier, fill=(255, 55, 70), stroke_width=1)
    metadata = {"camera": name, "capture_sha256": _capture_digest(frame, calibration),
        "image_size_wh": [calibration.width, calibration.height], "calibration": calibration.to_dict(),
        "depth_preview": {"black": "invalid depth", "gray_255_m": float(near), "gray_32_m": far,
                          "clipped_outside_range": True, "kind": "metric_optical_depth_not_ray_distance"},
        "pixel_convention": "original image integer [column,row]; rays use pixel centers +0.5"}
    if samples is not None:
        metadata["metric_samples"] = samples
    return metadata, [np.asarray(image), np.repeat(gray[..., None], 3, axis=2)]


def registration_details(frame):
    """Overlapping native-pixel views for identity, never a second box frame."""
    validate_capture(frame)
    rgb = np.asarray(frame["rgb"])
    height, width = rgb.shape[:2]
    if min(width, height) < 512:
        return [], [], []
    crop_width, crop_height = round(width * .65), round(height * .65)
    metadata, images, labels = [], [], []
    for y in (0, height - crop_height):
        for x in (0, width - crop_width):
            label = f"fixed RGB detail {len(images) + 1}"
            metadata.append({"image_label": label, "source_camera": "fixed",
                "source_box_xyxy_pixels": [x, y, x + crop_width, y + crop_height],
                "image_size_wh": [crop_width, crop_height], "resampled": False,
                "localization": "identity detail only; return all boxes in FIRST fixed RGB coordinates"})
            images.append(rgb[y:y + crop_height, x:x + crop_width].copy())
            labels.append(label)
    return metadata, images, labels


def target_details(frame, masks, entity_ids, *, entity_groups=None, limit=4):
    """Native RGB-D crops retain small goal objects in Jev's overview board."""
    calibration = validate_capture(frame)
    if min(calibration.width, calibration.height) < 512:
        return [], [], []
    metadata, images, labels = [], [], []
    groups = ([(name, [name]) for name in dict.fromkeys(entity_ids)] if entity_groups is None else entity_groups)
    for name, identifiers in groups:
        if len(metadata) >= limit:
            break
        supports = [masks[identifier] for identifier in identifiers if identifier in masks]
        if not supports:
            continue
        mask = np.logical_or.reduce(supports)
        if mask.sum() < 30:
            continue
        rows, columns = np.nonzero(mask)
        margin = max(16, round(max(np.ptp(rows), np.ptp(columns)) * .15))
        x0, x1 = max(0, int(columns.min()) - margin), min(calibration.width, int(columns.max()) + margin + 1)
        y0, y1 = max(0, int(rows.min()) - margin), min(calibration.height, int(rows.max()) + margin + 1)
        if (x1 - x0) * (y1 - y0) > .8 * calibration.width * calibration.height:
            context = _local_visible_context(frame, supports, calibration)
            if context is None:
                continue
            rows, columns = np.nonzero(context)
            margin = max(24, round(max(np.ptp(rows), np.ptp(columns)) * .35))
            x0, x1 = max(0, int(columns.min()) - margin), min(calibration.width, int(columns.max()) + margin + 1)
            y0, y1 = max(0, int(rows.min()) - margin), min(calibration.height, int(rows.max()) + margin + 1)
            if (x1 - x0) * (y1 - y0) > .8 * calibration.width * calibration.height:
                continue
        label = "fixed detail " + name
        item, pair = _detail_packet(frame, calibration, (x0, y0, x1, y1), label)
        coverage = {identifier: {"current_support_pixels": int(masks[identifier].sum()),
            "included_support_pixels": int(masks[identifier][y0:y1, x0:x1].sum())}
            for identifier in identifiers if identifier in masks}
        complete = all(value["current_support_pixels"] == value["included_support_pixels"]
                       for value in coverage.values())
        item.update(entity_id=name if entity_groups is None else None, entity_ids=identifiers,
                    goal_id=None if entity_groups is None else name,
                    source_camera="fixed", source_box_xyxy_pixels=[x0, y0, x1, y1],
                    resampled=False, full_entity_support_in_crop=complete, entity_support_coverage=coverage,
                    semantics="same-tick visible target crop, not hidden geometry or a new view; "
                        + ("complete current mask support" if complete else
                           "small entities and nearest measured patches of larger entities only; "
                           "cropped-out surfaces are not shown and no support/contact relation is inferred"))
        metadata.append(item)
        images.extend(pair)
        labels.extend([label + " RGB", label + " metric depth"])
    return metadata, images, labels


def _detail_packet(frame, calibration, box, label):
    x0, y0, x1, y1 = box
    intrinsics = calibration.intrinsics.copy()
    intrinsics[:2, 2] -= [x0, y0]
    cropped = replace(calibration, width=x1 - x0, height=y1 - y0, intrinsics=intrinsics)
    return view_packet({"rgb": frame["rgb"][y0:y1, x0:x1], "depth_m": frame["depth_m"][y0:y1, x0:x1],
                        "calibration": cropped.to_dict()}, label, include_metric_samples=False)


def wrist_opening_detail(frame, goal_id, entity_ids, opening_samples):
    """Use projected opening points to frame current wrist pixels, not to label them."""
    samples = np.asarray(opening_samples)
    if samples.ndim != 2 or samples.shape[1] != 3 or len(samples) < 4:
        return None
    calibration = validate_capture(frame)
    _, pixels, _ = project_world_points(samples, calibration)
    if len(pixels) < 4:
        return None
    low, high = pixels.min(axis=0), pixels.max(axis=0) + 1
    margin = max(24, round(max(high - low) * .25))
    x0, y0 = np.maximum(low - margin, 0).tolist()
    x1, y1 = np.minimum(high + margin, [calibration.width, calibration.height]).tolist()
    if (x1 - x0) * (y1 - y0) > .8 * calibration.width * calibration.height:
        return None  # The overview already shows this region at essentially the same scale.
    depth = frame["depth_m"][y0:y1, x0:x1]
    if not np.any(np.isfinite(depth) & (depth > calibration.near_m) & (depth < calibration.far_m)):
        return None
    label = "wrist opening " + goal_id
    metadata, images = _detail_packet(frame, calibration, (x0, y0, x1, y1), label)
    metadata.update(goal_id=goal_id, entity_ids=entity_ids, source_camera="wrist", resampled=False,
        source_box_xyxy_pixels=[x0, y0, x1, y1],
        semantics="Same-tick wrist pixels framed by the projected measured opening. Projection is a crop hint only, "
                  "not wrist segmentation, visibility of the projected points, or proof of containment.")
    return metadata, images, [label + " RGB", label + " metric depth"]


def _local_visible_context(frame, supports, calibration):
    from scipy.spatial import cKDTree

    areas = [int(mask.sum()) for mask in supports]
    anchors = [mask for mask, area in zip(supports, areas) if area <= max(areas) * .25]
    if len(supports) < 2 or not anchors:
        return None
    context = np.logical_or.reduce(anchors).copy()
    cloud = unproject_depth(frame["depth_m"], calibration)
    finite = np.isfinite(cloud).all(axis=2)
    points = cloud[context & finite]
    if len(points) < 30:
        return None
    tree = cKDTree(points)
    for mask, area in zip(supports, areas):
        if area <= max(areas) * .25:
            continue
        rows, columns = np.nonzero(mask & finite)
        if len(rows) < 30:
            return None
        distances = tree.query(cloud[rows, columns])[0]
        nearby = distances <= distances.min() + .01
        context[rows[nearby], columns[nearby]] = True
    return context


def _co_moving_envelopes(frame, calibration, supports):
    depth = np.asarray(frame["depth_m"])
    robot = (np.zeros(depth.shape, bool) if frame.get("robot_self_mask") is None else
             np.asarray(frame["robot_self_mask"]))
    result = []
    for name, support in supports.items():
        support = np.asarray(support)
        if support.dtype != bool or support.shape != depth.shape:
            continue
        valid = (support & ~robot & np.isfinite(depth)
                 & (depth > calibration.near_m) & (depth < calibration.far_m))
        rows, columns = np.nonzero(valid)
        if len(rows) < 30:
            continue
        result.append({"entity_id": name, "current_measured_pixels": len(rows),
            "box_xyxy_pixels": [int(columns.min()), int(rows.min()), int(columns.max()) + 1, int(rows.max()) + 1],
            "optical_depth_range_m": [float(depth[valid].min()), float(depth[valid].max())]})
    return result


def _fixed_tcp_gaze(target, tcp, tool_rotation, mount_position, mount_rotation, ray):
    from scipy.spatial.transform import Rotation

    candidate = tool_rotation.copy()
    for _ in range(16):
        direction = target - (tcp + candidate @ mount_position)
        length = float(np.linalg.norm(direction))
        if length <= 1e-6:
            return None, None
        direction /= length
        axis = candidate @ mount_rotation @ ray
        residual = float(np.arccos(np.clip(np.dot(axis, direction), -1., 1.)))
        if residual <= .001:
            break
        adjustment, _ = Rotation.align_vectors(direction, axis)
        candidate = adjustment.as_matrix() @ candidate
    direction = target - (tcp + candidate @ mount_position)
    length = float(np.linalg.norm(direction))
    residual = (float(np.arccos(np.clip(np.dot(candidate @ mount_rotation @ ray, direction / length), -1., 1.)))
                if length > 1e-6 else None)
    return (candidate if residual is not None and residual <= .01 else None), residual


def _conditional_gaze_projection(samples, calibration, envelopes, robot_depth):
    indices, pixels, _ = project_world_points(samples, calibration)
    optical = world_to_camera(samples, calibration)
    blocked = np.zeros(len(pixels), bool)
    for envelope in envelopes:
        x0, y0, x1, y1 = envelope["box_xyxy_pixels"]
        blocked |= ((pixels[:, 0] >= x0) & (pixels[:, 0] < x1)
                    & (pixels[:, 1] >= y0) & (pixels[:, 1] < y1)
                    & (optical[indices, 2] > envelope["optical_depth_range_m"][0] + .01))
    robot_blocked = robot_depth[pixels[:, 1], pixels[:, 0]] < optical[indices, 2] - .01
    return {"in_frame_sample_pixels": len(np.unique(pixels, axis=0)),
        "near_field_envelope_blocked_sample_pixels": len(np.unique(pixels[blocked], axis=0)),
        "robot_self_blocked_sample_pixels": len(np.unique(pixels[robot_blocked], axis=0)),
        "outside_near_field_envelope_sample_pixels": len(np.unique(pixels[~blocked], axis=0)),
        "outside_conditional_occluders_sample_pixels": len(np.unique(pixels[~(blocked | robot_blocked)], axis=0))}


def wrist_gaze_guidance(frame, robot_state, geometry, *, co_moving_supports=None):
    from scipy.spatial.transform import Rotation

    calibration = validate_capture(frame)
    tcp = np.asarray(robot_state["eef_position"], float)
    tool_rotation = Rotation.from_quat(robot_state["eef_quaternion_xyzw"]).as_matrix()
    camera = calibration.camera_to_world
    mount_position = tool_rotation.T @ (camera[:3, 3] - tcp)
    mount_rotation = tool_rotation.T @ camera[:3, :3]
    co_moving_supports = {} if co_moving_supports is None else co_moving_supports
    envelopes = _co_moving_envelopes(frame, calibration, co_moving_supports)
    depth = np.asarray(frame["depth_m"])
    robot_support = (np.zeros(depth.shape, bool) if frame.get("robot_self_mask") is None else
                     np.asarray(frame["robot_self_mask"]))
    robot_support = (robot_support & np.isfinite(depth)
                     & (depth > calibration.near_m) & (depth < calibration.far_m))
    robot_depth = np.where(robot_support, depth, np.inf)
    targets = {}
    for name, surface in geometry.items():
        target = np.asarray(surface["position"], float)
        optical = world_to_camera(target.reshape(1, 3), calibration)[0]
        distance = float(np.linalg.norm(optical))
        if distance <= 1e-6:
            targets[name] = {"status": "target_at_camera_origin", "candidate_tcp_orientation_xyzw": None}
            continue
        pixel = calibration.intrinsics @ optical
        pixel = (pixel[:2] / pixel[2]
                 if np.isfinite(optical).all() and calibration.near_m < optical[2] < calibration.far_m
                 else None)
        samples = np.asarray(surface.get("surface_samples_world_m", []), float).reshape(-1, 3)
        sample_indices, selected, _ = project_world_points(samples, calibration)
        sample_optical = world_to_camera(samples, calibration)
        depths = np.asarray(frame["depth_m"])[selected[:, 1], selected[:, 0]]
        usable = np.isfinite(depths) & (depths > calibration.near_m) & (depths < calibration.far_m)
        consistent = usable & (np.abs(depths - sample_optical[sample_indices, 2]) <= .01)
        occluded = usable & (depths < sample_optical[sample_indices, 2] - .01)
        robot = (np.zeros(len(selected), bool) if frame.get("robot_self_mask") is None else
                 np.asarray(frame["robot_self_mask"])[selected[:, 1], selected[:, 0]])
        consistent &= ~robot
        visible_pixels = len(np.unique(selected[consistent], axis=0))
        occluded_pixels = len(np.unique(selected[occluded], axis=0))
        view_status = ("outside_current_view" if not len(selected) else
                       "measured_support" if visible_pixels >= 30 else
                       "partial_support" if visible_pixels else
                       "occluded" if occluded_pixels else "unresolved_depth")
        candidates = []
        pixels = [calibration.intrinsics[:2, 2].tolist()]
        if envelopes and name not in co_moving_supports:
            pixels.extend([[x * calibration.width, y * calibration.height]
                           for x in (.1, .5, .9) for y in (.1, .5, .9)])
        if name not in co_moving_supports:
            for index, gaze_pixel in enumerate(pixels):
                ray = np.linalg.solve(calibration.intrinsics, [*gaze_pixel, 1.])
                ray /= np.linalg.norm(ray)
                candidate, residual = _fixed_tcp_gaze(target, tcp, tool_rotation, mount_position, mount_rotation, ray)
                if candidate is None:
                    continue
                pose = np.eye(4)
                pose[:3, :3], pose[:3, 3] = candidate @ mount_rotation, tcp + candidate @ mount_position
                projected = _conditional_gaze_projection(samples, replace(calibration, camera_to_world=pose),
                                                        envelopes, robot_depth)
                angle = float(Rotation.from_matrix(candidate @ tool_rotation.T).magnitude())
                candidates.append({"orientation": candidate, "pixel": gaze_pixel, "residual": residual,
                    "projection": projected, "centered": index == 0,
                    "rank": (projected["outside_conditional_occluders_sample_pixels"],
                             projected["in_frame_sample_pixels"], -angle)})
        selected_candidate = max(candidates, key=lambda item: item["rank"], default=None)
        centered = next((item for item in candidates if item["centered"]), None)
        accepted = selected_candidate is not None
        targets[name] = {"status": "co_moving_view_invariant" if name in co_moving_supports else
            "geometric_candidate" if accepted else "no_converged_fixed_tcp_gaze",
            "measured_target_world_m": target.tolist(), "current_median_optical_m": optical.tolist(),
            "current_median_pixel_xy": None if pixel is None else pixel.tolist(),
            "current_angle_off_optical_axis_rad": float(np.arccos(np.clip(optical[2] / distance, -1., 1.))),
            "sampled_surface_points": len(samples), "in_frame_sample_pixels": len(np.unique(selected, axis=0)),
            "same_tick_depth_consistent_sample_pixels": visible_pixels,
            "depth_occluded_sample_pixels": occluded_pixels,
            "robot_occluded_sample_pixels": len(np.unique(selected[occluded & robot], axis=0)),
            "unknown_depth_sample_pixels": len(np.unique(selected[~usable], axis=0)),
            "current_view_status": view_status,
            "candidate_tcp_position_world_m": tcp.tolist(),
            "candidate_tcp_orientation_xyzw": Rotation.from_matrix(selected_candidate["orientation"]).as_quat().tolist()
                if accepted else None,
            "candidate_gaze_error_rad": selected_candidate["residual"] if accepted else None,
            "candidate_optical_pixel_xy": selected_candidate["pixel"] if accepted else None,
            "conditional_candidate_projection": selected_candidate["projection"] if accepted and envelopes else None,
            "conditional_centered_projection": centered["projection"] if centered is not None and envelopes else None}
    return {"source": "same_tick_wrist_calibration_encoder_FK_and_measured_visible_surfaces",
        "camera_mount_in_tcp": {"position_m": mount_position.tolist(), "rotation_matrix": mount_rotation.tolist()},
        "conditional_occlusion_model": {"current_co_moving_supports": envelopes,
            "current_robot_self_pixels": int(robot_support.sum()),
            "assumptions": "Planning hypothesis only: currently co-moving measured patches remain rigid to the tool, "
                "current CAD-consistent wrist robot depth retains its optical support, and the target stays at its "
                "current measured world position. This is not a future arm-posture model. Bounding rectangles conservatively "
                "interpolate sparse support; they are not measured full silhouettes. Counts outside those envelopes "
                "are not free rays or predicted visibility; changing arm geometry and unmeasured occluders remain unresolved."},
        "targets": targets, "scope": "Planning-only geometric gaze suggestions, not executed motion, task evidence, "
            "IK admission or collision clearance. Sample counts are sparse lower bounds, not complete visibility or identity proof. "
            "Current view diagnostics do not predict candidate visibility. Conditional projection rankings are separate hypotheses. "
            "Candidates rotate about the CURRENT TCP; a tool-mounted camera and rigidly carried item move together, "
            "so aiming an external target off-axis may avoid that conditional silhouette, but cannot reveal a new side of the carried item. "
            "First choose a measured safe retreat/viewpoint or prerequisite interaction if necessary. "
            "Every selected pose must pass the original trajectory, IK, joint-limit and fixed-camera visibility guards."}


def image_board(images, labels):
    """Jev accepts one image; use labelled equal-size panels without cropping."""
    columns = 2 if len(images) <= 6 else 4
    rows = (len(images) + columns - 1) // columns
    native = max(max(image.shape[:2]) for image in images)
    size = min(max(384, native), 1568 // columns, 1568 // rows - 24)
    board = Image.new("RGB", (size * columns, (size + 24) * rows), (20, 20, 20))
    draw = ImageDraw.Draw(board)
    for index, (rgb, label) in enumerate(zip(images, labels)):
        x, y = (index % columns) * size, (index // columns) * (size + 24)
        draw.text((x + 8, y + 6), label, fill=(255, 255, 255))
        board.paste(ImageOps.pad(Image.fromarray(rgb), (size, size)), (x, y + 24))
    return np.asarray(board)
