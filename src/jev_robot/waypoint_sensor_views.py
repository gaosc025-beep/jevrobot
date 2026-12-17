"""Measured multi-view inputs, with explicit metric depth and pixel conventions."""
from __future__ import annotations

import hashlib
from dataclasses import replace

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from cap_policy.robotics.perception import CameraCalibration, project_world_points
from jev_robot.client import JevError
from jev_robot.waypoint_sensor_geometry import mask_window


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
    calibration = validate_capture(frame)
    digest = hashlib.sha256()
    for value in (frame["rgb"], frame["depth_m"], calibration.intrinsics, calibration.camera_to_world):
        digest.update(np.ascontiguousarray(value))
    return digest.hexdigest()


def _depth_preview(depth, far_m):
    valid = np.isfinite(depth) & (depth > 0) & (depth < far_m)
    measured = depth[valid]
    if not measured.size:
        return None
    near, far = np.percentile(measured, [2, 98])
    far = max(float(far), float(near) + 1e-6)
    gray = np.zeros(depth.shape, np.uint8)
    gray[valid] = (32 + 223 * np.clip((far - measured) / (far - near), 0, 1)).astype(np.uint8)
    return np.repeat(gray[..., None], 3, axis=2), float(near), far


def view_packet(frame, name, *, masks=None):
    calibration = validate_capture(frame)
    preview, near, far = _depth_preview(frame["depth_m"], calibration.far_m)
    rgb = np.asarray(frame["rgb"])
    image = Image.fromarray(rgb)
    if masks:
        draw = ImageDraw.Draw(image)
        for identifier, mask in masks.items():
            y, x = mask_window(mask)
            if x.stop > x.start:
                box = [x.start, y.start, x.stop - 1, y.stop - 1]
                draw.rectangle(box, outline=(255, 55, 70), width=2)
                draw.text((box[0], max(0, box[1] - 12)), identifier, fill=(255, 55, 70), stroke_width=1)
    metadata = {"camera": name,
        "image_size_wh": [calibration.width, calibration.height], "calibration": calibration.to_dict(),
        "depth_preview": {"black": "invalid depth", "gray_255_m": float(near), "gray_32_m": far,
                          "clipped_outside_range": True, "kind": "metric_optical_depth_not_ray_distance"},
        "pixel_convention": "original image integer [column,row]; rays use pixel centers +0.5"}
    return metadata, [np.asarray(image), preview]


def _crop_box(shape, bounds, padding):
    height, width = shape
    x0, y0, x1, y1 = bounds
    margin = max(16, round(max(x1 - x0, y1 - y0) * padding))
    x0, y0 = max(0, x0 - margin), max(0, y0 - margin)
    x1, y1 = min(width, x1 + margin), min(height, y1 + margin)
    if (x1 - x0) * (y1 - y0) <= .8 * width * height:
        return x0, y0, x1, y1


def _fixed_box(shape, supports):
    def enclosing(items, padding):
        _, left, top, right, bottom = zip(*items)
        return _crop_box(shape, (min(left), min(top), max(right), max(bottom)), padding)

    if supports:
        box = enclosing(supports, .15)
        if box:
            return box
        # A large support may fill the overview. Magnify the small visible objects instead.
        largest = max(item[0] for item in supports)
        small = [item for item in supports if item[0] < .25 * largest]
        if small:
            return enclosing(small, .35)


def _opening_box(samples, calibration):
    points = np.asarray(samples)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 4:
        return None
    _, pixels, _ = project_world_points(points, calibration)
    if len(pixels) >= 4:
        bounds = [*pixels.min(axis=0).tolist(), *(pixels.max(axis=0) + 1).tolist()]
        return _crop_box((calibration.height, calibration.width), bounds, .25)


def goal_details(fixed, masks, wrist, goals, openings, surfaces):
    """Yield distinct current RGB-D details, with a single wrist crop per shared opening."""
    boxes = {}
    if wrist is not None and openings:
        calibration = CameraCalibration(**wrist["calibration"])
        for region, names in openings.items():
            samples = surfaces.get(region, {}).get("surface_samples_world_m", [])
            box = _opening_box(samples, calibration)
            if box:
                boxes.setdefault(box, []).extend(names)
            if len(boxes) == 2:
                break
    bounds = {}
    shown = set()
    for box, names in boxes.items():
        pair = _detail_images(wrist, box)
        if pair is not None:
            shown.update(names)
            yield "wrist opening " + ", ".join(names), pair
    if min(fixed["depth_m"].shape) < 512:
        return
    boxes = {}
    for name, ids in goals:
        if name in shown:
            continue
        for key in ids:
            if key not in bounds and key in masks:
                mask = masks[key]
                y, x = mask_window(mask)
                count = np.count_nonzero(mask[y, x])
                bounds[key] = (count, x.start, y.start, x.stop, y.stop) if count >= 30 else None
        box = _fixed_box(fixed["depth_m"].shape, [bounds[key] for key in ids if bounds.get(key)])
        if box:
            boxes.setdefault(box, []).append(name)
    for box, names in boxes.items():
        pair = _detail_images(fixed, box)
        if pair is not None:
            yield "fixed detail " + ", ".join(names), pair


def _detail_images(frame, box):
    x0, y0, x1, y1 = box
    preview = _depth_preview(frame["depth_m"][y0:y1, x0:x1], frame["calibration"]["far_m"])
    if preview is not None:
        return frame["rgb"][y0:y1, x0:x1], preview[0]


def projected_depth_support(frame, calibration, samples):
    _, selected, optical_z = project_world_points(samples, calibration)
    depths = frame["depth_m"][selected[:, 1], selected[:, 0]]
    usable = np.isfinite(depths) & (depths > calibration.near_m) & (depths < calibration.far_m)
    robot = (np.zeros(len(selected), bool) if frame.get("robot_self_mask") is None else
             frame["robot_self_mask"][selected[:, 1], selected[:, 0]])
    consistent = usable & ~robot & (np.abs(depths - optical_z) <= .01)
    return selected, consistent, usable & (depths < optical_z - .01), usable, robot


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
