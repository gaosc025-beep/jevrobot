"""Local observation archives for waypoint display; never used as model input."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
from PIL import Image

from cap_policy.robotics.observation import CameraSensorError
from cap_policy.robotics.perception import CameraCalibration
from cap_policy.runtime.media import DISPLAY_JPEG_QUALITY
from cap_policy.runtime.runtime_support import _write_json
from jev_robot.waypoint_context import pickup_surface_measurement

OBSERVATION_FILE = re.compile(r"wp_\d{4,}-v\d{4,}(?:-(?:before|after))?-observation\.(jpg|json)")
MASK_COLORS = (
    (39, 196, 159),
    (255, 159, 67),
    (104, 151, 255),
    (227, 104, 180),
    (206, 184, 73),
    (106, 213, 207),
)


def pickup_display_camera(plan, state, *, target=None):
    if not any(task.gripper_target == "close" for task in plan.subtasks):
        return None
    if surface := pickup_surface_measurement(plan, state, payload=target):
        return surface["measurement_camera"]
    geometry = state["observation"].get("geometry", {})
    moved = {effect.metric_ref.partition(".")[0] for effect in plan.expected_effects if effect.trend != "maintain"}
    focused = ({target} if target else set(plan.focus_entity_ids)).intersection(geometry)
    cameras = {geometry[name].get("measurement_camera") for name in (focused & moved or focused)}
    return cameras.pop() if len(cameras) == 1 else None


def _mask_boundary(mask):
    """Return the one-pixel inner boundary of a boolean mask."""
    interior = mask.copy()
    if mask.shape[0] > 1:
        interior[1:] &= mask[:-1]
        interior[:-1] &= mask[1:]
    if mask.shape[1] > 1:
        interior[:, 1:] &= mask[:, :-1]
        interior[:, :-1] &= mask[:, 1:]
    return mask & ~interior


def _render_mask_overlays(rgb, mask_overlays):
    """Render pure graphical mask overlays without labels or text."""
    image = np.asarray(rgb, dtype=np.float32).copy()
    height, width = image.shape[:2]
    if isinstance(mask_overlays, dict):
        mask_overlays = list(mask_overlays.values())
    elif isinstance(mask_overlays, np.ndarray) and mask_overlays.ndim == 2:
        mask_overlays = [mask_overlays]
    elif mask_overlays is None:
        mask_overlays = ()
    rendered, skipped = 0, 0
    for index, item in enumerate(mask_overlays):
        if isinstance(item, dict):
            mask = item.get("mask")
            color = item.get("color", MASK_COLORS[index % len(MASK_COLORS)])
        else:
            mask, color = item, MASK_COLORS[index % len(MASK_COLORS)]
        mask = np.asarray(mask)
        if mask.dtype != bool or mask.shape != (height, width) or not mask.any():
            skipped += 1
            continue
        color = np.asarray(color, dtype=np.float32)
        if color.shape != (3,) or not np.isfinite(color).all() or np.any((color < 0) | (color > 255)):
            skipped += 1
            continue
        image[mask] = image[mask] * .68 + color * .32
        edge = _mask_boundary(mask)
        image[edge] = image[edge] * .12 + color * .88
        rendered += 1
    return np.clip(image, 0, 255).astype(np.uint8), rendered, skipped


def archive_observation(
    directory,
    *,
    waypoint_id,
    reference_version=0,
    capture_phase=None,
    frame_id,
    instruction,
    rgb=None,
    markers=(),
    mask_overlays=(),
    camera=None,
    reason=None,
):
    """Save an observation image, optional pure-graphic masks, and markers."""
    if capture_phase not in {None, "before", "after"}:
        raise ValueError("Invalid waypoint observation capture phase")
    phase_suffix = "" if capture_phase is None else f"-{capture_phase}"
    prefix = f"{waypoint_id}-v{reference_version:04d}{phase_suffix}-observation"
    if not OBSERVATION_FILE.fullmatch(prefix + ".json"):
        raise ValueError("Invalid waypoint observation identifier")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    record = {
        "waypoint_id": waypoint_id,
        "reference_version": reference_version,
        "capture_phase": capture_phase,
        "frame_id": str(frame_id),
        "instruction": instruction,
        "image_filename": None,
        "image_size": None,
        "markers": [],
        "reason": reason,
    }
    if rgb is not None:
        rgb = np.asarray(rgb)
        if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3 or not rgb.size:
            raise ValueError("Waypoint display requires a nonempty uint8 RGB image")
        height, width = rgb.shape[:2]
        if capture_phase == "after":
            rendered, mask_count, skipped_masks = rgb, 0, 0
            markers = ()
        else:
            rendered, mask_count, skipped_masks = _render_mask_overlays(rgb, mask_overlays)
        filename = prefix + ".jpg"
        temporary = directory / (filename + ".tmp")
        Image.fromarray(rendered).save(temporary, format="JPEG", quality=DISPLAY_JPEG_QUALITY, subsampling=0)
        temporary.replace(directory / filename)
        record.update(image_filename=filename, image_size=[width, height])
        if camera is not None:
            record["camera"] = camera
        if mask_count or skipped_masks:
            record["visual_overlay"] = {
                "mask_count": mask_count,
                "skipped_masks": skipped_masks,
                "kind": "segmentation_mask",
            }
        for marker in markers:
            pixel = marker.get("pixel")
            if pixel is not None:
                point = np.asarray(pixel, dtype=float)
                if point.shape != (2,) or not np.isfinite(point).all():
                    pixel = None
                elif 0 <= point[0] < width and 0 <= point[1] < height:
                    pixel = point.tolist()
                else:
                    pixel = None
            record["markers"].append({**marker, "pixel": pixel})
    _write_json(directory / (prefix + ".json"), record)
    return record


def observation_records(directory):
    """Read all waypoints, independently of the bounded execution trace view."""
    records = []
    for path in sorted(Path(directory).glob("wp_*-v*-observation.json")):
        if not OBSERVATION_FILE.fullmatch(path.name) or path.is_symlink():
            continue
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(record, dict):
            continue
        image = record.get("image_filename")
        if image is not None and image != path.with_suffix(".jpg").name:
            continue
        records.append(record)
    return records


def capture_legacy_observation(robot, active, observation, directory, *, capture_phase="before", camera=None,
                               reference_version=0):
    """Project v2 world-frame targets with the calibration of its local capture."""
    parameters = {
        "waypoint_id": active.id,
        "frame_id": observation["observation_id"],
        "instruction": active.plan.command,
        "capture_phase": capture_phase,
        "reference_version": reference_version,
    }
    reader = getattr(robot, "read_camera", None)
    visual_reader = getattr(robot, "waypoint_visual_capture", None)
    visual_capture = None
    if callable(visual_reader):
        try:
            visual_capture = visual_reader(camera) if camera else visual_reader()
        except (CameraSensorError, ValueError, OSError, RuntimeError):
            visual_capture = None
    visual_frame = None if not isinstance(visual_capture, dict) else visual_capture.get("frame")
    mask_overlays = () if not isinstance(visual_capture, dict) else visual_capture.get("masks", ())
    if isinstance(mask_overlays, dict):
        mask_overlays = list(mask_overlays.values())
    elif isinstance(mask_overlays, np.ndarray) and mask_overlays.ndim == 2:
        mask_overlays = [mask_overlays]
    elif mask_overlays is None:
        mask_overlays = ()
    if isinstance(visual_frame, dict):
        frame = visual_frame
        parameters["camera"] = visual_capture.get("camera")
    elif camera == "wrist":
        return archive_observation(directory, **parameters, reason="腕部相机画面不可用。")
    elif reader is None:
        return archive_observation(directory, **parameters, reason="该记录没有可用的观察相机。")
    else:
        display_reader = getattr(robot, "read_display_camera", None)
        try:
            if display_reader is not None:
                try:
                    frame = display_reader()
                except (CameraSensorError, ValueError, OSError, RuntimeError):
                    frame = reader()
            else:
                frame = reader()
        except (CameraSensorError, ValueError, OSError, RuntimeError) as exc:
            return archive_observation(directory, **parameters, reason=f"观察图像不可用：{exc}")
    rgb = frame["rgb"]
    calibration_data = frame.get("calibration")
    if calibration_data is None:
        return archive_observation(
            directory, **parameters, rgb=rgb, reason="缺少同帧相机标定，无法准确标注目标。"
        )
    try:
        calibration = CameraCalibration(**calibration_data)
        if np.shape(rgb)[:2] != (calibration.height, calibration.width):
            raise ValueError("相机标定与观察图像尺寸不一致")
    except (ValueError, TypeError) as exc:
        return archive_observation(directory, **parameters, rgb=rgb, reason=str(exc))
    # v2's calibrated sensor uses pixel centres at +0.5, in world metres.
    poses = active.poses or [active.start_pose]
    markers = []
    for index, pose in enumerate(poses):
        camera = np.linalg.solve(calibration.camera_to_world, [*pose["position"], 1.0])[:3]
        pixel = None
        if camera[2] > 0:
            projected = calibration.intrinsics @ camera
            pixel = (projected[:2] / projected[2] - 0.5).tolist()
        role = "final" if index == len(poses) - 1 else "intermediate"
        markers.append({"pixel": pixel, "label": f"目标 {index + 1}", "role": role})
    return archive_observation(directory, **parameters, rgb=rgb, markers=markers,
                              mask_overlays=mask_overlays)
