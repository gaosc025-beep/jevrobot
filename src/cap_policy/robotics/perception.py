"""A deliberately small RGB-D perception plugin for the red-cube tabletop demo.

The public API receives images and a fixed camera calibration, never an environment
or simulator state. A real calibrated RGB-D driver can provide the same inputs.
The known appearance/shape is a *red upright cube*, not its pose or model size.
This baseline is not a general object detector: ambiguity, missing depth, and
insufficient visible surfaces raise PerceptionError instead of using truth data.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from importlib.resources import files
from typing import Any

import numpy as np


class PerceptionError(RuntimeError):
    """A sensor observation cannot support a sufficiently reliable estimate."""


@dataclass(frozen=True)
class CameraCalibration:
    """Frozen pinhole calibration for one capture, optical depth/poses in meters.

    Images are top-down. Camera axes are +x right, +y down, +z forward.
    ``camera_to_world`` is a rigid transform into the robot's calibrated work
    frame. For moving cameras, freeze a fresh pose from encoders at each capture.
    ``near_m``/``far_m`` only decode this simulation camera's depth buffer;
    a real camera driver supplies metric optical depth directly.
    """

    name: str
    width: int
    height: int
    intrinsics: np.ndarray
    camera_to_world: np.ndarray
    near_m: float
    far_m: float

    def __post_init__(self) -> None:
        k = np.asarray(self.intrinsics, dtype=float).copy()
        pose = np.asarray(self.camera_to_world, dtype=float).copy()
        if not self.name or self.width < 1 or self.height < 1:
            raise ValueError("相机名称和图像尺寸无效")
        if k.shape != (3, 3) or not np.isfinite(k).all():
            raise ValueError("相机内参必须是有限的 3×3 矩阵")
        if k[0, 0] <= 0 or k[1, 1] <= 0 or not np.allclose(k[2], [0, 0, 1]):
            raise ValueError("相机焦距或内参格式无效")
        if pose.shape != (4, 4) or not np.isfinite(pose).all():
            raise ValueError("相机外参必须是有限的 4×4 矩阵")
        if not np.allclose(pose[3], [0, 0, 0, 1]):
            raise ValueError("相机外参必须是齐次刚体变换")
        rot = pose[:3, :3]
        if not np.allclose(rot @ rot.T, np.eye(3), atol=1e-6) or not np.isclose(
            np.linalg.det(rot), 1, atol=1e-6
        ):
            raise ValueError("相机外参旋转矩阵无效")
        if not np.isfinite([self.near_m, self.far_m]).all() or not (
            0 < self.near_m < self.far_m
        ):
            raise ValueError("相机深度范围无效")
        k.setflags(write=False)
        pose.setflags(write=False)
        object.__setattr__(self, "intrinsics", k)
        object.__setattr__(self, "camera_to_world", pose)

    @classmethod
    def load_default(cls, camera_name: str = "agentview") -> CameraCalibration:
        """Load the packaged, once-exported fixed camera calibration."""
        document = json.loads(files("cap_policy").joinpath("assets/camera.json").read_text())
        if document.get("schema_version") != 1:
            raise ValueError("不支持的相机标定版本")
        try:
            return cls(**document["cameras"][camera_name])
        except KeyError as exc:
            raise ValueError(f"相机没有固定标定: {camera_name}") from exc

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "width": self.width,
            "height": self.height,
            "intrinsics": self.intrinsics.tolist(),
            "camera_to_world": self.camera_to_world.tolist(),
            "near_m": self.near_m,
            "far_m": self.far_m,
        }


def normalized_depth_to_meters(
    depth: np.ndarray, calibration: CameraCalibration
) -> np.ndarray:
    """Decode a perspective depth buffer using fixed sensor calibration only.

    The result is distance along the camera optical z axis, not Euclidean ray
    length. Unobserved pixels at the far plane become NaN. Input is already
    top-down; RGB and depth must be flipped together by the sensor driver.
    """
    value = np.asarray(depth, dtype=np.float64)
    if value.shape != (calibration.height, calibration.width):
        raise PerceptionError("深度图尺寸与相机标定不一致")
    if not np.isfinite(value).all() or np.any((value < 0) | (value > 1)):
        raise PerceptionError("模拟相机深度缓冲值必须在 [0, 1] 范围内")
    near, far = calibration.near_m, calibration.far_m
    result = near / (1.0 - value * (1.0 - near / far))
    result[value >= 1.0] = np.nan
    return result


def unproject_depth(depth_m: np.ndarray, calibration: CameraCalibration, *, pixels_rc=None) -> np.ndarray:
    """Convert a top-down H×W metric optical-depth image to H×W×3 work-frame points.

    Invalid depth remains NaN rather than becoming a fabricated position. Pixel
    centers are at (column+0.5, row+0.5), matching the rendered raster convention.
    For a sampled view, pass matching row and column index arrays to project only those pixels.
    """
    depth = np.asarray(depth_m)
    if depth.shape != (calibration.height, calibration.width):
        raise PerceptionError("深度图尺寸与相机标定不一致")
    if pixels_rc is None:
        row, col = np.indices(depth.shape, dtype=float)
    else:
        row, col = pixels_rc
        depth = depth[row, col]
    depth = np.asarray(depth, dtype=np.float64)
    valid = np.isfinite(depth) & (depth > 0) & (depth < calibration.far_m)
    depth = np.where(valid, depth, np.nan)
    rays = np.stack([col + 0.5, row + 0.5, np.ones_like(col)], axis=-1)
    rays = rays @ np.linalg.inv(calibration.intrinsics).T
    optical = rays * depth[..., None]
    pose = calibration.camera_to_world
    return optical @ pose[:3, :3].T + pose[:3, 3]


def world_to_camera(points: np.ndarray, calibration: CameraCalibration) -> np.ndarray:
    """Transform world-frame points into the calibrated optical camera frame.

    The returned coordinates use the same convention as ``unproject_depth``:
    ``x`` right, ``y`` down and ``z`` metric optical depth. Keeping this
    conversion in one place prevents row-vector and column-vector variants
    from drifting between fixed-camera, wrist-camera and visibility code.
    """
    value = np.asarray(points, dtype=float)
    if value.shape[-1:] != (3,):
        raise PerceptionError("世界坐标点必须是 [..., 3]")
    pose = calibration.camera_to_world
    return (value - pose[:3, 3]) @ pose[:3, :3]


def project_world_points(
    points: np.ndarray, calibration: CameraCalibration
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project world points to original-image pixels with the depth convention.

    Pixel coordinates are returned as integer ``[column, row]`` indices. The
    calibrated projection is continuous in pixel-center coordinates; flooring
    therefore maps a point reconstructed from pixel ``[column, row]`` back to
    that same raster cell. The first return value indexes the flattened input.
    Points behind, outside the depth range or outside the image are omitted.
    """
    value = np.asarray(points, dtype=float)
    if value.shape[-1:] != (3,):
        raise PerceptionError("世界坐标点必须是 [..., 3]")
    flat = value.reshape(-1, 3)
    optical = world_to_camera(flat, calibration)
    valid = np.isfinite(optical).all(axis=1)
    valid &= optical[:, 2] > calibration.near_m
    valid &= optical[:, 2] < calibration.far_m
    pixels = np.full((len(flat), 2), -1, dtype=int)
    if valid.any():
        projected = optical[valid] @ calibration.intrinsics.T
        pixels[valid] = np.floor(projected[:, :2] / projected[:, 2:]).astype(int)
    valid &= pixels[:, 0] >= 0
    valid &= pixels[:, 0] < calibration.width
    valid &= pixels[:, 1] >= 0
    valid &= pixels[:, 1] < calibration.height
    indices = np.flatnonzero(valid)
    return indices, pixels[indices], optical[indices, 2]


def _red_component(rgb: np.ndarray, depth_valid: np.ndarray) -> np.ndarray:
    """Largest connected red region; reject two comparably plausible targets."""
    color = rgb.astype(float) / 255.0
    red, green, blue = np.moveaxis(color, -1, 0)
    mask = (
        (red > 0.18)
        & (red > green * 1.55)
        & (red > blue * 1.45)
        & ((red - green) > 0.06)
        & depth_valid
    )
    height, width = mask.shape
    remaining = set(np.flatnonzero(mask).tolist())
    components: list[list[int]] = []
    while remaining:
        seed = remaining.pop()
        stack, component = [seed], [seed]
        while stack:
            index = stack.pop()
            row, col = divmod(index, width)
            neighbors = []
            if row > 0:
                neighbors.append(index - width)
            if row + 1 < height:
                neighbors.append(index + width)
            if col > 0:
                neighbors.append(index - 1)
            if col + 1 < width:
                neighbors.append(index + 1)
            for neighbor in neighbors:
                if neighbor in remaining:
                    remaining.remove(neighbor)
                    stack.append(neighbor)
                    component.append(neighbor)
        if len(component) >= 25:
            components.append(component)
    components.sort(key=len, reverse=True)
    if not components:
        raise PerceptionError("RGB-D 图像中未检测到足够可见的红色方块")
    if len(components) > 1 and len(components[1]) > 0.4 * len(components[0]):
        raise PerceptionError("检测到多个红色候选目标，无法唯一定位方块")
    selected = np.zeros(mask.size, dtype=bool)
    selected[components[0]] = True
    return selected.reshape(mask.shape)


def _top_footprint(points: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Estimate a square footprint from its visible top, without a known size."""
    xy = points[:, :2]
    best: tuple[float, np.ndarray, np.ndarray] | None = None
    for angle in np.linspace(0, np.pi / 2, 181, endpoint=False):
        cosine, sine = np.cos(angle), np.sin(angle)
        rotation = np.array([[cosine, -sine], [sine, cosine]])
        oriented = xy @ rotation
        low, high = np.quantile(oriented, [0.01, 0.99], axis=0)
        sizes = high - low
        area = float(np.prod(sizes))
        if best is None or area < best[0]:
            best = (area, sizes, ((high + low) / 2) @ rotation.T)
    assert best is not None
    _, sizes, center = best
    if min(sizes) <= 0 or min(sizes) / max(sizes) < 0.68:
        raise PerceptionError("方块顶面不完整或形状不符合本示例的立方体假设")
    side = float(np.mean(sizes))
    if not 0.012 <= side <= 0.12:
        raise PerceptionError("感知到的目标尺寸超出桌面小方块示例范围")
    return center, side, float(min(sizes) / max(sizes))


def _table_height(cloud: np.ndarray, center_xy: np.ndarray, object_top: float) -> float:
    """Fit the dominant horizontal support surface from surrounding depth."""
    flat = cloud.reshape(-1, 3)
    distance = np.linalg.norm(flat[:, :2] - center_xy, axis=1)
    candidates = flat[
        np.isfinite(flat).all(axis=1)
        & (distance < 0.35)
        & (distance > 0.05)
        & (flat[:, 2] < object_top - 0.008)
    ]
    if len(candidates) < 200:
        raise PerceptionError("相机未观察到足够的周围桌面，无法估计支撑平面")
    # Histogram mode finds the visible plane; no simulator table height is used.
    z = candidates[:, 2]
    bins = np.floor(z / 0.003).astype(np.int64)
    values, counts = np.unique(bins, return_counts=True)
    dominant = float(values[np.argmax(counts)] * 0.003 + 0.0015)
    plane = candidates[np.abs(z - dominant) < 0.0045]
    if len(plane) < 200 or len(plane) < 0.15 * len(candidates):
        raise PerceptionError("深度点云中没有可靠的水平桌面")
    # A least-squares plane also detects calibration errors / a tilted tabletop.
    design = np.column_stack([plane[:, :2], np.ones(len(plane))])
    coefficients = np.linalg.lstsq(design, plane[:, 2], rcond=None)[0]
    residual = np.abs(design @ coefficients - plane[:, 2])
    if np.linalg.norm(coefficients[:2]) > 0.04 or np.quantile(residual, 0.9) > 0.004:
        raise PerceptionError("桌面平面估计不可靠；检查相机标定和遮挡")
    return float(np.r_[center_xy, 1.0] @ coefficients)


def estimate_red_cube(
    rgb: np.ndarray, depth_m: np.ndarray, calibration: CameraCalibration
) -> dict[str, Any]:
    """Estimate the red cube's center from calibrated RGB and metric depth.

    Color selects pixels; depth supplies geometry. The top footprint estimates
    the unknown cube side length, including when the cube is above the table.
    ``confidence`` is an explicitly heuristic quality score, not a probability.
    Only approximately upright cubes with a sufficiently visible top are valid.
    """
    image = np.asarray(rgb)
    if image.shape != (calibration.height, calibration.width, 3) or image.dtype != np.uint8:
        raise PerceptionError("RGB 输入必须是与标定尺寸一致的 uint8 三通道图像")
    cloud = unproject_depth(depth_m, calibration)
    mask = _red_component(image, np.isfinite(cloud).all(axis=-1))
    points = cloud[mask]
    # Use the upper visible horizontal surface, dropping edge/depth artifacts.
    top = float(np.quantile(points[:, 2], 0.85))
    top_points = points[np.abs(points[:, 2] - top) < 0.0025]
    if len(top_points) < 25 or len(top_points) < 0.1 * len(points):
        raise PerceptionError("目标顶面被遮挡或倾斜，无法可靠估计抓取中心")
    top = float(np.median(top_points[:, 2]))
    center_xy, side, aspect = _top_footprint(top_points)
    table = _table_height(cloud, center_xy, top)
    center_z = top - side / 2
    if center_z < table + 0.004:
        raise PerceptionError("方块几何估计与可见桌面不一致")
    return {
        "position": [float(center_xy[0]), float(center_xy[1]), float(center_z)],
        "table_height": table,
        "top_height": top,
        "estimated_height": side,
        "visible_pixels": int(mask.sum()),
        "top_pixels": len(top_points),
        "camera": calibration.name,
        "source": "rgbd_red_cube",
        "confidence": float(min(1.0, len(top_points) / 200) * aspect),
        "assumptions": ["one red upright cube", "visible top surface", "horizontal tabletop"],
    }
