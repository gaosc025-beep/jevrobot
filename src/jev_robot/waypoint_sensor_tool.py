"""Fixed Panda tool geometry for sensor-only straight-line clearance checks."""
from functools import lru_cache
from hashlib import sha256
from importlib.util import find_spec
from itertools import product
import json
from pathlib import Path
import struct

import numpy as np
from scipy.ndimage import maximum_filter
from scipy.spatial import ConvexHull, QhullError, cKDTree
from scipy.spatial.transform import Rotation

from cap_policy import PACKAGE_ROOT
from jev_robot.embodied_motion import ROBOSUITE_TCP_OFFSET

PALM_DESCENT_CONFLICT = "measured_palm_surface_conflict"
PALM_PAYLOAD_EDGE_M = .012


def _binary_stl_vertices(data):
    triangles, = struct.unpack_from("<I", data, 80)
    dtype = np.dtype([("normal", "<f4", 3), ("vertices", "<f4", (3, 3)), ("attributes", "<u2")])
    return np.frombuffer(data, dtype=dtype, count=triangles, offset=84)["vertices"].reshape(-1, 3)


@lru_cache(maxsize=1)
def _panda_parts():
    profile = json.loads((PACKAGE_ROOT / "assets/panda_gripper_geometry.json").read_text())
    package = find_spec("robosuite")
    if package is None or package.origin is None:
        return profile["profile"], None, None
    assets = Path(package.origin).parent / "models/assets/grippers"
    try:
        def verified_asset(name):
            body = (assets / name).read_bytes()
            if sha256(body).hexdigest() != profile["source_sha256"][f"grippers/{name}"]:
                raise ValueError("Unrecognized Panda gripper CAD")
            return body

        verified_asset("panda_gripper.xml")
        palm, finger = (_binary_stl_vertices(verified_asset(f"meshes/panda_gripper/{part}.stl"))
                        for part in ("hand", "finger"))
        # In the encoder TCP frame, the CAD palm and left finger have the mesh axes;
        # the right finger is turned 180 degrees. The slides are along TCP Y.
        pad_half = np.asarray(profile["contact_pad_half_size_eef"])[[1, 0, 2]]
        pad = np.array(list(product(*zip(-pad_half, pad_half))))
        tcp_z = .097 + ROBOSUITE_TCP_OFFSET[2]
        pad_z = profile["contact_pad_center_z_eef"] - ROBOSUITE_TCP_OFFSET[2]
        vertices = (palm + [0., 0., -tcp_z],
                    finger + [0., 0., .0524 - tcp_z],
                    finger * [-1., -1., 1.] + [0., 0., .0524 - tcp_z],
                    pad + [0., .0035, pad_z], pad + [0., -.0035, pad_z])
        hulls = tuple(ConvexHull(points) for points in vertices)
        return profile["profile"], tuple(hull.equations for hull in hulls), tuple(
            points[hull.vertices] for points, hull in zip(vertices, hulls))
    except (OSError, ValueError, struct.error, QhullError):
        return profile["profile"], None, None


@lru_cache(maxsize=1)
def _panda_calibration():
    profile, hulls, vertices = _panda_parts()
    return profile, hulls, None if vertices is None else np.array([vertices[0].min(0), vertices[0].max(0)])


def _finger_slides(gripper_positions):
    fingers = np.asarray(gripper_positions, dtype=float)
    if fingers.shape != (2,) or not np.isfinite(fingers).all():
        return None
    openings = fingers * [1., -1.]
    if np.any(openings < -.001) or np.any(openings > .041):
        return None
    return (0., *fingers, *fingers)


def panda_tool_vertices(profile, gripper_positions):
    """Fixed palm, finger and pad vertices at the specified jaw positions."""
    shifts = _finger_slides(gripper_positions)
    calibrated_profile, _, vertices = _panda_parts()
    if shifts is None or vertices is None or profile != calibrated_profile:
        return None
    return tuple(points + [0., slide, 0.] for points, slide in zip(vertices, shifts))


def panda_tool_hulls(profile, gripper_positions):
    """Return tool CAD at the measured jaw positions, or None for the coarse fallback."""
    shifts = _finger_slides(gripper_positions)
    calibrated_profile, hulls, _ = _panda_calibration()
    if shifts is None or hulls is None or profile != calibrated_profile:
        return None
    parts = []
    for hull, slide in zip(hulls, shifts):
        planes = hull.copy()
        planes[:, 3] -= planes[:, 1] * slide
        parts.append(planes)
    return parts


def first_swept_tool_sample(samples, delta, hulls, margin):
    """Intersect observed points with the swept union of convex tool parts."""
    hits = np.zeros(len(samples), dtype=bool)
    for planes in hulls:
        speed = planes[:, :3] @ delta
        distance = samples @ planes[:, :3].T + planes[:, 3] - margin
        enters, exits = speed > 1e-9, speed < -1e-9
        valid = (distance[:, ~(enters | exits)] <= 0.).all(axis=1)
        # Clip the interval where all half-space inequalities hold to the segment [0, 1].
        first = (distance[:, enters] / speed[enters]).max(axis=1, initial=0.)
        last = (distance[:, exits] / speed[exits]).min(axis=1, initial=1.)
        hits |= valid & (first <= last)
    indices = np.flatnonzero(hits)
    return int(indices[0]) if len(indices) else None


def first_observed_palm_descent(cloud, self_mask, profile, state, poses, *, carried_mask=None,
                                separate_mask=None):
    """Find stationary scene points entering the palm during a descending TCP segment."""
    if cloud is None or self_mask is None or profile is None:
        return None
    calibrated_profile, hulls, bounds = _panda_calibration()
    if hulls is None or profile != calibrated_profile:
        return None
    palm = hulls[0]
    radius = np.linalg.norm(np.abs(bounds).max(axis=0))
    position = np.asarray(state["eef_position"], dtype=float)
    rotation = Rotation.from_quat(state["eef_quaternion_xyzw"]).as_matrix()
    non_robot = None
    carried_surface = None

    def inside(points, tcp, orientation, inset):
        local = (points - tcp) @ orientation
        near = ((local >= bounds[0] + inset) & (local <= bounds[1] - inset)).all(axis=1)
        indices = np.flatnonzero(near)
        distance = local[indices] @ palm[:, :3].T + palm[:, 3]
        return indices[(distance <= -inset).all(axis=1)]

    for index, pose in enumerate(poses):
        basis = np.asarray(pose["position_basis"])[:, pose["position_mask"]]
        delta = basis @ (basis.T @ (np.asarray(pose["position"]) - position))
        end = position + delta
        desired = np.asarray(pose["orientation"]) if pose["orientation_constrained"] else rotation
        if delta[2] < -.002:
            if non_robot is None:
                # A one-pixel silhouette mismatch is not independent obstacle evidence.
                non_robot = ~maximum_filter(self_mask, size=3, mode="constant")
                if carried_mask is not None:
                    # A carried surface follows the hand, so its old world position is not an obstacle.
                    carried_pixels = carried_mask if separate_mask is None else carried_mask & ~separate_mask
                    non_robot &= ~carried_pixels
                    samples = cloud[carried_pixels]
                    samples = samples[np.isfinite(samples).all(axis=1)]
                    if len(samples):
                        carried_surface = cKDTree(samples)
            low, high = np.minimum(position, end) - radius, np.maximum(position, end) + radius
            candidate = non_robot & ((cloud >= low) & (cloud <= high)).all(axis=2)
            points = cloud[candidate]
            if carried_surface is not None and len(points):
                # Tracking can omit thin payload edges. Check their measured distance,
                # and preserve points assigned to a separately tracked item.
                distance, _ = carried_surface.query(points, distance_upper_bound=PALM_PAYLOAD_EDGE_M)
                keep = ~np.isfinite(distance)
                if separate_mask is not None:
                    keep |= separate_mask[candidate]
                points = points[keep]
            if len(points) >= 8:
                _, keep = np.unique(np.floor(points / .003).astype(np.int32), axis=0, return_index=True)
                points = points[keep]
                # An existing start overlap is not a new obstacle encountered by this descent.
                points = np.delete(points, inside(points, position, rotation, 0.), axis=0)
                if len(points) >= 8:
                    turn = Rotation.from_matrix(desired @ rotation.T).as_rotvec()
                    samples = int(np.ceil((np.linalg.norm(delta) + radius * np.linalg.norm(turn)) / .006))
                    for fraction in np.linspace(0., 1., samples + 1)[1:]:
                        tcp = position + fraction * delta
                        orientation = Rotation.from_rotvec(fraction * turn).as_matrix() @ rotation
                        hits = inside(points, tcp, orientation, .002)
                        if len(hits) >= 8:
                            return {"kind": PALM_DESCENT_CONFLICT, "pose_index": index,
                                "segment_fraction": round(float(fraction), 3), "observed_voxels": len(hits),
                                "surface_world_m": np.median(points[hits], axis=0).round(4).tolist(),
                                "physics_advanced": False}
        position, rotation = end, desired
    return None
