"""Fixed Panda tool geometry for sensor-only straight-line clearance checks."""
from functools import lru_cache
from hashlib import sha256
from importlib.util import find_spec
from itertools import product
import json
from pathlib import Path
import struct
from typing import NamedTuple

import numpy as np
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.transform import Rotation

from cap_policy import PACKAGE_ROOT
from jev_robot.embodied_motion import ROBOSUITE_TCP_OFFSET
from jev_robot.waypoint_schema import MIN_ARRIVAL_POSITION_TOLERANCE_M
from jev_robot.waypoint_sensor_geometry import points_in_bounds

PALM_PAYLOAD_EDGE_M = .012


def swept_box_hits(samples, box, delta, margin):
    low, high = np.asarray(box) + np.array([[-margin], [margin]])
    moving = np.abs(delta) > 1e-9
    if len(delta) == 3 and moving.sum() <= 1:
        return points_in_bounds(samples, low + np.minimum(delta, 0.), high + np.maximum(delta, 0.))
    enter = (samples[:, moving] - high[moving]) / delta[moving]
    exit = (samples[:, moving] - low[moving]) / delta[moving]
    stationary = samples[:, ~moving]
    inside = ((stationary >= low[~moving]) & (stationary <= high[~moving])).all(axis=1)
    first = np.minimum(enter, exit).max(axis=1, initial=0.)
    last = np.maximum(enter, exit).min(axis=1, initial=1.)
    return inside & (first <= last)


def panda_pickup_boxes(jaw_gap):
    """Outward-rounded RoboLab Panda parts in the grasp TCP frame."""
    blocks = {}
    for side, name in ((-1, "finger_minus_y"), (1, "finger_plus_y")):
        center = side * jaw_gap / 2
        edges = sorted((center - side * .001, center + side * .027))
        blocks[name] = ([-.011, edges[0], -.045], [.011, edges[1], .009])
    blocks["palm"] = ([-.032, -.104, -.130], [.032, .101, -.037])
    return blocks


def panda_pickup_self_mask(cloud, state):
    """Remove current RoboLab hand and wrist returns only for pickup planning.

    The RoboLab camera has no robot mask. The wrist can be in the *future*
    swept palm volume when the hand turns. Transform depth into the current
    TCP and link frames using the Panda mounting and encoders, never the scene.
    Bounds are rounded outwards from panda_instanceable.usd, in metres.
    """
    if not state or any(state.get(k) is None for k in ("eef_position", "eef_quaternion_xyzw", "gripper_positions")):
        return None
    tcp = np.asarray(state["eef_position"])
    nearby = points_in_bounds(cloud, tcp - .54, tcp + .54)
    local = (cloud[nearby] - tcp) @ Rotation.from_quat(state["eef_quaternion_xyzw"]).as_matrix()
    gap = np.abs(state["gripper_positions"]).sum()
    # Keep the gap between the jaws observable.
    on_robot = np.zeros(len(local), dtype=bool)
    for low, high in panda_pickup_boxes(gap).values():
        on_robot |= points_in_bounds(local, np.subtract(low, .002), np.add(high, .002))
    on_robot |= points_in_bounds(local, [-.047, -.057, -.162], [.047, .091, -.101])  # link 7
    joints = state.get("joint_positions")
    if joints is not None and len(joints) == 7:
        # TCP to flange is 103.4 mm, flange to joint 7 another 107 mm.
        to_six = Rotation.from_euler("ZX", [np.pi / 4 - joints[6], -np.pi / 2]).as_matrix()
        six = (local + [0., 0., .2104]) @ to_six + [.088, 0., 0.]
        on_robot |= points_in_bounds(six, [-.050, -.054, -.046], [.135, .084, .059])
        five = six @ Rotation.from_euler("ZX", [-joints[5], -np.pi / 2]).as_matrix()
        on_robot |= points_in_bounds(five, [-.058, -.058, -.262], [.058, .133, .055])
    nearby[nearby] = on_robot
    return nearby


def panda_hand_overlap(state):
    """Reject tracks dominated by the moving hand, without masking obstacles or the jaw gap."""
    origin = np.asarray(state["eef_position"])
    rotation = Rotation.from_quat(state["eef_quaternion_xyzw"]).as_matrix()
    gap = float(np.abs(state["gripper_positions"]).sum())
    boxes = panda_pickup_boxes(gap)

    def on_hand(points):
        local = (points - origin) @ rotation
        palm = points_in_bounds(local, *boxes["palm"])
        fingers = (points_in_bounds(local, *boxes["finger_minus_y"])
                   | points_in_bounds(local, *boxes["finger_plus_y"]))
        # The controller uses the visible median. It cannot locate an object
        # when most of the measured surface belongs to the hand.
        hit = palm | (fingers & (np.abs(local[:, 1]) > gap / 2))
        return 2 * np.count_nonzero(hit) > len(points)

    return on_hand


def _pickup_sweep(points, start, end, rotation, desired, jaw_gap):
    if len(points) < 3:
        return None
    blocks = panda_pickup_boxes(jaw_gap)
    turn = Rotation.from_matrix(desired @ rotation.T).as_rotvec()
    angle = np.linalg.norm(turn)
    steps = max(1, int(np.ceil(angle / .025)))
    delta = (end - start) / steps
    # Cover rotation between midpoint samples, including the far corner of the palm.
    margin = MIN_ARRIVAL_POSITION_TOLERANCE_M + .175 * angle / (2 * steps)
    # Cull points outside the swept world bounds before transforming a dense
    # depth image for every wrist rotation sample. Include the same margin as
    # the exact local test, also in the corners of the expanded boxes.
    bounds = np.asarray(list(blocks.values()))
    centers = bounds.mean(axis=1)
    radii = (bounds[:, 1] - bounds[:, 0]) / 2 + margin
    for index in range(steps):
        basis = Rotation.from_rotvec(turn * ((index + .5) / steps)).as_matrix() @ rotation
        origin = start + index * delta
        middle, extent = centers @ basis.T + origin, radii @ np.abs(basis.T)
        low = (middle - extent).min(axis=0) + np.minimum(delta, 0.) - 1e-9
        high = (middle + extent).max(axis=0) + np.maximum(delta, 0.) + 1e-9
        nearby = points[points_in_bounds(points, low, high)]
        if len(nearby) < 3:
            continue
        local = (nearby - origin) @ basis
        move = delta @ basis
        for part, box in blocks.items():
            hit = swept_box_hits(local, box, move, margin)
            if part == "palm" and hit.any():
                # The rounded palm is also bounded by |x| + |y| <= 118 mm
                # in TCP coordinates. Check both diagonals before rejecting.
                diagonals = np.array([[1., 1.], [1., -1.]])
                hit[hit] = swept_box_hits(local[hit, :2] @ diagonals, ([-.118] * 2, [.118] * 2),
                                          move[:2] @ diagonals, np.sqrt(2.) * margin)
            hits = nearby[hit]
            if len(hits) >= 3 and len(np.unique(np.floor(hits / .003), axis=0)) >= 3:
                return {"part": part, "target_tcp_world_m": end.round(4).tolist(),
                        "surface_world_m": np.median(hits, axis=0).round(4).tolist()}
    return None


class PickupSegment(NamedTuple):
    pose_index: int
    start: np.ndarray
    end: np.ndarray
    rotation: np.ndarray
    desired: np.ndarray
    gap: float


def pickup_segments(active, jaw_gap, full_gap):
    """Resolve partial axes from the previous endpoint up to the first close."""
    start = np.asarray(active.start_pose["position"])
    rotation = np.asarray(active.start_pose["orientation"])
    first = 0
    for task in active.plan.subtasks:
        if task.gripper_target == "close":
            break
        if task.gripper_target == "open":
            jaw_gap = full_gap
            continue
        if task.end_pose_index is None and not getattr(task, "motion_ref", None):
            continue
        last = task.end_pose_index if task.end_pose_index is not None else len(active.poses) - 1
        for index in range(first, last + 1):
            pose = active.poses[index]
            basis = np.asarray(pose["position_basis"])[:, pose["position_mask"]]
            end = start + basis @ (basis.T @ (pose["position"] - start))
            desired = np.asarray(pose["orientation"]) if pose["orientation_constrained"] else rotation
            yield PickupSegment(index, start, end, rotation, desired, jaw_gap)
            start, rotation = end, desired
        first = last + 1


def pinch_inside_measurement(position, rotation, tool, surface):
    """Check the pad midpoint against a corrected, free-description wrist measurement."""
    midpoint = tool.get("contact_pad_midpoint_tcp", [0., 0., 0.])
    pinch = np.asarray(position) + rotation @ midpoint
    low, high = np.asarray(surface["geometry"]["bounds"])
    return bool(np.all((pinch >= low) & (pinch <= high)))


def pickup_target(active, spec, geometry):
    """Resolve the payload at first close. Focus can also include supports and obstacles."""
    plan = active.plan
    focus = set(getattr(plan, "focus_entity_ids", ()))
    if not focus or not geometry:
        return None
    segments = list(pickup_segments(active, 0., 0.))
    position, rotation = ((segments[-1].end, segments[-1].desired) if segments else
                          (np.asarray(active.start_pose["position"]), np.asarray(active.start_pose["orientation"])))
    midpoint = spec.tool.get("geometry", {}).get("contact_pad_midpoint_tcp", [0., 0., 0.])
    pinch = position + rotation @ midpoint
    candidates = set()
    for name in focus:
        if not getattr(getattr(spec, "entities", {}).get(name), "interactive", True):
            continue
        surface = geometry.get(name, {})
        bounds = surface.get("bounds", surface.get("bounds_world_m"))
        if bounds is not None:
            low, high = np.asarray(bounds, dtype=float)
            # A visible top has no measured bottom. The planned opposing
            # contacts can be up to 18 mm below it, even on a thin depth mask.
            planes = surface.get("surface_planes", ())
            if (high[2] - low[2] < .02 and planes and abs(planes[0]["normal_world"][2]) >= .985):
                low = low.copy()
                low[2] = high[2] - .02
            if points_in_bounds(pinch, low - .01, high + .01):
                candidates.add(name)
    # Grouped placement goals may include multiple payloads. A nearby object's
    # bounding box can overlap the intended one, particularly beside a curved toy.
    linked = {name for goal in getattr(spec, "goal_tree", {}).get("children", ())
              if goal["id"] in plan.goal_links for name in goal.get("entity_ids", ())}
    changed = {effect.metric_ref.partition(".")[0] for effect in getattr(plan, "expected_effects", ())
               if effect.trend != "maintain"}
    for group in (linked, changed):
        if candidates & group:
            candidates &= group
    return next(iter(candidates)) if len(candidates) == 1 else None


def _view_conflict(points, segments):
    """Check the open-hand sweep against measured non-target surfaces."""
    for index, start, end, rotation, desired, gap in segments:
        if gap <= 0:
            continue
        low, high = np.minimum(start, end) - .18, np.maximum(start, end) + .18
        nearby = points[points_in_bounds(points, low, high)]
        if (index == 0 and end[2] > start[2] and np.allclose(start[:2], end[:2], atol=.0001)
                and np.allclose(rotation, desired)):
            # An upward recovery must be able to leave a pre-existing overlap.
            local = (nearby - start) @ rotation
            already_inside = np.zeros(len(local), bool)
            for box in panda_pickup_boxes(gap).values():
                already_inside |= swept_box_hits(local, box, np.zeros(3), MIN_ARRIVAL_POSITION_TOLERANCE_M)
            nearby = nearby[~already_inside]
        if conflict := _pickup_sweep(nearby, start, end, rotation, desired, gap):
            return {**conflict, "pose_index": index}
    return None


def robolab_pickup_conflict(obstacles, segments, *, suggest_transit=False):
    """Report the first blocked pose, retaining evidence from both cameras."""
    hits = {camera: hit for camera, points in obstacles.items() if (hit := _view_conflict(points, segments))}
    if hits:
        first = min(hits.values(), key=lambda hit: hit["pose_index"])
        result = {**first, "view_hits": hits}
        # A descending diagonal to the entry may clip a rim. Only suggest
        # crossing high if the entire amended path passes both camera checks.
        entry = segments[0]
        if (suggest_transit and len(segments) > 1 and first["pose_index"] == 0
                and entry.start[2] > entry.end[2] + .01
                and np.linalg.norm(entry.start[:2] - entry.end[:2]) > .01):
            via = np.array([*entry.end[:2], entry.start[2]]).round(4)
            revised = [entry._replace(end=via), entry._replace(start=via, rotation=entry.desired), *segments[1:]]
            if not any(_view_conflict(points, revised) for points in obstacles.values()):
                result["suggested_transit_before_entry"] = {
                    "tcp_world_m": via.tolist(),
                    "quaternion_xyzw": Rotation.from_matrix(entry.desired).as_quat().round(6).tolist()}
        return result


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
    calibrated_profile, hulls, _ = _panda_parts()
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
