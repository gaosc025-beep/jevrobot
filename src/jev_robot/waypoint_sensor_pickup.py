"""Pickup hypotheses and obstacle samples from concurrent world-frame RGB-D surfaces."""

import numpy as np
from scipy.ndimage import label
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from jev_robot.waypoint_schema import (
    MIN_ARRIVAL_ORIENTATION_TOLERANCE_RAD,
    MIN_ARRIVAL_POSITION_TOLERANCE_M,
)
from jev_robot.waypoint_sensor_geometry import points_in_bounds, spatial_surface_samples
from jev_robot.waypoint_sensor_mug import mug_approaches
from jev_robot.waypoint_sensor_tool import (
    PickupSegment,
    panda_pickup_boxes,
    robolab_pickup_conflict,
    swept_box_hits,
)

TEST_LIFT_M = .06
# The palm's far corner is about 170 mm from the TCP. Half a degree
# of residual wrist error can move it another 1.5 mm on descent.
_PALM_SETTLING_MARGIN_M = .0015

# Panda search order: straight first, then wrist tilt for palm clearance,
# finally diagonal grasps to move the fingers away from adjacent objects.
# (yaw degrees, tilt degrees, contact depth below the top, lateral shift)
_FACE_GRASPS = (
    (0, 0, .018, 0.), (0, 0, .013, 0.),
    (0, 18, .018, 0.), (0, 20, .016, .003), (0, 18, .013, .002),
    *((turn, 0, .018, 0.) for turn in (10, 20, 30, 40, 45)),
)


def pickup_obstacles(views, surface, low, high):
    """Same-frame, non-robot depth, including unlabelled neighbors in either camera."""
    if surface is not None:
        target_low, target_high = np.asarray(surface['bounds'])
    observed = []
    for cloud, _, mask in views.values():
        if surface is not None and mask is not None:
            points = cloud[mask]
            observed.append(points[points_in_bounds(points, target_low - .01, target_high + .01)])
    # A mask may be missing in the other camera or end a pixel short. Only
    # discard depth coincident with a measured target surface, never its AABB.
    tree = cKDTree(np.concatenate(observed)) if observed else None
    for camera, (cloud, self_mask, target_mask) in views.items():
        local = points_in_bounds(cloud, low, high)
        if self_mask is not None:
            local &= ~self_mask
        if surface is not None and target_mask is not None:
            local &= ~(target_mask & points_in_bounds(cloud, target_low - .01, target_high + .01))
        points = cloud[local]
        if tree is not None:
            near = points_in_bounds(points, target_low - .014, target_high + .014)
            near[near] = np.isfinite(tree.query(points[near], distance_upper_bound=.004)[0])
            points = points[~near]
        yield camera, points


def local_approaches(surface, neighbors, gap):
    samples = np.asarray(surface.get('surface_samples_world_m', []), float).reshape(-1, 3)
    if len(samples) < 8 or not neighbors.size:
        return []
    center = np.median(samples[:, :2], axis=0)
    voxel = .004
    # Sort one integer per occupied cell, preserving lexicographic XYZ order.
    cells = np.floor(neighbors / voxel).astype(np.int32)
    lower = cells.min(axis=0)
    shape = cells.max(axis=0) - lower + 1
    indices = np.unique(np.ravel_multi_index((cells - lower).T, shape))
    neighbors = (np.array(np.unravel_index(indices, shape)).T + lower + .5) * voxel
    _, axes = np.linalg.eigh(np.cov(samples[:, :2].T))
    major = axes[:, -1]
    along = (samples[:, :2] - center) @ major
    boxes = panda_pickup_boxes(gap)
    top = np.max(samples[:, 2])
    options = []
    for fraction in (.5, .25, .75):
        section = samples[np.abs(along - np.quantile(along, fraction)) <= .011]
        if len(section) < 4:
            continue
        origin = np.median(section, axis=0)
        for angle in (0., np.pi / 6, -np.pi / 6, np.pi / 2):
            yaw = np.arctan2(major[1], major[0]) + angle
            rotation = Rotation.from_euler('z', yaw).as_matrix() @ np.diag([1., -1., -1.])
            strip = (samples - origin) @ rotation
            strip = strip[np.abs(strip[:, 0]) <= .011]
            if len(strip) < 4:
                continue
            edges = [strip[:, 1].min(), strip[:, 1].max()]
            span = edges[1] - edges[0]
            if not .003 < span < gap - 2 * MIN_ARRIVAL_POSITION_TOLERANCE_M:
                continue
            tcp = origin + np.mean(edges) * rotation[:, 1]
            entry = tcp.copy()
            entry[2] = max(top, tcp[2]) + .05
            local = (neighbors - tcp) @ rotation
            clearance = np.inf
            for low, high in boxes.values():
                swept_low = np.asarray(low) - [0., 0., entry[2] - tcp[2]]
                outside = np.maximum(np.maximum(swept_low - local, local - high), 0.)
                clearance = min(clearance, np.sqrt(np.square(outside).sum(axis=1).min()))
            clearance -= np.sqrt(3.) * voxel / 2
            if clearance > MIN_ARRIVAL_POSITION_TOLERANCE_M:
                options.append((min(clearance, .04) - .15 * np.linalg.norm(tcp[:2] - center), {
                    'entry_tcp_world_m': entry.round(4).tolist(), 'pinch_tcp_world_m': tcp.round(4).tolist(),
                    'quaternion_xyzw': Rotation.from_matrix(rotation).as_quat().round(6).tolist(),
                    'visible_span_m': round(float(span), 4), 'observed_margin_m': round(float(clearance), 4)}))
    return [option for _, option in sorted(options, key=lambda item: -item[0])[:3]]


def _inclined_pinch(surface, target, neighbors, gap):
    """Straddle a measured planar face while allowing the palm to swing away from clutter."""
    planes = surface.get('surface_planes', ())
    if not planes or len(target) < 80 or not len(neighbors):
        return []
    plane = planes[0]
    normal = np.asarray(plane['normal_world'])
    normal = normal * np.sign(normal[2])
    if not .7 < normal[2] < .985:
        return []
    center = np.asarray(plane['point_world_m'])
    offsets = target - center
    face = offsets[np.abs(offsets @ normal) < .002]
    if len(face) < .6 * len(target):
        return []
    values, axes = np.linalg.eigh(np.cov(face.T))
    if values[1] < 1e-6 or values[2] < 1.5 * values[1]:
        return []
    jaw = axes[:, 1] - normal * (axes[:, 1] @ normal)
    jaw /= np.linalg.norm(jaw)
    if jaw[np.argmax(np.abs(jaw))] < 0:
        jaw = -jaw
    basis = np.column_stack((np.cross(jaw, -normal), jaw, -normal))
    local = offsets @ basis
    boxes = panda_pickup_boxes(gap)
    margin = MIN_ARRIVAL_POSITION_TOLERANCE_M
    # The pads have to approach the target more closely than other objects.
    pad_margin = .002
    options = []
    for x in (0., -.01, .01, -.02, .02, -.03, .03, -.04, .04):
        strip = local[np.abs(local[:, 0] - x) <= .011]
        if len(strip) < 30 or not (strip[:, 0].min() < x < strip[:, 0].max()):
            continue
        left, right = np.percentile(strip[:, 1], [.5, 99.5])
        if not .02 < right - left < gap - 2 * pad_margin:
            continue
        # Place the pad midpoints slightly below the observed face. Rotate
        # about TCP Y so both contacts remain aligned with the short edges.
        tcp = center + basis @ [x, (left + right) / 2, .005]
        for tilt in (0, 10, -10, 20, -20, 25, -25, 30, -30, 35, -35, 40, -40):
            rotation = basis @ Rotation.from_euler('y', tilt, degrees=True).as_matrix()
            approach = np.array([0., 0., -.08])
            samples = (target - tcp) @ rotation
            if any(swept_box_hits(samples, box, approach, pad_margin).any() for box in boxes.values()):
                continue
            samples = (neighbors - tcp) @ rotation
            if any(swept_box_hits(samples, box, move, margin).any()
                   for move in (approach, .06 * rotation[2]) for box in boxes.values()):
                continue
            options.append((abs(x) + .04 * abs(np.deg2rad(tilt)), {
                'entry_tcp_world_m': (tcp + rotation @ approach).round(4).tolist(),
                'pinch_tcp_world_m': tcp.round(4).tolist(),
                'quaternion_xyzw': Rotation.from_matrix(rotation).as_quat().round(6).tolist(),
                'visible_span_m': round(float(right - left), 4), 'checked_margin_m': margin,
                'target_pad_margin_m': pad_margin,
                'approach': 'along_tool_axis', 'palm_tilt_from_surface_deg': tilt}))
            break
    return [item for _, item in sorted(options, key=lambda row: row[0])[:3]]


def _rim_exit(target, wall, center, floor, neighbors):
    """Return a low withdrawal vector, zero for no overhang, or None for a blocked exit."""
    offsets = wall - center[:2]
    distances = np.linalg.norm(offsets, axis=1)
    nearest = offsets[distances <= np.percentile(distances, 1) + .02]
    toward = nearest.mean(axis=0)
    if len(nearest) < 3 or np.linalg.norm(toward) < .005:
        return None
    toward /= np.linalg.norm(toward)
    # A short retraction must clear the rim with room for positioning error.
    basis = np.array([[toward[0], -toward[1], 0.], [toward[1], toward[0], 0.], [0., 0., 1.]])
    low, high = np.percentile((target - center) @ basis, [1, 99], axis=0)
    overlap = high[0] - np.percentile(offsets @ toward, 2)
    margin = MIN_ARRIVAL_POSITION_TOLERANCE_M
    if overlap < -margin:
        return np.zeros(3)
    distance = max(.022, overlap + 3 * margin)
    if distance > .04:
        return None
    # Also check the carried outline, down to its measured support, during
    # retraction and the subsequent vertical test lift.
    low[2] = floor - center[2]
    delta = np.array([-distance, 0., 0.])
    points = (neighbors - center) @ basis
    # The starting footprint already contains edge pixels missed by the
    # segmentation. Test newly occupied space, including everything overhead.
    points = points[~points_in_bounds(points, low - margin, high + margin)]
    if (swept_box_hits(points, (low, high), delta, margin).any()
            or swept_box_hits(points - delta, (low, high), np.array([0., 0., .06]), margin).any()):
        return None
    return basis @ delta


def _support_level(neighbors, ceiling):
    below = neighbors[neighbors[:, 2] < ceiling, 2]
    if len(below) >= 100:
        levels, counts = np.unique(below.round(3), return_counts=True)
        if counts.max() >= .5 * len(below):
            return levels[counts.argmax()]


def _withdrawal(target, wall, center, floor, neighbors):
    """Check disconnected rims separately, keeping all points for the sweep."""
    cells = np.rint((wall - wall.min(axis=0)) / .005).astype(int)
    occupied = np.zeros(cells.max(axis=0) + 1, bool)
    occupied[tuple(cells.T)] = True
    labels, count = label(occupied, np.ones((3, 3)))
    groups = labels[tuple(cells.T)]
    move = np.zeros(3)
    for component in range(1, count + 1):
        points = wall[groups == component]
        if len(points) < 3:
            # A sparse isolated return gives no reliable rim direction.
            # It stays in the swept obstacle cloud.
            continue
        needed = _rim_exit(target, points, center, floor, neighbors)
        if needed is None or (needed.any() and move.any()):
            return None  # No verified single withdrawal for two overhangs.
        if needed.any():
            move = needed
    return move


def _end_pinch(target, neighbors, gap):
    """Prefer an exposed end near a wall. None permits ordinary top-down candidates."""
    if len(target) < 30 or not len(neighbors):
        return None
    low, high = np.percentile(target, [2, 98], axis=0)
    center = (low + high) / 2
    tall = neighbors[neighbors[:, 2] > high[2] + .02]
    tall = tall[np.linalg.norm(tall[:, :2] - center[:2], axis=1) < .11]
    if not len(tall):
        return None
    major = np.linalg.eigh(np.cov(target[:, :2].T))[1][:, -1]
    # Use spatial occupancy so dense wrist pixels do not dominate the direction.
    wall = np.unique(np.floor(tall[:, :2] / .005), axis=0) * .005 + .0025
    if len(wall) < 3:
        return None
    if (wall.mean(axis=0) - center[:2]) @ major < 0:
        major = -major
    boxes = panda_pickup_boxes(gap)
    # Separate a well-sampled flat support from raised obstacles. The same
    # margin on all sides of a tilted box otherwise pushes pads up a dome.
    floor = _support_level(neighbors, low[2] - .004)
    if floor is not None:
        neighbors = neighbors[neighbors[:, 2] > floor + .001]
    exit_move = _withdrawal(target, wall, center, floor, neighbors) if floor is not None else np.zeros(3)
    if exit_move is None:
        # A plain vertical approach would still leave the payload trapped.
        return []
    margin = MIN_ARRIVAL_POSITION_TOLERANCE_M
    pad_margin = .002 if exit_move.any() else margin
    # A few uncertain edge pixels can block a perfectly centered hand.
    # Try a small lateral adjustment before retreating to a narrower tip.
    shifts = (0., .0025, -.0025) if exit_move.any() else (0.,)
    # Prefer a wider contact band further in from the tip, even when that
    # requires a different yaw. A narrow end grip is prone to sliding off.
    sections = []
    for turn in (0, -10, 10, -20, 20, -25, 25, -30, 30, -35, 35):
        yaw = np.arctan2(major[1], major[0]) + np.deg2rad(turn)
        axes = Rotation.from_euler('z', yaw).as_matrix() @ np.diag([1., -1., -1.])
        local = (target - center) @ axes
        start = np.percentile(local[:, 0], 1)
        sections.extend((axes, local, start, shift) for shift in shifts)
    for inset in (.022, .019, .016, .013, .010, .007):
        candidates = []
        for axes, local, start, shift in sections:
            along = start + inset
            band = local[np.abs(local[:, 0] - along) <= .011]
            if len(band) < 30 or along >= 0:
                continue
            left, right = np.percentile(band[:, 1], [1, 99])
            if not .02 < right - left < gap - 2 * margin:
                continue
            tcp = center + axes @ [along, (left + right) / 2 + shift, 0.]
            edges = [band[band[:, 1] <= left + .003], band[band[:, 1] >= right - .003]]
            # Grip low on the exposed opposing sides. The midpoint of the
            # visible depth range can be on the sloping roof of a round body.
            if floor is not None and min(map(len, edges)) >= 5:
                tcp[2] = max(np.percentile(center[2] - edge[:, 2], 25) for edge in edges)
            if exit_move.any() and tcp[2] > floor + .6 * (high[2] - floor):
                continue  # A roof-only grip can slip off during lateral extraction.
            # Sweep the open hand vertically in world coordinates, including
            # the target itself. Only the palm tilts, the jaw axis stays level.
            rise = .12  # Local approach only. Transit to this pose is planned separately.
            contact_height = tcp[2]
            relative = (neighbors - tcp) @ axes
            relative = relative[np.abs(relative[:, 1]) < .11]
            for tilt in (20, 30, 40, 45):
                pitch = Rotation.from_euler('y', tilt, degrees=True).as_matrix()
                rotation = axes @ pitch
                if floor is not None:
                    # Lowest open finger corner above the measured support.
                    tcp[2] = max(contact_height, floor + .002 + .011 * rotation[2, 0] - .009 * rotation[2, 2])
                    if tcp[2] >= high[2]:
                        continue
                # The pads can approach the payload closer than the surroundings.
                own = (target - tcp) @ rotation
                if any(swept_box_hits(own, box, rise * rotation[2], pad_margin).any() for box in boxes.values()):
                    continue
                samples = relative @ pitch + (contact_height - tcp[2]) * rotation[2]
                if any(swept_box_hits(samples, box, rise * rotation[2], margin).any()
                       for box in boxes.values()):
                    continue
                option = {'entry_tcp_world_m': (tcp + [0, 0, rise]).round(4).tolist(),
                          'pinch_tcp_world_m': tcp.round(4).tolist(),
                          'quaternion_xyzw': Rotation.from_matrix(rotation).as_quat().round(6).tolist(),
                          'visible_span_m': round(float(right - left), 4),
                          'palm_tilt_deg': tilt, 'checked_margin_m': margin, 'target_pad_margin_m': pad_margin}
                if floor is not None:
                    option['support_margin_m'] = .002
                if exit_move.any():
                    samples = (neighbors - tcp) @ rotation
                    move = exit_move @ rotation
                    held = panda_pickup_boxes(right - left)
                    if any((swept_box_hits(cloud, box, delta, margin)
                            & ~swept_box_hits(samples, box, np.zeros(3), margin)).any()
                           for cloud, delta in ((samples, move), (samples - move, .06 * rotation[2]))
                           for box in held.values()):
                        continue
                    option['low_exit_tcp_world_m'] = (tcp + exit_move).round(4).tolist()
                    option['test_lift_m'] = TEST_LIFT_M
                candidates.append(option)
                break
        if candidates:
            return [max(candidates, key=lambda item: item["visible_span_m"])]
    return [] if exit_move.any() else None


def _long_face_approaches(surface, target, neighbors, gap, start_rotation):
    """Search across a long, thin face, including diagonal pinches off center.

    Fit the footprint to the dominant face, so a thin protrusion or a
    second object under a tilted slab cannot become the gripping section.
    """
    if len(target) < 80 or np.linalg.norm(np.ptp(target[:, :2], axis=0)) < .14:
        return []
    # A distant tray bottom may cover more wrist pixels than the table
    # directly below this item. Estimate support locally, keep the whole
    # obstacle cloud for clearance.
    distance_xy = np.linalg.norm(neighbors[:, :2] - np.median(target[:, :2], axis=0), axis=1)
    floor = _support_level(neighbors[distance_xy < .13], np.median(target[:, 2]) - .004)
    if floor is None:
        return []
    target = target[target[:, 2] > floor + .004]
    if len(target) < 80:
        return []
    top = np.percentile(target[:, 2], 98)
    inclined = top > floor + .04
    face = target
    if inclined:
        planes = surface.get("surface_planes", ())
        if not planes or not .7 < abs(planes[0]["normal_world"][2]) < .985:
            return []
        distances = (target - planes[0]["point_world_m"]) @ planes[0]["normal_world"]
        face = target[np.abs(distances) < .002]
        if len(face) < .8 * len(target):
            return []
    major = np.linalg.eigh(np.cov(face[:, :2].T))[1][:, -1]
    yaw = np.arctan2(major[1], major[0])
    axes = Rotation.from_euler("z", yaw).as_matrix()[:2, :2]
    local = face[:, :2] @ axes
    low, high = np.percentile(local, [1, 99], axis=0)
    length, width = high - low
    margin = MIN_ARRIVAL_POSITION_TOLERANCE_M
    if not (.14 <= length <= .24 and .022 <= width < min(length / 2, gap - 2 * margin)):
        return []
    cells = np.clip(((local - low) / (high - low) * 5).astype(int), 0, 4)
    if len(np.unique(cells[:, 0] * 5 + cells[:, 1])) < 22:
        return []
    # Check the actual footprint for an overhang. Combining the wall on
    # one side and a container on the other into one rim gives a false trap.
    overhead = neighbors[(neighbors[:, 2] > top + .004) & (neighbors[:, 2] < top + TEST_LIFT_M + margin)]
    projected = overhead[:, :2] @ axes
    if np.any(np.all((projected >= low - margin) & (projected <= high + margin), axis=1)):
        return []
    center = axes @ ((low + high) / 2)
    nearby = neighbors[(neighbors[:, 2] > floor + .001)
                       & (np.linalg.norm(neighbors[:, :2] - center, axis=1) < length / 2 + .14)]
    # Prefer the center of mass and a small wrist turn. Search both ends
    # before going farther out, where a grip is more likely to slip.
    turns = (0, 5, -5, 10, -10) if inclined else (0, 10, -10, 20, -20, 25, -25, 30, -30, 35, -35)
    rotations = []
    for turn in turns:
        rotation = Rotation.from_euler("z", yaw + np.deg2rad(turn)).as_matrix() @ np.diag([1., -1., -1.])
        if np.sum(rotation[:, :2] * start_rotation[:, :2]) < 0:
            rotation[:, :2] *= -1
        rotations.append(rotation)
    options = []
    boxes = panda_pickup_boxes(gap)
    for offset in np.arange(0., length / 2 - .015, .01):
        for rotation in rotations:
            for distance in (offset, -offset) if offset else (0.,):
                xy = center + distance * major
                band = face[np.abs((face[:, :2] - xy) @ rotation[:2, 0]) <= .011]
                if len(band) < 20:
                    continue
                left, right = np.percentile((band[:, :2] - xy) @ rotation[:2, 1], [1, 99])
                if not .85 * width <= right - left < gap - 2 * margin:
                    continue
                height = np.percentile(band[:, 2], 10) - .006 if inclined else floor + .0115
                if height < floor + .011 or height > np.median(band[:, 2]) - .004:
                    continue
                tcp = np.r_[xy + rotation[:2, 1] * ((left + right) / 2), height]
                entry = tcp + [0., 0., .08]
                own = (target - tcp) @ rotation
                if any(swept_box_hits(own, box, .08 * rotation[2], .001).any() for box in boxes.values()):
                    continue
                segment = PickupSegment(1, entry, tcp, rotation, rotation, gap)
                if robolab_pickup_conflict({"combined": nearby}, [segment]):
                    continue
                options.append({"entry_tcp_world_m": entry.round(4).tolist(),
                    "pinch_tcp_world_m": tcp.round(4).tolist(),
                    "quaternion_xyzw": Rotation.from_matrix(rotation).as_quat().round(6).tolist(),
                    "visible_span_m": round(float(right - left), 4), "checked_margin_m": margin,
                    "test_lift_m": TEST_LIFT_M})
                if len(options) == 3:
                    return options
    return options


def _flat_approaches(surface, target, neighbors, gap, start_rotation, evidence):
    """Search opposing edges of a horizontal rectangular face, including square faces with unstable PCA."""
    import cv2

    planes = surface.get("surface_planes", ())
    if not planes or not len(neighbors) or abs(planes[0]["normal_world"][2]) < .985:
        return []
    top = planes[0]["point_world_m"][2]
    face = target[np.abs(target[:, 2] - top) < .002, :2]
    if len(face) < max(30, .25 * len(target)) or top < surface["bounds"][1][2] - .003:
        return []
    xy, size, yaw = cv2.minAreaRect(np.ascontiguousarray(face, np.float32))
    margin = MIN_ARRIVAL_POSITION_TOLERANCE_M
    if min(size) < .022 or min(size) > gap - 2 * margin or max(size) > .14:
        return []
    axes = Rotation.from_euler("z", yaw, degrees=True).as_matrix()[:2, :2]
    local = (face - xy) @ axes
    cells = np.clip(((local / size + .5) * 5).astype(int), 0, 4)
    if len(np.unique(cells[:, 0] * 5 + cells[:, 1])) < 22:
        return []  # Fragment, edge or hollow rim
    # Do not propose a vertical test lift through an observed overhang.
    overhead = neighbors[(neighbors[:, 2] > top + .004) & (neighbors[:, 2] < top + TEST_LIFT_M + margin)]
    if np.any(np.all(np.abs((overhead[:, :2] - xy) @ axes) <= np.array(size) / 2 + margin, axis=1)):
        return []
    center = np.r_[xy, top]
    boxes = panda_pickup_boxes(gap)
    approach = np.array([0., 0., -.08])
    nearby = neighbors[points_in_bounds(neighbors, center - [.16, .16, .05], center + [.16, .16, .25])]
    # Choose the equivalent wrist half-turn closest to the current orientation.
    # A roll moves the two pad centers to different heights. Both must still
    # reach below the face. Pitch keeps the closing axis horizontal.
    def basis(angle):
        rot = Rotation.from_euler("z", angle, degrees=True).as_matrix() @ np.diag([1., -1., -1.])
        if np.sum(rot[:, :2] * start_rotation[:, :2]) < 0:
            rot[:, :2] *= -1
        return rot

    def blocked(samples, rotation, straight):
        for delta, phase in ((approach, "straight_descent" if straight else "descent"),
                             (TEST_LIFT_M * rotation[2], "lift")):
            for part, box in boxes.items():
                clearance = margin + _PALM_SETTLING_MARGIN_M if part == "palm" else margin
                hits = swept_box_hits(samples, box, delta, clearance)
                if not hits.any():
                    continue
                # Keep one obstruction instead of repeating the entire table for each object.
                if "blocked_approach" not in evidence:
                    evidence["blocked_approach"] = {"phase": phase, "part": part,
                        "surface_world_m": np.median(nearby[hits], axis=0).round(4).tolist()}
                return True
        return False

    options = []
    for turn, tilt, depth, offset in _FACE_GRASPS:
        for azimuth in (turn, -turn) if turn else (0,):
            bases = [basis(yaw + azimuth + correction) for correction in (0., 90.)]
            for base in sorted(bases, key=lambda r: -np.sum(r * start_rotation)):
                span = np.ptp((face - xy) @ base[:2, 1])
                if span > gap - 2 * margin:
                    continue
                for axis, angle in ((("y", tilt), ("y", -tilt), ("x", tilt), ("x", -tilt)) if tilt else (("x", 0),)):
                    rotation = base @ Rotation.from_euler(axis, angle, degrees=True).as_matrix()
                    if depth - span * abs(rotation[2, 1]) / 2 < .004:
                        continue
                    tcp = center - [0., 0., depth]
                    if offset:
                        # Shift a few mm toward the high side for the lower finger to clear.
                        tcp[:2] -= offset * rotation[:2, 2] / np.linalg.norm(rotation[:2, 2])
                    own = (target - tcp) @ rotation
                    if any(swept_box_hits(own, box, approach, .001).any() for box in boxes.values()):
                        continue
                    if blocked((nearby - tcp) @ rotation, rotation, not turn and not tilt):
                        continue
                    options.append({"entry_tcp_world_m": (tcp + rotation @ approach).round(4).tolist(),
                        "pinch_tcp_world_m": tcp.round(4).tolist(),
                        "quaternion_xyzw": Rotation.from_matrix(rotation).as_quat().round(6).tolist(),
                        "visible_span_m": round(float(span), 4), "checked_margin_m": margin,
                        "approach": "along_tool_axis", "test_lift_m": TEST_LIFT_M})
                    if len(options) == 3:
                        return options
    return options


def pickup_depth_floor(surface, supports):
    """Use the same lower depth bound for preselection and admission.

    A known support is checked against the finger corners during grasp
    synthesis. Without it a top-only mask must not hide shorter neighbors.
    """
    # Without a registered support keep the entire sweep. A tilted finger
    # corner can extend more than 9 mm below the pinch.
    return min(surface["bounds"][0][2], *supports) + .004 if supports and surface else -np.inf


def _pickup_path_conflict(obstacles, segments, *, suggest_transit=False):
    """Check both the declared poses and the moves with all offered axes enabled.

    channels() omits small components even when the full rotation is large.
    The resulting wrist orientation persists through the translation-only
    descent. Individual motor choices are still checked at dispatch.
    """
    if hit := robolab_pickup_conflict(obstacles, segments, suggest_transit=suggest_transit):
        return hit

    def enabled(delta, tolerance):
        if np.linalg.norm(delta) <= tolerance:
            return np.zeros(3)
        return np.where(np.abs(delta) <= tolerance / np.sqrt(3.), 0., delta)

    start, rotation = segments[0].start, segments[0].rotation
    commanded = []
    changed = False
    for segment in segments:
        end = start + enabled(segment.end - start, MIN_ARRIVAL_POSITION_TOLERANCE_M)
        error = Rotation.from_matrix(segment.desired @ rotation.T).as_rotvec()
        turn = enabled(error, MIN_ARRIVAL_ORIENTATION_TOLERANCE_RAD)
        desired = Rotation.from_rotvec(turn).as_matrix() @ rotation
        changed |= (np.linalg.norm(end - segment.end) > 1e-8 or np.linalg.norm(error - turn) > 1e-8)
        commanded.append(segment._replace(start=start, end=end, rotation=rotation, desired=desired))
        start, rotation = end, desired
    if changed:
        return robolab_pickup_conflict(obstacles, commanded, suggest_transit=suggest_transit)


def checked_pickup_routes(options, surface, views, tool, start, *, evidence=None, supports=()):
    """Use the admission sweep on the rounded coordinates the planner can actually select."""
    if (not options or not start or start.get("gripper_command") not in {"open", "hold_position"}
            or any(start.get(key) is None for key in ("eef_position", "eef_quaternion_xyzw", "gripper_positions"))):
        return options
    gap = np.abs(start["gripper_positions"]).sum()
    if not np.isfinite(gap) or gap < tool["full_open_inner_pad_gap_m"] - .002:
        return options
    origin = np.asarray(start["eef_position"])
    initial = Rotation.from_quat(start["eef_quaternion_xyzw"]).as_matrix()
    path = np.array([origin, *(option[key] for option in options
                            for key in ("entry_tcp_world_m", "pinch_tcp_world_m"))])
    low, high = path.min(axis=0) - .18, path.max(axis=0) + .18
    low[2] = max(low[2], pickup_depth_floor(surface, supports))
    obstacles = dict(pickup_obstacles(views, surface, low, high))
    result = []
    for option in options:
        if start["gripper_command"] != "open" and not option.get("contact"):
            result.append(option)
            continue
        rotation = Rotation.from_quat(option["quaternion_xyzw"]).as_matrix()
        entry, pinch = (np.asarray(option[key]) for key in ("entry_tcp_world_m", "pinch_tcp_world_m"))
        segments = [PickupSegment(0, origin, entry, initial, rotation, gap),
                    PickupSegment(1, entry, pinch, rotation, rotation, gap)]
        conflict = _pickup_path_conflict(obstacles, segments, suggest_transit=True)
        if conflict:
            via = conflict.get("suggested_transit_before_entry")
            if via:
                crossing = np.asarray(via["tcp_world_m"])
                amended = [segments[0]._replace(end=crossing),
                           segments[0]._replace(start=crossing, rotation=rotation), segments[1]]
                # A detour found for one trajectory must also clear the other.
                if not _pickup_path_conflict(obstacles, amended):
                    option = {**option, "transit_tcp_world_m": via["tcp_world_m"]}
                else:
                    via = None
            if not via:
                if evidence is not None:
                    evidence.setdefault("blocked_approach", {
                        "phase": "transit" if conflict["pose_index"] == 0 else "descent",
                        "part": conflict["part"], "surface_world_m": conflict["surface_world_m"]})
                continue
        result.append({**option, "open_path_checked": True})
    return result


def pickup_context(surface, primary, views, tool, start=None, *, sorting_fragment=None, measured_outline=False,
                   reorient_mug=False):
    low, high = np.asarray(surface['bounds'])
    points_by_view, evidence = [], {}
    for camera, points in pickup_obstacles(views, surface, low - .20, high + .20):
        target_mask = views[camera][2]
        evidence[camera] = {'nearby_points': len(points), 'target_mask_available': target_mask is not None,
            'surface_samples_world_m': spatial_surface_samples(points, maximum=12).round(4).tolist()}
        if len(points):
            points_by_view.append(points)
    result = {'contact_measurement_camera': primary, 'environment_views': evidence}
    if tool.get('source') == 'robolab_panda_gripper_open_target':
        neighbors = np.concatenate(points_by_view) if points_by_view else np.empty((0, 3))
        gap = tool['full_open_inner_pad_gap_m']
        options = []
        confirmed_fragment = (sorting_fragment is not None
                              and np.all((low - .01 <= sorting_fragment) & (sorting_fragment <= high + .01)))
        cloud, _, mask = views[primary]
        complete = mask is not None and not (mask[[0, -1]].any() or mask[:, [0, -1]].any())
        if reorient_mug:
            if complete and start and start.get("eef_quaternion_xyzw") is not None:
                rotation = Rotation.from_quat(start["eef_quaternion_xyzw"]).as_matrix()
                target = cloud[mask & points_in_bounds(cloud, low - .01, high + .01)]
                nearby = neighbors[np.linalg.norm(neighbors[:, :2] - (low + high)[:2] / 2, axis=1) < .14]
                floor = _support_level(nearby, high[2] - .04)
                options = mug_approaches(target, neighbors, gap, rotation, floor, TEST_LIFT_M, result)
            result["ranked_local_approaches"] = options
            return result
        if complete and start and start.get("eef_quaternion_xyzw") is not None:
            rotation = Rotation.from_quat(start["eef_quaternion_xyzw"]).as_matrix()
            target = cloud[mask & points_in_bounds(cloud, low - .01, high + .01)]
            options = _flat_approaches(surface, target, neighbors, gap, rotation, result)
            if not options:
                options = _long_face_approaches(surface, target, neighbors, gap, rotation)
        if not options and primary == 'wrist' and (measured_outline or confirmed_fragment):
            if complete:
                target = cloud[mask & points_in_bounds(cloud, low - .01, high + .01)]
                options = _inclined_pinch(surface, target, neighbors, gap) or _end_pinch(target, neighbors, gap)
                if options is None:
                    options = local_approaches(surface, neighbors, gap)
        elif not options:
            options = local_approaches(surface, neighbors, gap)
        result['ranked_local_approaches'] = options
    return result
