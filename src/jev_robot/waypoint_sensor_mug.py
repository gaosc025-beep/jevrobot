"""Measured rim and handle pinches for wide mugs on a horizontal support."""

import re

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from jev_robot.waypoint_schema import MIN_ARRIVAL_POSITION_TOLERANCE_M
from jev_robot.waypoint_sensor_tool import (
    PickupSegment, panda_pickup_boxes, robolab_pickup_conflict, swept_box_hits,
)


def mug_goal(name, mechanics, goal_tree):
    """Bind the thin-contact policy to an explicit visual reorientation objective."""
    label = mechanics.get("semantic_segmentation_label") or mechanics.get("visual_description") or ""
    if not re.search(r"\b(?:mugs?|cups?)\b|杯", label, re.I):
        return None
    matches = [goal for goal in goal_tree.get("children", ())
               if goal.get("id") and name in goal.get("entity_ids", ()) and goal.get("kind") == "sensor_visual_criterion"
               and goal.get("placement_relation", "none") == "none"
               and re.search(r"\bupright\b|\bupwards?\b|朝上|竖直|立起|正立|扶正", goal.get("criterion") or "", re.I)]
    return matches[0] if len(matches) == 1 else None


def mug_goals(spec):
    """Map registered bodies to unambiguous mug goals in a sensor task."""
    goals = {}
    for name, entity in spec.get("entities", {}).items():
        if entity.get("kind") == "rigid_body" and entity.get("interactive"):
            goal = mug_goal(name, entity.get("mechanics", {}), spec.get("goal_tree", {}))
            if goal:
                goals[name] = goal
    return goals


def _rim_frame(target, floor, height):
    """Fit the upper arc of a resting tapered cup. Ignore low handle/table returns.

    Search several yaw seeds because a short, partially visible cup has no
    reliable long PCA axis. At the reference section the radius is approximately
    the axis height above the support. Fit taper and pitch independently.
    """
    upper = target[target[:, 2] > floor + .45 * height]
    if len(upper) < 100:
        return None
    upper = upper[::len(upper) // 900 + 1]
    center = upper[:, :2].mean(axis=0)
    xy, z = upper[:, :2] - center, upper[:, 2] - floor

    def residual(params):
        yaw, offset, radius, taper, slope = params
        c, s = np.cos(yaw), np.sin(yaw)
        along = xy @ [c, s]
        across = xy @ [-s, c] - offset
        normal = (z - radius - slope * along) / np.hypot(1., slope)
        return np.hypot(across, normal) - radius - taper * along

    fits = (least_squares(residual, [yaw, 0., .44 * height, 0., 0.], loss="soft_l1", f_scale=.001,
                         max_nfev=45, bounds=([-np.inf, -.05, .027, -.35, -.35], [np.inf, .05, .06, .35, .35]))
            for yaw in np.arange(0., np.pi, np.pi / 4))
    fit = min(fits, key=lambda candidate: candidate.cost)
    yaw, offset, radius, taper, slope = fit.x
    inliers = upper[np.abs(fit.fun) < .004]
    # Require a flared, rising end. A straight cylinder, flat base or partial
    # wall does not identify which end is open.
    if (len(inliers) < .8 * len(upper) or not .05 < abs(taper) < .28
            or taper * slope <= 0 or not .045 < abs(slope) < .30):
        return None
    sign = np.sign(taper)
    axis = sign * np.array([np.cos(yaw), np.sin(yaw), slope]) / np.hypot(1., slope)
    across = np.array([-np.sin(yaw), np.cos(yaw), 0.])
    top = np.cross(axis, sign * across)
    origin = np.r_[center, floor + radius] + offset * across
    patch = inliers[np.abs((inliers - origin) @ across) < .011]
    if len(patch) < 20:
        return None
    along = (patch - origin) @ axis
    end = np.percentile(along, 99)
    lip = patch[along > end - .022]
    if len(lip) < 5 or end - np.percentile(along, 1) < .05:
        return None
    outer = np.percentile((lip - origin) @ top, 75)
    if outer < .038 or abs((origin + end * axis + outer * top)[2] - (floor + height)) > .007:
        return None
    # Seat the pads inside the lip, with one finger in the opening. The
    # outside diameter is observable. Wall thickness is not, so test it.
    pinch = origin + (end - .018) * axis + (outer - .006) * top
    return pinch, axis, top


def _rolled_rim(target, floor):
    """Fit a straight side wall despite a handle sticking up above the cylinder.

    A raised band around the *end* of the wall identifies the mouth. Merely
    finding a cylinder, a high return or a handle does not identify that end.
    """
    upper = target[target[:, 2] > floor + .03]
    if len(upper) < 200:
        return
    samples = upper[::len(upper) // 1600 + 1]
    center = samples[:, :2].mean(axis=0)
    xy, z = samples[:, :2] - center, samples[:, 2] - floor

    def residual(params):
        yaw, offset, radius, height, slope = params
        c, s = np.cos(yaw), np.sin(yaw)
        along = xy @ [c, s]
        across = xy @ [-s, c] - offset
        normal = (z - height - slope * along) / np.hypot(1., slope)
        return np.hypot(across, normal) - radius

    fits = (least_squares(residual, [yaw, 0., .04, .042, 0.], loss="cauchy", f_scale=.002,
                         bounds=([-np.inf, -.03, .032, .032, -.20], [np.inf, .03, .055, .059, .20]),
                         max_nfev=50) for yaw in np.arange(0., np.pi, np.pi / 4))
    fit = min(fits, key=lambda item: item.cost)
    yaw, offset, radius, height, slope = fit.x
    if (np.mean(np.abs(fit.fun) < .002) < .63 or abs(height - radius) > .009
            or not .02 < abs(slope) < .18):
        return
    across = np.array([-np.sin(yaw), np.cos(yaw), 0.])
    origin = np.r_[center, floor + height] + offset * across
    sign = np.sign(slope)
    axis = sign * np.array([np.cos(yaw), np.sin(yaw), slope]) / np.hypot(1., slope)
    top = np.cross(axis, sign * across)
    along, lateral, vertical = ((upper - origin) @ np.column_stack((axis, across, top))).T
    distance = np.hypot(lateral, vertical)
    wall = np.abs(distance - radius) < .007
    start, end = np.percentile(along[wall], [1, 99.75])
    lip = wall & (along > end - .003)
    if (not .055 < end - start < .12 or lip.sum() < 12
            or np.median(distance[lip]) < radius + .002
            or np.ptp(lateral[lip & (distance > radius + .002)]) < radius):
        return
    return origin + axis * end, axis, top, radius, end - start


def _handle_frame(target, center, radius, ceiling):
    """Require a single narrow radial projection outside the measured base."""
    delta = target[:, :2] - center
    distance = np.linalg.norm(delta, axis=1)
    use = (distance > radius + .006) & (target[:, 2] < ceiling - .004)
    if use.sum() < 30:
        return None
    radial = np.mean(delta[use], axis=0)
    if np.linalg.norm(radial) < radius:
        return None
    radial /= np.linalg.norm(radial)
    across = np.array([-radial[1], radial[0]])
    along, side = delta[use] @ radial, delta[use] @ across
    extent = np.percentile(along, 98)
    if not .016 < extent - radius < .06 or np.percentile(along, 5) > radius + .012:
        return None
    edges = np.percentile(side, [2, 98])
    span = edges[1] - edges[0]
    if not .008 < span < .024:
        return None
    reach = extent - .005
    band = target[use][np.abs(along - reach) < .004]
    if len(band) < 12:
        return None
    xy = center + reach * radial + edges.mean() * across
    # Keep the palm above the base while straddling the far bridge of the loop.
    z = max(ceiling - .035, np.median(band[:, 2]) - .017)
    if z > np.median(band[:, 2]) - .008:
        return None
    return np.r_[xy, z], np.r_[radial, 0.], span


def mug_held_gap(option):
    """Aperture guards for a single wall or a measured handle bridge."""
    if option.get("contact") == "mug_rim":
        return [.004, .024]
    if option.get("contact") == "mug_handle":
        span = option["visible_span_m"]
        return [round(max(.005, .55 * span), 4), round(max(.020, span + .01), 4)]


def mug_approaches(target, neighbors, gap, start_rotation, floor, lift, evidence):
    """Return only locally clear candidates. Never fall back to a chord of the curved roof."""
    if floor is None or len(target) < 100:
        return []
    ceiling = np.percentile(target[:, 2], 99.7)
    height = ceiling - floor
    if not .065 < height < .13:
        return []
    base = target[target[:, 2] >= ceiling - .004, :2]
    poses = []
    if len(base) >= .25 * len(target):
        low, high = np.percentile(base, [1, 99], axis=0)
        center = (low + high) / 2
        if min(high - low) < .055 or max(high - low) > .11 or np.ptp(high - low) > .012:
            return []
        # An upright cup can also show a circular rim and a radial handle.
        # Require depth returns across the middle of the putative base.
        distances = np.linalg.norm(base - center, axis=1)
        radius = np.percentile(distances, 98)
        if np.mean(distances < .5 * radius) < .12:
            return []
        handle = _handle_frame(target, center, radius, ceiling)
        if handle is None:
            evidence["inspect_handle"] = {"base_center_world_m": [*center.round(4), round(float(ceiling), 4)]}
            return []
        pinch, radial, span = handle
        down = np.array([0., 0., -1.])
        poses.append((pinch, np.cross(down, radial), down, .09))
        contact = {"contact": "mug_handle", "visible_span_m": round(float(span), 4),
                   "handle_radial_world": radial.round(5).tolist(), "support_z_m": float(floor),
                   "handle_reach_m": round(float(np.linalg.norm(pinch[:2] - center)), 4),
                   "body_radius_m": round(float(radius), 4), "body_height_m": round(float(height), 4)}
    else:
        fit = _rim_frame(target, floor, height)
        if fit is not None:
            pinch, axis, top = fit
            grips = [(pinch, top, tilt) for tilt in (24, 28, 18)]
            contact = {}
        elif rolled := _rolled_rim(target, floor):
            mouth, axis, top, radius, height = rolled
            # Try the two shoulders, clear of a loop handle at the crown.
            grips = []
            for tilt in (25, 32, 38, 43):
                for roll in (-55, -45, 45, 55, -38, 38):
                    radial = Rotation.from_rotvec(np.deg2rad(roll) * axis).apply(top)
                    pinch = mouth - .018 * axis + (radius - .0035) * radial
                    grips.append((pinch, radial, tilt))
            contact = {"rolled_lip": True, "support_z_m": float(floor),
                       "body_height_m": round(float(height), 4), "body_radius_m": round(float(radius), 4)}
        else:
            return []
        for pinch, top, tilt in grips:
            angle = np.deg2rad(tilt)
            down = -axis * np.cos(angle) - top * np.sin(angle)
            closing = top * np.cos(angle) - axis * np.sin(angle)
            poses.append((pinch, closing, down, .084))
        contact.update(contact="mug_rim", opening_axis_estimate_world=axis.round(4).tolist())

    options = []
    for pinch, closing, down, reach in poses:
        rotation = np.column_stack((np.cross(closing, down), closing, down))
        if (closing[2] > 0 if contact.get("rolled_lip") else np.sum(rotation[:, :2] * start_rotation[:, :2]) < 0):
            rotation[:, :2] *= -1
        entry = pinch - reach * down
        own = (target - pinch) @ rotation
        if any(swept_box_hits(own, box, [0., 0., -reach], .001).any()
               for box in panda_pickup_boxes(gap).values()):
            continue
        descent = PickupSegment(1, entry, pinch, rotation, rotation, gap)
        if robolab_pickup_conflict({"combined": neighbors}, [descent]):
            continue
        outside = neighbors
        if contact["contact"] == "mug_handle":
            # The loop tip can lie beyond the mask's 2–98% bounds. During
            # the lift only, allow the measured bridge between the pads at
            # the initial contact. Keep the full cloud for open-hand entry.
            local = np.abs((neighbors - pinch) @ rotation)
            pad = np.array([.011, span / 2, .009]) + MIN_ARRIVAL_POSITION_TOLERANCE_M
            outside = neighbors[~np.all(local <= pad, axis=1)]
        lift_segments = [PickupSegment(2, pinch, pinch + [0., 0., lift], rotation, rotation, held)
                         for held in mug_held_gap(contact)]
        if robolab_pickup_conflict({"combined": outside}, lift_segments):
            continue
        options.append({**contact, "entry_tcp_world_m": entry.round(4).tolist(),
                        "pinch_tcp_world_m": pinch.round(4).tolist(),
                        "quaternion_xyzw": Rotation.from_matrix(rotation).as_quat().round(6).tolist(),
                        "approach": "along_tool_axis", "test_lift_m": lift})
    return options
