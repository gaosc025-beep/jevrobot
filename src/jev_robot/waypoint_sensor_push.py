"""Fit and monitor a declared supported push using RGB-D and the calibrated tool."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from jev_robot.embodied_motion import MotionRejected
from jev_robot.waypoint_conditions import fact
from jev_robot.waypoint_control import reference_duration
from jev_robot.waypoint_schema import PlannerAnswer
from jev_robot.waypoint_sensor_placement import (
    REFERENCE_ROTATION_RAD,
    _bounds,
    _geometry,
    _motion_reference,
    _samples,
)
from jev_robot.waypoint_sensor_tool import PALM_DESCENT_CONFLICT, panda_tool_vertices

PUSH_LOOKAHEAD_UNRESOLVED = "supported_push_lookahead_unresolved"
PUSH_HEIGHT_UNRESOLVED = "supported_push_height_unresolved"
FLOOR_MARGIN_M = .0025
ALIGN_MARGIN_M = .004
CONTACT_TRAVEL_M = .016
REFERENCE_EDGE_TOLERANCE_M = .020


def _pose(position, rotation):
    return {"position": np.asarray(position).tolist(), "orientation": np.asarray(rotation).tolist(),
            "position_mask": [True] * 3, "position_basis": np.eye(3).tolist(), "orientation_constrained": True}


def _lean(rotation, side, angle):
    axis = np.cross([0., 0., -1.], [*side, 0.])
    return Rotation.from_rotvec(axis * np.deg2rad(angle)).as_matrix() @ rotation


def _box(observation, name):
    shape = _geometry(observation, name)
    if shape.get("depth_filter", {}).get("status") in {"fragmented_unresolved", "insufficient"}:
        return None
    return _bounds(shape.get("bounds_world_m"))


def _plane_height(point, normal, xy):
    return (point @ normal - np.asarray(xy) @ normal[:2]) / normal[2]


@dataclass(frozen=True)
class PushGeometry:
    goal_id: str
    payload: str
    region: str
    box: np.ndarray
    aim: np.ndarray
    axis: int
    sign: float
    plane_point: np.ndarray
    normal: np.ndarray
    floor_margin: float
    tool: tuple
    obstacles: tuple
    reference_bounds: np.ndarray
    reference_tracking: tuple | None

    @property
    def lateral(self):
        return 1 - self.axis

    @classmethod
    def measure(cls, spec, observation, goal_id, payload, *, closing=False, anchor=None):
        goal = next((goal for goal in spec.goal_tree.get("children", []) if goal["id"] == goal_id), None)
        if goal is None or goal.get("placement_relation") != "relative":
            return None
        entities = goal.get("entity_ids", [])
        aperture = fact(observation, "robot.gripper_aperture_m")
        if payload not in entities or (aperture is not None and aperture > .003
                and fact(observation, payload + ".motion_coupled") is True
                and fact(observation, "robot.bilateral_contact") is True):
            return None
        bodies = [name for name in entities if name != payload and spec.entities[name].kind == "rigid_body"]
        regions = [name for name in entities if spec.entities[name].mechanics.get("measurement_role") == "target_region"]
        if len(bodies) != 1 or len(regions) != 1:
            return None
        region, = regions
        box, reference, landing = (_box(observation, name) for name in (payload, bodies[0], region))
        anchored = anchor is not None and (anchor.goal_id, anchor.payload, anchor.region) == (goal_id, payload, region)
        reference_shape = _geometry(observation, bodies[0])
        fragment = reference is None
        if (fragment and anchored and reference_shape.get("depth_filter", {}).get("status") == "fragmented_unresolved"
                and reference_shape.get("tracking_quality", {}).get("motion_reference_continuous") is True):
            # Matched fragments can corroborate part of a known footprint, never define a new edge.
            reference = _bounds(reference_shape.get("bounds_world_m"))
        if box is None or reference is None or landing is None:
            return None
        span = np.ptp(box, axis=0)
        if min(span[:2]) < .025 or span[2] > min(.035, .35 * min(span[:2])):
            return None
        plane = next((patch for patch in _geometry(observation, region).get("surface_planes", [])
                      if abs(patch["normal_world"][2]) >= .995 and patch["residual_p95_m"] <= .002), None)
        if plane is None:
            return None
        normal, point = np.array(plane["normal_world"]), np.asarray(plane["point_world_m"])
        normal *= np.sign(normal[2])
        tracking = _motion_reference(observation, bodies[0])
        if anchored:
            axis, sign, aim = anchor.axis, anchor.sign, anchor.aim
            edge_index, lateral = int(sign > 0), 1 - axis
            previous = anchor.reference_bounds
            tol = REFERENCE_EDGE_TOLERANCE_M
            same_edge = (not fragment and abs(reference[edge_index, axis] - previous[edge_index, axis]) <= tol
                         and reference[0, lateral] - .006 <= aim[lateral] <= reference[1, lateral] + .006)
            # A cropped mask of a continuously tracked reference can lose the facing edge.
            # Compare to the original measurement, never accumulate small changes across replans.
            old = anchor.reference_tracking
            continuous = old is not None and tracking is not None and old[0] == tracking[0]
            if continuous and (np.linalg.norm(old[1] - tracking[1]) > tol or (old[2] is not None
                    and tracking[2] is not None and Rotation.from_matrix(tracking[2] @ old[2].T).magnitude()
                    > REFERENCE_ROTATION_RAD)):
                return None
            cropped = (continuous and np.all(reference[0] >= previous[0] - tol)
                       and np.all(reference[1] <= previous[1] + tol))
            if (not (same_edge or cropped) or abs(_plane_height(point, normal, aim)
                    - _plane_height(anchor.plane_point, anchor.normal, aim)) > .005):
                return None
            reference, tracking = previous, old
        else:
            gaps = np.array([landing[0, :2] - reference[1, :2], reference[0, :2] - landing[1, :2]])
            side, axis = np.unravel_index(gaps.argmax(), gaps.shape)
            lateral = 1 - axis
            if (gaps[side, axis] < -.006 or min(landing[1, lateral], reference[1, lateral])
                    <= max(landing[0, lateral], reference[0, lateral])):
                return None
            sign = 1. if side == 0 else -1.
            aim = landing.mean(axis=0)[:2]
            aim[lateral] = np.clip(reference.mean(axis=0)[lateral], landing[0, lateral], landing[1, lateral])
        plane_z = _plane_height(point, normal, box.mean(axis=0)[:2])
        if not -.004 <= box[0, 2] - plane_z <= .018 or not .006 <= box[1, 2] - plane_z <= .045:
            return None
        fingers = [.0015, -.0015] if closing else observation.get("robot", {}).get("gripper_positions")
        if not closing and (fact(observation, "robot.gripper_command") != "closed"
                            or aperture is None or not 0. <= aperture <= .008):
            return None
        tool = panda_tool_vertices(spec.tool.get("geometry", {}).get("profile"), fingers)
        if tool is None:
            return None
        obstacles = tuple(samples for name, entity in spec.entities.items()
                          if name != payload and entity.kind == "rigid_body"
                          and (samples := _samples(observation, name)) is not None)
        return cls(goal_id, payload, region, box, aim, axis, sign, point, normal,
                   max(FLOOR_MARGIN_M, 2 * plane["residual_p95_m"]), tool, obstacles, reference, tracking)

    def heights(self, first_xy, last_xy, rotation):
        """Keep even the low tool corner off the support and the tips below the rim top."""
        minima = np.array([(part @ (rotation.T @ self.normal)).min() for part in self.tool])
        plane_z = _plane_height(self.plane_point, self.normal, [first_xy, last_xy])
        bottom = max(plane_z) + (self.floor_margin - minima.min()) / self.normal[2]
        # Bottom clearance alone allows the fingertip to enter beneath a raised rim.
        bottom = max(bottom, self.box[0, 2] - .001 - minima[1:3].min() / self.normal[2])
        rim = self.box[1, 2] - self.floor_margin - max(minima[1:3]) / self.normal[2]
        return bottom, rim

    def front(self, direction, tcp_z, rotation):
        fingers = np.concatenate(self.tool[1:]) @ rotation.T
        low = fingers[fingers[:, 2] + tcp_z <= self.box[1, 2]]
        return None if len(low) == 0 else float((low[:, :2] @ direction).max())

    def footprint_clear(self, start, end):
        """Reject only observed samples that intrude into the predicted supported footprint."""
        half = np.ptp(self.box, axis=0)[:2] / 2
        delta = (end - start) / half
        length_squared = delta @ delta
        for points in self.obstacles:
            points = points[(points[:, 2] >= self.box[0, 2] - .004) & (points[:, 2] <= self.box[1, 2] + .004)]
            if not len(points):
                continue
            local = (points[:, :2] - start) / half
            fraction = np.clip(local @ delta / length_squared, 0., 1.) if length_squared > 0 else np.zeros(len(local))
            if np.any(np.linalg.norm(local - fraction[:, None] * delta, axis=1) < 1.):
                return False
        return True

    def align_limit(self, center, direction):
        lateral = self.lateral
        side = np.sign(direction[lateral])
        # The nearest point to the reference midline may still clip a neighbor.
        # Try a small offset along the intended detour, within the observed landing strip.
        target = self.aim[lateral] + side * ALIGN_MARGIN_M
        for offset in (0., .012, .024, .036):
            limit = target + side * offset
            aligned = center + direction * max(0., (limit - center[lateral]) / direction[lateral])
            end = aligned.copy()
            end[self.axis] = self.aim[self.axis]
            if self.footprint_clear(center, aligned) and self.footprint_clear(aligned, end):
                return limit
        return None

    def continuation(self, box, start_pose, preview, *, prefix=(), ramp_fraction=1., seconds=None):
        """Find one sampled inward route from a current or projected push endpoint."""
        center = box.mean(axis=0)[:2]
        distance = (center[self.axis] - self.aim[self.axis]) * self.sign
        if distance < .025:
            return None
        landing = center.copy()
        landing[self.axis] = self.aim[self.axis]
        if not self.footprint_clear(center, landing):
            return None
        outward = np.eye(2)[self.axis] * self.sign
        start = np.asarray(start_pose["position"])
        initial = np.asarray(start_pose["orientation"])
        down = np.stack(([*outward, 0.], [outward[1], -outward[0], 0.], [0., 0., -1.]), axis=1)
        facing = (down, down @ np.diag([-1., -1., 1.]))
        facing = sorted(facing, key=lambda r: Rotation.from_matrix(r @ initial.T).magnitude())
        half = np.ptp(box, axis=0)[self.axis] / 2
        for tilt in (18., 32., 10.):
            for base in facing:
                rotation = _lean(base, outward, tilt)
                xy = center + outward * (half + .018)
                low, high = self.heights(xy, landing, rotation)
                if low > high:
                    continue
                front = self.front(-outward, low, rotation)
                if front is None:
                    continue
                # The gap is measured from the leading low finger, not the TCP.
                xy = center + outward * (half + front + .010)
                end = xy - outward * (distance + .010)
                low, high = self.heights(xy, end, rotation)
                if low > high:
                    continue
                for clearance in (.065, .092):
                    z = max(start[2], low + clearance)
                    route = [_pose([*start[:2], z], initial), _pose([*xy, z], rotation),
                             _pose([*xy, low], rotation), _pose([*end, low], rotation)]
                    if z - start[2] < .003:
                        route.pop(0)
                    if seconds is not None:
                        required = 0.
                        prior = start_pose
                        for step in route:
                            required += reference_duration(np.linalg.norm(np.subtract(step["position"], prior["position"])),
                                Rotation.from_matrix(np.asarray(step["orientation"]) @ np.asarray(prior["orientation"]).T)
                                .magnitude(), ramp_fraction)
                            prior = step
                        if required > seconds:
                            continue
                    try:
                        if preview([*prefix, *route]) is not None:
                            return route
                    except MotionRejected:
                        continue
        return None


@dataclass(frozen=True)
class SupportedPush:
    geometry: PushGeometry
    low_index: int
    direction: np.ndarray
    alignment_limit: float | None
    free_travel: float
    pusher_start: np.ndarray
    clearance_m: float
    continuation_previewed: bool

    @classmethod
    def fit(cls, answer, active, spec, observation, preview, *, anchor=None):
        """Refine only a staged descent followed by a closed-jaw planar push."""
        plan = active.plan
        effects = {spec.metrics[effect.metric_ref].entity_id for effect in plan.expected_effects if effect.trend != "maintain"}
        if (len(effects) != 1 or len(plan.goal_links) != 1 or not plan.staged_path or active.frame_id != "world"
                or any(task.mode == "wait" or task.gripper_target == "open" for task in plan.subtasks)
                or any(not all(pose["position_mask"]) or not pose["orientation_constrained"] for pose in active.poses)
                or any(pose.position.mode != "target" for pose in plan.motion.poses)):
            return None
        payload, = effects
        if spec.entities[payload].kind != "rigid_body" or plan.motion.stop_when is not None:
            return None
        points = np.array([pose["position"] for pose in active.poses])
        low_index = len(points) - 1
        while low_index > 0 and abs(points[low_index, 2] - points[low_index - 1, 2]) <= .001:
            low_index -= 1
        if not 0 < low_index < len(points) - 1 or points[low_index - 1, 2] - points[low_index, 2] < .015:
            return None
        r = np.asarray(active.poses[low_index]["orientation"])
        if r[2, 2] >= -.75 or any(not np.allclose(pose["orientation"], r, atol=.005)
                                  for pose in active.poses[low_index - 1:]):
            return None
        stages = {task.end_pose_index: task for task in plan.subtasks if task.end_pose_index is not None}
        if (low_index not in stages or any(i not in stages or stages[i].mode != "translate"
                                          for i in range(low_index + 1, len(points)))
                or np.linalg.norm(points[low_index, :2] - points[low_index - 1, :2]) > .004
                or "z" not in stages[low_index].axes):
            return None
        closing = any(task.gripper_target == "close" for task in plan.subtasks)
        if closing and (sum(task.gripper_target == "close" for task in plan.subtasks) != 1
                or next(i for i, task in enumerate(plan.subtasks) if task.gripper_target == "close")
                   > list(plan.subtasks).index(stages[low_index])):
            return None
        geometry = PushGeometry.measure(spec, observation, plan.goal_links[0], payload, closing=closing,
                                        anchor=anchor)
        if geometry is None:
            return None
        start = points[low_index, :2]
        delta = np.diff(points[-2:, :2], axis=0)[0]
        stroke = np.linalg.norm(delta)
        if stroke < .025:
            return None
        direction = delta / stroke
        center = geometry.box.mean(axis=0)[:2]
        offset = center - start
        if (offset @ direction < -.008 or abs(offset @ np.array([-direction[1], direction[0]]))
                > .55 * max(np.ptp(geometry.box, axis=0)[:2])):
            return None
        lateral = geometry.lateral
        side = np.sign(direction[lateral])
        toward_band = abs(direction[lateral]) > .25 and side * (geometry.aim[lateral] - center[lateral]) >= -.012
        bypass = toward_band and -direction[geometry.axis] * geometry.sign < .85
        approach = stages.get(low_index - 1)
        rotate_in_clearance = approach is not None and {"rx", "ry", "rz"} <= set(approach.axes)
        # If the proposed detour moves unnecessarily far outward, test a more centered
        # contact along the same lateral direction, using only already declared axes.
        variants = [(points, r)]
        if rotate_in_clearance and r[2, 2] < -.94:
            variants.append((points, _lean(r, -np.eye(2)[lateral] * side if bypass else -direction, 17.)))
        normal_axis = "xy"[geometry.axis]
        if (bypass and low_index == len(points) - 2 and approach is not None
                and normal_axis in approach.axes and normal_axis in stages[len(points) - 1].axes):
            for fraction in (.45, 0.):
                narrowed = points.copy()
                along_normal = direction[geometry.axis] / direction[lateral] * fraction
                narrowed[low_index - 1:low_index + 1, geometry.axis] = (
                    center[geometry.axis] + (start[lateral] - center[lateral]) * along_normal)
                narrowed[-1, geometry.axis] = center[geometry.axis] + (
                    points[-1, lateral] - center[lateral]) * along_normal
                adjusted = (_lean(r, -np.eye(2)[lateral] * side, 17.)
                            if rotate_in_clearance and r[2, 2] < -.985 else r)
                variants.append((narrowed, adjusted))
        reason, details = PUSH_HEIGHT_UNRESOLVED, None
        for points, rotation in variants:
            start = points[low_index, :2]
            last = points[-2, :2]
            delta = points[-1, :2] - last
            stroke = np.linalg.norm(delta)
            direction = delta / stroke
            offset = center - start
            limit = geometry.align_limit(center, direction) if bypass else None
            if bypass and limit is None:
                reason = PUSH_LOOKAHEAD_UNRESOLVED
                continue
            low, high = geometry.heights(start, points[-1, :2], rotation)
            # Leave a few millimetres of control margin when the deepest geometrical height is unreachable.
            heights = sorted({low, low + .004, low + .008, max(low, points[low_index, 2])})
            for height in heights:
                if height > high:
                    continue
                front = geometry.front(direction, height, rotation)
                if front is None:
                    continue
                radius = np.linalg.norm(np.ptp(geometry.box, axis=0)[:2] * direction) / 2
                free_travel = max(0., float(offset @ direction) - radius - front)
                prior_travel = float((last - start) @ direction)
                length = stroke
                if bypass:
                    length = min(length, ((limit - center[lateral]) / direction[lateral]) + free_travel - prior_travel)
                if length < .012:
                    reason = PUSH_LOOKAHEAD_UNRESOLVED
                    continue
                path = [dict(pose) for pose in active.poses]
                path[low_index - 1]["position"] = points[low_index - 1].tolist()
                for i in range(low_index - 1, len(points)):
                    path[i]["orientation"] = rotation.tolist()
                for i in range(low_index, len(points)):
                    path[i]["position"] = [*points[i, :2], height]
                path[-1]["position"] = [*(last + direction * length), height]
                try:
                    result = preview(path)
                except MotionRejected as exc:
                    details = exc.details
                    if details and details.get("kind") == PALM_DESCENT_CONFLICT and details.get("pose_index") < low_index:
                        raise
                    continue
                if result is None:
                    return None  # This adapter does not provide numeric previews.
                if bypass:
                    displacement = max(0., prior_travel + length - free_travel)
                    future = geometry.box + [*(direction * displacement), 0.]
                    if geometry.continuation(future, path[-1], preview, prefix=path) is None:
                        reason = PUSH_LOOKAHEAD_UNRESOLVED
                        break  # Change the contact corridor, not just another few millimetres of height.
                data = answer.model_dump()
                for i in range(low_index - 1, len(points)):
                    item = data["waypoint"]["motion"]["poses"][i]
                    item["position"]["value_m"] = path[i]["position"]
                    if rotation is not r:
                        item["orientation"] = {"mode": "target", "quaternion_xyzw": Rotation.from_matrix(rotation).as_quat().tolist()}
                return (PlannerAnswer.model_validate(data), cls(geometry, low_index, direction, limit, free_travel,
                    start, float(height - low + geometry.floor_margin), bypass), result)
        if details and reason == PUSH_HEIGHT_UNRESOLVED:
            raise MotionRejected("No low supported push height passed the measured palm and IK preview", details=details)
        message = ("This supported push leaves no sampled inward continuation from its projected endpoint. "
                   "Keep the object aligned with the measured landing strip and change the approach, or choose a verified carry."
                   if reason == PUSH_LOOKAHEAD_UNRESOLVED else
                   "No calibrated fingertip height overlaps the rim above the measured support at this wrist tilt. "
                   "Set a different tilt in clearance.")
        raise MotionRejected(message, details={"kind": reason, "pose_index": low_index,
            "payload_id": payload, "target_region_id": geometry.region, "target_xy_m": geometry.aim.tolist(),
            "physics_advanced": False})


class PushProgress:
    """Stop a supported stroke on corroborated slip or measured overtravel."""

    def __init__(self, push, before):
        self.push = push
        self.tcp = np.asarray(fact(before, "robot.tcp_position"))[:2]
        initial_box = _box(before, push.geometry.payload)
        self.center = (initial_box if initial_box is not None else push.geometry.box).mean(axis=0)[:2]
        self.last_center = self.center
        self.last_progress_tcp = self.tcp
        self.travel_at_contact = max(0., push.free_travel - (self.tcp - push.pusher_start) @ push.direction)
        self.acquired = False
        self.no_contact = 0
        self.last_seconds = before["sim_seconds"]
        self.evidence = None

    def check(self, observation):
        if observation["sim_seconds"] <= self.last_seconds:
            return None
        self.last_seconds = observation["sim_seconds"]
        push, geometry = self.push, self.push.geometry
        tcp = np.asarray(fact(observation, "robot.tcp_position"))[:2]
        touch = [fact(observation, "robot." + finger + "_contact") for finger in ("left", "right")]
        self.no_contact = self.no_contact + 1 if touch == [False, False] else 0
        box = _box(observation, geometry.payload)
        if box is None:
            return None
        direction = push.direction
        center = box.mean(axis=0)[:2]
        lateral = geometry.lateral
        sign = np.sign(direction[lateral])
        traveled = float((tcp - self.tcp) @ direction)
        spans = np.ptp(box, axis=0)[:2] / np.ptp(geometry.box, axis=0)[:2]
        reached = (push.alignment_limit is not None and spans[lateral] >= .50 and traveled > .005
                   and sign * (center[lateral] - push.alignment_limit) >= 0.)
        if not reached and np.any(spans < .72):
            return None
        advance = (center - self.last_center) @ direction
        if advance > .003:
            self.acquired |= True in touch
            self.last_center = center
            self.last_progress_tcp = tcp
        side_error = abs((center - self.center) @ np.array([-direction[1], direction[0]]))
        if reached:
            reason = "supported_push_alignment_reached"
        elif traveled > .025 and side_error > .025:
            reason = "supported_push_sideways_drift"
        elif (self.acquired and self.no_contact >= 3 and (tcp - self.last_progress_tcp) @ direction > CONTACT_TRAVEL_M):
            reason = "supported_push_contact_lost"
        elif (not self.acquired and self.no_contact >= 3 and traveled > self.travel_at_contact + .025
                and (center - self.center) @ direction < .006):
            reason = "supported_push_contact_missed"
        else:
            return None
        self.evidence = {"kind": reason, "payload_id": geometry.payload, "target_region_id": geometry.region,
            "visible_footprint_midpoint_xy_m": center.tolist(), "target_xy_m": geometry.aim.tolist(),
            "stroke_travel_m": traveled, "direction_xy": direction.tolist(), "finger_touch": touch,
            "observation_id": observation["observation_id"]}
        return reason


def _hint(request, route, scope):
    return {"payload_id": request.payload, "goal_id": request.goal_id, "target_region_id": request.region,
        "poses_world": [{"position_m": np.round(pose["position"], 6).tolist(), "quaternion_xyzw":
            Rotation.from_matrix(pose["orientation"]).as_quat().round(8).tolist()} for pose in route],
        "scope": scope}


def continuation_hint(spec, request, observation, preview, seconds):
    geometry = PushGeometry.measure(spec, observation, request.goal_id, request.payload, anchor=request)
    if geometry is None or abs(geometry.box.mean(axis=0)[geometry.lateral] - geometry.aim[geometry.lateral]) > .04:
        return None
    start = _pose(fact(observation, "robot.tcp_position"),
                  Rotation.from_quat(fact(observation, "robot.tcp_orientation")).as_matrix())
    route = geometry.continuation(geometry.box, start, preview, seconds=seconds,
                                  ramp_fraction=spec.tool.get("trajectory_reference_ramp_fraction", 1.))
    if route is None:
        return None
    return _hint(geometry, route, "Sampled from current measurements; not a collision guarantee or a placement result.")


def unload_hint(spec, request, observation, alignment, preview, seconds):
    """Expose a short reversal of the just-traversed stroke, without assuming the rim is flat."""
    if (alignment.get("payload_id") != request.payload
            or not any(fact(observation, f"robot.{finger}_contact") is True for finger in ("left", "right"))):
        return None
    distance = min(.045, alignment["stroke_travel_m"])
    ramp = spec.tool.get("trajectory_reference_ramp_fraction", 1.)
    if distance < CONTACT_TRAVEL_M or reference_duration(distance, 0., ramp) > seconds:
        return None
    target = np.array(fact(observation, "robot.tcp_position"))
    target[:2] -= distance * np.asarray(alignment["direction_xy"])
    orientation = Rotation.from_quat(fact(observation, "robot.tcp_orientation")).as_matrix()
    route = [_pose(target, orientation)]
    try:
        if preview(route) is None:
            return None
    except MotionRejected:
        return None
    return _hint(request, route, "Unload contact along the traversed stroke, then remeasure the supported payload.")
