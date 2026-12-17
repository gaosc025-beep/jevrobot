"""Scoped execution checks for pickup, drawer transfer, and container placement."""
from __future__ import annotations

from copy import copy, deepcopy
from dataclasses import dataclass, replace
from itertools import product

import numpy as np
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.transform import Rotation

from jev_robot.waypoint_conditions import fact, pose_error
from jev_robot.waypoint_schema import (
    MIN_ARRIVAL_ORIENTATION_TOLERANCE_RAD,
    MIN_ARRIVAL_POSITION_TOLERANCE_M,
    PlannerAnswer,
    condition_nodes,
)
from jev_robot.waypoint_sensor_geometry import samples_over_observed_patch
from jev_robot.waypoint_sensor_tool import first_swept_tool_sample, panda_tool_hulls, panda_tool_vertices, swept_box_hits
from jev_robot.waypoint_task import NATIVE_MODEL_SAFETY, container_placement_relations

REFERENCE_DRIFT_M = .05
REFERENCE_ROTATION_RAD = .15
MEASUREMENT_TOLERANCE_M = .004
TRANSFER_MARGIN_M = .002
MIN_DIRECT_RELEASE_SPAN_M = 4 * MIN_ARRIVAL_POSITION_TOLERANCE_M
DRAWER_DESCENT_MARGIN_M = TRANSFER_MARGIN_M
RELATIVE_PLACEMENT_MARGIN_M = TRANSFER_MARGIN_M
RELATIVE_PLACEMENT_CONFLICT = "measured_relative_placement_conflict"
DRAWER_CARRY_MARGIN_M = TRANSFER_MARGIN_M
MOTION_EPSILON_M = .001
PICKUP_AXIS_TOLERANCE_M = .010
FIXED_WRIST_TOLERANCE_RAD = .02
FITTED_DESCENT_DRAWER_ROTATION_TOLERANCE_RAD = .08
GRIP_APERTURE_CHANGE_M = .008
GRIP_LOSS_SAMPLES = 2
POST_RELEASE_WITHDRAWAL_M = .03
# An ambiguous visual rejection should not authorize undoing a deposit.
POST_RELEASE_NEGATIVE_MARGIN = .15
MIN_ALTERNATE_VIEW_OFFSET_M = .025
MIN_ALTERNATE_VIEW_ANGLE_RAD = .20
LANDING_PLANAR_ADJUSTMENT_M = .006
LANDING_VERTICAL_ADJUSTMENT_M = .010
LANDING_LIP_MARGIN_M = TRANSFER_MARGIN_M
LANDING_VISIBLE_FLOOR_GAP_M = .040
MAX_SETTLE_ADVANCE_M = .050
DEPOSIT_POSITION_TOLERANCE_M = MIN_ARRIVAL_POSITION_TOLERANCE_M
DEPOSIT_ORIENTATION_TOLERANCE_RAD = MIN_ARRIVAL_ORIENTATION_TOLERANCE_RAD


def withdrew_after_release(evidence):
    delta = evidence.get("tcp_displacement_since_open_command_world_m")
    return delta is not None and np.linalg.norm(delta) >= POST_RELEASE_WITHDRAWAL_M


@dataclass(frozen=True)
class PostReleaseViewReview:
    """Require a changed camera viewpoint, not a new timestamp or wrist roll."""

    release_step: int | None
    tried_views: tuple[np.ndarray, ...] = ()
    confirmed_miss: bool = False

    def new_view(self, view):
        for previous in self.tried_views:
            offset = np.linalg.norm(view[:3, 3] - previous[:3, 3])
            angle = np.arccos(np.clip(view[:3, 2] @ previous[:3, 2], -1., 1.))
            if offset < MIN_ALTERNATE_VIEW_OFFSET_M and angle < MIN_ALTERNATE_VIEW_ANGLE_RAD:
                return False
        return True


class PlacementReleaseEvidence:
    """Compare tracked surfaces across open-jaw withdrawal, not object poses."""

    def __init__(self):
        self.previous_command = None
        self.opened = None
        self.references = {}

    def update(self, step, values, relations, motions, visible):
        command = values["robot.gripper_command"]
        tcp = np.asarray(values["robot.tcp_position"])
        aperture = values["robot.gripper_aperture_m"]
        if command == "open" and self.previous_command == "closed":
            self.opened = step, tcp, aperture
        elif command != "open":
            self.opened = None
            self.references.clear()
        self.previous_command = command
        if self.opened is None:
            return {}

        open_step, open_tcp, open_aperture = self.opened
        result = {}
        for name, relation in relations.items():
            pair = (relation.payload, relation.container)
            tracked = [motions.get(entity, {}) for entity in pair]
            epochs = tuple(motion.get("epoch") for motion in tracked)
            translations = np.asarray([motion.get("translation_world_m", [np.nan] * 3) for motion in tracked])
            comparison = None
            if (all(entity in visible for entity in pair) and None not in epochs
                    and translations.shape == (2, 3) and np.isfinite(translations).all()):
                relative = translations[0] - translations[1]
                baseline = self.references.get(name)
                if baseline is None or baseline[1] != epochs:
                    self.references[name] = step, epochs, relative
                elif step > baseline[0]:
                    comparison = {"from_control_step": baseline[0],
                                  "delta_world_m": (relative - baseline[2]).tolist()}
            else:
                self.references.pop(name, None)
            result[name] = {"open_command_observed_at_control_step": open_step,
                "aperture_at_open_command_m": open_aperture, "current_aperture_m": aperture,
                "tcp_displacement_since_open_command_world_m": (tcp - open_tcp).tolist(),
                "payload_motion_relative_to_container": comparison,
                "semantics": "Matched visible-surface displacement, not whole-object pose or support. "
                             "An open command or a stationary surface alone does not establish containment."}
        return result


def _affected_entities(plan, spec):
    affected = set()
    for effect in plan.expected_effects:
        if effect.trend != "maintain":
            name = spec.metrics[effect.metric_ref].entity_id
            while name is not None and name not in affected:
                affected.add(name)
                name = spec.entities[name].parent_id
    return affected


def sorting_relations(goals, relations):
    """Independent, current inside goals sharing one destination."""
    placements = tuple(relations)
    if (len(goals) < 2 or len(placements) != len(goals)
            or {item.goal_id for item in placements} != {goal["id"] for goal in goals}
            or len({item.container for item in placements}) != 1
            or any(goal.get("after") or goal.get("temporal", "current") != "current" for goal in goals)):
        return ()
    return placements


def sorting_protections(placements, observation):
    """Protect likely deposits without changing visual verdicts or claiming task completion."""
    placements = tuple(placements)
    if not placements:
        return {}
    container = placements[0].container
    points = _samples(observation, container)
    box = _bounds(_geometry(observation, container).get("bounds_world_m"))
    hull = _payload_hull(points[:, :2]) if points is not None else None
    margin = 2 * MEASUREMENT_TOLERANCE_M
    protected = {}
    for item in placements:
        name = item.payload
        if fact(observation, name + ".motion_coupled") is True:
            continue
        if fact(observation, item.completion_ref) is True:
            protected[name] = "current_positive_verdict"
            continue
        # A tilted item may expose most of its upper face beyond the rim. Require
        # both a central span inside the measured footprint and a lower part in it.
        body = _samples(observation, name)
        bounds = _bounds(_geometry(observation, name).get("bounds_world_m"))
        opening = _bounds(_geometry(observation, item.region).get("bounds_world_m"))
        if (hull is None or box is None or bounds is None or opening is None or body is None
                or len(body) < 12 or opening[1, 2] < box[1, 2] - margin):
            continue
        center = bounds.mean(axis=0)
        if np.max(hull[:, :2] @ center[:2] + hull[:, 2]) > -margin:
            continue
        inside = (body[:, :2] @ hull[:, :2].T + hull[:, 2]).max(axis=1) < -margin
        below_rim = (body[:, 2] < box[1, 2] - margin) & (body[:, 2] >= box[0, 2] - margin)
        over_opening = ((body[:, :2] >= opening[0, :2] - margin)
                        & (body[:, :2] <= opening[1, :2] + margin)).all(axis=1)
        if np.count_nonzero(inside & below_rim & over_opening) >= len(body) / 6:
            protected[name] = "visible_span_center_inside_and_lower_surface_below_rim"
    return protected


def sorting_inventory_hint(goals, relations, observation, *, protected=None):
    """Redirect a completed visual sorting checklist to the rest of the workspace."""
    evaluation = observation["evaluation"]
    placements = sorting_relations(goals, relations)
    if (evaluation.get("official_evaluator_access") != "task_success_boolean_only"
            or evaluation.get("task_success") is not False or not placements):
        return None
    if protected is None:
        protected = sorting_protections(placements, observation)
    if any(item.payload not in protected for item in placements):
        return None
    return {"destination": placements[0].container,
            "visually_placed": {item.goal_id: item.payload for item in placements
                                if fact(observation, item.completion_ref) is True},
            "next_objective": "Finish any carry first. Check visible items outside the destination against the "
                              "instruction. Use the root goal for overlooked matches. Inspect a hidden area only "
                              "if no matching item is already grounded."}


def validate_deposited_payloads(plan, spec, observation, relations):
    """Reject a push or pickup, but allow viewing and using deposits as route references."""
    relations = tuple(relations)
    protected = sorting_protections(relations, observation)
    affected = _affected_entities(plan, spec)
    closes_jaws = any(task.gripper_target == "close" for task in plan.subtasks)
    for relation in relations:
        targeted_pickup = closes_jaws and relation.goal_id in plan.goal_links
        if relation.payload in protected and (relation.payload in affected or targeted_pickup):
            reason = (f"already satisfies {relation.goal_id}" if fact(observation, relation.completion_ref) is True
                      else "has its measured center over the container and lower surface inside")
            raise ValueError(f"{relation.payload} {reason} in the current RGB-D views. "
                             "Leave it in place and look for another item outside the destination.")


def validate_placement_handoff(plan, spec, observation, placement_observations):
    """Keep dependent closure and blind payload corrections on the right side of verification."""
    from jev_robot.waypoint_skills import closure_goals

    spec_data = spec.model_dump()
    goals = {goal["id"]: goal for goal in spec_data["goal_tree"].get("children", [])}
    dependent_closures = closure_goals(spec_data)
    prerequisites = {parent for goal in dependent_closures.values() for parent in goal.get("after", [])}
    if not prerequisites:
        return
    for goal_id in plan.goal_links:
        goal = dependent_closures.get(goal_id)
        if goal is None:
            continue
        if any(fact(observation, goals.get(parent, {}).get("fact_ref")) is not True
               for parent in goal.get("after", [])):
            raise ValueError("Closing requires the prior placement event. First obtain a clear view "
                             "of the payload relative to the opening; do not move the door to check it.")

    affected = _affected_entities(plan, spec)
    links = set(plan.goal_links)
    for relation in container_placement_relations(spec_data):
        if relation.goal_id not in prerequisites:
            continue
        result = fact(observation, relation.completion_ref)
        changes_payload = relation.payload in affected
        closes_container = any(relation.goal_id in dependent_closures[goal_id].get("after", [])
                               for goal_id in links & dependent_closures.keys())
        if result is True and changes_payload and (relation.goal_id in links or closes_container):
            raise ValueError("Placement is verified. Continue by operating the closure without moving the payload.")
        if relation.goal_id not in links:
            continue
        release = placement_observations.get(relation.goal_id, {})
        closes_jaws = any(task.gripper_target == "close" for task in getattr(plan, "subtasks", ()))
        if result is True and closes_jaws and links == {relation.goal_id}:
            raise ValueError("Placement has already been verified. Do not move the payload solely to repeat it; "
                             "continue the dependent closing goal from current measurements.")
        if release and result is None and (changes_payload or closes_jaws):
            guidance = ("Withdraw the released hand to uncover the opening." if not withdrew_after_release(release)
                        else "Obtain a different view that distinguishes a missed deposit from occlusion.")
            raise ValueError("Placement is unobserved after opening the jaws. Before moving the payload again: " + guidance)


def _geometry(observation, name):
    shape = observation.get("geometry", {}).get(name, {})
    if shape.get("coordinate_frame") == "world" and fact(observation, name + ".position") is not None:
        return shape
    return {}


def _motion_reference(observation, name):
    motion = _geometry(observation, name).get("visual_motion") or {}
    translation = np.asarray(motion.get("translation_world_m", []), dtype=float)
    if motion.get("epoch") is not None and translation.shape == (3,) and np.isfinite(translation).all():
        rotation = np.asarray(motion.get("rotation_world_from_reference"), dtype=float)
        rotation = rotation if rotation.shape == (3, 3) and np.isfinite(rotation).all() else None
        return motion["epoch"], translation, rotation
    return None


def _bounds(value):
    box = np.asarray(value, dtype=float)
    if box.shape == (2, 3) and np.isfinite(box).all() and np.all(box[0] <= box[1]):
        return box
    return None


def visible_placement_gap(surfaces, relation):
    """XY separation from both the container and opening in the current RGB-D capture."""
    bounds = [_bounds(surfaces.get(name, {}).get("bounds"))
              for name in (relation.payload, relation.container, relation.region)]
    if any(box is None for box in bounds):
        return None
    payload, container, opening = bounds
    low = np.minimum(container[0, :2], opening[0, :2])
    high = np.maximum(container[1, :2], opening[1, :2])
    return max(0., float(np.maximum(low - payload[1, :2], payload[0, :2] - high).max()))


class PlacementCenters:
    """Placement footprints and closed-grasp crossing heights from this episode's RGB-D."""

    def __init__(self, relations, observation):
        self.relations = tuple(relations)
        self.episode = observation["episode_id"]
        self.initial = {}
        self.pregrasp_outlines = {}
        self.grasp_reach = {}
        for relation in self.relations:
            self.pregrasp_outlines[relation.payload] = _samples(observation, relation.payload)
            for name in (relation.payload, relation.region, relation.container):
                shape = _geometry(observation, name)
                self.initial[name] = _bounds(shape.get("bounds_world_m")), _motion_reference(observation, name)

    def _stationary(self, name, observation):
        _, before = self.initial[name]
        now = _motion_reference(observation, name)
        return (before is not None and now is not None and before[0] == now[0]
                and before[2] is not None and now[2] is not None
                and np.linalg.norm(before[1] - now[1]) <= MEASUREMENT_TOLERANCE_M
                and Rotation.from_matrix(now[2] @ before[2].T).magnitude() <= REFERENCE_ROTATION_RAD)

    def record_gripper(self, command, plan, before, after):
        if command == "open":
            self.grasp_reach.clear()
            return
        if (command != "close" or after["robot"]["tool"].get("geometry", {}).get("source")
                != "robolab_panda_gripper_open_target"
                or before["episode_id"] != self.episode or after["episode_id"] != self.episode
                or fact(after, "robot.gripper_command") != "closed"):
            return
        matches = {r.payload for r in self.relations if r.goal_id in plan.goal_links}
        if len(matches) != 1:
            return
        name, = matches
        tcp = fact(after, "robot.tcp_position")
        points = _samples(before, name)
        if tcp is None or points is None:
            return
        initial = self.pregrasp_outlines[name]
        if initial is not None and self._stationary(name, before):
            points = np.vstack((points, initial))
        # An elongated body pinched near either end can pivot below the pads.
        # Keep its observed lever arm through the grasp even if the far end disappears.
        offsets = points - tcp
        _, lengths, axes = np.linalg.svd(points - points.mean(axis=0), full_matrices=False)
        along = offsets @ axes[0]
        low, high = np.percentile(along, [2, 98])
        end_grasp = lengths[0] > 2 * lengths[1] and min(-low, high) < .25 * (high - low)
        reach = np.linalg.norm(offsets, axis=1).max() if end_grasp else max(0., -offsets[:, 2].min())
        self.grasp_reach[name] = max(self.grasp_reach.get(name, 0.), float(reach))

    def rim_clearance(self, relation, observation):
        if (relation.payload not in self.grasp_reach or observation["episode_id"] != self.episode
                or fact(observation, "robot.gripper_command") != "closed"):
            return None
        rim = _bounds(_geometry(observation, relation.container).get("bounds_world_m"))
        opening = _bounds(_geometry(observation, relation.region).get("bounds_world_m"))
        tcp = fact(observation, "robot.tcp_position")
        if rim is None or opening is None or tcp is None:
            return None
        reach = self.grasp_reach[relation.payload]
        bottom = fact(observation, relation.payload + ".visible_min_z_m")
        if bottom is not None:
            reach = max(reach, tcp[2] - bottom)
        lip = max(rim[1, 2], opening[1, 2])
        minimum = lip + reach + MEASUREMENT_TOLERANCE_M + MIN_ARRIVAL_POSITION_TOLERANCE_M
        return {"rim_z_m": float(lip), "payload_reach_below_tcp_m": reach,
                "minimum_crossing_tcp_z_m": float(np.ceil(minimum * 1000.) / 1000.)}

    def hints(self, observation):
        if observation["episode_id"] != self.episode:
            return []
        result = []
        for relation in self.relations:
            name, region = relation.payload, relation.region
            if fact(observation, relation.completion_ref) is True:
                continue
            opening = _bounds(_geometry(observation, region).get("bounds_world_m"))
            payload = _bounds(_geometry(observation, name).get("bounds_world_m"))
            if opening is None or payload is None:
                continue
            first, _ = self.initial[region]
            if (first is not None and self._stationary(region, observation)
                    and self._stationary(relation.container, observation)):
                # Complementary rim measurements survive partial occlusion of a stationary opening.
                opening = np.array([np.minimum(opening[0], first[0]), np.maximum(opening[1], first[1])])
            center = opening.mean(axis=0)[:2].round(5).tolist()
            width = np.ptp(payload[:, :2], axis=0)
            original, _ = self.initial[name]
            if original is not None:
                width = np.maximum(width, np.ptp(original[:, :2], axis=0))
            inset = width / 2 + TRANSFER_MARGIN_M
            low, high = opening[0, :2] + inset, opening[1, :2] - inset
            span = high - low
            hint = {"goal_id": relation.goal_id, "opening_id": region,
                    "opening_center_xy_m": center, "payload_id": name}
            if clearance := self.rim_clearance(relation, observation):
                hint["over_rim_transfer"] = clearance
            if np.all(span >= MIN_DIRECT_RELEASE_SPAN_M):
                # Bounds suggest candidate positions, not free space for the hand or payload.
                hint["placement_mode"] = "direct_release"
                hint["payload_center_xy_candidate_bounds_m"] = np.array([low, high]).round(5).tolist()
            elif np.all(span >= 0):
                hint["payload_center_xy_candidate_m"] = center
            else:
                hint["footprint_fit_unresolved"] = True
            result.append(hint)
        return result


def _samples(observation, name):
    points = np.asarray(_geometry(observation, name).get("surface_samples_world_m", []), dtype=float)
    return points if points.ndim == 2 and points.shape[1] == 3 and len(points) >= 3 and np.isfinite(points).all() else None


def _body_lip_margin(surfaces, inward, lip):
    # Require the midpoint of each measured axial span, not a point-count majority or a merged span.
    def margin(points):
        depths = points @ inward - lip
        return .5 * (depths.min() + depths.max())

    return float(min(map(margin, surfaces)))


def _over_measured_floor(points, plane):
    covered = samples_over_observed_patch(points, plane)
    if len(covered) < 3:
        return False
    near = (covered - plane["point_world_m"]) @ np.asarray(plane["normal_world"])
    return np.count_nonzero((near >= -.002) & (near <= LANDING_VISIBLE_FLOOR_GAP_M)) >= 3


def _first_swept_sample(samples, box, delta, margin=TRANSFER_MARGIN_M):
    """Intersect observed points with a translating envelope over t in [0, 1]."""
    hit = np.flatnonzero(swept_box_hits(samples, box, delta, margin))
    return None if not len(hit) else int(hit[0])


def _tool_box(observation):
    tool = observation["robot"].get("tool", {}).get("geometry", {})
    if tool.get("frame") != "encoder_reported_tcp" or tool.get("units") != "m":
        return None
    box = tool.get("collision_aabb_tcp", {})
    low, high = (np.asarray(box.get(key), dtype=float) for key in ("minimum", "maximum"))
    return _bounds([low, high]) if low.shape == high.shape == (3,) else None


def _payload_hull(points):
    try:
        return ConvexHull(points).equations if points is not None and len(points) >= 4 else None
    except QhullError:
        return None


def _swept_payload_sample(samples, offsets, hull, start, delta, *, margin=TRANSFER_MARGIN_M):
    index = _first_swept_sample(samples, offsets + start, delta, margin)
    if index is None or hull is None:
        return index
    nearby = ((samples >= np.minimum(start, start + delta) + offsets[0] - margin)
              & (samples <= np.maximum(start, start + delta) + offsets[1] + margin)).all(axis=1)
    indices = np.flatnonzero(nearby)
    hit = first_swept_tool_sample(samples[indices] - start, delta, [hull], margin)
    return None if hit is None else int(indices[hit])


@dataclass(frozen=True)
class RelativePlacementClearance:
    """Clear measured neighbors during a beside-placement descent and jaw release."""

    payload: str
    obstacles: tuple[str, ...]

    @classmethod
    def bind(cls, spec, plan, observation, *, supported_push_payload=None):
        relative = {name for goal in spec.goal_tree.get("children", [])
                    if goal.get("placement_relation") == "relative" and goal.get("id") in plan.goal_links
                    for name in goal.get("entity_ids", [])}

        def root(name):
            while spec.entities[name].parent_id is not None:
                name = spec.entities[name].parent_id
            return name

        bodies = {root(name) for name in relative if name in spec.entities
                  and spec.entities[root(name)].kind == "rigid_body"}
        # A fitted push has a measured contact target; incidental co-motion is not a grasp.
        candidates = ({supported_push_payload} if supported_push_payload in bodies else
                      {name for name in bodies if fact(observation, name + ".motion_coupled") is True})
        if len(candidates) != 1:
            candidates = bodies & _affected_entities(plan, spec)
        if not candidates:
            candidates = bodies
        if len(candidates) != 1:
            return None
        payload, = candidates
        return cls(payload, tuple(name for name in spec.entities if root(name) not in {payload, "robot"}))

    def _issue(self, observation, start, end, rotation, desired, *, fingers=None, release=False,
               carried=None):
        tool = observation["robot"].get("tool", {}).get("geometry", {})
        base_hulls = panda_tool_hulls(tool.get("profile"), [0., 0.] if fingers is None else fingers)
        if base_hulls is None and carried is None:
            return None
        boundaries = [(name, points) for name in self.obstacles
                      if (points := _samples(observation, name)) is not None]
        if not boundaries:
            return None
        actual_fingers = np.zeros(2) if fingers is None else np.asarray(fingers)
        margin = RELATIVE_PLACEMENT_MARGIN_M

        def hit(name, points, index, envelope):
            return {"kind": RELATIVE_PLACEMENT_CONFLICT, "entity_id": name, "payload_id": self.payload,
                "envelope": envelope, "boundary_sample_world_m": points[index].tolist(),
                "target_tcp_world_m": end.tolist(), "margin_m": margin, "physics_advanced": False}

        turn = Rotation.from_matrix(desired @ rotation.T).as_rotvec()
        angle = np.linalg.norm(turn)
        segments = max(1, int(np.ceil(angle / .05)))
        tool_box = _tool_box(observation)
        reach = (0. if tool_box is None else np.linalg.norm(np.abs(tool_box).max(axis=0)))
        if carried is not None:
            vertices = (np.array(list(product(*carried.T))) - start) @ rotation
            reach = max(reach, np.linalg.norm(vertices, axis=1).max())
        # Test the linear sweep at each midpoint orientation; reserve its maximum rotational drift.
        swept_margin = margin + reach * angle / (2 * segments)
        delta = (end - start) / segments
        if np.linalg.norm(delta) > 1e-9 or angle > 1e-9:
            for segment in range(segments):
                point = start + segment * delta
                mid = Rotation.from_rotvec(turn * ((segment + .5) / segments)).as_matrix() @ rotation
                for name, points in boundaries:
                    if base_hulls is not None:
                        # Future grasp aperture is unknown during plan preview. The palm is fixed.
                        hulls = base_hulls[:1] if fingers is None else base_hulls
                        index = first_swept_tool_sample((points - point) @ mid, delta @ mid, hulls, swept_margin)
                        if index is not None:
                            return hit(name, points, index, "calibrated_tool")
                    if carried is not None:
                        body = vertices @ mid.T + point
                        box = np.array([body.min(axis=0), body.max(axis=0)])
                        above_support = points[:, 2] > box[0, 2] + min(0., delta[2]) + margin
                        samples = points[above_support]
                        index = _first_swept_sample(samples, box, delta, swept_margin)
                        if index is not None:
                            return hit(name, samples, index, "visible_payload")
        if release and base_hulls is not None:
            for name, points in boundaries:
                local = (points - end) @ desired
                for jaw, slide in enumerate(np.array([.04, -.04]) - actual_fingers):
                    index = first_swept_tool_sample(local, np.array([0., slide, 0.]),
                        (base_hulls[1 + jaw], base_hulls[3 + jaw]), margin)
                    if index is not None:
                        return hit(name, points, index, "opening_jaws")
        return None

    def preview(self, active, observation):
        if (not active.poses or active.frame_id != "world"
                or active.plan.motion.anchor_policy != "freeze_at_activation"
                or any(not all(pose["position_mask"]) or not pose["orientation_constrained"]
                       for pose in active.poses)):
            return None
        tasks = {task.id: task for task in active.plan.subtasks}
        for task in tasks.values():
            if task.mode != "gripper" or task.gripper_target != "open":
                continue
            before, pending = set(), list(task.after)
            while pending:
                name = pending.pop()
                if name not in before:
                    before.add(name)
                    pending.extend(tasks[name].after)
            future_grasp = any(tasks[name].gripper_target == "close" for name in before)
            if not future_grasp and fact(observation, "robot.gripper_command") != "closed":
                continue
            indices = [tasks[name].end_pose_index for name in before if tasks[name].end_pose_index is not None]
            if not indices and (active.plan.motion.kind != "pose"
                    or not any(tasks[name].motion_ref for name in before)):
                continue
            index = max(indices, default=0)
            at = active.poses[index]
            previous = active.poses[index - 1] if index else active.start_pose
            end, desired = np.asarray(at["position"]), np.asarray(at["orientation"])
            start, rotation = np.asarray(previous["position"]), np.asarray(previous["orientation"])
            if start[2] - end[2] <= MOTION_EPSILON_M:
                start, rotation = end, desired
            fingers = None if future_grasp else observation["robot"].get("gripper_positions")
            issue = self._issue(observation, start, end, rotation, desired, fingers=fingers, release=True)
            if issue is not None:
                return {**issue, "pose_index": index}
        return None

    def check(self, active, observation, motion, start):
        if fact(observation, "robot.gripper_command") != "closed":
            return None
        end = np.asarray(motion.target)
        release = motion.gripper == "open"
        close_stages = [task.id for task in active.plan.subtasks if task.gripper_target == "close"]
        if close_stages and not any(active.subtask_states[name] == "completed" for name in close_stages):
            return None
        if not release and start[2] - end[2] <= MOTION_EPSILON_M:
            return None
        carried = None
        if fact(observation, self.payload + ".motion_coupled") is True:
            carried = _bounds(_geometry(observation, self.payload).get("bounds_world_m"))
        rotation = Rotation.from_quat(fact(observation, "robot.tcp_orientation")).as_matrix()
        return self._issue(observation, start, end, rotation, motion.orientation,
            fingers=observation["robot"].get("gripper_positions"), release=release, carried=carried)


@dataclass
class FittedPayload:
    payload: str
    offsets: np.ndarray
    wrist: Rotation
    epoch: int
    aperture: float
    samples: np.ndarray

    @classmethod
    def capture(cls, observation, payload, offsets):
        samples, reference = _samples(observation, payload), _motion_reference(observation, payload)
        aperture = fact(observation, "robot.gripper_aperture_m")
        if samples is None or reference is None or aperture is None or offsets is None:
            return None
        wrist = Rotation.from_quat(fact(observation, "robot.tcp_orientation"))
        tcp = fact(observation, "robot.tcp_position")
        return cls(payload, offsets.copy(), wrist, reference[0], aperture, (samples - tcp) @ wrist.as_matrix())

    def envelope(self, observation, tcp):
        reference = _motion_reference(observation, self.payload)
        samples = _samples(observation, self.payload)
        aperture = fact(observation, "robot.gripper_aperture_m")
        wrist = Rotation.from_quat(fact(observation, "robot.tcp_orientation"))
        if (reference is None or reference[0] != self.epoch or samples is None or aperture is None
                or abs(aperture - self.aperture) >= GRIP_APERTURE_CHANGE_M
                or (wrist * self.wrist.inv()).magnitude() > FIXED_WRIST_TOLERANCE_RAD
                or (fact(observation, self.payload + ".motion_coupled") is not True
                    and fact(observation, "robot.bilateral_contact") is not True)):
            return None
        points = np.vstack((wrist.apply(self.samples), samples - tcp))
        body = _bounds(_geometry(observation, self.payload).get("bounds_world_m"))
        offsets = self.offsets if body is None else np.array([
            np.minimum(body[0] - tcp, self.offsets[0]), np.maximum(body[1] - tcp, self.offsets[1])])
        return offsets + tcp, _payload_hull(points)


def _transfer_issue(observation, payload, boundaries, tcp, delta, *, fixed_orientation,
                    upward=False, landing=False, carried=None, fitted_payload=None,
                    margin=TRANSFER_MARGIN_M):
    hull = None
    if fixed_orientation and fitted_payload is not None:
        envelope = fitted_payload.envelope(observation, tcp)
        if envelope is not None:
            carried, hull = envelope
    if carried is None:
        carried = _bounds(_geometry(observation, payload).get("bounds_world_m"))
    tool = observation["robot"].get("tool", {}).get("geometry", {})
    tool_box = _tool_box(observation)
    quaternion = fact(observation, "robot.tcp_orientation")
    tool_rotation = (Rotation.from_quat(quaternion).as_matrix()
                     if quaternion is not None and tool_box is not None else None)
    tool_hulls = None
    if tool_rotation is not None and fixed_orientation and tool.get("profile"):
        tool_hulls = panda_tool_hulls(tool["profile"], observation["robot"].get("gripper_positions", []))
    local_delta = delta @ tool_rotation if tool_rotation is not None else None
    for name in boundaries:
        samples = np.asarray(_geometry(observation, name).get("surface_samples_world_m", []), dtype=float)
        if samples.ndim != 2 or samples.shape[1] != 3 or not len(samples) or not np.isfinite(samples).all():
            continue
        payload_samples = samples
        if upward and carried is not None:
            # Don't mistake the support the payload is lifting away from for an overhead obstacle.
            payload_samples = samples[samples[:, 2] > carried[0, 2] + MEASUREMENT_TOLERANCE_M]
        elif landing and carried is not None:
            # The final support can touch the payload bottom. A lip above it cannot.
            payload_samples = samples[samples[:, 2] > carried[0, 2] + delta[2] + MEASUREMENT_TOLERANCE_M]
        index = None if carried is None else _swept_payload_sample(
            payload_samples, carried - tcp, hull, tcp, delta, margin=margin)
        hit = None if index is None else payload_samples[index]
        envelope = "visible_payload"
        if hit is None and tool_rotation is not None:
            local_samples = (samples - tcp) @ tool_rotation
            index = (_first_swept_sample(local_samples, tool_box, local_delta, margin) if tool_hulls is None
                     else first_swept_tool_sample(local_samples, local_delta, tool_hulls, margin))
            hit = None if index is None else samples[index]
            envelope = "calibrated_tool"
        if hit is not None:
            return {"reason": "observed_boundary_in_transfer_envelope", "entity_id": name,
                    "envelope": envelope, "boundary_sample_world_m": hit.tolist(),
                    "visible_payload_bounds_world_m": None if carried is None else carried.tolist(),
                    "margin_m": margin}
    return None


def _attached_boundaries(entities, parent):
    """Walk physical parts, including a pull registered under a separate front panel."""
    for name, entity in entities.items():
        if entity.get("parent_id") != parent:
            continue
        role = entity.get("mechanics", {}).get("measurement_role")
        if role == "interaction_feature" or (role == "body" and entity.get("kind") == "link"):
            yield name
            yield from _attached_boundaries(entities, name)


def _pickup_boundaries(entities, part):
    parent = entities[part].get("parent_id")
    required = (part, parent) if parent is not None else (part,)
    return required, tuple(_attached_boundaries(entities, part))


def check_pickup_lift(spec, goal_links, observation, motion, start_tcp, *, channel_errors=None):
    """Protect a registered, visibly carried payload before dispatching an upward move."""
    from jev_robot.waypoint_skills import obstructed_pickup_targets

    delta = np.asarray(motion.target) - start_tcp
    # An incomplete channel selection must not move sideways into an unapproved lift.
    reference = delta if channel_errors is None else np.asarray([
        channel_errors.get(axis, {}).get("error", 0.) for axis in ("x", "y", "z")])
    if reference[2] <= MOTION_EPSILON_M or fact(observation, "robot.gripper_command") != "closed":
        return None, None
    entities = {name: entity.model_dump() for name, entity in spec.entities.items()}
    matches = {(payload, part) for goal in spec.goal_tree.get("children", []) if goal.get("id") in goal_links
               for payload, part in obstructed_pickup_targets(goal, entities)
               if fact(observation, payload + ".motion_coupled") is True}
    if len(matches) != 1:
        return None, None
    payload, part = next(iter(matches))
    quat = fact(observation, "robot.tcp_orientation")
    wrist_delta = 0. if quat is None else Rotation.from_matrix(
        motion.orientation @ Rotation.from_quat(quat).as_matrix().T).magnitude()
    if channel_errors is not None:
        wrist_delta = np.linalg.norm([channel_errors.get(axis, {}).get("error", 0.)
                                     for axis in ("rx", "ry", "rz")])
    mixed_axes = np.linalg.norm(reference[:2]) > PICKUP_AXIS_TOLERANCE_M or wrist_delta > FIXED_WRIST_TOLERANCE_RAD
    if mixed_axes and reference[2] <= PICKUP_AXIS_TOLERANCE_M:
        return None, None
    if mixed_axes:
        issue = {"reason": "mixed_axis_carried_lift", "guidance": "Keep measured XY and wrist fixed for the "
                 "lift. If the vertical path is blocked, move farther out at the current height first."}
    elif delta[2] <= MOTION_EPSILON_M:
        return None, None
    else:
        required, features = _pickup_boundaries(entities, part)
        issue = _transfer_issue(observation, payload, (*required, *features), start_tcp, delta,
                                fixed_orientation=True, upward=True)
        if issue is not None:
            issue["guidance"] = "Choose a new low extraction endpoint that clears the observed obstacle before lift."
    if issue is not None:
        issue.update(payload_id=payload, barrier_id=part, start_tcp_world_m=start_tcp.tolist(),
                     reference_tcp_world_m=(start_tcp + reference).tolist(),
                     commanded_tcp_world_m=motion.target, no_motion_applied=True,
                     observation_id=observation["observation_id"], physics_step=observation["physics_step"])
    return payload, issue


def _approaches_footprint(start, end, offsets, obstacle, *, allow_extraction):
    # Expand the observed footprint by the moving box. Intersect the TCP segment
    # with that rectangle; using just the endpoints misses a crossed lip.
    low = obstacle[0, :2] - offsets[1, :2] - TRANSFER_MARGIN_M
    high = obstacle[1, :2] - offsets[0, :2] + TRANSFER_MARGIN_M
    start, end = start[:2], end[:2]
    delta = end - start
    edges = np.r_[start - low, high - start]
    if allow_extraction and np.all(edges >= 0.):
        nearest = edges <= edges.min() + MOTION_EPSILON_M
        if np.any(np.r_[delta, -delta][nearest] < -MOTION_EPSILON_M):
            return False  # Already overlapping this footprint and retreating toward its near edge.
    moving = np.abs(delta) > 1e-9
    if np.any((start[~moving] < low[~moving]) | (start[~moving] > high[~moving])):
        return False
    a, b = (low[moving] - start[moving]) / delta[moving], (high[moving] - start[moving]) / delta[moving]
    return np.minimum(a, b).max(initial=0.) <= np.maximum(a, b).min(initial=1.)


@dataclass
class DrawerTransferGuard:
    """Gate a confirmed carry going back over a goal-linked drawer, even without an opening ID."""

    goal_id: str
    payload: str
    required_boundaries: tuple[str, ...]
    features: tuple[str, ...]
    confirmed_carry: bool = False
    offsets: np.ndarray | None = None
    rotation: Rotation | None = None
    aperture: float | None = None
    pregrasp_surface: tuple | None = None

    @classmethod
    def bind(cls, spec):
        from jev_robot.waypoint_skills import obstructed_pickup_targets

        entities = {name: entity.model_dump() for name, entity in spec.entities.items()}
        return tuple(cls(goal["id"], payload, *_pickup_boundaries(entities, part))
            for goal in spec.goal_tree.get("children", [])
            for payload, part in obstructed_pickup_targets(goal, entities, drawer_only=True))

    def observe(self, observation):
        if fact(observation, "robot.gripper_command") != "closed":
            self.confirmed_carry, self.offsets, self.rotation, self.aperture = False, None, None, None
            points = _samples(observation, self.payload)
            track = _motion_reference(observation, self.payload)
            if points is not None and track is not None and track[2] is not None and (
                    self.pregrasp_surface is None or track[0] != self.pregrasp_surface[1][0]):
                self.pregrasp_surface = points, track
            return
        if fact(observation, self.payload + ".motion_coupled") is not True:
            return
        self.confirmed_carry = True
        aperture = fact(observation, "robot.gripper_aperture_m")
        if aperture is not None:
            self.aperture = aperture if self.aperture is None else min(self.aperture, aperture)
        tcp = fact(observation, "robot.tcp_position")
        quat = fact(observation, "robot.tcp_orientation")
        body = _bounds(_geometry(observation, self.payload).get("bounds_world_m"))
        if body is None or tcp is None or quat is None:
            return
        rotation = Rotation.from_quat(quat)
        measured = body - tcp
        if self.rotation is None or (rotation * self.rotation.inv()).magnitude() > FIXED_WRIST_TOLERANCE_RAD:
            self.offsets, self.rotation = measured, rotation
        else:
            # View changes must not shrink a previously measured offset on the same closed grasp.
            self.offsets = np.array([np.minimum(self.offsets[0], measured[0]),
                                     np.maximum(self.offsets[1], measured[1])])

    def top_entry_hint(self, relation, observation, *, scene_points=None):
        """Locate a short fixed-wrist deposit over a measured horizontal drawer floor."""
        if (not self.confirmed_carry or self.offsets is None or len(self.required_boundaries) != 2
                or relation.container != self.required_boundaries[0]
                or fact(observation, self.payload + ".motion_coupled") is not True
                or fact(observation, relation.completion_ref) is True):
            return None
        tcp = np.asarray(fact(observation, "robot.tcp_position"))
        quat = fact(observation, "robot.tcp_orientation")
        opening = _geometry(observation, relation.region)
        box = _bounds(opening.get("bounds_world_m"))
        housing = _bounds(_geometry(observation, self.required_boundaries[1]).get("bounds_world_m"))
        if tcp.shape != (3,) or quat is None or box is None or housing is None:
            return None
        rotation = Rotation.from_quat(quat)
        if (rotation * self.rotation.inv()).magnitude() > FIXED_WRIST_TOLERANCE_RAD:
            return None
        tool = observation["robot"].get("tool", {}).get("geometry", {})
        fingers = panda_tool_vertices(tool.get("profile"), [.040, -.040])
        if fingers is None:
            return None
        # Identify the drawer depth axis from its housing.
        inward = (housing.mean(axis=0) - box.mean(axis=0))[:2]
        axis = int(np.argmax(np.abs(inward)))
        if abs(inward[axis]) < .03 or abs(inward[1 - axis]) > .3 * abs(inward[axis]):
            return None
        body = _samples(observation, self.payload)
        offsets = self.offsets
        track = _motion_reference(observation, self.payload)
        if self.pregrasp_surface is not None and body is not None and track is not None and track[2] is not None:
            points, before = self.pregrasp_surface
            turn = Rotation.from_matrix(track[2] @ before[2].T)
            if track[0] == before[0] and turn.magnitude() <= REFERENCE_ROTATION_RAD:
                # Carry the measured pre-grasp outline forward when fingers occlude the near rim.
                center = np.median(points, axis=0)
                prior = turn.apply(points - center) + center + (track[1] - before[1])
                offsets = offsets.copy()
                offsets[0, :2] = np.minimum(offsets[0, :2], prior[:, :2].min(0) - tcp[:2])
                offsets[1, :2] = np.maximum(offsets[1, :2], prior[:, :2].max(0) - tcp[:2])
        low = box[0, :2] - offsets[0, :2] + TRANSFER_MARGIN_M
        high = box[1, :2] - offsets[1, :2] - TRANSFER_MARGIN_M
        if np.any(high < low):
            return None
        floor = next((plane for plane in opening.get("surface_planes", ())
                      if plane["normal_world"][2] > .98 and plane["residual_p95_m"] <= .003
                      and box[0, 2] - MEASUREMENT_TOLERANCE_M <= plane["point_world_m"][2] < box[1, 2] - .02), None)
        if floor is None:
            return None
        normal = np.asarray(floor["normal_world"])
        sites = np.array([[0., 0.], [1., 0.], [-1., 0.], [0., 1.], [0., -1.]]) * np.ptp(offsets, axis=0)[:2] / 4
        wrist = rotation.as_matrix()
        joint_positions = observation["robot"].get("gripper_positions", [])
        closed = panda_tool_hulls(tool["profile"], joint_positions)
        opened = panda_tool_hulls(tool["profile"], [.040, -.040])
        if closed is None or opened is None:
            return None
        lowest = min(rotation.apply(np.concatenate(fingers))[:, 2].min(), offsets[0, 2])
        rim_clear = box[1, 2] + TRANSFER_MARGIN_M - lowest
        transit_z = rim_clear + POST_RELEASE_WITHDRAWAL_M + TRANSFER_MARGIN_M
        boundaries = (*self.required_boundaries, relation.region, *self.features)
        points = [_samples(observation, name) for name in boundaries]
        local_body = body - tcp if body is not None else None
        payload_hull = _payload_hull(local_body)
        reach = np.maximum(abs(offsets).max(0), abs(rotation.apply(np.concatenate(fingers))).max(0)) + TRANSFER_MARGIN_M
        if scene_points is not None:
            bounds = np.array([np.minimum(tcp, box[0]) - reach, np.maximum(tcp, housing[1]) + reach])
            points.append(scene_points(bounds, self.payload))
        obstacles = np.concatenate([np.empty((0, 3)), *(p for p in points if p is not None)])

        def clear(start, end, hulls, *, carrying):
            delta = end - start
            nearby = obstacles[((obstacles >= np.minimum(start, end) - reach)
                                & (obstacles <= np.maximum(start, end) + reach)).all(1)]
            if carrying and _swept_payload_sample(nearby, offsets, payload_hull, start, delta) is not None:
                return False
            return first_swept_tool_sample((nearby - start) @ wrist, delta @ wrist, hulls, TRANSFER_MARGIN_M) is None

        # Prefer a centered release over a marginal fit against the lip.
        middle = (low + high) / 2
        sites_xy = sorted(product(np.linspace(low[0], high[0], 9), np.linspace(low[1], high[1], 9)),
                          key=lambda p: (np.linalg.norm(p - middle), p[axis] * inward[axis]))
        floor_gaps = (LANDING_VISIBLE_FLOOR_GAP_M, LANDING_VISIBLE_FLOOR_GAP_M + TRANSFER_MARGIN_M, None)
        for xy, floor_gap in product(sites_xy, floor_gaps):
            center = xy + offsets.mean(0)[:2]
            support_xy = center + sites
            support_z = (normal @ floor["point_world_m"] - support_xy @ normal[:2]) / normal[2]
            if not _over_measured_floor(np.c_[support_xy, support_z], floor):
                continue
            # Prefer a low deposit; also test release just above the lip when the jaws need room.
            release_z = rim_clear if floor_gap is None else min(rim_clear, support_z[0] + floor_gap - offsets[0, 2])
            if release_z + lowest <= support_z.max() + TRANSFER_MARGIN_M:
                continue
            release = np.r_[xy, release_z]
            withdraw = np.r_[xy, max(rim_clear, release_z + POST_RELEASE_WITHDRAWAL_M + TRANSFER_MARGIN_M)]
            for z in dict.fromkeys((max(tcp[2], transit_z), transit_z)):
                start, hover = np.r_[tcp[:2], z], np.r_[xy, z]
                issue = self._lateral_issue(observation, start, hover, rotation, fixed_wrist=True)
                if issue is not None:
                    if issue["reason"] != "drawer_carry_height_insufficient":
                        continue
                    start[2] = hover[2] = issue["min_tcp_z_world_m"] + TRANSFER_MARGIN_M
                if not all(clear(a, b, closed, carrying=True) for a, b in ((tcp, start), (start, hover), (hover, release))):
                    continue
                local = (obstacles - release) @ wrist
                if any(first_swept_tool_sample(local, np.array([0., travel, 0.]), [closed[i+1], closed[i+3]],
                                               TRANSFER_MARGIN_M) is not None
                       for i, travel in enumerate(np.array([.040, -.040]) - joint_positions)):
                    continue
                if clear(release, withdraw, opened, carrying=False):
                    approach = start.tolist() if abs(start[2] - tcp[2]) > MOTION_EPSILON_M else None
                    return {"goal_id": relation.goal_id, "payload_id": self.payload, "opening_id": relation.region,
                            "approach_tcp_world_m": approach, "transfer_tcp_world_m": hover.tolist(),
                            "release_tcp_world_m": release.tolist(), "withdraw_tcp_world_m": withdraw.tolist(),
                            "keep_measured_wrist": True}
        return None

    def _lateral_issue(self, observation, start, end, rotation, *, fixed_wrist):
        tool = _tool_box(observation)
        if (self.offsets is None or tool is None or
                (rotation * self.rotation.inv()).magnitude() > FIXED_WRIST_TOLERANCE_RAD):
            return {"reason": "drawer_carry_clearance_unmeasured",
                    "guidance": "Remeasure the attached payload and calibrated tool before carrying toward the drawer."}
        vertices = rotation.apply(list(product(*zip(*tool))))
        tool_offsets = np.array([vertices.min(axis=0), vertices.max(axis=0)])
        fixed_height = abs(end[2] - start[2]) <= PICKUP_AXIS_TOLERANCE_M
        limiting = None
        for name in (*self.required_boundaries, *self.features):
            box = _bounds(_geometry(observation, name).get("bounds_world_m"))
            if box is None:
                if name in self.required_boundaries:
                    return {"reason": "drawer_carry_clearance_unmeasured", "entity_id": name,
                            "guidance": "Measure the drawer and fixed housing before resuming lateral carry."}
                continue
            for envelope, offsets in (("visible_payload", self.offsets), ("calibrated_tool", tool_offsets)):
                footprint = offsets
                if not fixed_wrist:
                    # Rotation can bring surfaces outside the start envelope into the path.
                    reach = float(np.linalg.norm(np.abs(offsets).max(axis=0)))
                    footprint = np.array([[-reach] * 3, [reach] * 3])
                if not _approaches_footprint(start, end, footprint, box,
                                             allow_extraction=fixed_height and fixed_wrist):
                    continue
                if not fixed_wrist:
                    return {"reason": "drawer_carry_wrist_rotation", "entity_id": name, "envelope": envelope,
                            "guidance": "Reorient outside the drawer, then cross at fixed wrist orientation."}
                minimum = float(box[1, 2] + DRAWER_CARRY_MARGIN_M - offsets[0, 2])
                if limiting is None or minimum > limiting["min_tcp_z_world_m"]:
                    limiting = {"entity_id": name, "envelope": envelope,
                                "observed_boundary_top_z_world_m": float(box[1, 2]),
                                "lowest_envelope_offset_from_tcp_z_m": float(offsets[0, 2]),
                                "min_tcp_z_world_m": minimum, "clearance_margin_m": DRAWER_CARRY_MARGIN_M}
        if limiting is None or min(start[2], end[2]) >= limiting["min_tcp_z_world_m"]:
            return None
        return {**limiting, "reason": "drawer_carry_height_insufficient",
                "carry_start_tcp_world_m": start.tolist(), "carry_target_tcp_world_m": end.tolist(),
                "guidance": "Before horizontal carry, lift vertically outside the drawer with XY and wrist fixed. "
                    "Allow for pose tolerance above min_tcp_z_world_m, then recheck actual height. Keep the wrist "
                    "fixed across the barrier and descend only over a measured clear opening."}

    def _preview_lift_handoff(self, active, task, observation, start, rotation):
        if (not active.plan.staged_path or active.frame_id != "world" or task.axes != ["z"]
                or task.end_pose_index != active.cursor):
            return None
        carry = next((item for item in active.plan.subtasks if item.after == [task.id]), None)
        if (carry is None or carry.mode != "translate" or set(carry.axes) - {"x", "y"}
                or carry.end_pose_index is None):
            return None
        lifted = start.copy()
        lifted[2] = active.pose["position"][2] - task.done_when.position_tolerance_m
        for pose in active.poses[active.cursor + 1:carry.end_pose_index + 1]:
            target = np.where([axis in carry.axes for axis in "xyz"], pose["position"], lifted)
            if np.linalg.norm((target - lifted)[:2]) > MOTION_EPSILON_M:
                issue = self._lateral_issue(observation, lifted, target, rotation, fixed_wrist=True)
                if issue is not None:
                    return {**issue, "phase": "planned_carry_after_lift"}
            lifted = target
        return None

    def check(self, active, task, observation, motion, start):
        if (self.goal_id not in active.plan.goal_links or not self.confirmed_carry
                or fact(observation, "robot.gripper_command") != "closed"):
            return None
        end = np.asarray(motion.target)
        delta = end - start
        if np.linalg.norm(delta) <= MOTION_EPSILON_M:
            return None
        rotation = Rotation.from_quat(fact(observation, "robot.tcp_orientation"))
        fixed_wrist = (Rotation.from_matrix(motion.orientation) * rotation.inv()).magnitude() <= FIXED_WRIST_TOLERANCE_RAD
        aperture = fact(observation, "robot.gripper_aperture_m")
        if (fact(observation, self.payload + ".motion_coupled") is False and self.aperture is not None
                and aperture is not None and abs(aperture - self.aperture) >= GRIP_APERTURE_CHANGE_M):
            issue = {"reason": "suspected_payload_slip", "carried_aperture_m": self.aperture, "aperture_m": aperture,
                     "guidance": "Reassess the grasp and visible payload position before continuing."}
        elif np.linalg.norm(delta[:2]) > MOTION_EPSILON_M:
            issue = self._lateral_issue(observation, start, end, rotation, fixed_wrist=fixed_wrist)
        elif delta[2] > MOTION_EPSILON_M:
            issue = self._preview_lift_handoff(active, task, observation, start, rotation)
        else:
            carried = (None if self.offsets is None or
                       (rotation * self.rotation.inv()).magnitude() > FIXED_WRIST_TOLERANCE_RAD
                       else self.offsets + start)
            issue = _transfer_issue(observation, self.payload, (*self.required_boundaries, *self.features), start, delta,
                                    fixed_orientation=fixed_wrist, landing=True, carried=carried,
                                    fitted_payload=active.fitted_drawer_payload, margin=DRAWER_DESCENT_MARGIN_M)
            if issue is not None:
                issue["guidance"] = ("The observed lip or housing overlaps the descent. Remeasure the opening "
                    "and reposition at carry height before lowering; do not release at this blocked pose.")
        if issue is None:
            return None
        return {**issue, "payload_id": self.payload, "barrier_id": self.required_boundaries[0], "goal_id": self.goal_id,
                "subtask": task.id, "observation_id": observation["observation_id"], "physics_step": observation["physics_step"],
                "start_tcp_world_m": start.tolist(), "commanded_tcp_world_m": motion.target, "no_motion_applied": True}


def pickup_lift_loss(payload, before, after):
    """Require corroboration before invalidating an upward move for lost carry."""
    aperture_before = fact(before, "robot.gripper_aperture_m")
    aperture_after = fact(after, "robot.gripper_aperture_m")
    if (fact(after, "robot.gripper_command") == "closed"
            and fact(after, payload + ".motion_coupled") is False
            and fact(before, "robot.bilateral_contact") is True
            and fact(after, "robot.bilateral_contact") is False
            and aperture_before is not None and aperture_after is not None
            and aperture_before - aperture_after >= .002 and aperture_after < .5 * aperture_before):
        return {"reason": "payload_lost_during_lift", "payload_id": payload,
                "carried_aperture_m": aperture_before, "aperture_m": aperture_after,
                "observation_id": after["observation_id"], "physics_step": after["physics_step"],
                "no_motion_applied": False,
                "guidance": "Locate the released payload from current evidence before planning another grasp."}
    return None


@dataclass(frozen=True)
class FittedDescent:
    release: np.ndarray
    hover_z: float
    wrist: Rotation
    container_motion: tuple
    payload_epoch: int
    aperture: float


@dataclass
class ContainerPlacementGuard:
    payload: str
    region: str
    container: str
    completion_ref: str | None
    boundaries: tuple[str, ...]
    references: dict
    region_fixed_to_container: bool = False
    confirmed_carry: bool = False
    grasp_baseline: tuple[float, bool | None] | None = None
    last_loss_step: int | None = None
    loss_samples: int = 0
    checked_descent: bool = False
    landing_surface: tuple | None = None
    landing_floor: tuple = ()
    landing_aperture: float | None = None
    landing_resumed: bool = False
    deposit_opening: tuple | None = None
    deposit_handoff_body: np.ndarray | None = None
    fitted_descent: FittedDescent | None = None
    crossing_clearance: dict | None = None
    crossing_bounds: np.ndarray | None = None

    @classmethod
    def bind(cls, spec, plan, observation):
        # Bind from registered roles and the declared payload effect, never task words.
        affected = _affected_entities(plan, spec)
        spec_data = spec.model_dump()
        matches = {(relation.payload, relation.region, relation.container, relation.completion_ref)
                   for relation in container_placement_relations(spec_data)
                   if relation.goal_id in plan.goal_links and relation.payload in affected
                   and fact(observation, relation.completion_ref) is not True}
        if len(matches) != 1:
            return None
        payload, region, container, completion_ref = next(iter(matches))
        parts = _attached_boundaries(spec_data["entities"], container)
        region_entity = spec.entities[region]
        guard = cls(payload, region, container, completion_ref, (container, region, *parts),
                    {name: _motion_reference(observation, name) for name in (container, region)},
                    region_fixed_to_container=region_entity.kind == "region" and not region_entity.interactive)
        if guard.region_fixed_to_container and len(plan.goal_links) == 1:
            guard._record_landing_surface(observation)
        return guard

    def bind_rim_clearance(self, active, observation, centers, relation):
        """Retain clearance for motor dispatch on over-rim routes."""
        clearance = centers.rim_clearance(relation, observation)
        if clearance is None or not active.poses or active.frame_id != "world":
            return None
        rim = _bounds(_geometry(observation, self.container).get("bounds_world_m"))
        start = np.asarray(active.start_pose["position"])
        count = len(active.poses)
        if active.plan.staged_path:
            count = 0
            for task in active.plan.subtasks:
                if task.gripper_target == "open":
                    break
                if task.end_pose_index is not None:
                    count = task.end_pose_index + 1
        for pose in active.poses[:count]:
            basis = np.asarray(pose["position_basis"])[:, pose["position_mask"]]
            end = start + basis @ (basis.T @ (pose["position"] - start))
            # Side-entry paths remain governed by the existing surface checks.
            if max(start[2], end[2]) >= clearance["rim_z_m"]:
                self.crossing_clearance, self.crossing_bounds = clearance, rim
                return
            start = end
        return None

    def _rim_issue(self, start, end, *, measured=False):
        if self.crossing_clearance is None or np.linalg.norm(end[:2] - start[:2]) <= MOTION_EPSILON_M:
            return None
        reach = self.crossing_clearance["payload_reach_below_tcp_m"]
        offsets = np.array([[-reach, -reach], [reach, reach]])
        if not _approaches_footprint(start, end, offsets, self.crossing_bounds, allow_extraction=True):
            return None
        allowance = MIN_ARRIVAL_POSITION_TOLERANCE_M if measured else 0.
        if min(start[2], end[2]) + allowance < self.crossing_clearance["minimum_crossing_tcp_z_m"]:
            return {"reason": "insufficient_over_rim_height", "payload_id": self.payload,
                    **self.crossing_clearance, "guidance": "Lift vertically to crossing height before translating."}
        return None

    def record_top_entry(self, observation, hint):
        """Anchor the fitted descent to the measured drawer and the current grasp."""
        parent = _motion_reference(observation, self.container)
        payload = _motion_reference(observation, self.payload)
        aperture = fact(observation, "robot.gripper_aperture_m")
        if (self.region_fixed_to_container and parent is not None and parent[2] is not None
                and payload is not None and aperture is not None):
            self.confirmed_carry = True
            self.fitted_descent = FittedDescent(np.asarray(hint["release_tcp_world_m"]),
                hint["transfer_tcp_world_m"][2], Rotation.from_quat(fact(observation, "robot.tcp_orientation")),
                parent, payload[0], aperture)

    def _over_fitted_descent(self, observation, target):
        route = self.fitted_descent
        if route is None or fact(observation, self.region + ".visible") is not False:
            return False
        parent = _motion_reference(observation, self.container)
        payload = _motion_reference(observation, self.payload)
        aperture = fact(observation, "robot.gripper_aperture_m")
        coupled = fact(observation, self.payload + ".motion_coupled") is True
        contact = fact(observation, "robot.bilateral_contact") is True
        if (parent is None or parent[2] is None or parent[0] != route.container_motion[0]
                or payload is None or aperture is None
                or abs(aperture - route.aperture) >= GRIP_APERTURE_CHANGE_M
                or not (coupled or contact)):
            return False
        # A reacquired visual track can confirm the same grasp from current motion and touch.
        if payload[0] != route.payload_epoch and not (coupled and contact):
            return False
        tcp = np.asarray(fact(observation, "robot.tcp_position"))
        wrist = Rotation.from_quat(fact(observation, "robot.tcp_orientation"))
        return (np.linalg.norm(parent[1] - route.container_motion[1]) <= MEASUREMENT_TOLERANCE_M
                and Rotation.from_matrix(parent[2] @ route.container_motion[2].T).magnitude()
                <= FITTED_DESCENT_DRAWER_ROTATION_TOLERANCE_RAD
                and (wrist * route.wrist.inv()).magnitude() <= FIXED_WRIST_TOLERANCE_RAD
                and all(np.linalg.norm(p[:2] - route.release[:2]) <= DEPOSIT_POSITION_TOLERANCE_M
                        and route.release[2] - DEPOSIT_POSITION_TOLERANCE_M <= p[2] <= route.hover_z + DEPOSIT_POSITION_TOLERANCE_M
                        for p in (tcp, target)))

    def _record_landing_surface(self, observation):
        if (fact(observation, "robot.gripper_command") != "closed"
                or fact(observation, self.payload + ".motion_coupled") is not True):
            return
        tcp = fact(observation, "robot.tcp_position")
        quat = fact(observation, "robot.tcp_orientation")
        if tcp is None or quat is None:
            return
        rotation = Rotation.from_quat(quat).as_matrix()
        samples, reference = _samples(observation, self.payload), _motion_reference(observation, self.payload)
        if samples is None or reference is None:
            return
        self.landing_surface = reference[0], (samples - tcp) @ rotation
        self.landing_floor = tuple(plane for plane in _geometry(observation, self.region).get("surface_planes", ())
                                   if plane["normal_world"][2] >= .95)
        self.landing_aperture = fact(observation, "robot.gripper_aperture_m")

    def _landing_body_surfaces(self, observation, tcp, rotation):
        aperture = fact(observation, "robot.gripper_aperture_m")
        if (self.landing_surface is None or self.landing_aperture is None or aperture is None
                or abs(aperture - self.landing_aperture) >= GRIP_APERTURE_CHANGE_M
                or fact(observation, "robot.gripper_command") != "closed"
                or (fact(observation, self.payload + ".motion_coupled") is not True
                    and fact(observation, "robot.bilateral_contact") is not True)):
            return None
        if not self._landing_references_match(observation):
            return None
        epoch, local = self.landing_surface
        seen, reference = _samples(observation, self.payload), _motion_reference(observation, self.payload)
        if seen is None or reference is None or reference[0] != epoch:
            return None
        surfaces = (seen, local @ rotation.T + tcp)
        if self.deposit_handoff_body is not None:
            surfaces = (*surfaces, self.deposit_handoff_body @ rotation.T + tcp)
        return surfaces

    def _landing_references_match(self, observation):
        # A briefly occluded floor is usable only while its registered container and opening stay aligned.
        for name, before in self.references.items():
            now = _motion_reference(observation, name)
            if (before is None or now is None or now[0] != before[0]
                    or np.linalg.norm(now[1] - before[1]) > .003):
                return False
            if name == self.container and (before[2] is None or now[2] is None or
                    Rotation.from_matrix(now[2] @ before[2].T).magnitude() > .02):
                return False
        return True

    def _deposit_supported(self, observation, body, inward, lip):
        planes = (*self.landing_floor, *_geometry(observation, self.region).get("surface_planes", ()))
        for plane in planes:
            bounds = _bounds(plane.get("bounds_world_m"))
            if plane["normal_world"][2] < .95 or bounds is None:
                continue
            lo, hi = (np.where(inward >= 0, bounds[0], bounds[1]) @ inward,
                      np.where(inward >= 0, bounds[1], bounds[0]) @ inward)
            if abs(lo - lip) <= LANDING_VERTICAL_ADJUSTMENT_M and hi - lip >= POST_RELEASE_WITHDRAWAL_M:
                if _over_measured_floor(body, plane):
                    return True
        return False

    def deposit_after_transfer(self, active, spec, observation):
        """Propose one local deposit only at the measured end of a straight side-entry transfer."""
        plan = active.plan
        if (active.status != "completed" or self.landing_surface is None or active.frame_id != "world"
                or len(plan.subtasks) != 1 or getattr(plan.motion, "stop_when", None) is not None
                or not {"cartesian_increment", "short_path", "gripper_command"} <= set(spec.capabilities)
                or "robot.gripper_aperture_m" not in spec.metrics or self.goal_complete(observation)
                or any(getattr(node, "fact_ref", None) == "robot.gripper_command"
                       or getattr(node, "metric_ref", None) == "robot.gripper_aperture_m"
                       for test in plan.invariants for node in condition_nodes(test))):
            return None
        task = plan.subtasks[0]
        tcp = np.asarray(fact(observation, "robot.tcp_position"))
        quat = fact(observation, "robot.tcp_orientation")
        if (task.mode != "translate" or task.contact_profile_ref is not None or not set(task.axes) <= {"x", "y"}
                or tcp.shape != (3,) or quat is None or active.guards(observation, task, ignore_sensor_effects=True) is not True):
            return None
        rotation = Rotation.from_quat(quat).as_matrix()
        start = np.asarray(active.start_pose["position"])
        inward = np.array([d if axis in task.axes else 0. for d, axis in zip(tcp - start, "xyz")])
        travel = np.linalg.norm(inward)
        if (travel < .015 or abs(tcp[2] - start[2]) > LANDING_PLANAR_ADJUSTMENT_M
                or Rotation.from_matrix(rotation @ np.asarray(active.start_pose["orientation"]).T).magnitude() > .02):
            return None
        if (surfaces := self._landing_body_surfaces(observation, tcp, rotation)) is None:
            return None
        inward /= travel
        body = np.concatenate(surfaces)
        for plane in _geometry(observation, self.region).get("surface_planes", ()):
            normal = np.asarray(plane["normal_world"])
            if abs(normal @ inward) < .98 or abs(normal[2]) > .15:
                continue
            lip = np.asarray(plane["point_world_m"]) @ inward
            if (start @ inward > lip - POST_RELEASE_WITHDRAWAL_M
                    or any(np.max(points @ inward) <= lip for points in surfaces)):
                continue
            margin = _body_lip_margin(surfaces, inward, lip)
            extra = (0. if margin >= LANDING_LIP_MARGIN_M
                     else LANDING_LIP_MARGIN_M + 2 * DEPOSIT_POSITION_TOLERANCE_M - margin)
            if extra > MAX_SETTLE_ADVANCE_M:
                continue
            delta = extra * inward
            end = tcp + delta
            retreat = tcp - inward * max(POST_RELEASE_WITHDRAWAL_M, tcp @ inward - lip + POST_RELEASE_WITHDRAWAL_M)
            if (not self._deposit_supported(observation, body + delta, inward, lip)
                    or (extra > 0 and self._transfer_issue(observation, tcp, delta, fixed_orientation=True) is not None)
                    or not self._open_exit_clear(observation, end, rotation, retreat)):
                continue
            answer = _deposit_answer(active, spec, self.payload, tcp, end, retreat, quat, advance=extra > 0)
            # Preserve the low surfaces visible at handoff when the final short advance hides them.
            self.deposit_handoff_body = (surfaces[0] - tcp) @ rotation
            return answer, (inward, lip, retreat), {"transfer_waypoint_id": active.id,
                "landing_tcp_world_m": end.tolist(), "retreat_tcp_world_m": retreat.tolist(),
                "body_lip_margin_m": margin, "residual_advance_m": float(extra), "placement_verified": False}
        return None

    def landing_tail(self, active, task, observation):
        """Find an already-declared open-and-exit tail next to a stalled landing."""
        if (self.landing_surface is None or self.landing_resumed or self.goal_complete(observation)
                or not active.plan.staged_path or active.frame_id != "world" or active.plan.motion.stop_when is not None
                or task.mode != "translate" or task.end_pose_index != active.cursor
                or fact(observation, "robot.gripper_command") != "closed"):
            return None
        stages = active.plan.subtasks
        if len(stages) < 3:
            return None
        landing, release, exit_stage = stages[-3:]
        if (landing.mode != "translate" or release.gripper_target != "open" or exit_stage.mode != "translate"
                or not set(exit_stage.axes) <= {"x", "y"} or exit_stage.end_pose_index != landing.end_pose_index + 1):
            return None
        end = landing.end_pose_index
        if task.id != landing.id and (len(stages) < 4 or task.id != stages[-4].id
                or set(landing.axes) != {"z"} or end != active.cursor + 1):
            return None
        poses = active.poses[active.cursor:]
        orientation = np.asarray(poses[0]["orientation"])
        if any(not all(pose["position_mask"]) or not pose["orientation_constrained"]
               or not np.allclose(pose["orientation"], orientation, atol=1e-6, rtol=0.) for pose in poses):
            return None
        error = pose_error(observation, active.poses[end])
        if error is None:
            return None
        delta, angle = error
        tcp = np.asarray(fact(observation, "robot.tcp_position"))
        if not -LANDING_VERTICAL_ADJUSTMENT_M <= delta[2] <= .002:
            return None
        for stage in (task, landing):
            difference = np.asarray(active.poses[stage.end_pose_index]["position"]) - tcp
            if (np.linalg.norm(difference[:2]) > LANDING_PLANAR_ADJUSTMENT_M
                    or abs(difference[2]) > LANDING_VERTICAL_ADJUSTMENT_M
                    or np.linalg.norm(angle) > stage.done_when.orientation_tolerance_rad):
                return None
        exit_position = np.asarray(active.poses[-1]["position"])
        exit_delta = exit_position - active.poses[end]["position"]
        moving = np.abs(exit_delta) > 1e-6
        if (any(moving[index] and axis not in exit_stage.axes for index, axis in enumerate("xyz"))
                or np.linalg.norm(exit_delta) < POST_RELEASE_WITHDRAWAL_M):
            return None
        return landing, release, exit_stage, tcp, np.where(moving, exit_position, tcp)

    def _landing_evidence(self, observation, tcp, exit_position):
        quat = fact(observation, "robot.tcp_orientation")
        if quat is None or fact(observation, self.payload + ".motion_coupled") is not True:
            return None
        rotation = Rotation.from_quat(quat).as_matrix()
        if (surfaces := self._landing_body_surfaces(observation, tcp, rotation)) is None:
            return None
        inward = tcp - exit_position
        inward /= np.linalg.norm(inward)
        mouth_margin = None
        current_planes = _geometry(observation, self.region).get("surface_planes", ())
        for plane in current_planes:
            point, normal = np.asarray(plane["point_world_m"]), np.asarray(plane["normal_world"])
            if abs(normal @ inward) < .95 or abs(normal[2]) > .15:
                continue
            normal = normal if normal @ inward > 0 else -normal
            margin = _body_lip_margin(surfaces, normal, point @ normal)
            if (margin >= LANDING_LIP_MARGIN_M and (tcp - point) @ normal > 0
                    and (exit_position - point) @ normal <= -POST_RELEASE_WITHDRAWAL_M):
                mouth_margin = margin
                break
        if mouth_margin is None or not any(_over_measured_floor(surfaces[0], plane)
                for plane in (*self.landing_floor, *(p for p in current_planes if p["normal_world"][2] >= .95))):
            return None
        if not self._open_exit_clear(observation, tcp, rotation, exit_position):
            return None
        return mouth_margin

    def _open_exit_clear(self, observation, tcp, rotation, exit_position):
        robot = observation["robot"]
        tool = robot.get("tool", {}).get("geometry", {})
        if tool.get("frame") != "encoder_reported_tcp" or tool.get("units") != "m":
            return False
        fingers = np.asarray(robot.get("gripper_positions", []))
        # The supported CAD profile has 40 mm joint travel per finger.
        opened = np.array([.040, -.040])
        closed_tool = panda_tool_hulls(tool.get("profile"), fingers)
        open_tool = panda_tool_hulls(tool.get("profile"), opened)
        if closed_tool is None or open_tool is None:
            return False
        retreat = (exit_position - tcp) @ rotation
        for name in self.boundaries:
            samples = _samples(observation, name)
            if samples is None:
                if name in {self.container, self.region}:
                    return False
                continue
            local = (samples - tcp) @ rotation
            if first_swept_tool_sample(local, retreat, open_tool, TRANSFER_MARGIN_M) is not None:
                return False
            for i, travel in enumerate(opened - fingers):
                if first_swept_tool_sample(local, np.array([0., travel, 0.]),
                        [closed_tool[1 + i], closed_tool[3 + i]], TRANSFER_MARGIN_M) is not None:
                    return False
        return True

    def resume_landing(self, active, task, observation, tail):
        """Amend only the nearby release anchor; recheck every ordinary handoff."""
        landing, release, exit_stage, tcp, exit_position = tail
        margin = self._landing_evidence(observation, tcp, exit_position)
        if margin is None or active.guards(observation, task, ignore_sensor_effects=True) is not True:
            return None
        poses = active.poses.copy()
        end = landing.end_pose_index
        for index in range(active.cursor, end + 1):
            poses[index] = {**poses[index], "position": tcp.tolist()}
        poses[-1] = {**poses[-1], "position": exit_position.tolist()}
        trial = replace(active, poses=poses, nominal_stage_positions=tuple(pose["position"] for pose in poses),
                        subtask_states=active.subtask_states.copy(), completion_clock=copy(active.completion_clock),
                        subtask_completion_clocks=deepcopy(active.subtask_completion_clocks))
        trial.refresh(observation, ignore_sensor_effects=True)
        if end != active.cursor:
            if landing not in trial.enabled(observation, ignore_sensor_effects=True):
                return None
            trial.advance_path(observation, landing, ignore_sensor_effects=True)
            trial.refresh(observation, ignore_sensor_effects=True)
        if release not in trial.enabled(observation, ignore_sensor_effects=True):
            return None
        self.landing_resumed = True
        return trial, {"waypoint_id": active.id, "subtask": task.id, "release_subtask": release.id,
            "retreat_subtask": exit_stage.id, "physics_step": observation["physics_step"],
            "original_landing_tcp_world_m": active.poses[end]["position"],
            "measured_release_tcp_world_m": tcp.tolist(), "retreat_tcp_world_m": exit_position.tolist(),
            "body_lip_margin_m": margin, "placement_verified": False,
            "no_motion_applied": True}

    def _floor_under_descent(self, observation, delta):
        """Confirm the registered opening floor against current depth on its parent."""
        if not self.region_fixed_to_container or fact(observation, self.payload + ".motion_coupled") is not True:
            return False
        before = self.references[self.container]
        now = _motion_reference(observation, self.container)
        if (before is None or now is None or before[0] != now[0] or before[2] is None or now[2] is None
                or np.linalg.norm(now[1] - before[1]) > MEASUREMENT_TOLERANCE_M):
            return False
        opening = _geometry(observation, self.region)
        floors = opening.get("surface_planes", ()) if opening else self.landing_floor
        # A hidden opening needs a stationary parent. A newly visible patch is measured directly.
        angle = Rotation.from_matrix(now[2] @ before[2].T).magnitude()
        if angle > (REFERENCE_ROTATION_RAD if opening else FIXED_WRIST_TOLERANCE_RAD):
            return False
        body = _bounds(_geometry(observation, self.payload).get("bounds_world_m"))
        samples = _samples(observation, self.container)
        if body is None or samples is None:
            return False
        landing = body + delta
        underneath = np.all((samples[:, :2] >= landing[0, :2]) & (samples[:, :2] <= landing[1, :2]), axis=1)
        points = samples[underneath & (samples[:, 2] < landing[0, 2])]
        center = landing.mean(axis=0)[:2]
        for floor in floors:
            normal = np.asarray(floor["normal_world"])
            if normal[2] < .98:
                continue
            patch = samples_over_observed_patch(points, floor)
            surface = patch[np.abs((patch - floor["point_world_m"]) @ normal) <= MEASUREMENT_TOLERANCE_M]
            if len(surface) >= 3:
                # Samples surround the projected center iff no semicircle contains all their directions.
                xy = surface[:, :2] - center
                angles = np.sort(np.arctan2(xy[:, 1], xy[:, 0]))
                if np.max(np.diff(angles, append=angles[0] + 2 * np.pi)) < np.pi:
                    return True
        return False

    def _destination_issue(self, observation, *, require_opening, descent=None, fitted_target=None):
        for name, before in self.references.items():
            current = _motion_reference(observation, name)
            if before is None or current is None or before[0] != current[0]:
                if name == self.region and require_opening:
                    if current is None and fitted_target is not None and self._over_fitted_descent(observation, fitted_target):
                        continue
                    if descent is not None and self._floor_under_descent(observation, descent):
                        continue
                    return {"reason": "opening_reference_unavailable", "entity_id": name,
                            "tracking_status": "not_currently_measured" if current is None else "no_shared_epoch"}
                continue
            distance = float(np.linalg.norm(current[1] - before[1]))
            rotation = None
            # An attached region is a visible patch, not a separate rigid part. Its
            # surface fit can turn as the payload occludes it; track rotation on the parent.
            use_rotation = name != self.region or not self.region_fixed_to_container
            if use_rotation and before[2] is not None and current[2] is not None:
                rotation = float(Rotation.from_matrix(current[2] @ before[2].T).magnitude())
            if distance > REFERENCE_DRIFT_M or (rotation is not None and rotation > REFERENCE_ROTATION_RAD):
                return {"reason": "destination_reference_moved", "entity_id": name,
                        "matched_translation_m": distance, "matched_rotation_rad": rotation,
                        "translation_delta_world_m": (current[1] - before[1]).tolist()}
        return None

    def goal_complete(self, observation):
        return self.completion_ref is not None and fact(observation, self.completion_ref) is True

    def _grip_issue(self, observation):
        coupling = fact(observation, self.payload + ".motion_coupled")
        aperture = fact(observation, "robot.gripper_aperture_m")
        touch = fact(observation, "robot.bilateral_contact")
        baseline = self.grasp_baseline
        if coupling is True:
            self.confirmed_carry = True
            if aperture is not None and (baseline is None or (touch is True and baseline[1] is not True)):
                self.grasp_baseline = (aperture, touch)
        if (coupling is not False or baseline is None or aperture is None
                or abs(aperture - baseline[0]) < GRIP_APERTURE_CHANGE_M
                or (baseline[1] is True and touch is not False)):
            self.last_loss_step, self.loss_samples = None, 0
            return None
        step = observation["physics_step"]
        if step != self.last_loss_step:
            self.last_loss_step = step
            self.loss_samples += 1
        if self.loss_samples < GRIP_LOSS_SAMPLES:
            return None
        return {"reason": "suspected_payload_slip", "motion_coupled": False,
                "aperture_m": aperture, "carried_aperture_m": baseline[0],
                "bilateral_contact": touch, "carried_bilateral_contact": baseline[1],
                "distinct_samples": self.loss_samples}

    def _transfer_issue(self, observation, tcp, delta, *, fixed_orientation):
        return _transfer_issue(observation, self.payload, self.boundaries, tcp, delta,
                               fixed_orientation=fixed_orientation)

    def check(self, active, task, observation, motion, *, start_tcp, in_flight=False):
        """Reject unsupported lowering or a measured hazard; never certify free space."""
        if self.goal_complete(observation) and self.deposit_opening is None:
            return None
        release = motion.gripper == "open" and not in_flight
        if (fact(observation, "robot.gripper_command") != "closed"
                or (task.mode not in {"translate", "pose", "rotate"} and not release)):
            return None
        issue = self._grip_issue(observation)
        if issue is None and release and self.deposit_opening is not None:
            inward, lip, retreat = self.deposit_opening
            axes = active.plan.subtasks[-1].axes
            retreat = np.where([axis in axes for axis in "xyz"], retreat, start_tcp)
            quat = fact(observation, "robot.tcp_orientation")
            rotation = None if quat is None else Rotation.from_quat(quat).as_matrix()
            surfaces = None if rotation is None else self._landing_body_surfaces(observation, start_tcp, rotation)
            if (surfaces is None or _body_lip_margin(surfaces, inward, lip) < LANDING_LIP_MARGIN_M
                    or not self._deposit_supported(observation, np.concatenate(surfaces), inward, lip)
                    or not self._open_exit_clear(observation, start_tcp, rotation, retreat)):
                issue = {"reason": "measured_deposit_evidence_changed"}
        carry = self.confirmed_carry or fact(observation, self.payload + ".motion_coupled") is None or any(
            item.mode == "gripper" and item.gripper_target == "close"
            and active.subtask_states[item.id] == "completed" for item in active.plan.subtasks)
        delta = np.asarray(motion.target) - start_tcp
        lateral = np.linalg.norm(delta[:2]) > MOTION_EPSILON_M
        lowering = delta[2] < -MOTION_EPSILON_M
        if issue is None and lateral and self.crossing_clearance is not None:
            measured_tcp = fact(observation, "robot.tcp_position")
            bottom = fact(observation, self.payload + ".visible_min_z_m")
            if measured_tcp is not None and bottom is not None:
                clearance = self.crossing_clearance
                measured_reach = measured_tcp[2] - bottom
                if measured_reach > clearance["payload_reach_below_tcp_m"]:
                    clearance["minimum_crossing_tcp_z_m"] += measured_reach - clearance["payload_reach_below_tcp_m"]
                    clearance["payload_reach_below_tcp_m"] = measured_reach
            if measured_tcp is not None:
                issue = self._rim_issue(np.asarray(measured_tcp), np.asarray(motion.target), measured=True)
        if issue is None and carry and (lateral or lowering or release):
            require_opening = not in_flight and (lowering or (release and not self.checked_descent))
            descent = delta if lowering and not lateral and task.mode == "translate" else None
            fitted_target = motion.target if descent is not None and self.fitted_descent is not None else None
            issue = self._destination_issue(observation, require_opening=require_opening or fitted_target is not None,
                                            descent=descent, fitted_target=fitted_target)
            if issue is None and lateral and not in_flight:
                issue = _transfer_issue(observation, self.payload, self.boundaries, start_tcp, delta,
                                        fixed_orientation=task.mode == "translate", fitted_payload=active.fitted_drawer_payload)
        if issue is None and not in_flight and not release and (lateral or abs(delta[2]) > MOTION_EPSILON_M):
            self.checked_descent = carry and lowering
        if issue is not None:
            return {**issue, "payload_id": self.payload, "container_id": self.container,
                    "target_region_id": self.region, "goal_links": active.plan.goal_links,
                    "subtask": task.id, "cursor": active.cursor, "observation_id": observation["observation_id"],
                    "physics_step": observation["physics_step"], "commanded_tcp_world_m": motion.target,
                    "no_motion_applied": not in_flight}
        return None


def _deposit_answer(active, spec, payload, start, end, retreat, quat, *, advance):
    pose_done = {"kind": "pose_reached", "motion_ref": "motion",
        "position_tolerance_m": DEPOSIT_POSITION_TOLERANCE_M,
        "orientation_tolerance_rad": DEPOSIT_ORIENTATION_TOLERANCE_RAD}
    closed = {"kind": "fact_equals", "fact_ref": "robot.gripper_command", "value": "closed"}
    opened = {**closed, "value": "open"}
    poses = [start, end, retreat] if advance else [start, retreat]
    tasks = []

    def translate(name, command, index, jaw, after):
        return {"id": name, "command": command, "mode": "translate", "motion_ref": "motion",
            "axes": [axis for axis, delta in zip("xy", poses[index] - poses[index - 1]) if abs(delta) > 1e-6],
            "gripper_target": None, "entry_when": jaw, "maintain": [jaw], "done_when": pose_done,
            "after": after, "repeat_policy": "until_done", "limits": {"max_decisions": 4}, "end_pose_index": index}

    if advance:
        tasks.append(translate("advance_to_deposit", "Complete the measured insertion", 1, closed, []))
    tasks.extend([{"id": "release", "command": "Open at the measured landing", "mode": "gripper",
        "motion_ref": None, "axes": [], "gripper_target": "open", "entry_when": None,
        "maintain": [], "done_when": {"kind": "metric_compare", "metric_ref": "robot.gripper_aperture_m",
            "op": "ge", "value": .072, "unit": "m"}, "after": ["advance_to_deposit"] if advance else [],
        "repeat_policy": "until_done", "limits": {"max_decisions": 4}},
        translate("withdraw", "Withdraw straight without changing height or wrist angle", len(poses) - 1, opened, ["release"])])
    command = "Complete the measured deposit and withdraw straight"
    return PlannerAnswer.model_validate({"status": "waypoint", "summary": command,
        "observation_request": None, "blocking_reason": None, "evidence_refs": [], "waypoint": {
            "command": command, "goal_links": active.plan.goal_links, "focus_entity_ids": active.plan.focus_entity_ids,
            "motion": {"kind": "path", "frame_id": "world", "anchor_policy": "freeze_at_activation",
                "poses": [{"position": {"mode": "target", "value_m": p.tolist(), "axes": list("xyz")},
                           "orientation": {"mode": "target", "quaternion_xyzw": quat}} for p in poses],
                "interpolation": "linear_slerp", "stop_when": None,
                "segment_position_tolerance_m": DEPOSIT_POSITION_TOLERANCE_M,
                "segment_orientation_tolerance_rad": DEPOSIT_ORIENTATION_TOLERANCE_RAD,
                "max_deviation_m": None if spec.tool.get("safety_policy") == NATIVE_MODEL_SAFETY else .006},
            "subtasks": tasks, "completion": {"test": pose_done, "temporal": {"mode": "current", "hold_seconds": 0.}},
            "invariants": [c.model_dump() for c in active.plan.invariants],
            "expected_effects": [{"metric_ref": f"{payload}.position", "trend": "change"},
                                 {"metric_ref": "robot.gripper_aperture_m", "trend": "increase"}],
            "required_capabilities": ["cartesian_increment", "gripper_command", "short_path"],
        }})
