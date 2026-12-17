"""Separate the handle turnover and measured rim transfer at a supported release."""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from jev_robot.embodied_motion import MotionRejected
from jev_robot.waypoint_conditions import fact
from jev_robot.waypoint_context import _values, requested_pickup_name
from jev_robot.waypoint_joint_reach import mug_path_conflict
from jev_robot.waypoint_reply import parse_proposal, unwrap_reply
from jev_robot.waypoint_schema import MIN_ARRIVAL_POSITION_TOLERANCE_M, MIN_ARRIVAL_ORIENTATION_TOLERANCE_RAD
from jev_robot.waypoint_sensor_mug import mug_goals

_DOWN = np.array([0., 0., -1.])


def _pose(point, rotation):
    return {"position": np.round(point, 5).tolist(), "orientation": rotation.tolist(),
            "position_mask": [True] * 3, "position_basis": np.eye(3).tolist(), "orientation_constrained": True}


def _supports(spec, geometry):
    return [(name, geometry[name]) for name, entity in spec["entities"].items()
            if name in geometry and entity.get("mechanics", {}).get("measurement_role") == "support_surface"]


def _clear_landing(name, center, radius, floor, supports, geometry):
    """Require observed table extent and separate the whole footprint from other objects."""
    tables = {key for key, _ in supports}
    for _, plane in supports:
        box = np.asarray(plane.get("bounds_world_m"))
        if (box.shape == (2, 3) and abs(box[1, 2] - floor) <= .006
                and np.all(center - radius >= box[0, :2]) and np.all(center + radius <= box[1, :2])):
            break
    else:
        return False
    for other, surface in geometry.items():
        if other == name or other in tables:
            continue
        box = np.asarray(surface.get("bounds_world_m"))
        if box.shape == (2, 3) and box[1, 2] > floor + .005:
            if np.linalg.norm(center - np.clip(center, box[0, :2], box[1, :2])) < radius:
                return False
    return True


def transfer_paths(route, position, rotation):
    """Pose hypotheses, relative to the measured pinch and support. Recheck after lifting."""
    floor = route["support_z_m"]
    if route["contact"] == "mug_handle":
        height = route["body_height_m"]
        # Turn about the actual closing axis so the loop stays above the body.
        # Stop short of horizontal to leave the wrist clear of the table.
        handed = np.sign(rotation[:, 0] @ route["handle_radial_world"])
        inward = -handed * rotation[:, 0]
        inward[2] = 0.
        if np.linalg.norm(inward) < .9:
            return
        inward /= np.linalg.norm(inward)
        roll = Rotation.from_rotvec(np.cross(-_DOWN, inward) * np.deg2rad(73))
        raised = np.r_[position[:2], max(position[2], floor + 2 * height + .014)]
        for yaw, advance in ((12, 1.32), (-12, 1.32), (0, 1.1), (0, 1.5)):
            turned = (Rotation.from_rotvec(-_DOWN * np.deg2rad(yaw)) * roll).as_matrix() @ rotation
            xy = position[:2] + advance * height * inward[:2]
            above = np.r_[xy, floor + 2 * height + .006]
            landing = np.r_[xy, floor + route["body_radius_m"] + route["handle_reach_m"] - .004]
            inspect = np.r_[xy - inward[:2] * height * .81, floor + .24]
            yield [_pose(raised, rotation), _pose(above, turned), _pose(landing, turned),
                   _pose(above, turned), _pose(inspect, rotation)]
    elif route.get("rolled_lip"):
        # A wall can settle between the pads. Align the insertion direction with gravity.
        turned = Rotation.align_vectors(_DOWN[None], rotation[:, 2][None])[0].as_matrix() @ rotation
        height = route["body_height_m"]
        # A released cup may roll near a neighbour. Shift the high turn endpoint
        # to a clear landing when there is insufficient room directly below.
        for offset in ((0, 0), (0, .04), (0, -.04), (.04, 0), (-.04, 0)):
            xy = position[:2] + offset
            above = np.r_[xy, max(position[2], floor + 2 * height + .006)]
            landing = np.r_[xy, floor + height + .009]
            yield [_pose(above, turned), _pose(landing, turned), _pose(above, turned)]


def _landing_path(name, route, position, rotation, preview, geometry, supports, *, prefix=(), start=None):
    if not callable(preview):
        return
    for poses in transfer_paths(route, position, rotation):
        handle = route["contact"] == "mug_handle"
        landing = poses[2 if handle else 1]
        clearance = route["body_radius_m"] + (.044 if handle else .048)
        if not _clear_landing(name, np.array(landing["position"][:2]), clearance, route["support_z_m"],
                              supports, geometry):
            continue
        path = [*prefix, *poses]
        conflict = mug_path_conflict(preview, path, start=start or _pose(position, rotation), supports=supports)
        if not conflict:
            return poses
        if conflict.get("pose_index", len(prefix)) < len(prefix):
            # Changing the landing does not fix a failed approach. Try another pinch.
            return


def transfer_answer(spec, name, route, poses):
    """Use the ordinary waypoint compiler, aperture guards, executor and local finish checks."""
    handle = route["contact"] == "mug_handle"
    command = ("Set the mug on its side, release, withdraw and measure the exposed rim" if handle else
               "Turn the rim-held mug upright, lower to support, release and withdraw")
    reached = {"kind": "pose_reached", "position_tolerance_m": MIN_ARRIVAL_POSITION_TOLERANCE_M,
               "orientation_tolerance_rad": MIN_ARRIVAL_ORIENTATION_TOLERANCE_RAD}
    closed = {"kind": "fact_equals", "fact_ref": "robot.gripper_command", "value": "closed"}
    opened = {**closed, "value": "open"}
    aperture = {"kind": "metric_compare", "metric_ref": "robot.gripper_aperture_m", "unit": "m"}
    low, high = route["held_gap_m"]
    held = [closed, {**aperture, "op": "ge", "value": low}, {**aperture, "op": "le", "value": high}]
    free = [opened, {**aperture, "op": "ge", "value": spec.tool["geometry"]["full_open_inner_pad_gap_m"] - .005}]

    def move(identifier, text, pose, guards, vertical=False):
        return {"id": identifier, "command": text, "mode": "translate" if vertical else "pose",
                "axes": ["z"] if vertical else ["x", "y", "z", "rx", "ry", "rz"],
                "entry_when": guards[0], "maintain": guards, "done_when": reached, "done_hold_seconds": 0.,
                "limits": {"max_decisions": 20}, "poses": [{"position": pose["position"], "orientation":
                    Rotation.from_matrix(pose["orientation"]).as_quat().tolist()}]}

    turn, lower, withdraw = poses[1:4] if handle else poses
    tasks = [move("turn", "Tip the mug onto its side" if handle else "Bring the opening upward", turn, held),
             move("lower", "Lower vertically to the measured support", lower, held, True),
             {"id": "release", "command": "Open the jaws at the supported landing", "mode": "gripper",
              "gripper_target": "open", "entry_when": None, "maintain": [],
              "done_when": {"kind": "all", "conditions": free}, "done_hold_seconds": .25,
              "limits": {"max_decisions": 8}},
             move("withdraw", "Clear the cup vertically", withdraw, free, True)]
    if handle:
        tasks.insert(0, move("raise", "Lift clear before turning", poses[0], held, True))
        tasks.append(move("inspect", "Measure the released cup from above", poses[-1], free))
    plan = {"command": command, "goal_links": [route["goal"]], "focus_entity_ids": [name],
            "wrist_pickup_target": name if handle else None,
            "motion": {"kind": "staged_path", "frame_id": "world", "stop_when": None,
                       "segment_position_tolerance_m": MIN_ARRIVAL_POSITION_TOLERANCE_M,
                       "segment_orientation_tolerance_rad": MIN_ARRIVAL_ORIENTATION_TOLERANCE_RAD,
                       "max_deviation_m": .01},
            "subtasks": tasks, "completion": {"test": {"kind": "all", "conditions": [reached, *free]},
                                             "temporal": {"mode": "current", "hold_seconds": 0.}},
            "invariants": [{"kind": "fact_equals", "fact_ref": "safety.clear", "value": True}],
            "expected_effects": [{"metric_ref": name + ".position", "trend": "change"},
                                 {"metric_ref": "robot.gripper_aperture_m", "trend": "increase"}],
            "required_capabilities": ["cartesian_increment", "world_rotation_increment", "coupled_pose_increment",
                                      "frozen_reference", "short_path", "gripper_command"]}
    wire = {"plan": {"status": "waypoint", "waypoint": plan}}
    return parse_proposal(unwrap_reply(wire, sensor=True), spec, set())


def _wrist_margin(poses, geometry, name, supports):
    """Prefer the shoulder whose wrist and palm stay farther from neighbouring bodies."""
    exclude = {key for key, _ in supports} | {name}
    bounds = [g["bounds_world_m"] for k, g in geometry.items() if k not in exclude and "bounds_world_m" in g]
    if not bounds:
        return np.inf
    lo, hi = np.asarray(bounds).transpose(1, 0, 2)
    margin = np.inf
    for point in poses:
        p, r = np.asarray(point["position"]), np.asarray(point["orientation"])
        # Include the palm ends and the shaft up to the centre of joint seven.
        samples = p + np.array([[0., -.085, -.08], [0., .085, -.08], [0., 0., -.10],
                                [0., 0., -.155], [0., 0., -.2104]]) @ r.T
        nearest = np.clip(samples[:, None], lo, hi)
        gaps = np.linalg.norm(samples[:, None] - nearest, axis=2).min(axis=1)
        margin = min(margin, np.min(gaps - [.022, .022, .032, .038, .05]))
    return float(margin)


def _pickup_poses(route):
    rotation = Rotation.from_quat(route["quaternion_xyzw"]).as_matrix()
    prefix = [_pose(route[k], rotation) for k in
              ("transit_tcp_world_m", "entry_tcp_world_m", "pinch_tcp_world_m") if k in route]
    lifted = np.array(route.get("low_exit_tcp_world_m") or route["pinch_tcp_world_m"], dtype=float)
    if route.get("low_exit_tcp_world_m"):
        prefix.append(_pose(lifted, rotation))
    lifted[2] += route["test_lift_m"]
    return [*prefix, _pose(lifted, rotation)]


def screen_approaches(state, preview, staged=()):
    """Filter *before* the model sees route IDs. Do not change the scene or the raw measurement cache."""
    guidance = state["planning_guidance"]
    repairs = guidance.get("automatic_repairs", [])
    spec = state["task_spec"]
    if not callable(preview) or spec.get("tool", {}).get("geometry", {}).get("source") != "robolab_panda_gripper_open_target":
        return set()
    mugs = mug_goals(spec)
    if not mugs and not repairs:
        return set()
    geometry = state["observation"]["geometry"]
    supports = _supports(spec, geometry)
    values = _values(state["observation"].get("facts", {}), current=state["observation"])
    tcp, quat = values.get("robot.tcp_position"), values.get("robot.tcp_orientation")
    start = _pose(tcp, Rotation.from_quat(quat).as_matrix()) if tcp and quat else None
    checked_targets = set()

    def screened(name, planning):
        options = planning.get("ranked_local_approaches", [])
        recheck = any(r["kind"] == "change_approach" and r.get("target") in (None, name) for r in repairs)
        if not options or (name not in mugs and not recheck):
            return planning
        ranked, accepted = [], []
        for option in options:
            if name in mugs and (option.get("contact") == "mug_handle" or option.get("rolled_lip")):
                checked_targets.add(name)
            if not option.get("open_path_checked"):
                continue
            if name in staged and option.get("contact") != "mug_rim":
                continue
            prefix = _pickup_poses(option)
            margin = _wrist_margin(prefix, geometry, name, supports) if option.get("rolled_lip") else 0.
            if margin < 0:
                continue
            ranked.append((margin, prefix, option))
        ranked.sort(key=lambda item: item[0], reverse=True)
        for margin, prefix, option in ranked:
            joint_margin = np.inf

            def inspect(path):
                nonlocal joint_margin
                result = preview(path)
                if isinstance(result, dict):
                    joint_margin = result.get("minimum_joint_margin_rad", np.inf)
                return result

            if option.get("contact") == "mug_handle" or option.get("rolled_lip"):
                last = prefix[-1]
                future = _landing_path(name, option, np.array(last["position"]), np.array(last["orientation"]),
                                       inspect, geometry, supports, prefix=prefix, start=start)
                if not future:
                    continue
            elif mug_path_conflict(inspect, prefix):
                continue
            accepted.append((joint_margin >= .035, option))
            if sum(safe for safe, _ in accepted) >= 3:
                break
        accepted.sort(key=lambda pair: pair[0], reverse=True)
        return {**planning, "ranked_local_approaches": [opt for _, opt in accepted]}

    if options := guidance.get("pickup_options"):
        guidance["pickup_options"] = {name: screened(name, group) for name, group in options.items()}
    if wrist := guidance.get("wrist_pickup_surface"):
        if "pickup_planning" in wrist:
            guidance["wrist_pickup_surface"] = {**wrist, "pickup_planning":
                screened(wrist["target"], wrist["pickup_planning"])}
    feedback = state.get("feedback") or {}
    if measured := feedback.get("surface_measurement"):
        if "pickup_planning" in measured:
            state["feedback"] = {**feedback, "surface_measurement": {**measured, "pickup_planning":
                screened(requested_pickup_name(state), measured["pickup_planning"])}}
    return checked_targets


class MugTransfer:
    """A handle pickup authorizes one side landing. The next pickup needs a new rim measurement."""

    def __init__(self):
        self.held = None
        self.pending = False
        self.staged = set()
        self.checked_targets = set()

    def screen(self, state, preview):
        guidance = state["planning_guidance"]
        wrist = guidance.get("wrist_pickup_surface") or {}
        name = wrist.get("target")
        capture = state["observation"].get("sensor_capture_sha256")
        # A cup can roll back onto its mouth. Only a new measured, filled base
        # with a radial handle can supersede a previous side placement.
        if (name in self.staged and capture and wrist.get("capture_sha256") == capture
                and wrist.get("status") == "measured" and any(
                    opt.get("contact") == "mug_handle"
                    for opt in wrist.get("pickup_planning", {}).get("ranked_local_approaches", ()))):
            self.staged.remove(name)
        if self.staged:
            guidance["mugs_requiring_fresh_rim"] = sorted(self.staged)
        self.checked_targets = screen_approaches(state, preview, self.staged)

    def interrupted(self, active, selected, observation):
        """An interrupted lift can still leave the handle firmly between the pads."""
        if not selected or selected[1].get("contact") != "mug_handle":
            return
        closed = any(t.gripper_target == "close" and active.subtask_states[t.id] in {"running", "completed"}
                     for t in active.plan.subtasks)
        low, high = selected[1]["held_gap_m"]
        if (closed and fact(observation, "robot.gripper_command") == "closed"
                and low <= (fact(observation, "robot.gripper_aperture_m") or 0.) <= high):
            self.held = selected[:2]
            self.pending = False

    def completed(self, selected):
        if selected:
            name, route, _ = selected
            if route.get("contact") == "mug_handle" or route.get("rolled_lip"):
                self.held = (name, route)
                self.pending = True

    def update(self, observation):
        if self.held and fact(observation, "robot.gripper_command") == "open":
            name, route = self.held
            if route["contact"] == "mug_handle":
                self.staged.add(name)
            self.held = None
            self.pending = False

    def continuation(self, spec, current, preview):
        if not self.held:
            return
        name, route = self.held
        low, high = route["held_gap_m"]
        if (fact(current, "robot.gripper_command") != "closed"
                or not low <= (fact(current, "robot.gripper_aperture_m") or 0.) <= high
                or fact(current, "safety.clear") is not True):
            return
        position = np.array(fact(current, "robot.tcp_position"))
        rotation = Rotation.from_quat(fact(current, "robot.tcp_orientation")).as_matrix()
        observed = fact(current, name + ".visible_min_z_m")
        if (fact(current, name + ".motion_coupled") is not True
                and (observed is None or observed < route["support_z_m"] + .01)):
            return
        geometry = current["geometry"]
        supports = _supports(spec.model_dump(), geometry)
        poses = _landing_path(name, route, position, rotation, preview, geometry, supports)
        if poses:
            return transfer_answer(spec, name, route, poses)

    def guard(self, candidate, selected):
        if self.held and self.held[1]["contact"] == "mug_handle":
            # A partial turn followed by another WP can exceed the limit cumulatively.
            # Use a world reference, independent of the number of waypoints.
            for pose in candidate.poses:
                if pose["orientation_constrained"] and np.asarray(pose["orientation"])[2, 2] > 0.:
                    raise MotionRejected("Set the handle-held cup on its side before turning it upright. "
                                         "Release with support, withdraw and take a fresh rim measurement.",
                                         details={"kind": "mug_joint_reach", "reason": "handle_turn_past_side",
                                                  "target": self.held[0], "no_motion_applied": True})
        if self.held:
            # A replan after a partial transfer must not skip the supported descent.
            name, route = self.held
            offset = (route["body_radius_m"] + route["handle_reach_m"]
                      if route["contact"] == "mug_handle" else route["body_height_m"] + .009)
            position = np.asarray(candidate.start_pose["position"])
            index = 0
            for task in candidate.plan.subtasks:
                if task.gripper_target == "open":
                    if position[2] > route["support_z_m"] + offset + MIN_ARRIVAL_POSITION_TOLERANCE_M:
                        raise MotionRejected("Lower the held mug onto the support before releasing.",
                                             details={"kind": "mug_landing", "reason": "release_above_support",
                                                      "target": name, "no_motion_applied": True})
                    break
                while task.end_pose_index is not None and index <= task.end_pose_index:
                    pose = candidate.poses[index]
                    basis = np.asarray(pose["position_basis"])[:, pose["position_mask"]]
                    position = position + basis @ (basis.T @ (pose["position"] - position))
                    index += 1
        target = candidate.pickup_target
        if target is None and (self.staged or self.checked_targets) and any(
                t.gripper_target == "close" for t in candidate.plan.subtasks):
            affected = (self.staged | self.checked_targets).intersection(candidate.plan.focus_entity_ids)
            if len(affected) == 1:
                target, = affected
        if target in self.staged and not (
                selected and selected[0] == target and selected[1].get("contact") == "mug_rim"):
            raise MotionRejected("This staged mug requires a current, reachable rim route. "
                                 "Remeasure the opening before closing.",
                                 details={"kind": "wrist_measurement_required",
                                          "target": target, "no_motion_applied": True})
        if target in self.checked_targets and (not selected or selected[0] != target):
            raise MotionRejected("Use a measured mug route with a reachable landing or take another view.",
                                 details={"kind": "wrist_measurement_required", "target": target,
                                          "no_motion_applied": True})
