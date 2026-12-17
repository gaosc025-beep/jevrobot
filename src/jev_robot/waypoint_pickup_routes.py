"""Request-local choices for measured open-hand approaches and short test lifts."""

from __future__ import annotations

import json
from collections import defaultdict
from hashlib import sha256

import numpy as np
from scipy.spatial.transform import Rotation

from jev_robot.waypoint_conditions import evaluate, fact
from jev_robot.waypoint_context import compact_checked_pickup, requested_pickup_name
from jev_robot.waypoint_schema import (
    ARM_SELECTION,
    MIN_ARRIVAL_ORIENTATION_TOLERANCE_RAD,
    MIN_ARRIVAL_POSITION_TOLERANCE_M,
)
from jev_robot.waypoint_sensor_pickup import TEST_LIFT_M
from jev_robot.waypoint_sensor_mug import mug_goals, mug_held_gap
from jev_robot.waypoint_sensor_placement import sorting_relations
from jev_robot.waypoint_sensor_tool import pickup_segments, pinch_inside_measurement
from jev_robot.waypoint_task import container_placement_relations

_PICKUP_CAPABILITIES = [
    "cartesian_increment",
    "world_rotation_increment",
    "coupled_pose_increment",
    "frozen_reference",
    "short_path",
    "gripper_command",
]


def _missed_aperture_minimum(conditions, observation):
    """Only mandatory lower bounds establish a too-small aperture."""
    for test in conditions:
        if test.kind == "all":
            yield from _missed_aperture_minimum(test.conditions, observation)
        elif (test.kind == "metric_compare" and test.metric_ref == "robot.gripper_aperture_m"
              and test.op in {"ge", "gt"} and evaluate(test, observation) is False):
            yield test.value


class PickupRecovery:
    """Remember failed approaches, never a reusable mask, route or clearance verdict."""

    def __init__(self):
        self.failed = []
        self.pending_lift = None

    def clear(self, target=None):
        if self.pending_lift and target in (None, self.pending_lift[2]["target"]):
            self.pending_lift = None
        if target is None:
            self.failed.clear()
        else:
            self.failed = [row for row in self.failed if row[2].get("target") != target]

    @staticmethod
    def _approach(active, details, geometry):
        item = {
            key: details[key] for key in ("target", "kind", "pose_index", "part", "surface_world_m") if key in details
        }
        segments = list(pickup_segments(active, 0.0, 0.0))
        if segments:
            pinch = segments[-1]
            item.update(
                entry_m=pinch.start.round(4).tolist(),
                pinch_m=pinch.end.round(4).tolist(),
                xyzw=Rotation.from_matrix(pinch.desired).as_quat().round(5).tolist(),
            )
            if item.get("pose_index", pinch.pose_index) < pinch.pose_index:
                item["phase"] = "transit"
            if len(segments) > 2:
                item["transit_m"] = segments[-2].start.round(4).tolist()
        shape = (geometry or {}).get(item.get("target"), {})
        if item.get("kind") == "pickup_aperture_below_minimum" and "wrist_bounds_world_m" in shape:
            item["measurement_camera"] = "wrist"
            bounds = shape["wrist_bounds_world_m"]
        else:
            bounds = shape.get("bounds_world_m")
        if bounds is not None:
            bounds = np.array(bounds, copy=True)
        return bounds, item

    def record(self, capture, active, details, geometry=None):
        if not capture or details.get("kind") not in {
            "pickup_descent_conflict", "wrist_measurement_required", "no_local_motion_progress", "mug_joint_reach"
        }:
            return
        bounds, item = self._approach(active, details, geometry)
        self.failed = [*self.failed[-5:], (capture, bounds, item)]

    def interrupted_pickup(self, active, reason, details, observation, geometry):
        """Remember a measured shortfall at close or test lift, even after the open sweep was discarded."""
        pending, self.pending_lift = self.pending_lift, None
        capture = observation.get("sensor_capture_sha256")
        tasks = active.plan.subtasks
        if (not capture or reason not in {"local_guard_failed", "jev_requested_replan"}
                or fact(observation, "robot.gripper_command") != "closed"
                or active.frame_id != "world" or tasks[-1].mode != "translate" or "z" not in tasks[-1].axes):
            return
        gap = fact(observation, "robot.gripper_aperture_m")
        if gap is None or not np.isfinite(gap):
            return
        lift = tasks[-1]
        if (active.pickup_target and active.plan.staged_path and len(tasks) >= 3
                and tasks[-2].gripper_target == "close" and active.physics_seconds[tasks[-2].id] > 0):
            bounds, item = self._approach(active, {
                "target": active.pickup_target, "kind": "pickup_aperture_below_minimum",
            }, geometry)
        elif (pending and active.revision == pending[0] + 1 and len(tasks) == 1
              and pending[2]["target"] in active.plan.focus_entity_ids and lift.axes == ["z"]):
            # Planning may have stopped between a verified close and its trial lift.
            _, bounds, item = pending
        else:
            return
        if "pinch_m" not in item or active.poses[-1]["position"][2] <= item["pinch_m"][2]:
            return
        if reason == "local_guard_failed" and details.get("subtask") == lift.id:
            phase, tests = "lift", lift.maintain
        elif reason == "jev_requested_replan" and len(tasks) > 1 and not active.physics_seconds[lift.id]:
            grip = tasks[-2]
            if active.subtask_states[grip.id] == "completed" and evaluate(grip.done_when, observation, active) is True:
                self.pending_lift = active.revision, bounds, item
                return
            phase, tests = "close", [grip.done_when]
        else:
            return
        minimum = max(_missed_aperture_minimum(tests, observation), default=None)
        if minimum is None:
            return
        item.update(phase=phase, minimum_m=minimum, aperture_m=round(gap, 4))
        self.failed = [*self.failed[-5:], (capture, bounds, item)]

    def guidance(self, capture, geometry=None):
        current, previous, keep = [], [], []
        for row in self.failed:
            recorded, bounds, item = row
            if recorded == capture:
                current.append(item)
            elif capture and bounds is not None and geometry is not None:
                key = "wrist_bounds_world_m" if item.get("measurement_camera") == "wrist" else "bounds_world_m"
                now = geometry.get(item.get("target"), {}).get(key)
                if now is not None:
                    if np.max(np.abs(np.subtract(now, bounds))) > .015:
                        # The closing hand may hide part of a stationary target. Do not
                        # reuse this failure until a matching full view returns.
                        if (item["kind"] == "pickup_aperture_below_minimum"
                                and np.all(now[0] >= bounds[0] - .015) and np.all(now[1] <= bounds[1] + .015)):
                            keep.append(row)
                        continue  # The tracked object moved or its visible extent changed.
                    if item["kind"] != "wrist_measurement_required":
                        previous.append(item)
            keep.append(row)
        self.failed = keep
        if not current and not previous:
            return None
        latest = (current or previous)[-1].get("target")
        recent = [item for item in previous if item.get("target") == latest][-2:]
        repeated = bool(latest) and sum(item.get("target") == latest for item in current) >= 2
        return {
            "rejected_on_current_capture": current[-3:],
            **({"failed_on_earlier_views": recent} if recent else {}),
            "require_new_route": repeated,
            "next": "Prefer a checked route. Change the blocked part of the approach before retrying.",
        }


def _same_approach(item, option, *, previous):
    if item.get("kind") == "wrist_measurement_required" or not all(
        key in item for key in ("entry_m", "pinch_m", "xyzw")
    ):
        return False
    if item.get("kind") == "pickup_aperture_below_minimum":
        # A higher entry or swapping the pads leaves the same pinch. Keep
        # distinct insertion tilts, even when the closing axis hardly turns.
        before, after = Rotation.from_quat([item["xyzw"], option["quaternion_xyzw"]]).as_matrix()
        return (np.linalg.norm(np.subtract(item["pinch_m"], option["pinch_tcp_world_m"]))
                < 2 * MIN_ARRIVAL_POSITION_TOLERANCE_M
                and abs(before[:, 1] @ after[:, 1]) > np.cos(np.deg2rad(15.))
                and before[:, 2] @ after[:, 2] > np.cos(np.deg2rad(3.)))
    if item.get("phase") == "transit":
        # Moving the start or adding a high crossing can resolve a transit hit
        # without changing the final descent.
        if item.get("transit_m") != option.get("transit_tcp_world_m"):
            return False
        if previous and item.get("kind") not in {"no_local_motion_progress", "mug_joint_reach"}:
            return False
    close = .008 if item.get("kind") == "no_local_motion_progress" else .003
    return (np.linalg.norm(np.subtract(item["pinch_m"], option["pinch_tcp_world_m"])) < close
            and np.linalg.norm(np.subtract(item["entry_m"], option["entry_tcp_world_m"])) < close
            and abs(np.dot(item["xyzw"], option["quaternion_xyzw"])) > .9995)


def _placement_goals(spec, geometry, facts):
    goals = defaultdict(set)
    children = {goal["id"]: goal for goal in spec["goal_tree"].get("children", []) if "id" in goal}
    inside = {}
    for relation in container_placement_relations(spec):
        after = children[relation.goal_id].get("after", ())
        if facts.get(relation.completion_ref) is True or any(
            facts.get(children.get(parent, {}).get("fact_ref")) is not True for parent in after
        ):
            continue
        # A grouped goal can remain false after an individual deposit. Avoid
        # advertising a new pickup inside the destination; keep its raw evidence
        # available for the planner to assess a possible missed placement.
        container = geometry.get(relation.container, {}).get("bounds_world_m")
        payload = geometry.get(relation.payload, {}).get("bounds_world_m")
        if container and payload:
            low, high = np.asarray(container)
            center = np.mean(payload, axis=0)
            if np.all(center >= low) and np.all(center <= high):
                inside[relation.payload] = relation.container
                continue
        goals[relation.payload].add(relation.goal_id)
    return goals, inside


def _sorting_destination(state):
    """Only extend an exhausted independent sorting checklist, never an ordered task."""
    spec, observation = state["task_spec"], state["observation"]
    guidance = state.get("planning_guidance", {})
    evaluation = observation.get("evaluation", {})
    if (not guidance.get("sorting_inventory")
            or evaluation.get("official_evaluator_access") != "task_success_boolean_only"
            or evaluation.get("task_success") is not False):
        return None
    placements = sorting_relations(spec["goal_tree"]["children"], container_placement_relations(spec))
    if not placements or any(p.payload not in guidance.get("leave_in_place", {}) for p in placements):
        return None
    return observation.get("geometry", {}).get(placements[0].container, {}).get("bounds_world_m")


def _outside(bounds, destination):
    if bounds is None or destination is None:
        return False
    low, high = np.asarray(bounds)[:, :2]
    near, far = np.asarray(destination)[:, :2]
    margin = MIN_ARRIVAL_POSITION_TOLERANCE_M
    return bool(np.any((high + margin < near) | (low - margin > far)))


def sorting_pickup_targets(state):
    """Measured bodies that GPT may compare to the instruction, not new task facts."""
    destination = _sorting_destination(state)
    if destination is None:
        return None
    spec = state["task_spec"]
    geometry = state["observation"].get("geometry", {})
    assigned = {name for goal in spec["goal_tree"]["children"] for name in goal.get("entity_ids", ())}
    return frozenset(name for name, item in spec["entities"].items()
                     if name not in assigned and item.get("kind") == "rigid_body"
                     and item.get("interactive") and not item.get("parent_id")
                     and _outside(geometry.get(name, {}).get("bounds_world_m"), destination))


def _outside_wrist_surface(state, measurement):
    """Keep free descriptions local to one measured, unassigned wrist outline."""
    if (measurement.get("measurement_camera") != "wrist"
            or measurement.get("source") != "sam_mask_and_same_frame_depth"):
        return False
    shape = measurement.get("geometry", {})
    bounds = shape.get("bounds")
    if (not shape.get("mask_box_xyxy_pixels") or shape.get("depth_valid_ratio", 0.) < .9
            or not _outside(bounds, _sorting_destination(state))):
        return False
    center = np.mean(bounds, axis=0)
    for name in state["planning_guidance"].get("leave_in_place", {}):
        protected = state["observation"]["geometry"].get(name, {}).get("bounds_world_m")
        if protected is not None and np.all(center >= protected[0]) and np.all(center <= protected[1]):
            return False
    return True


def pickup_recovery_geometry(state):
    """Keep wrist bounds distinct from the fixed view, which can be occluded by the hand."""
    observation, feedback = state["observation"], state.get("feedback") or {}
    geometry = observation.get("geometry", {})
    wrist = state.get("planning_guidance", {}).get("wrist_pickup_surface")
    surface = wrist or feedback.get("surface_measurement") or {}
    name = surface.get("target") or requested_pickup_name(state)
    if (name and surface.get("status") == "measured"
            and surface.get("measurement_camera") == "wrist"
            and surface.get("capture_sha256") == observation.get("sensor_capture_sha256")
            and "bounds" in surface.get("geometry", {})):
        shape = {**geometry.get(name, {}), "wrist_bounds_world_m": surface["geometry"]["bounds"]}
        if name not in state["task_spec"]["entities"]:
            shape["bounds_world_m"] = surface["geometry"]["bounds"]
        return {**geometry, name: shape}
    return geometry


def _current_options(state, compact, capture):
    spec = state["task_spec"]
    guidance = compact.get("planning_guidance", {})
    options = {name: group for name, group in guidance.get("pickup_options", {}).items()
               if name in spec["entities"]}
    # Admission uses the requested box for this payload ahead of the track,
    # and the pending wrist measurement ahead of either. Use the same source.
    feedback = compact.get("feedback") or {}
    requested = feedback.get("surface_measurement") or {}
    name = requested_pickup_name(state)
    if (
        name and (name in spec["entities"] or _outside_wrist_surface(state, requested))
        and requested.get("status") == "measured"
        and requested.get("capture_sha256") == capture
    ):
        guidance.get("pickup_options", {}).pop(name, None)
        options[name] = requested.get("pickup_planning", {})
    if wrist := guidance.get("wrist_pickup_surface"):
        name = wrist["target"]
        if name not in spec["entities"]:
            if not _outside_wrist_surface(state, wrist):
                return {}
            options = {}  # A pending free description binds the next close to this outline.
            guidance.pop("pickup_options", None)
        options.pop(name, None)
        if (
            wrist.get("status") == "measured"
            and wrist.get("capture_sha256") == capture
            and wrist.get("measurement_camera") == "wrist"
        ):
            options[name] = wrist.get("pickup_planning", {})
    return options


def _route_choices(state, compact):
    """Offer current measured pickups with an open gripper and an eligible task goal."""
    spec = state["task_spec"]
    tool = spec.get("tool", {}).get("geometry", {})
    capture = state.get("observation", {}).get("sensor_capture_sha256")
    guidance = compact.get("planning_guidance", {})
    facts = compact.get("observation", {}).get("facts", {})
    gap = tool.get("full_open_inner_pad_gap_m")
    if (not capture or tool.get("source") != "robolab_panda_gripper_open_target" or not gap
            or ARM_SELECTION in spec["capabilities"] or spec.get("contact_profiles")
            or not set(_PICKUP_CAPABILITIES).issubset(spec["capabilities"]) or "plate_carry" in guidance):
        return {}
    options = _current_options(state, compact, capture)
    if recovery := guidance.get("pickup_recovery"):
        # A planner can copy numeric candidates even when the jaws still need
        # opening, or the task has no shortcut route. Filter those hints too.
        failed = recovery.get("rejected_on_current_capture", [])
        previous = recovery.get("failed_on_earlier_views", [])
        for name, group in options.items():
            if "ranked_local_approaches" in group:
                group["ranked_local_approaches"] = [
                    option for option in group["ranked_local_approaches"] if not any(
                        item.get("target") == name and _same_approach(item, option, previous=prior)
                        for prior, failures in ((False, failed), (True, previous)) for item in failures
                    )
                ]
    command = facts.get("robot.gripper_command")
    if (command not in {"open", "hold_position"} or facts.get("safety.clear") is not True
            or (facts.get("robot.gripper_aperture_m") or 0.0) < gap - 0.002):
        return {}
    goals, inside = _placement_goals(spec, state["observation"].get("geometry", {}), facts)
    mugs = mug_goals(spec)
    goal_refs = {child["id"]: child.get("fact_ref")
                 for child in spec["goal_tree"].get("children", ()) if "id" in child}
    outside = sorting_pickup_targets(state) or ()
    routes = {}
    wrist = state.get("planning_guidance", {}).get("wrist_pickup_surface") or {}
    for name, group in options.items():
        if name in inside and not goals[name]:
            group["center_inside_destination_bounds"] = inside[name]
            group.pop("ranked_local_approaches", None)
            continue
        anonymous = name not in spec["entities"]
        if name in guidance.get("leave_in_place", {}) or facts.get(name + ".motion_coupled") is True:
            continue
        if not anonymous and name + ".z_m" not in spec["metrics"]:
            continue
        mug = mugs.get(name)
        if mug:
            if (facts.get(mug.get("fact_ref")) is True
                    or (facts.get(name + ".visible") is not True and name != wrist.get("target"))
                    or any(facts.get(goal_refs.get(parent)) is not True for parent in mug.get("after", ()))):
                continue
            goal = mug["id"]
        elif command != "open":
            continue
        elif len(goals[name]) == 1:
            (goal,) = goals[name]
        elif anonymous or (name in outside and facts.get(name + ".visible") is True):
            goal = spec["goal_tree"]["id"]
        else:
            continue
        candidates = []
        for option in group.get("ranked_local_approaches", ()):
            if len(candidates) == 2:
                break
            if (name == wrist.get("target") and "measured_description" in wrist
                    and not pinch_inside_measurement(option["pinch_tcp_world_m"],
                        Rotation.from_quat(option["quaternion_xyzw"]).as_matrix(), tool, wrist)):
                continue
            if not option.get("open_path_checked") or option.get("test_lift_m") != TEST_LIFT_M:
                candidates.append(option)
                continue
            if mug:
                held = mug_held_gap(option)
                if held is None:
                    continue
            else:
                span = option["visible_span_m"]
                held = [round(max(.02, .6 * span), 4), round(min(gap - .005, span + .012), 4)]
            route = {**option, "goal": goal, "held_gap_m": held}
            if command == "hold_position":
                route["open_before_approach"] = True
            # A new segmentation can replace a route even on the same frame.
            identity = json.dumps([capture, name, route], sort_keys=True, allow_nan=False).encode()
            if anonymous:
                route["wrist_outline_only"] = True
            route["route_id"] = f"{'wrist' if anonymous else name}/{sha256(identity).hexdigest()[:8]}"
            candidates.append(route)
            routes[route["route_id"]] = (name, route, gap)
        if "ranked_local_approaches" in group:
            group["ranked_local_approaches"] = candidates
    return routes


def measured_rim_choice(state, staged):
    """Continue a staged turnover only with an eligible new measurement of that very cup."""
    from jev_robot.waypoint_context import planner_context

    wrist = state["planning_guidance"].get("wrist_pickup_surface") or {}
    name = wrist.get("target")
    if name not in staged or wrist.get("status") != "measured":
        return
    routes = _route_choices(state, planner_context(state))
    for identifier, selected in routes.items():
        if selected[0] == name and selected[1].get("contact") == "mug_rim":
            choice = {"plan": {"status": "pickup", "route_id": identifier,
                               "command": "Regrasp the staged mug by the newly measured rim and test lift"}}
            return expand_pickup_choice(choice, routes), selected


def offer_pickup_routes(state, compact, schema):
    """Specialize the reply before generation. Never turn an arbitrary failed plan into a different move."""
    routes = _route_choices(state, compact)
    (field,) = schema["required"]
    if routes:
        props = {
            "status": {"type": "string", "enum": ["pickup"]},
            "route_id": {"type": "string", "enum": list(routes)},
            "command": {"type": "string", "minLength": 1, "maxLength": 180},
        }
        schema["properties"][field]["anyOf"].append(
            {
                "type": "object",
                "additionalProperties": False,
                "properties": props,
                "required": list(props),
                "description": "Select one matching route exactly. Approach open, verify held_gap_m for 0.2 s, "
                "withdraw if low_exit is present, lift 0.06 m and reassess. No carry or release.",
            }
        )
    guidance = compact.get("planning_guidance", {})
    recovery = guidance.get("pickup_recovery", {})
    rejected = recovery.get("rejected_on_current_capture") or recovery.get("failed_on_earlier_views", [])
    failed_target = rejected[-1].get("target") if rejected else None
    selected = (guidance.get("wrist_pickup_surface") or {}).get("target") or requested_pickup_name(state)
    offered = {target for target, _, _ in routes.values()}
    if offered:
        compact_checked_pickup(compact, offered)
    alternative = failed_target in offered
    if recovery:
        guidance["pickup_recovery"] = {
            **recovery,
            "require_new_route": alternative,
            "next": ("Use status=pickup for the matching target. Do not repeat the failed approach."
                     if alternative else "Use a different clear approach or another target. "
                     "Only move to inspect a specific missing surface."),
        }
    if inventory := guidance.get("sorting_inventory"):
        inventory = dict(inventory)
        guidance["sorting_inventory"] = inventory
        if routes:
            inventory["outside_pickup_candidates"] = list(dict.fromkeys(name for name, _, _ in routes.values()))
            inventory["next_objective"] = (
                "Check outside candidates against the instruction in both images. For a match select its "
                "route_id now. A route checks geometry only. It does not establish identity or task relevance.")
            cue = inventory.get("wrist_search", {})
            if selected in offered or alternative or "wrist_fragment_xyxy_pixels" not in cue:
                inventory.pop("wrist_search", None)
    # A route for one cup must not disable independent actions on other
    # kinds of objects in mixed tasks.
    mugs_only = False
    if any(route.get("contact") in {"mug_rim", "mug_handle"} for _, route, _ in routes.values()):
        spec = state["task_spec"]
        mug_ids = {goal["id"] for goal in mug_goals(spec).values()}
        mugs_only = all(goal.get("id") in mug_ids for goal in spec["goal_tree"]["children"])
    if selected in offered or alternative or mugs_only:
        # There is a checked alternative for the selected object. Without
        # one, forbidding *all* other closes forces a pointless view loop.
        for name, definition in schema["$defs"].items():
            if name.endswith("GripperSubtask"):
                definition["properties"]["gripper_target"] = {"type": "string", "enum": ["open"]}
    return routes


def expand_pickup_choice(reply, routes):
    """Compile an explicit choice to the existing stage wire format, before all normal checks."""
    if not isinstance(reply, dict) or reply.keys() not in ({"plan"}, {"answer"}):
        return reply
    choice = next(iter(reply.values()))
    if not isinstance(choice, dict) or choice.get("status") != "pickup":
        return reply
    if (
        choice.keys() != {"status", "route_id", "command"}
        or not isinstance(choice["route_id"], str)
        or choice["route_id"] not in routes
        or not isinstance(choice["command"], str)
        or not 1 <= len(choice["command"]) <= 180
    ):
        raise ValueError("Choose an offered pickup route from this request without modification")
    name, route, gap = routes[choice["route_id"]]
    lower, upper = route["held_gap_m"]
    position = route["pinch_tcp_world_m"]
    exit_point = route.get("low_exit_tcp_world_m")
    lifted = [*(exit_point or position)[:2], position[2] + route["test_lift_m"]]
    anonymous = route.get("wrist_outline_only", False)
    approach = [route[key] for key in ("transit_tcp_world_m", "entry_tcp_world_m") if key in route]
    reached = {
        "kind": "pose_reached",
        "position_tolerance_m": MIN_ARRIVAL_POSITION_TOLERANCE_M,
        "orientation_tolerance_rad": MIN_ARRIVAL_ORIENTATION_TOLERANCE_RAD,
    }

    def aperture(op, value):
        return {
            "kind": "metric_compare",
            "metric_ref": "robot.gripper_aperture_m",
            "op": op,
            "value": value,
            "unit": "m",
        }

    def commanded(value):
        return {"kind": "fact_equals", "fact_ref": "robot.gripper_command", "value": value}

    opened = [commanded("open"), aperture("ge", gap - 0.005)]
    held = [commanded("closed"), aperture("ge", lower), aperture("le", upper)]

    def move(identifier, command, points, axes, guards):
        return {
            "id": identifier,
            "command": command,
            "mode": "pose" if "rx" in axes else "translate",
            "axes": axes,
            "entry_when": guards[0],
            "maintain": guards,
            "done_when": reached,
            "done_hold_seconds": 0.0,
            "limits": {"max_decisions": 20},
            "poses": [{"position": point, "orientation": route["quaternion_xyzw"]} for point in points],
        }

    waypoint = {
        "command": choice["command"],
        "goal_links": [route["goal"]],
        "focus_entity_ids": ["robot" if anonymous else name],
        "motion": {
            "kind": "staged_path",
            "frame_id": "world",
            "segment_position_tolerance_m": MIN_ARRIVAL_POSITION_TOLERANCE_M,
            "segment_orientation_tolerance_rad": MIN_ARRIVAL_ORIENTATION_TOLERANCE_RAD,
            "max_deviation_m": 0.01,
            "stop_when": None,
        },
        "subtasks": [
            move("align", "Align open pads above the target", approach, ["x", "y", "z", "rx", "ry", "rz"], opened),
            move("descend", "Follow the measured approach to the pinch", [position], ["x", "y", "z"], opened),
            {
                "id": "grip",
                "command": "Close and verify aperture",
                "mode": "gripper",
                "gripper_target": "close",
                "entry_when": None,
                "maintain": [],
                "done_when": {"kind": "all", "conditions": held},
                "done_hold_seconds": 0.2,
                "limits": {"max_decisions": 8},
            },
            move("lift", "Test lift vertically with the jaws closed", [lifted], ["z"], held),
        ],
        "completion": {
            "test": {"kind": "all", "conditions": [reached, *held]},
            "temporal": {"mode": "current", "hold_seconds": 0.0},
        },
        "invariants": [{"kind": "fact_equals", "fact_ref": "safety.clear", "value": True}],
        "expected_effects": [
            ({"metric_ref": "robot.tcp_position", "trend": "change"} if anonymous
             else {"metric_ref": name + ".z_m", "trend": "increase"}),
            {"metric_ref": "robot.gripper_aperture_m", "trend": "decrease"},
        ],
        "required_capabilities": _PICKUP_CAPABILITIES,
    }
    if exit_point:
        waypoint["subtasks"].insert(-1, move(
            "withdraw", "Clear the rim at the pinch height", [exit_point], ["x", "y"], held))
    if route.get("open_before_approach"):
        waypoint["subtasks"].insert(0, {
            "id": "open", "command": "Confirm the open jaws before alignment",
            "mode": "gripper", "gripper_target": "open", "entry_when": None, "maintain": [],
            "done_when": {"kind": "all", "conditions": opened},
            "done_hold_seconds": 0., "limits": {"max_decisions": 8},
        })
    return {"plan": {"status": "waypoint", "waypoint": waypoint}}
