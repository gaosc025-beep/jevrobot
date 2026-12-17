"""Pre-generation choices for sorting and recovery across wrist views."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
from test_waypoint_pickup_clearance import long_face_scene
from test_waypoint_pickup_routes import placement
from test_waypoint_sorting import setup_views

from jev_robot.waypoint_context import (
    observation_context,
    planner_context,
    planning_guidance,
    requested_pickup_name,
)
from jev_robot.waypoint_control import ActiveWaypoint, validate_answer
from jev_robot.waypoint_controller import admit_sensor_pickup
from jev_robot.waypoint_pickup_routes import (
    PickupRecovery,
    expand_pickup_choice,
    offer_pickup_routes,
    pickup_recovery_geometry,
    sorting_pickup_targets,
)
from jev_robot.waypoint_planner import planner_output_schema
from jev_robot.waypoint_reply import parse_proposal, unwrap_reply
from jev_robot.waypoint_rgbd import RGBDWaypointAdapter
from jev_robot.waypoint_sensors import SensorWaypointRobot
from jev_robot.waypoint_task import Metric


def sorting_state():
    spec, current, state = placement()
    spec.entities["placed"] = spec.entities["cup"].model_copy(update={"id": "placed"})
    spec.goal_tree["children"][0]["entity_ids"][0] = "placed"
    spec.metrics["cup.visible"] = Metric(entity_id="cup", unit="1", source="camera", kind="bool")
    current["facts"]["cup.visible"] = dict(current["facts"]["safety.clear"], value=True)
    current["task_spec_hash"] = spec.fingerprint
    current["evaluation"]["official_evaluator_access"] = "task_success_boolean_only"
    current["geometry"]["shelf"] = {"bounds_world_m": [[.2, -.1, 0], [.4, .1, .12]]}
    current["geometry"]["distractor"] = {
        "bounds_world_m": [[.22, -.03, 0], [.28, .03, .06]],
        "surface_samples_world_m": [[.22, 0., .04], [.28, .01, .02]],
    }
    state.update(task_spec=spec.model_dump(), task_spec_hash=spec.fingerprint,
                 observation=observation_context(current, spec))
    guidance = state["planning_guidance"]
    del guidance["wrist_pickup_surface"]
    guidance.update(leave_in_place={"placed": "deposited", "distractor": "deposited"},
                    sorting_inventory={"wrist_search": {"evidence": "possible_blind_area_behind_container"}},
                    measurements_remaining=0)
    return spec, current, state


def choices(state):
    compact, schema = planner_context(state), planner_output_schema(state)
    return offer_pickup_routes(state, compact, schema), compact, schema


def activate(routes, spec, current):
    identifier, = routes
    raw = expand_pickup_choice({"plan": {"status": "pickup", "route_id": identifier,
                                          "command": "Test the matching item"}}, routes)
    proposal = parse_proposal(unwrap_reply(raw, sensor=True), spec, set())
    validate_answer(proposal, spec)
    return ActiveWaypoint.activate(proposal, spec, current, 1)


def test_registered_outside_item_uses_root_goal_without_more_measurements():
    spec, current, state = sorting_state()
    original = deepcopy(state)
    assert sorting_pickup_targets(state) == {"cup"}
    routes, compact, schema = choices(state)
    active = activate(routes, spec, current)
    assert active.plan.focus_entity_ids == ["cup"] and active.plan.goal_links == ["root"]
    assert active.plan.expected_effects[0].metric_ref == "cup.z_m"
    inventory = compact["planning_guidance"]["sorting_inventory"]
    assert inventory["outside_pickup_candidates"] == ["cup"]
    assert "wrist_search" not in inventory
    assert "wrist_pickup_target" not in schema["$defs"]["MotionWaypoint"]["properties"]
    assert "surface_samples_world_m" not in compact["scene_geometry"]["distractor"]
    assert "bounds_world_m" in compact["scene_geometry"]["distractor"]
    assert original == state


def test_checked_grasp_omits_only_placement_hints_for_protected_items():
    _, _, state = sorting_state()
    centers = [{"payload_id": "placed"}, {"payload_id": "cup"}]
    state["planning_guidance"]["placement_centers_world"] = centers
    routes, compact, _ = choices(state)
    assert routes and compact["planning_guidance"]["placement_centers_world"] == [{"payload_id": "cup"}]
    assert state["planning_guidance"]["placement_centers_world"] == [{"payload_id": "placed"}, {"payload_id": "cup"}]
    centers.pop()
    assert "placement_centers_world" not in choices(state)[1]["planning_guidance"]


def test_outside_route_from_fixed_depth_through_sensor_wrapper_and_admission():
    spec, current, state = sorting_state()
    start, surface, views = long_face_scene()
    face, _, mask = views["fixed"]
    environment = views["wrist"][0].reshape(-1, 3)
    width = mask.shape[1]
    environment = np.pad(environment, ((0, -len(environment) % width), (0, 0)),
                         constant_values=np.nan).reshape(-1, width, 3)
    adapter = RGBDWaypointAdapter(read_camera=None, motion=None)
    robot = SensorWaypointRobot(adapter)
    adapter.spec = spec
    adapter.scene = SimpleNamespace(
        entities=[SimpleNamespace(id="cup", measurement_role="body"),
                  SimpleNamespace(id="table", measurement_role="support_surface")],
        goals=[SimpleNamespace(entity_ids=["placed"], after=[])],
    )
    adapter.frame_digest = adapter.geometry_digest = current["sensor_capture_sha256"]
    adapter.capture_robot_state = start
    adapter.surfaces = {"cup": surface, "table": {"position": [0., 0., .003]}}
    adapter.tracker.cloud = np.concatenate((face, environment))
    adapter.tracker.masks["cup"] = np.pad(mask, ((0, len(environment)), (0, 0)))
    adapter.frame = {"robot_self_mask": np.zeros_like(adapter.tracker.masks["cup"])}
    current["geometry"]["cup"] = {"bounds_world_m": surface["bounds"]}
    current["facts"]["robot.tcp_position"]["value"] = start["eef_position"]
    current["facts"]["robot.tcp_orientation"]["value"] = start["eef_quaternion_xyzw"]
    state["observation"] = observation_context(current, spec)
    assert robot.waypoint_pickup_planning() == {}
    targets = sorting_pickup_targets(state)
    options = robot.waypoint_pickup_planning(sorting_targets=targets)
    assert options is robot.waypoint_pickup_planning(sorting_targets=targets)
    assert options["cup"]["contact_measurement_camera"] == "fixed"
    state["planning_guidance"]["pickup_options"] = options
    routes, _, _ = choices(state)
    assert routes
    for identifier, route in routes.items():
        active = activate({identifier: route}, spec, current)
        admit_sensor_pickup(adapter, active, spec, state, adapter.frame_digest)
        assert active.pickup_target == "cup" and "fixed" in active.pickup_obstacles
    assert robot.waypoint_pickup_planning() == {}
    adapter.tracker.temporary_occlusions["cup"] = {}
    assert not robot.waypoint_pickup_planning(sorting_targets=targets)


@pytest.mark.parametrize("case", ["ordered", "unfinished", "inside", "hidden", "unknown_result", "child", "closed"])
def test_no_root_pickup_outside_verified_sorting_scope(case):
    _, _, state = sorting_state()
    obs, spec = state["observation"], state["task_spec"]
    if case == "ordered":
        spec["goal_tree"]["children"][1]["after"] = ["goal"]
    elif case == "unfinished":
        del state["planning_guidance"]["leave_in_place"]["placed"]
    elif case == "inside":
        obs["geometry"]["cup"] = obs["geometry"]["shelf"]
    elif case == "hidden":
        obs["facts"]["values"]["cup.visible"]["value"] = False
    elif case == "unknown_result":
        obs["evaluation"]["task_success"] = None
    elif case == "child":
        spec["entities"]["cup"]["parent_id"] = "shelf"
    else:
        obs["facts"]["values"]["robot.gripper_command"]["value"] = "closed"
    assert not choices(state)[0]


def wrist_state():
    spec, current, state = sorting_state()
    guidance = state["planning_guidance"]
    option = guidance.pop("pickup_options")["cup"]
    option["ranked_local_approaches"][0]["low_exit_tcp_world_m"] = [.02, -.03, .04]
    guidance["wrist_pickup_surface"] = {
        "target": "dark oval", "status": "measured", "capture_sha256": "abcdef1",
        "measurement_camera": "wrist", "source": "sam_mask_and_same_frame_depth",
        "geometry": {"bounds": current["geometry"]["cup"]["bounds_world_m"],
                     "mask_box_xyxy_pixels": [10, 12, 50, 66], "depth_valid_ratio": .99},
        "pickup_planning": option,
    }
    return spec, current, state


def test_free_wrist_choice_expands_to_guarded_low_exit_and_cannot_create_an_entity():
    spec, current, state = wrist_state()
    routes, _, schema = choices(state)
    assert next(iter(routes)).startswith("wrist/")
    assert schema["$defs"]["GripperSubtask"]["properties"]["gripper_target"]["enum"] == ["open"]
    active = activate(routes, spec, current)
    assert active.plan.focus_entity_ids == ["robot"] and active.plan.goal_links == ["root"]
    assert all(effect.metric_ref.startswith("robot.") for effect in active.plan.expected_effects)
    assert [task.id for task in active.plan.subtasks] == ["align", "descend", "grip", "withdraw", "lift"]
    withdraw, lift = active.plan.subtasks[-2:]
    assert withdraw.axes == ["x", "y"] and lift.axes == ["z"]
    assert len(withdraw.maintain) == 3 and withdraw.maintain == lift.maintain
    assert np.allclose(active.poses[-2]["position"], [.02, -.03, .04])
    assert np.allclose(active.poses[-1]["position"], [.02, -.03, .10])
    seen = []
    robot = SimpleNamespace(pickup_descent_conflict=lambda plan, surface: seen.append(surface["target"]))
    admit_sensor_pickup(robot, active, spec, state, "abcdef1")
    assert seen == ["dark oval"]


@pytest.mark.parametrize("case", ["stale", "unknown", "over_bin", "over_deposit", "poor_depth", "not_wrist"])
def test_free_wrist_route_needs_its_own_current_outside_mask(case):
    _, _, state = wrist_state()
    wrist = state["planning_guidance"]["wrist_pickup_surface"]
    if case == "stale":
        wrist["capture_sha256"] = "old"
    elif case == "unknown":
        wrist["status"] = "unresolved_mask"
    elif case == "over_bin":
        wrist["geometry"]["bounds"] = state["observation"]["geometry"]["shelf"]["bounds_world_m"]
    elif case == "over_deposit":
        state["observation"]["geometry"]["placed"] = {"bounds_world_m": wrist["geometry"]["bounds"]}
    elif case == "poor_depth":
        wrist["geometry"]["depth_valid_ratio"] = .4
    else:
        wrist["measurement_camera"] = "fixed"
    assert not choices(state)[0]


def test_explicit_box_description_requires_named_unique_overlapping_body():
    _, _, state = sorting_state()
    geometry = state["observation"]["geometry"]
    description = "cup, long dark body"
    state["feedback"] = {"request": {"description": description},
                         "surface_measurement": {"geometry": {"bounds": geometry["cup"]["bounds_world_m"]}}}
    assert requested_pickup_name(state) == "cup"
    geometry["placed"] = geometry["cup"]
    assert requested_pickup_name(state) == description
    geometry["cup"] = geometry["shelf"]
    assert requested_pickup_name(state) == description


def test_repeated_failed_pickup_does_not_force_an_observation_without_an_alternative():
    spec, current, state = sorting_state()
    active = activate(choices(state)[0], spec, current)
    recovery = PickupRecovery()
    for _ in range(2):
        recovery.record("abcdef1", active, {"kind": "pickup_descent_conflict", "target": "cup",
                                            "pose_index": 1}, current["geometry"])
    state["planning_guidance"]["pickup_recovery"] = recovery.guidance("abcdef1")
    routes, context, schema = choices(state)
    assert not routes
    assert not context["planning_guidance"]["pickup_recovery"]["require_new_route"]
    assert "close" in schema["$defs"]["GripperSubtask"]["properties"]["gripper_target"]["enum"]


def test_recovery_filters_before_limiting_the_number_of_advertised_routes():
    spec, current, state = sorting_state()
    active = activate(choices(state)[0], spec, current)
    recovery = PickupRecovery()
    recovery.record("abcdef1", active, {"kind": "pickup_descent_conflict", "target": "cup",
                                        "pose_index": 1}, current["geometry"])
    guidance = state["planning_guidance"]
    guidance["pickup_recovery"] = recovery.guidance("abcdef1")
    options = guidance["pickup_options"]["cup"]["ranked_local_approaches"]
    jitter = deepcopy(options[0])
    jitter["pinch_tcp_world_m"][0] += .001
    different = deepcopy(options[0])
    different["pinch_tcp_world_m"][0] -= .03
    options.extend([jitter, different])
    routes, _, _ = choices(state)
    assert len(routes) == 1
    assert next(iter(routes.values()))[1]["pinch_tcp_world_m"] == different["pinch_tcp_world_m"]


def test_corrected_free_outline_checks_pad_position_before_generation():
    _, _, state = wrist_state()
    wrist = state["planning_guidance"]["wrist_pickup_surface"]
    wrist["measured_description"] = "small oval item"
    assert choices(state)[0]
    wrist["geometry"]["bounds"] = [[-.05, -.02, .01], [-.02, .02, .05]]
    assert not choices(state)[0]


def test_free_wrist_history_needs_a_fresh_measurement_of_the_same_description():
    spec, current, state = wrist_state()
    active = activate(choices(state)[0], spec, current)
    recovery = PickupRecovery()
    recovery.record("abcdef1", active, {"kind": "pickup_descent_conflict", "target": "dark oval",
                                        "pose_index": 1}, pickup_recovery_geometry(state))
    state["observation"]["sensor_capture_sha256"] = "new"
    assert not recovery.guidance("new", pickup_recovery_geometry(state))
    state["planning_guidance"]["wrist_pickup_surface"]["capture_sha256"] = "new"
    assert recovery.guidance("new", pickup_recovery_geometry(state))["failed_on_earlier_views"]
    assert "dark oval" not in state["observation"]["geometry"]


def test_timeout_history_survives_view_motion_only_for_a_stationary_track():
    spec, current, state = sorting_state()
    active = activate(choices(state)[0], spec, current)
    recovery = PickupRecovery()
    recovery.record("abcdef1", active, {"kind": "no_local_motion_progress", "target": "cup",
                                        "pose_index": 0}, current["geometry"])
    assert recovery.guidance("new", {}) is None
    state["observation"]["sensor_capture_sha256"] = "new"
    history = recovery.guidance("new", current["geometry"])
    assert history["failed_on_earlier_views"][0]["phase"] == "transit"
    assert not history["rejected_on_current_capture"]
    state["planning_guidance"]["pickup_recovery"] = history
    assert not choices(state)[0]
    option = state["planning_guidance"]["pickup_options"]["cup"]["ranked_local_approaches"][0]
    option["transit_tcp_world_m"] = [.04, -.01, .21]
    assert choices(state)[0]  # new crossing
    moved = {"cup": {"bounds_world_m": np.array(current["geometry"]["cup"]["bounds_world_m"]) + .03}}
    assert recovery.guidance("moved", moved) is None
    assert recovery.guidance("returned", current["geometry"]) is None


def test_view_counter_ignores_declared_tcp_deltas_and_preserved_placements():
    view = {"status": "completed", "plan": {"expected_effects": [
        {"metric_ref": "robot.tcp_position", "trend": "change"},
        {"metric_ref": "robot.tcp_orientation", "trend": "change"},
        {"metric_ref": "goal_0.satisfied", "trend": "maintain"}], "subtasks": [{"mode": "pose"}]}}
    manipulation = deepcopy(view)
    manipulation["plan"]["expected_effects"].append({"metric_ref": "cup.z_m", "trend": "increase"})
    guidance = planning_guidance({"recent_waypoints": [view, manipulation, view, view]})
    assert guidance["consecutive_observation_waypoints"] == 2
    assert guidance["action_priority"] == "high"


def test_predicted_shadow_is_not_a_new_detection_on_each_capture():
    adapter = setup_views()
    adapter.wrist_frame["depth_m"][:] = 1
    adapter.frame_digest = "first"
    cue = adapter.sorting_search("bin")
    assert cue["evidence"] == "possible_blind_area_behind_container"
    assert adapter.sorting_search("bin") == cue
    adapter.frame_digest = "next"
    assert adapter.sorting_search("bin") is None
    adapter.wrist_frame["depth_m"][72:88, 76:88] = .96
    adapter.frame_digest = "new evidence"
    assert "wrist_fragment_xyxy_pixels" in adapter.sorting_search("bin")
