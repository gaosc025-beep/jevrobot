"""Pre-request pickup routing, same-capture retries and independent motion admission."""

import json
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from test_waypoint_jev_context import observe, plan, scene
from test_waypoint_planning_wire import relay

from jev_robot.embodied_motion import MotionRejected
from jev_robot.waypoint_context import observation_context, planner_context
from jev_robot.waypoint_control import ActiveWaypoint, validate_answer
from jev_robot.waypoint_controller import admit_sensor_pickup
from jev_robot.waypoint_pickup_routes import (
    PickupRecovery,
    expand_pickup_choice,
    offer_pickup_routes,
)
from jev_robot.waypoint_planner import planner_output_schema
from jev_robot.waypoint_rgbd import RGBDWaypointAdapter
from jev_robot.waypoint_sensor_pickup import checked_pickup_routes, pickup_context
from jev_robot.waypoint_sensor_tool import _pickup_sweep, pickup_target
from jev_robot.waypoint_task import Entity, Metric

TOOL = {"source": "robolab_panda_gripper_open_target", "full_open_inner_pad_gap_m": 0.08}
START = {
    "eef_position": [0.0, 0.0, 0.21],
    "eef_quaternion_xyzw": [0.0, 1.0, 0.0, 0.0],
    "gripper_positions": [0.04, 0.04],
    "gripper_command": "open",
}


def placement():
    spec = scene()
    spec.source = "robot_sensors/test"
    spec.capabilities.append("segment_surface")
    spec.tool["geometry"] = TOOL
    spec.metrics["robot.gripper_aperture_m"] = Metric(entity_id="robot", source="encoder", kind="number", unit="m")
    spec.entities["cup"].mechanics.update(measurement_role="body")
    spec.entities["distractor"].mechanics.update(measurement_role="body")
    spec.entities["opening"] = Entity(
        id="opening",
        parent_id="shelf",
        kind="region",
        interactive=False,
        mechanics={"measurement_role": "target_region"},
    )
    spec.goal_tree = {
        "id": "root",
        "children": [
            {"id": "goal", "entity_ids": ["cup", "shelf", "opening"], "placement_relation": "inside"},
            {"id": "other", "entity_ids": ["distractor", "shelf", "opening"], "placement_relation": "inside"},
        ],
    }
    current = observe(
        spec,
        **{
            "robot.tcp_position": START["eef_position"],
            "robot.tcp_orientation": START["eef_quaternion_xyzw"],
            "robot.gripper_aperture_m": 0.08,
        },
    )
    current["sensor_capture_sha256"] = "abcdef1"
    current["geometry"] = {
        name: {"bounds_world_m": [[-0.03, -0.03, 0.0], [0.07, 0.03, 0.06]]} for name in ("cup", "distractor")
    }
    option = {
        "pinch_tcp_world_m": [0.04, -0.01, 0.04],
        "entry_tcp_world_m": [0.04, -0.01, 0.12],
        "quaternion_xyzw": [0.0, 1.0, 0.0, 0.0],
        "test_lift_m": 0.06,
        "open_path_checked": True,
        "visible_span_m": 0.055,
    }
    guidance = {
        "pickup_options": {"cup": {"contact_measurement_camera": "fixed", "ranked_local_approaches": [option]}},
        "wrist_pickup_surface": {"target": "distractor", "status": "snapshot_unavailable"},
    }
    state = {
        "task_spec": spec.model_dump(),
        "task_spec_hash": spec.fingerprint,
        "observation": observation_context(current, spec),
        "planning_guidance": guidance,
        "sensor_views": {"views": [{"camera": "fixed"}, {"camera": "wrist"}]},
        "controller_contract": {"surface_cameras_available": [], "snapshot_available": False},
    }
    return spec, current, state


def routes_for(state):
    return offer_pickup_routes(state, planner_context(state), planner_output_schema(state))


def test_pending_wrist_measurement_does_not_bind_obstacle_or_hide_actual_collision():
    spec, current, state = placement()
    answer = plan()
    answer.waypoint.focus_entity_ids = ["distractor", "cup", "shelf"]
    active = ActiveWaypoint.activate(answer, spec, current, 1)
    calls = []

    def check(candidate, measurement):
        calls.append((candidate.pickup_target, measurement))
        return {"part": "finger_plus_y", "pose_index": 0, "surface_world_m": [0.08, 0.0, 0.05]}

    robot = SimpleNamespace(pickup_descent_conflict=check)
    with pytest.raises(MotionRejected) as err:
        admit_sensor_pickup(robot, active, spec, state, "abcdef1")
    assert err.value.details["kind"] == "pickup_descent_conflict"
    assert calls == [("cup", None)]
    state["planning_guidance"]["wrist_pickup_surface"]["target"] = "cup"
    with pytest.raises(MotionRejected) as err:
        admit_sensor_pickup(robot, active, spec, state, "abcdef1")
    assert err.value.details["kind"] == "wrist_measurement_required"
    assert not err.value.details["can_measure"] and "segment_surface" not in str(err.value)
    assert len(calls) == 1


def test_top_only_surface_and_ambiguous_focus_never_disable_clearance():
    spec, current, _ = placement()
    answer = plan()
    answer.waypoint.focus_entity_ids = ["cup", "distractor"]
    active = ActiveWaypoint.activate(answer, spec, current, 1)
    top = {
        "bounds": [[0.02, -0.03, 0.018], [0.06, 0.01, 0.019]],
        "surface_planes": [{"normal_world": [0.0, 0.0, 1.0]}],
    }
    adapter = RGBDWaypointAdapter(read_camera=None, motion=None)
    adapter.spec = spec
    adapter.capture_robot_state = START
    adapter.placement_relations = {}
    adapter.surfaces = {"cup": top, "distractor": top}
    assert pickup_target(active, spec, adapter.surfaces) == "cup"
    active.plan.goal_links = ["root"]
    active.plan.expected_effects = []
    assert pickup_target(active, spec, adapter.surfaces) is None
    adapter.frame = {"robot_self_mask": np.zeros((1, 3), bool)}
    adapter.tracker.cloud = np.array([[[0.04 + dx, 0.04, 0.013] for dx in (-0.006, 0.0, 0.006)]])
    adapter.tracker.masks["cup"] = np.ones((1, 3), bool)
    assert adapter.pickup_descent_conflict(active)["part"].startswith("finger")


def test_projected_mask_replaces_sparse_ambiguous_wrist_search():
    adapter = RGBDWaypointAdapter(read_camera=None, motion=None)
    mask = np.zeros((40, 40), bool)
    mask[15:25, 15:25] = True
    adapter.wrist_frame = {
        "rgb": np.zeros((40, 40, 3), np.uint8),
        "depth_m": np.ones((40, 40)),
        "calibration": {
            "name": "wrist",
            "width": 40,
            "height": 40,
            "near_m": 0.01,
            "far_m": 2.0,
            "intrinsics": [[100, 0, 20], [0, 100, 20], [0, 0, 1]],
            "camera_to_world": np.eye(4).tolist(),
        },
    }
    adapter.frame_digest = "capture"
    adapter.spec = SimpleNamespace(tool={}, entities={})
    rows, cols = np.indices(mask.shape)
    adapter.tracker.cloud = np.stack(((cols + 0.5 - 20) / 100, (rows + 0.5 - 20) / 100, np.ones_like(rows)), axis=-1)
    adapter.tracker.masks["item"] = mask
    adapter.surfaces["item"] = {
        "bounds": [[-0.05, -0.05, 1.0], [0.05, 0.05, 1.0]],
        "surface_samples_world_m": adapter.tracker.cloud[mask][:18],
    }
    prompts = []

    def segment(frame, box):
        prompts.append(box)
        return {"instances": [{"mask": mask}]}

    adapter.skills = SimpleNamespace(segment_object=segment)
    measured = adapter.measure_wrist_pickup("item", "capture")
    assert prompts == [[15, 15, 25, 25]]
    assert measured["status"] == "measured" and measured["geometry"]["depth_points"] == 100


def rectangular_target():
    x, y = np.mgrid[-0.028:0.029:0.002, -0.028:0.029:0.002]
    face = np.stack((x, y, 0.06 + x * 0), axis=-1)
    mask = np.pad(np.ones(face.shape[:2], bool), 1)
    cloud = np.pad(face, ((1, 1), (1, 1), (0, 0)), constant_values=np.nan)
    surface = {
        "bounds": [[-0.028, -0.028, 0.06], [0.028, 0.028, 0.06]],
        "surface_samples_world_m": face.reshape(-1, 3)[::7].tolist(),
        "surface_planes": [{"point_world_m": [0.0, 0.0, 0.06], "normal_world": [0.0, 0.0, 1.0]}],
    }
    return surface, cloud, mask


def test_preselection_leaves_room_for_palm_settling_at_entry():
    surface, cloud, mask = rectangular_target()
    points = np.array([[dx, 0.1068, 0.095] for dx in (-0.006, 0.0, 0.006)])
    rotation = Rotation.from_quat(START["eef_quaternion_xyzw"]).as_matrix()
    entry, pinch = np.array([0.0, 0.0, 0.122]), np.array([0.0, 0.0, 0.042])
    # Nominally clear, but a 1 mm lateral tracking error blocks the palm.
    assert _pickup_sweep(points, entry, pinch, rotation, rotation, 0.08) is None
    shift = np.array([0.0, 0.001, 0.0])
    assert _pickup_sweep(points, entry + shift, pinch + shift, rotation, rotation, 0.08)["part"] == "palm"
    views = {"wrist": (cloud, None, mask), "fixed": (points[:, None, :], None, None)}
    context = pickup_context(surface, "wrist", views, TOOL, START)
    assert context["blocked_approach"]["part"] == "palm"
    assert context["ranked_local_approaches"]
    for option in context["ranked_local_approaches"]:
        assert not np.allclose(Rotation.from_quat(option["quaternion_xyzw"]).as_matrix(), rotation)


def test_rectangular_face_needs_tilt_and_prechecks_full_transit():
    surface, cloud, mask = rectangular_target()
    x, y = np.mgrid[-0.025:0.026:0.004, -0.085:-0.072:0.001]
    rim = np.stack((x, y, 0.108 + x * 0), axis=-1)
    x, y = np.mgrid[0.095:0.105:0.002, -0.018:0.019:0.002]
    toy = np.stack((x, y, 0.087 + x * 0), axis=-1)
    obstacles = np.vstack([rim.reshape(-1, 3), toy.reshape(-1, 3)])
    views = {"wrist": (cloud, None, mask), "fixed": (obstacles[:, None, :], None, None)}
    for yaw in (0.0, 90.0):
        rot = Rotation.from_euler("z", yaw, degrees=True).as_matrix() @ np.diag([1.0, -1.0, -1.0])
        assert _pickup_sweep(obstacles, np.array([0.0, 0.0, 0.12]), np.array([0.0, 0.0, 0.042]), rot, rot, 0.08)
    context = pickup_context(surface, "wrist", views, TOOL, START, measured_outline=True)
    assert context["blocked_approach"]["phase"] == "straight_descent"
    assert len(context["blocked_approach"]["surface_world_m"]) == 3
    unchecked = checked_pickup_routes(
        context["ranked_local_approaches"], surface, views, TOOL, {**START, "eef_quaternion_xyzw": None}
    )
    assert unchecked and all("open_path_checked" not in option for option in unchecked)
    routes = checked_pickup_routes(context["ranked_local_approaches"], surface, views, TOOL, START)
    assert routes and all(option["open_path_checked"] for option in routes)
    for option in routes:
        rot = Rotation.from_quat(option["quaternion_xyzw"]).as_matrix()
        start, end = (np.asarray(option[key]) for key in ("entry_tcp_world_m", "pinch_tcp_world_m"))
        assert abs(rot[2, 2]) < 0.99 and np.allclose(end - start, 0.08 * rot[:, 2], atol=0.00011)
        assert _pickup_sweep(obstacles, start, end, rot, rot, 0.08) is None
    # A new anonymous obstacle in the open path must revoke the route.
    blocker = (
        np.asarray(routes[0]["pinch_tcp_world_m"])
        + np.array([[dx, 0.05, 0.0] for dx in (-0.006, 0.0, 0.006)])
        @ Rotation.from_quat(routes[0]["quaternion_xyzw"]).as_matrix().T
    )
    views["fixed"] = blocker[:, None, :], None, None
    evidence = {}
    assert not checked_pickup_routes(routes[:1], surface, views, TOOL, START, evidence=evidence)
    assert evidence["blocked_approach"]["part"].startswith("finger")


@pytest.mark.parametrize("compact", [True, False])
def test_request_local_route_decodes_to_guarded_pickup_and_still_checks_admission(tmp_path, monkeypatch, compact):
    spec, current, state = placement()
    original = deepcopy(state)
    monkeypatch.setenv("JEV_COMPACT_PLANNER_OUTPUT", str(int(compact)))
    key = "plan" if compact else "answer"
    (identifier,) = routes_for(state)
    choice = {key: {"status": "pickup", "route_id": identifier, "command": "Test lift the cup"}}
    calls = []
    planner = relay(tmp_path, iter([choice]), calls)
    try:
        answer = planner.plan(state, revision=1)
    finally:
        planner.close()
    assert state == original and len(calls) == 1
    wire = calls[0]["text"]["format"]["schema"]
    assert "wrist_pickup_target" not in wire["$defs"]["MotionWaypoint"]["properties"]
    assert "SensorNeedObservationAnswer" not in wire["$defs"]
    assert wire["properties"][key]["anyOf"][-1]["properties"]["route_id"]["enum"] == [identifier]
    sent = json.loads(calls[0]["input"][0]["content"][0]["text"])
    option = sent["planning_guidance"]["pickup_options"]["cup"]["ranked_local_approaches"][0]
    assert option["held_gap_m"] == [0.033, 0.067] and option["goal"] == "goal"
    validate_answer(answer, spec)
    active = ActiveWaypoint.activate(answer, spec, current, 1)
    assert [t.id for t in active.plan.subtasks] == ["align", "descend", "grip", "lift"]
    assert active.plan.subtasks[-1].axes == ["z"] and active.plan.subtasks[2].done_hold_seconds == 0.2
    assert np.allclose(active.poses[-1]["position"], [0.04, -0.01, 0.10])
    assert active.plan.focus_entity_ids == ["cup"] and active.plan.goal_links == ["goal"]
    robot = SimpleNamespace(pickup_descent_conflict=lambda *_: {"part": "palm", "pose_index": 1})
    with pytest.raises(MotionRejected, match="open palm"):
        admit_sensor_pickup(robot, active, spec, state, "abcdef1")


def test_first_failure_with_an_alternative_restricts_all_raw_close_variants(tmp_path):
    spec, current, state = placement()
    bad = ActiveWaypoint.activate(plan(), spec, current, 1)
    recovery = PickupRecovery()
    recovery.record("abcdef1", bad, {"target": "cup", "kind": "pickup_descent_conflict", "part": "palm"})
    state["planning_guidance"]["pickup_recovery"] = recovery.guidance("abcdef1")
    original = deepcopy(state)
    (identifier,) = routes_for(state)
    choice = {"plan": {"status": "pickup", "route_id": identifier, "command": "Try the clear route"}}
    calls = []
    planner = relay(tmp_path, iter([choice]), calls)
    try:
        answer = planner.plan(state, revision=2, replan=True)
    finally:
        planner.close()
    validate_answer(answer, spec)
    assert state == original
    (request,) = calls
    schema = request["text"]["format"]["schema"]
    for key in ("GripperSubtask", "StagedGripperSubtask", "SensorStationaryGripperSubtask"):
        assert schema["$defs"][key]["properties"]["gripper_target"]["enum"] == ["open"]
    guidance = json.loads(request["input"][0]["content"][0]["text"])["planning_guidance"]
    assert guidance["pickup_recovery"]["require_new_route"]
    state["planning_guidance"].pop("pickup_options")
    schema = planner_output_schema(state)
    assert not offer_pickup_routes(state, planner_context(state), schema)
    assert "close" in schema["$defs"]["GripperSubtask"]["properties"]["gripper_target"]["enum"]


def test_sweep_pruning_preserves_rotating_contact_evidence(monkeypatch):
    from jev_robot import waypoint_sensor_tool

    rng = np.random.default_rng(791)
    for _ in range(10):
        start, end = rng.uniform(-0.1, 0.1, (2, 3))
        initial, final = Rotation.random(2, random_state=rng).as_matrix()
        points = rng.uniform(-0.21, 0.21, (500, 3))
        args = (points, start, end, initial, final, 0.08)
        result = _pickup_sweep(*args)
        with monkeypatch.context() as patch:
            # Rotated paths use the slab test, so only the initial world bounds use this function.
            patch.setattr(waypoint_sensor_tool, "points_in_bounds", lambda cloud, *_: np.ones(len(cloud), bool))
            assert _pickup_sweep(*args) == result


def test_recovery_only_on_same_evidence_and_no_replay_of_failed_or_unavailable_choices():
    spec, current, state = placement()
    failure = {"kind": "pickup_descent_conflict", "target": "cup", "part": "palm", "pose_index": 0}
    active = ActiveWaypoint.activate(plan(), spec, current, 1)
    recovery = PickupRecovery()
    recovery.record("abcdef1", active, failure)
    assert not recovery.guidance("abcdef1")["require_new_route"]
    recovery.record("abcdef1", active, failure)
    assert recovery.guidance("other") is None
    state["planning_guidance"]["pickup_recovery"] = recovery.guidance("abcdef1")
    schema = planner_output_schema(state)
    routes = offer_pickup_routes(state, planner_context(state), schema)
    assert schema["$defs"]["GripperSubtask"]["properties"]["gripper_target"]["enum"] == ["open"]
    assert schema["$defs"]["SensorStationaryGripperSubtask"]["properties"]["gripper_target"]["enum"] == ["open"]
    (identifier,) = routes
    choice = {"plan": {"status": "pickup", "route_id": identifier, "command": "Test lift"}}
    with pytest.raises(ValueError, match="without modification"):
        expand_pickup_choice({"plan": {**choice["plan"], "poses": []}}, routes)
    state["observation"]["sensor_capture_sha256"] = "new"
    with pytest.raises(ValueError, match="offered"):
        expand_pickup_choice(choice, offer_pickup_routes(state, planner_context(state), planner_output_schema(state)))
    recovery.clear("distractor")
    assert recovery.guidance("abcdef1")["require_new_route"]
    recovery.clear("cup")
    assert recovery.guidance("abcdef1") is None


def test_remeasurement_replaces_routes_even_on_identical_capture():
    _, _, state = placement()
    (identifier,) = routes_for(state)
    guidance = state["planning_guidance"]
    measured = deepcopy(guidance["pickup_options"]["cup"])
    changed = measured["ranked_local_approaches"][0]
    changed["entry_tcp_world_m"][0] += 0.01
    state["feedback"] = {
        "request": {"description": "cup"},
        "surface_measurement": {
            "status": "measured",
            "capture_sha256": "abcdef1",
            "measurement_camera": "fixed",
            "pickup_planning": measured,
        },
    }
    original = deepcopy(state)
    compact = planner_context(state)
    fresh = offer_pickup_routes(state, compact, planner_output_schema(state))
    assert fresh and identifier not in fresh and state == original
    assert "cup" not in compact["planning_guidance"]["pickup_options"]
    assert (
        compact["feedback"]["surface_measurement"]["pickup_planning"]["ranked_local_approaches"][0]["route_id"]
        in fresh
    )
    guidance["pickup_recovery"] = {
        "rejected_on_current_capture": [
            {
                "target": "cup",
                "entry_m": changed["entry_tcp_world_m"],
                "pinch_m": changed["pinch_tcp_world_m"],
                "xyzw": [0.0, -1.0, 0.0, 0.0],
            }
        ]
    }
    compact = planner_context(state)
    assert not offer_pickup_routes(state, compact, planner_output_schema(state))
    assert not compact["feedback"]["surface_measurement"]["pickup_planning"]["ranked_local_approaches"]
    assert measured["ranked_local_approaches"]


@pytest.mark.parametrize(
    "case", ["unmeasured", "protected", "over_destination", "not_checked", "closed", "completed", "prerequisite"]
)
def test_only_current_clear_eligible_routes_are_advertised(case):
    _, _, state = placement()
    guidance = state["planning_guidance"]
    if case == "unmeasured":
        guidance["wrist_pickup_surface"]["target"] = "cup"
    elif case == "protected":
        guidance["leave_in_place"] = {"cup": "measured deposit"}
    elif case == "over_destination":
        state["observation"]["geometry"]["shelf"] = {"bounds_world_m": [[-0.12, -0.1, 0.0], [0.12, 0.1, 0.11]]}
    elif case == "not_checked":
        guidance["pickup_options"]["cup"]["ranked_local_approaches"][0]["open_path_checked"] = False
    elif case == "closed":
        state["observation"]["facts"]["values"]["robot.gripper_command"]["value"] = "closed"
    elif case == "completed":
        state["task_spec"]["goal_tree"]["children"][0]["fact_ref"] = "distractor.right_contact"
    elif case == "prerequisite":
        children = state["task_spec"]["goal_tree"]["children"]
        children[0]["after"] = ["other"]
        children[1]["fact_ref"] = "shelf.supported"
    assert not routes_for(state)
