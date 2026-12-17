from types import SimpleNamespace

import numpy as np
import pytest

from jev_robot.waypoint_rgbd import RGBDWaypointAdapter, VisualGoal
from jev_robot.waypoint_sensor_placement import (
    ContainerPlacementGuard, PlacementCenters, sorting_inventory_hint, validate_deposited_payloads,
)
from jev_robot.waypoint_sensor_tool import _pickup_sweep
from jev_robot.waypoint_sensors import SensorWaypointRobot
from jev_robot.waypoint_task import ContainerPlacementRelation


def placement_observation(opening_width):
    bounds = {
        "box": [[0, 0, 0], [opening_width, .20, .10]],
        "opening": [[0, 0, .10], [opening_width, .20, .10]],
        "payload": [[.30, .30, 0], [.35, .34, .04]],
    }
    meta = {"episode_id": "episode", "physics_step": 0}
    return {**meta, "geometry": {
        name: {"coordinate_frame": "world", "bounds_world_m": box} for name, box in bounds.items()
    }, "facts": {
        f"{name}.position": {**meta, "availability": "known", "value": box[0]}
        for name, box in bounds.items()
    }}


@pytest.mark.parametrize("opening_width", [.20, .055, .051])
def test_placement_hint_distinguishes_roomy_tight_and_unresolved_openings(opening_width):
    relation = ContainerPlacementRelation("goal_0", "goal_0.satisfied", "payload", "opening", "box")
    observation = placement_observation(opening_width)
    hint, = PlacementCenters([relation], observation).hints(observation)

    if opening_width == .20:
        assert hint["placement_mode"] == "direct_release"
        assert hint["payload_center_xy_candidate_bounds_m"] == [[.027, .022], [.173, .178]]
        assert "payload_center_xy_candidate_m" not in hint
    elif opening_width == .055:
        assert "placement_mode" not in hint
        assert hint["payload_center_xy_candidate_m"] == [.0275, .10]
    else:
        assert "placement_mode" not in hint
        assert "payload_center_xy_candidate_m" not in hint
        assert hint["footprint_fit_unresolved"] is True


def test_official_completion_keeps_visual_placement_questions():
    adapter = RGBDWaypointAdapter(read_camera=None, motion=None)
    adapter.emit = lambda *_: None
    adapter.scene = SimpleNamespace(goals=[
        VisualGoal(criterion="The keyboard is inside the bin", entity_ids=["object_1", "object_2", "object_3"],
                   placement_relation="inside"),
        VisualGoal(criterion="The bin is on the table", entity_ids=["object_2", "object_4"]),
    ])
    adapter.spec = SimpleNamespace(entities={}, instruction="Put the black items in the bin")
    adapter.frame_digest = "current-capture"
    adapter.capture_control_steps = 42
    adapter.placement_relations = {"goal_0": ContainerPlacementRelation(
        "goal_0", "goal_0.satisfied", "object_1", "object_3", "object_2")}
    robot = SensorWaypointRobot(adapter, read_task_success=lambda: False, official_task_completion_only=True)
    assert set(robot.waypoint_sensor_questions()) == {"sensor_goal_0"}
    robot.apply_waypoint_sensor_evidence({"sensor_goal_0": {"choice": "satisfied", "probabilities": {
        "satisfied": .87, "not_satisfied": .11, "unknown": .02}}})
    assert adapter.goal_evidence == {"goal_0.satisfied": True, "goal_1.satisfied": None}
    assert robot.waypoint_sensor_questions() == {}


def test_sorting_inventory_only_redirects_a_current_complete_placement_checklist():
    relations = [ContainerPlacementRelation(name, name + ".satisfied", payload, "opening", "bin")
                 for name, payload in [("goal_0", "keyboard"), ("goal_1", "glasses")]]
    goals = [{"id": item.goal_id, "fact_ref": item.completion_ref} for item in relations]
    stamp = {"episode_id": "episode", "physics_step": 42}
    observation = {**stamp, "evaluation": {"official_evaluator_access": "task_success_boolean_only",
                   "task_success": False}, "facts": {item.completion_ref: {**stamp, "availability": "known",
                   "value": True} for item in relations}}
    assert sorting_inventory_hint(goals, relations, observation)["visually_placed"] == {
        "goal_0": "keyboard", "goal_1": "glasses"}
    assert sorting_inventory_hint([*goals, {"id": "close_bin"}], relations, observation) is None
    for change in ({"value": False}, {"availability": "unknown"}, {"physics_step": 41}):
        observation["facts"]["goal_0.satisfied"] = {**stamp, "value": True, "availability": "known", **change}
        assert sorting_inventory_hint(goals, relations, observation) is None


def test_deposited_item_cannot_be_regrasped_but_can_be_a_route_reference():
    relation = ContainerPlacementRelation("goal_0", "goal_0.satisfied", "keyboard", "opening", "bin")
    observation = {"episode_id": "episode", "physics_step": 42, "facts": {"goal_0.satisfied": {
        "episode_id": "episode", "physics_step": 42, "availability": "known", "value": True}}}
    spec = SimpleNamespace(metrics={}, entities={})
    plan = SimpleNamespace(subtasks=[SimpleNamespace(gripper_target="close")], expected_effects=[],
                           focus_entity_ids=["keyboard", "mouse"], goal_links=["goal_0"])
    with pytest.raises(ValueError, match="keyboard already satisfies goal_0"):
        validate_deposited_payloads(plan, spec, observation, [relation])
    plan.goal_links = ["goal_1"]
    validate_deposited_payloads(plan, spec, observation, [relation])
    plan.goal_links = ["goal_0"]
    observation["physics_step"] += 1
    validate_deposited_payloads(plan, spec, observation, [relation])


@pytest.mark.parametrize("payload_y,coupled,command,expected", [
    (.31, True, "closed", False), (.02, True, "closed", True),
    (.31, None, "closed", True), (.31, True, "open", True),
])
def test_contradictory_deposit_evidence(payload_y, coupled, command, expected):
    adapter = RGBDWaypointAdapter(read_camera=None, motion=None)
    adapter.scene = SimpleNamespace(goals=[VisualGoal(criterion="Frame inside bin",
        entity_ids=["frame", "opening", "bin"], placement_relation="inside")])
    adapter.placement_relations = {"goal_0": ContainerPlacementRelation(
        "goal_0", "goal_0.satisfied", "frame", "opening", "bin")}
    adapter.surfaces = {"frame": {"bounds": [[0, payload_y, .07], [.16, payload_y + .08, .12]]},
        "opening": {"bounds": [[0, -.3, .01], [.3, 0, .1]]},
        "bin": {"bounds": [[0, -.32, 0], [.31, .03, .12]]}}
    adapter.spec = SimpleNamespace(entities={}, instruction="Put the frame in the bin")
    adapter.emit = lambda *_: None
    adapter.frame_digest, adapter.capture_control_steps = "frame-1", 12
    adapter.capture_robot_state = {"gripper_command": command}
    adapter.coupling["frame"] = SimpleNamespace(result=coupled)
    adapter.evidence_questions()
    adapter.apply_evidence({"sensor_goal_0": {"choice": "satisfied", "probabilities": {
        "satisfied": .9, "not_satisfied": .08, "unknown": .02}}})
    assert adapter.goal_evidence["goal_0.satisfied"] is expected


@pytest.mark.parametrize('source', ['registered', 'fixed', 'wrist', 'both'])
def test_anonymous_neighbor_in_open_finger_descent(source):
    adapter = RGBDWaypointAdapter(read_camera=None, motion=None)
    adapter.spec = SimpleNamespace(tool={"geometry": {"source": "robolab_panda_gripper_open_target",
        "full_open_inner_pad_gap_m": .08}})
    adapter.placement_relations = {"goal": ContainerPlacementRelation("goal", "goal.satisfied", "remote", "rim", "bin")}
    adapter.capture_robot_state = {"gripper_positions": [0., 0.]}
    adapter.frame = {}
    adapter.surfaces = {"remote": {"measurement_camera": "fixed", "bounds": [[-.08, -.02, 0], [.08, .02, .025]]}}
    adapter.tracker.cloud = np.array([[[x, .05, z] for x in [-.005, 0., .005]] for z in [.042, .047, .052]])
    adapter.tracker.masks = {"remote": np.zeros((3, 3), dtype=bool)}
    down = np.diag([1., -1., -1.])
    def stage(mode, *, jaw=None, end=None):
        return SimpleNamespace(mode=mode, gripper_target=jaw, end_pose_index=end)
    def pose(position, mask):
        return dict(position=position, position_mask=mask, position_basis=np.eye(3),
                    orientation=down, orientation_constrained=True)
    plan = SimpleNamespace(goal_links=["goal"], staged_path=True, subtasks=[stage("gripper", jaw="open"),
        stage("pose", end=0), stage("translate", end=1), stage("gripper", jaw="close")])
    active = SimpleNamespace(plan=plan, frame_id="world", start_pose=dict(position=[.4, 0, .35], orientation=down),
        poses=[pose([0., 0., .13], [True]*3), pose([.4, 0., .016], [False, False, True])])
    measurement = None
    if source != 'registered':
        adapter.placement_relations = {}
        adapter.frame_digest = 'same-tick'
        measurement = {'capture_sha256': 'same-tick', 'measurement_camera': 'wrist',
                       'geometry': adapter.surfaces.pop('remote')}
        raised = adapter.tracker.cloud.copy()
        table = raised.copy()
        table[:, :, 2] = 0.
        adapter.tracker.cloud = raised if source in {'fixed', 'both'} else table
        adapter.wrist_frame = {}
        adapter.wrist_cloud = raised if source in {'wrist', 'both'} else table
        assert adapter.pickup_descent_conflict(active, dict(measurement, capture_sha256='old')) is None
    conflict = adapter.pickup_descent_conflict(active, measurement)
    assert conflict["part"] == "finger_minus_y"
    expected = {'fixed', 'wrist'} if source == 'both' else {'fixed' if source == 'registered' else source}
    assert set(conflict['view_hits']) == expected
    active.poses[0]["position"][0] = .055
    assert adapter.pickup_descent_conflict(active, measurement) is None


def test_turning_outer_jaw_crosses_neighbor_between_clear_endpoints():
    from scipy.spatial.transform import Rotation

    down = np.diag([1., -1., -1.])
    turned = Rotation.from_euler("z", np.pi / 2).as_matrix() @ down
    points = np.array([[.044 + dx, .044 + dy, .030] for dx in (-.003, 0., .003) for dy in (-.003, 0., .003)])
    start, end = np.array([0., 0., .043]), np.array([0., 0., .015])
    assert _pickup_sweep(points, start, end, down, down, .08) is None
    assert _pickup_sweep(points, start, end, turned, turned, .08) is None
    # The negative-Y finger of the downward hand turns from world +Y toward -X.
    points[:, 0] *= -1
    assert _pickup_sweep(points, start, end, down, turned, .08)["part"].startswith("finger")


def test_end_grasp_clearance_survives_partial_view_until_release():
    relation = ContainerPlacementRelation("g", "g.satisfied", "payload", "opening", "box")
    obs = placement_observation(.2)
    meta = {"episode_id": obs["episode_id"], "physics_step": 0, "availability": "known"}
    obs["robot"] = {"tool": {"geometry": {"source": "robolab_panda_gripper_open_target"}}}
    tcp = [.35, .10, .02]
    obs["facts"].update({key: {**meta, "value": value} for key, value in
                         [("robot.gripper_command", "closed"), ("robot.tcp_position", tcp)]})
    payload = obs["geometry"]["payload"]
    payload["visual_motion"] = {"epoch": 0, "translation_world_m": [0., 0., 0.],
                                "rotation_world_from_reference": np.eye(3).tolist()}
    payload["surface_samples_world_m"] = [[x, y, .02] for x in np.linspace(.35, .50, 10) for y in (.09, .11)]
    centers = PlacementCenters([relation], obs)
    payload["surface_samples_world_m"] = payload["surface_samples_world_m"][:8]
    plan = SimpleNamespace(goal_links=["g"], staged_path=False)
    centers.record_gripper("close", plan, obs, obs)
    guard = ContainerPlacementGuard("payload", "opening", "box", "g.satisfied", (), {})
    def pose(x, z):
        return {"position": [x, .1, z], "position_basis": np.eye(3), "position_mask": [True]*3}
    active = SimpleNamespace(plan=plan, frame_id="world", start_pose={"position": tcp},
                             poses=[pose(.35, .20), pose(.12, .20)])
    assert guard.bind_rim_clearance(active, obs, centers, relation) is None
    issue = guard._rim_issue(np.array([.35, .10, .20]), np.array([.12, .10, .20]), measured=True)
    assert issue["minimum_crossing_tcp_z_m"] == pytest.approx(.260)
    assert guard._rim_issue(np.array([.35, .10, .26]), np.array([.12, .10, .26]), measured=True) is None
    centers.record_gripper("open", plan, obs, obs)
    assert centers.rim_clearance(relation, obs) is None
