"""Sensor-derived two-grasp turnover and transfer handoff."""
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from test_waypoint_joint_reach import TABLE, fixture
from test_waypoint_mug_pickup import measure, mug_state, overhead
from test_waypoint_planning_wire import relay

from jev_robot.embodied_motion import MotionRejected
from jev_robot.waypoint_control import ActiveWaypoint, validate_answer
from jev_robot.waypoint_joint_reach import check_mug_reach
from jev_robot.waypoint_mug_transfer import MugTransfer, screen_approaches, transfer_answer, transfer_paths
from jev_robot.waypoint_pickup_routes import measured_rim_choice, offer_pickup_routes
from jev_robot.waypoint_planner import planner_output_schema
from jev_robot.waypoint_context import planner_context
from jev_robot.waypoint_sensor_mug import _rolled_rim, mug_approaches


def upright_handle():
    return {"contact": "mug_handle", "support_z_m": .05, "body_radius_m": .0388,
            "body_height_m": .0811, "handle_reach_m": .0571, "handle_radial_world": [-.99871, -.05085, 0.],
            "held_gap_m": [.0061, .0211], "goal": "target"}


def side_cylinder(yaw, lip=True):
    # Upper half of a constant-radius cylinder with a high handle and a rolled lip.
    axis = np.array([np.cos(yaw), np.sin(yaw), .1]) / np.hypot(1., .1)
    across = np.array([-np.sin(yaw), np.cos(yaw), 0.])
    top = np.cross(axis, across)
    x, angle = np.mgrid[-.039:.041:100j, -1.28:1.28:80j]
    radius = np.where((x > .038) & lip, .045, .040)
    radius[(abs(x) < .025) & (abs(angle) < .14)] = .068
    cloud = (np.r_[.41, .04, .093] + x[..., None]*axis + (radius*np.cos(angle))[..., None]*top
             + (radius*np.sin(angle))[..., None]*across)
    return cloud.reshape(-1, 3), axis


@pytest.mark.parametrize("yaw", [-2.9, -.2, 1.6])
def test_rolled_lip_requires_end_evidence_and_a_clear_shoulder(yaw):
    target, axis = side_cylinder(yaw)
    assert _rolled_rim(side_cylinder(yaw, False)[0], .05) is None
    options = mug_approaches(target, np.empty((0, 3)), .08, np.eye(3), .05, .06, {})
    assert options
    for opt in options:
        assert opt["contact"] == "mug_rim" and opt["rolled_lip"]
        assert np.dot(opt["opening_axis_estimate_world"], axis) > .99
        assert abs((opt["pinch_tcp_world_m"] - np.r_[.41, .04, .093]) @ [-np.sin(yaw), np.cos(yaw), 0]) > .019
    wall = np.mgrid[.21:.61:.005, -.15:.24:.005, .05:.23:.005].reshape(3, -1).T
    assert not mug_approaches(target, wall, .08, np.eye(3), .05, .06, {})


def held_mug():
    robot, _, spec, current = fixture([2.34225, .41605, -2.10617, -2.84855, .65247, 2.52371, .42707], [])
    current["geometry"] = {"table": TABLE}
    current["task_spec_hash"] = spec.fingerprint
    for key, value in {"robot.gripper_command": "closed", "robot.gripper_aperture_m": .012,
                       "robot.tcp_position": [.3467, .03404, .15319],
                       "robot.tcp_orientation": [1., 0., 0., 0.], "cup.visible_min_z_m": .082}.items():
        current["facts"][key] = dict(current["facts"]["safety.clear"], value=value)
    stage = MugTransfer()
    stage.completed(("cup", upright_handle(), .08))
    return stage, robot, spec, current


def test_side_landing_runs_before_another_turn_and_needs_a_new_view():
    stage, robot, spec, current = held_mug()
    answer = stage.continuation(spec, current, robot.preview_waypoint_path)
    validate_answer(answer, spec, require_arm=True)
    active = ActiveWaypoint.activate(answer, spec, current, 7)
    stage.guard(active, None)
    check_mug_reach(robot, active, spec, current)
    assert active.plan.wrist_pickup_target == "cup"
    assert [t.id for t in active.plan.subtasks] == ["raise", "turn", "lower", "release", "withdraw", "inspect"]
    assert active.plan.subtasks[3].after == ["lower"]
    assert active.plan.subtasks[4].after == ["release"]
    assert all(p["orientation"][2][2] <= 0. for p in active.poses)
    active.poses[1]["orientation"] = np.eye(3).tolist()
    with pytest.raises(MotionRejected, match="on its side"):
        stage.guard(active, None)
    current["facts"]["robot.gripper_command"]["value"] = "open"
    stage.update(current)
    assert not stage.held and stage.staged == {"cup"}
    fake = SimpleNamespace(poses=[], pickup_target="cup")
    with pytest.raises(MotionRejected, match="rim route"):
        stage.guard(fake, ("cup", upright_handle(), .08))
    stage.guard(fake, ("cup", {"contact": "mug_rim"}, .08))


@pytest.mark.parametrize("failure", ["gap", "no_lift", "no_support", "occupied", "joint_limit"])
def test_no_blind_release_after_lost_lift_or_infeasible_landing(failure):
    stage, robot, spec, current = held_mug()
    preview = robot.preview_waypoint_path
    if failure == "gap":
        current["facts"]["robot.gripper_aperture_m"]["value"] = .001
    if failure == "no_lift":
        current["facts"]["cup.visible_min_z_m"]["value"] = .05
    if failure == "no_support":
        current["geometry"].clear()
    if failure == "occupied":
        current["geometry"]["block"] = {"bounds_world_m": [[.36, -.1, .05], [.6, .1, .16]]}
    if failure == "joint_limit":
        preview = Mock(side_effect=MotionRejected("unreachable", details={"kind": "cartesian_path_preview"}))
    assert stage.continuation(spec, current, preview) is None


@pytest.mark.parametrize("blocked_pose", [1, 4])
def test_regrasp_requires_current_eligible_wrist_observation_and_rechecks_landing(blocked_pose):
    target = side_cylinder(.4)[0]
    options = mug_approaches(target, np.empty((0, 3)), .08, np.eye(3), .05, .06, {})
    spec, _, state = mug_state({})
    state["task_spec"]["entities"]["table"] = {"mechanics": {"measurement_role": "support_surface"}}
    state["observation"]["geometry"] = {"table": TABLE}
    capture = state["observation"]["sensor_capture_sha256"]
    raw = {"ranked_local_approaches": [dict(o, open_path_checked=True) for o in options]}
    state["planning_guidance"] = {"wrist_pickup_surface": {"target": "cup", "status": "measured",
        "capture_sha256": capture, "measurement_camera": "wrist", "pickup_planning": raw}}
    original = deepcopy(raw)
    checked = []
    def preview(poses):
        checked.append(poses)
        if len(checked) == 1:
            raise MotionRejected("unreachable", details={"kind": "cartesian_path_preview", "pose_index": blocked_pose})
    screen_approaches(state, preview, {"cup"})
    assert raw == original and len(checked) >= 2
    assert all(len(path) == 6 and path[-2]["position"][2] < path[-3]["position"][2] for path in checked)
    _, selected = measured_rim_choice(state, {"cup"})
    if blocked_pose == 1:
        assert checked[1][1] != checked[0][1]
    else:
        assert checked[1][:3] == checked[0][:3] and checked[1][4] != checked[0][4]
    route = selected[1]
    rotation = Rotation.from_quat(route["quaternion_xyzw"]).as_matrix()
    poses = next(transfer_paths(route, np.asarray(route["pinch_tcp_world_m"]) + [0, 0, .06], rotation))
    answer = transfer_answer(spec, "cup", route, poses)
    validate_answer(answer, spec)
    assert [t.id for t in answer.waypoint.subtasks] == ["turn", "lower", "release", "withdraw"]
    assert not answer.waypoint.wrist_pickup_target
    state["planning_guidance"]["wrist_pickup_surface"]["capture_sha256"] = "stale"
    assert not measured_rim_choice(state, {"cup"})


def test_planner_binds_only_the_current_pickup_route(tmp_path):
    spec, _, state = mug_state(measure(overhead(True)))
    routes = offer_pickup_routes(state, planner_context(state), planner_output_schema(state))
    identifier = next(iter(routes))
    reply = {"plan": {"status": "pickup", "route_id": identifier, "command": "Test lift"}}
    planner = relay(tmp_path, iter([reply, {"plan": {"status": "blocked", "blocking_reason": "occluded"}}]), [])
    try:
        validate_answer(planner.plan(state, revision=1), spec)
        assert planner.last_pickup == routes[identifier]
        planner.plan(state, revision=2)
        assert planner.last_pickup is None
    finally:
        planner.close()


def test_interrupted_test_lift_retains_constraint_but_never_triggers_automatic_release():
    _, _, _, current = held_mug()
    stage = MugTransfer()
    selected = ("cup", upright_handle(), .08)
    active = SimpleNamespace(plan=SimpleNamespace(subtasks=[SimpleNamespace(gripper_target="close", id="grasp")]),
                             subtask_states={"grasp": "ready"})
    stage.interrupted(active, selected, current)
    assert not stage.held
    active.subtask_states["grasp"] = "completed"
    stage.interrupted(active, selected, current)
    assert stage.held == selected[:2] and not stage.pending
    with pytest.raises(MotionRejected, match="on its side"):
        stage.guard(SimpleNamespace(poses=[{"orientation_constrained": True, "orientation": np.eye(3)}]), None)


def test_require_new_wrist_evidence_before_retrying_inverted_mug_and_no_unchecked_close():
    _, _, state = mug_state({})
    state["observation"]["geometry"] = {}
    wrist = {"target": "cup", "status": "measured", "capture_sha256": "stale",
             "pickup_planning": measure(overhead(True), camera="wrist")}
    state["planning_guidance"] = {"wrist_pickup_surface": wrist}
    stage = MugTransfer()
    stage.staged.add("cup")
    stage.screen(state, Mock())
    assert stage.staged
    wrist["capture_sha256"] = state["observation"]["sensor_capture_sha256"]
    state["planning_guidance"] = {"wrist_pickup_surface": wrist}
    stage.screen(state, Mock())
    assert not stage.staged
    assert not state["planning_guidance"]["wrist_pickup_surface"]["pickup_planning"]["ranked_local_approaches"]
    close = SimpleNamespace(poses=[], pickup_target=None, plan=SimpleNamespace(
        focus_entity_ids=["cup", "other"], subtasks=[SimpleNamespace(gripper_target="close")]))
    with pytest.raises(MotionRejected, match="reachable landing"):
        stage.guard(close, None)


def test_replan_cannot_release_a_handle_held_mug_in_midair():
    stage, robot, spec, current = held_mug()
    answer = stage.continuation(spec, current, robot.preview_waypoint_path)
    active = ActiveWaypoint.activate(answer, spec, current, 7)
    active.poses[2]["position"][2] += .06
    with pytest.raises(MotionRejected, match="support before releasing"):
        stage.guard(active, None)
