"""The optional reviewer can only summarize evidence from this planner call."""

from copy import deepcopy
import json

import pytest
from test_waypoint_pickup_aperture import attempted_pickup
from test_waypoint_pickup_routes import placement, routes_for
from test_waypoint_planning_wire import relay

from jev_robot.waypoint_pickup_routes import PickupRecovery
from jev_robot.waypoint_recovery_review import recovery_review


def policy():
    return {"mode": "auto", "modules": {
        "recovery_review": ["grip_loss", "motion_axes", "motion_stall", "pickup_clearance"]}}


def loaded(signal):
    return [{"id": "experience_" + signal}]


def test_review_only_changes_evidence_on_the_planner_wire(tmp_path, monkeypatch):
    monkeypatch.setenv("JEV_COMPACT_PLANNER_OUTPUT", "1")
    _, _, state = placement()
    state["feedback"] = {"kind": "plan_rejected", "details": {
        "stage": "admission", "kind": "pickup_descent_conflict", "target": "cup", "part": "palm"}}
    state["evolution"] = {**policy(), "rules": [{"signal": "pickup_clearance", "scope": "*"}]}
    identifier, = routes_for(state)
    answer = {"plan": {"status": "pickup", "route_id": identifier, "command": "Test lift the cup"}}
    calls = []
    planner = relay(tmp_path, iter([answer, answer]), calls)
    try:
        enabled = planner.plan(state, revision=1, replan=True)
        state["evolution"]["modules"] = []
        control = planner.plan(state, revision=2, replan=True)
    finally:
        planner.close()
    assert enabled == control
    assert calls[0]["text"] == calls[1]["text"]
    candidate, baseline = [json.loads(call["input"][0]["content"][0]["text"]) for call in calls]
    review = candidate["planning_guidance"].pop("recovery_review")
    assert review["checked_route_ids"] == [identifier]
    assert candidate == baseline
    payload = json.loads((tmp_path / "waypoint/gpt/0001-request.json").read_text())
    assert payload["context_metrics"]["recovery_review_signal"] == "pickup_clearance"


def test_review_uses_only_checked_current_target_routes_and_preserves_state():
    _, _, state = placement()
    state["evolution"] = policy()
    state["feedback"] = {"kind": "plan_rejected", "details": {
        "stage": "admission", "kind": "pickup_descent_conflict", "target": "cup",
        "part": "palm", "surface_world_m": [.35, .12, .07],
        "view_hits": {"fixed": {"part": "palm"}, "wrist": {"part": "finger_minus_y"}}}}
    guidance = state["planning_guidance"]
    del guidance["wrist_pickup_surface"]
    options = guidance["pickup_options"]
    options["distractor"] = deepcopy(options["cup"])
    options["cup"]["ranked_local_approaches"].append({"route_id": "unchecked", "open_path_checked": False})
    options["cup"]["blocked_approach"] = {"phase": "transit", "part": "finger_plus_y"}
    routes = routes_for(state)
    assert {name for name, _, _ in routes.values()} == {"cup", "distractor"}
    original = deepcopy((state, routes))
    result = recovery_review(state, routes, loaded("pickup_clearance"))
    assert result == {"signal": "pickup_clearance", "target": "cup",
                      "checked_route_ids": [key for key in routes if key.startswith("cup/")],
                      "parts_in_blocked_approaches": ["finger_minus_y", "finger_plus_y", "palm"]}
    assert (state, routes) == original


def test_do_not_choose_from_focus_list_previous_views_or_ambiguous_blockers():
    _, _, state = placement()
    routes = routes_for(state)
    state["evolution"] = policy()
    state["feedback"] = {"kind": "pickup_descent_conflict", "details": {"part": "palm"},
                         "previous_waypoint": {"plan": {"focus_entity_ids": ["cup", "distractor"]}}}
    hit = {"kind": "pickup_descent_conflict", "target": "cup"}
    recovery = {"failed_on_earlier_views": [hit]}
    state["planning_guidance"]["pickup_recovery"] = recovery
    assert recovery_review(state, routes, loaded("pickup_clearance")) is None
    recovery["rejected_on_current_capture"] = [hit, {**hit, "target": "distractor"}]
    assert recovery_review(state, routes, loaded("pickup_clearance")) is None
    recovery["rejected_on_current_capture"] = [hit]
    result = recovery_review(state, routes, loaded("pickup_clearance"))
    assert result["checked_route_ids"] == list(routes)


def test_closed_gripper_can_report_shortfall_without_issuing_a_pickup_id():
    active, observation, state = attempted_pickup()
    state["observation"]["sensor_capture_sha256"] = observation["sensor_capture_sha256"]
    for key in ("robot.gripper_command", "robot.gripper_aperture_m"):
        state["observation"]["facts"]["values"][key]["value"] = observation["facts"][key]["value"]
    recovery = PickupRecovery()
    recovery.interrupted_pickup(active, "local_guard_failed", {"subtask": "lift"}, observation, observation["geometry"])
    state["planning_guidance"]["pickup_recovery"] = recovery.guidance("after")
    state["evolution"] = policy()
    state["feedback"] = {"kind": "local_guard_failed", "details": {"guard_failure": {"subtask_maintenance": [
        {"condition": {"kind": "fact_equals", "fact_ref": "robot.gripper_command", "value": "closed"}, "result": True},
        {"condition": {"kind": "metric_compare", "metric_ref": "robot.gripper_aperture_m", "op": "ge",
                       "value": .033}, "result": False}]}}}
    routes = routes_for(state)
    assert not routes
    assert recovery_review(state, routes, loaded("grip_loss")) == {
        "signal": "grip_loss", "target": "cup", "checked_route_ids": [], "aperture_shortfall_mm": 4.}


def test_motion_coverage_requires_enabled_architecture_and_matching_skill():
    state = {"feedback": {"kind": "motion_channels_cannot_reach_reference", "details": {
        "declared_axes": ["z"], "unactuated_error_world": {"rz": .55945}}}}
    skill = loaded("motion_axes")
    assert recovery_review(state, {}, skill) is None
    state["evolution"] = {**policy(), "mode": "shadow"}
    assert recovery_review(state, {}, skill) is None
    state["evolution"] = {"mode": "auto", "modules": []}
    assert recovery_review(state, {}, skill) is None
    state["evolution"] = {"mode": "auto", "modules": {"recovery_review": ["motion_stall"]}}
    assert recovery_review(state, {}, skill) is None
    state["evolution"] = policy()
    assert recovery_review(state, {}, loaded("motion_stall")) is None
    assert recovery_review(state, {}, skill) == {"signal": "motion_axes", "axes_if_reference_retained": ["z", "rz"]}


def test_stall_reports_above_tolerance_vector_errors_only_from_matching_execution():
    # Two orthogonal rotations require rotation composition, not component subtraction.
    execution = {"coordinate_frame": "world", "commanded_delta_m": [-.02, -.004, -.033],
                 "actual_delta_m": [.001, -.005, -.005], "target_position_tolerance_m": .005,
                 "commanded_rotation_delta_rad": [1., 0., 0.], "actual_rotation_delta_rad": [0., 1., 0.],
                 "target_orientation_tolerance_rad": .1}
    last = {"observation_id": 749, "waypoint_id": "wp_0005", "selected_subtask": "d", "execution": execution}
    state = {"evolution": policy(), "observation": {"observation_id": 749}, "recent_outcomes": [last],
             "feedback": {"kind": "no_local_motion_progress", "previous_waypoint": {"id": "wp_0005"},
                          "details": {"subtask": "d", "cursor": 3, "cause": "servo_timeout_budget_exhausted"}}}
    skill = loaded("motion_stall")
    result = recovery_review(state, {}, skill)
    assert result["last_command_residual_world_m_rad"] == pytest.approx(
        {"x": -.021, "z": -.028, "rx": .91252, "ry": -.91252, "rz": -.49851}, abs=1e-5)
    for change in ({"observation_id": 748}, {"waypoint_id": "wp_0001"}, {"selected_subtask": "b"}):
        state["recent_outcomes"] = [{**last, **change}]
        assert recovery_review(state, {}, skill) is None
