"""Cross-episode planning hints stay scoped, bounded and separate from execution."""
from copy import deepcopy
from hashlib import sha256
import json

import pytest
from test_waypoint_pickup_routes import placement, routes_for
from test_waypoint_planning_wire import relay

from jev_robot.waypoint_control import validate_answer
from jev_robot.waypoint_lessons import learned_skills
from jev_robot.waypoint_skills import load_applicable_skills


def policy(*rules):
    return {"mode": "auto", "rules": [
        {"signal": signal, "scope": scope, "strategy": strategy} for signal, scope, strategy in rules]}


def test_live_failure_prefers_matching_scope_and_past_strategy_only_for_current_signal():
    _, _, state = placement()
    state["feedback"] = {"kind": "pickup_lift_guard", "details": {"reason": "payload_lost_during_lift"}}
    state["evolution"] = policy(
        ("pickup_clearance", "*", "turn"),
        ("grip_loss", "*", "release"),
        ("grip_loss", "mug_reorientation", "reposition"),
        ("grip_loss", "placing", "regrasp"),
        ("grip_loss", "placing", "inspect"),
        ("placement", "placing", "release"),
    )
    original = deepcopy(state)
    skills = load_applicable_skills(state, sensor_mode=True)
    correction, reminder = learned_skills(state, skills, sensor_mode=True)
    assert correction["id"] == "experience_grip_loss"
    assert "another measured contact" in correction["content"]
    assert reminder["id"] == "experience_pickup_clearance"
    assert "turn with clearance" not in reminder["content"].lower()
    for lesson in correction, reminder:
        assert lesson["sha256"] == sha256(lesson["content"].encode()).hexdigest()
    assert state == original
    state["feedback"] = {"kind": "previous_waypoint_completed"}
    assert learned_skills(state, skills, sensor_mode=True) == [reminder]


@pytest.mark.parametrize("mode,sensor", [("auto", False), ("shadow", True), ("off", True), ("other", True)])
def test_disabled_or_privileged_plans_never_receive_lesson(mode, sensor):
    evolution = policy(("motion_axes", "*", "reposition"))
    state = {"evolution": dict(evolution, mode=mode), "feedback": {"kind": "motion_channels_cannot_reach_reference"}}
    assert not learned_skills(state, [], sensor_mode=sensor)


@pytest.mark.parametrize("feedback,expected", [
    ({"kind": "no_local_motion_progress"}, "motion_stall"),
    ({"kind": "plan_rejected", "details": {"stage": "protocol"}}, "protocol"),
    ({"kind": "plan_rejected", "details": {"stage": "admission"}}, "preflight"),
    ({"kind": "container_placement_guard"}, "placement"),
])
def test_generic_rule_without_strategy_matches_its_own_failure(feedback, expected):
    state = {"feedback": feedback, "evolution": policy((expected, "*", None), ("motion_axes", "*", "turn"))}
    lesson, = learned_skills(state, [], sensor_mode=True)
    assert lesson["id"] == "experience_" + expected
    assert "previous recovery" not in lesson["content"]


def test_unrecognized_rules_unrelated_scopes_and_missing_feedback_have_no_effect():
    state = {"feedback": {"kind": "motion_channels_cannot_reach_reference"}}
    assert not learned_skills(state, [], sensor_mode=True)
    state["evolution"] = policy(("motion_axes", "turning", "turn"), ("unknown", "*", None),
                                ("motion_axes", "*", "invented"), ("motion_axes", [], "turn"),
                                (["motion_axes"], "*", None), ("motion_axes", "*", {}))
    state["evolution"]["rules"].extend([None, "custom prompt", {}])
    state["evolution"]["rules"].append({"signal": "motion_axes", "scope": "unknown"})
    assert not learned_skills(state, [{"id": "placing"}, {"id": "unknown"}], sensor_mode=True)
    state["evolution"] = policy(("motion_axes", "*", "reposition"))
    correction, = learned_skills(state, [], sensor_mode=True)
    assert correction["id"] == "experience_motion_axes"
    assert "clear path" in correction["content"]
    del state["feedback"]
    assert not learned_skills(state, [], sensor_mode=True)


def test_preventive_cues_respect_current_capture_and_protected_payload():
    state = {"evolution": policy(("grip_loss", "*", "inspect"), ("placement", "*", "release")),
             "observation": {"sensor_capture_sha256": "now"}}
    guidance = state["planning_guidance"] = {"wrist_pickup_surface": {
        "status": "measured", "target": "cup", "capture_sha256": "before"}}
    assert not learned_skills(state, [], sensor_mode=True)
    guidance["wrist_pickup_surface"]["capture_sha256"] = "now"
    pickup, = learned_skills(state, [], sensor_mode=True)
    assert pickup["id"] == "experience_grip_loss" and "fresh view" not in pickup["content"]
    guidance.update(leave_in_place={"cup": {}}, placement_centers_world=[{"payload_id": "cup"}])
    assert not learned_skills(state, [], sensor_mode=True)
    guidance["placement_centers_world"].append({"payload_id": "other"})
    landing, = learned_skills(state, [], sensor_mode=True)
    assert landing["id"] == "experience_placement" and "release only" not in landing["content"].lower()


def test_local_relay_sends_only_template_and_keeps_pickup_contract(tmp_path, monkeypatch):
    monkeypatch.setenv("JEV_COMPACT_PLANNER_OUTPUT", "1")
    spec, _, state = placement()
    state["feedback"] = {"kind": "pickup_descent_conflict"}
    state["evolution"] = policy(("pickup_clearance", "placing", "inspect"))
    state["evolution"].update(control_rules=[], signal="pickup_clearance")
    state["evolution"]["rules"][0]["content"] = "ARCHIVE_COMMAND_MUST_STAY_LOCAL"
    identifier, = routes_for(state)
    choice = {"plan": {"status": "pickup", "route_id": identifier, "command": "Test lift the cup"}}
    skills = load_applicable_skills(state, sensor_mode=True)
    lesson, = learned_skills(state, skills, sensor_mode=True)
    calls = []
    planner = relay(tmp_path, iter([choice, choice]), calls)
    try:
        upgraded = planner.plan(state, revision=1, replan=True)
        state["evolution"]["mode"] = "shadow"
        baseline = planner.plan(state, revision=2, replan=True)
    finally:
        planner.close()
    validate_answer(upgraded, spec)
    assert upgraded == baseline
    active, shadow = calls
    assert "ARCHIVE_COMMAND_MUST_STAY_LOCAL" not in json.dumps(calls)
    assert "fresh view" in lesson["content"]
    assert lesson["content"] in active["instructions"] and lesson["content"] not in shadow["instructions"]
    assert active["text"] == shadow["text"] and active["input"] == shadow["input"]
    archived = json.loads((tmp_path / "waypoint/gpt/0001-request.json").read_text())
    assert {"id": lesson["id"], "sha256": lesson["sha256"]} in archived["loaded_skills"]
    assert archived["context_metrics"]["changed_experience_signal"] == "pickup_clearance"
    assert "changed_experience_signal" not in planner.last_metrics
