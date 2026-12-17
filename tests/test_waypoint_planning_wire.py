"""Both GPT input views and on-wire plans use the real client/decoder with a local relay."""
from copy import deepcopy
import json

import httpx
import numpy as np
import pytest

from cap_policy.agents.agent_client import AgentConfig
from jev_robot.waypoint_context import _truth_geometry, _values, observation_context, planner_context
from jev_robot.waypoint_control import validate_answer
from jev_robot.waypoint_planner import WaypointPlanner, planner_output_schema
from jev_robot.waypoint_reply import parse_proposal, unwrap_reply
from jev_robot.waypoint_sensor_wire import wire_answer
from test_waypoint_jev_context import observe, plan, scene


def response(payload):
    return httpx.Response(200, json={"status": "completed",
        "usage": {"input_tokens": 120, "output_tokens": 20},
        "output": [{"type": "message", "content": [{"type": "output_text", "text": json.dumps(payload)}]}]})


def relay(tmp_path, replies, calls):
    def handler(request):
        calls.append(json.loads(request.content))
        return response(next(replies))

    return WaypointPlanner(archive=tmp_path, check_stop=lambda: None, emit=lambda *_: None, max_calls=3,
        config=AgentConfig(base_url="https://relay.invalid", api_key="test-secret", model="test-model",
                           reasoning_effort="high"), transport=httpx.MockTransport(handler))


def reply(sensor, compact, *, canonical=None):
    data = canonical or plan().model_dump()
    if compact:
        data = wire_answer(data, sensor=sensor, expand=False)
    if data["status"] == "waypoint":
        data["waypoint"].pop("arm")
        data["waypoint"].pop("wrist_pickup_target")
    return {("plan" if compact else "answer"): data} if sensor else data


@pytest.mark.parametrize("sensor", [True, False])
@pytest.mark.parametrize("compact", [True, False])
def test_planner_request_decodes_preserves_contract_and_archives_separate_state(tmp_path, monkeypatch, sensor, compact):
    monkeypatch.setenv("JEV_COMPACT_PLANNER_OUTPUT", "1" if compact else "0")
    spec = scene()
    if sensor:
        spec.source = "robot_sensors/test"
    current = observe(spec)
    state = {"task_spec": spec.model_dump(), "task_spec_hash": spec.fingerprint,
             "observation": observation_context(current, spec), "budget": {"max_decisions": 20}}
    args = {}
    if sensor:
        state["sensor_views"] = {"views": [{"camera": "fixed"}], "image_order": ["fixed RGB", "fixed metric depth"]}
        args["images"] = [np.zeros((32, 32, 3), np.uint8)] * 2
    original = deepcopy(state)
    calls = []
    planner = relay(tmp_path, iter([reply(sensor, compact)]), calls)
    try:
        answer = planner.plan(state, revision=1, **args)
    finally:
        planner.close()
    validate_answer(answer, spec)
    assert state == original
    assert answer.waypoint == plan().waypoint
    assert (planner.calls, planner.input_tokens, planner.output_tokens) == (1, 120, 20)
    wire, = calls
    schema = wire["text"]["format"]["schema"]
    content = wire["input"][0]["content"]
    sent = json.loads(content[0]["text"])
    assert len(content) == (3 if sensor else 1)
    assert wire["model"] == "test-model" and wire["reasoning"] == {"effort": "high"}
    assert sent["observation"]["facts"]["shelf.z_m"] == .123456789123
    assert "budget" not in sent and "geometry" not in sent["observation"]
    assert sent["planner_context_format"] == "waypoint-v3"
    assert ("motion_ref" not in schema["$defs"]["TranslateSubtask"]["properties"]) == compact
    assert ("anchor_policy" not in schema["$defs"]["PoseMotion"]["properties"]) == compact
    assert schema["$defs"]["EventObserved"]["properties"]["event_ref"]["enum"] == ["support_started"]
    if sensor:
        assert schema["required"] == (["plan"] if compact else ["answer"])
        assert ("repeat_policy" not in schema["$defs"]["TranslateSubtask"]["properties"]) == compact
    else:
        assert "repeat_policy" in schema["$defs"]["TranslateSubtask"]["properties"]
    if compact:
        assert answer.summary == answer.waypoint.command
    directory = tmp_path / "waypoint" / "gpt"
    assert json.loads((directory / "0001-source-state.json").read_text()) == original
    saved = json.loads((directory / "0001-request.json").read_text())
    assert saved["state"] == sent and saved["schema"] == schema
    assert saved["context_metrics"]["source_state_bytes"] == (directory / "0001-source-state.json").stat().st_size
    assert saved["context_metrics"]["input_image_count"] == len(content) - 1


@pytest.mark.parametrize("sensor", [True, False])
def test_unavailable_event_conditions_are_not_offered(sensor):
    spec = scene()
    if sensor:
        spec.source = "robot_sensors/test"
    spec.events.clear()
    schema = planner_output_schema({}, spec=spec)
    assert "EventObserved" not in json.dumps(schema)
    assert schema["$defs"]["Temporal"]["properties"]["mode"]["enum"] == ["current", "continuous"]


@pytest.mark.parametrize("new_capture", [True, False])
def test_targeted_repair_only_on_same_capture_keeps_limits(tmp_path, monkeypatch, new_capture):
    monkeypatch.delenv("JEV_COMPACT_PLANNER_OUTPUT", raising=False)
    spec = scene()
    spec.source = "robot_sensors/test"
    observation = dict(observation_context(observe(spec), spec), sensor_capture_sha256="original")
    state = {"task_spec": spec.model_dump(), "task_spec_hash": spec.fingerprint, "observation": observation}
    calls = []
    replacement = {"repair": {"focus_entity_ids": ["shelf"]}}
    planner = relay(tmp_path, iter([reply(True, True), reply(True, True) if new_capture else replacement]), calls)
    try:
        first = planner.plan(state, revision=1)
        state["feedback"] = {"kind": "plan_rejected", "details": {
            "proposed": first.model_dump(), "stage": "protocol", "consecutive_rejections": 1,
            "violations": [{"path": ["waypoint", "focus_entity_ids"], "type": "invalid_references"}]}}
        observation.update(physics_step=1, sensor_capture_sha256="changed" if new_capture else "original")
        second = planner.plan(state, revision=2, replan=True)
    finally:
        planner.close()
    schema = calls[1]["text"]["format"]["schema"]
    assert schema["required"] == (["plan"] if new_capture else ["repair"])
    assert second.waypoint.focus_entity_ids == (["cup"] if new_capture else ["shelf"])
    assert second.waypoint.subtasks == first.waypoint.subtasks
    sent = json.loads(calls[1]["input"][0]["content"][0]["text"])
    assert sent["feedback"]["details"]["proposed"]["waypoint"]["subtasks"][0]["limits"] == {"max_decisions": 5}


def test_constant_fields_are_restored_without_inferring_thresholds_or_changing_contact_choices():
    spec = scene()
    canonical = plan().model_dump()
    wp = canonical["waypoint"]
    wp["subtasks"][0].update(contact_profile_ref="cup-contact", repeat_policy="once")
    wp["completion"]["test"]["conditions"].append({"kind": "event_observed", "event_ref": "support_started",
                                                "since": "waypoint_activation"})
    wire = wire_answer(canonical, sensor=False, expand=False, contact_profiles=True)
    assert wire["waypoint"]["subtasks"][0]["repeat_policy"] == "once"
    assert wire["waypoint"]["subtasks"][1]["contact_profile_ref"] is None
    assert "since" not in wire["waypoint"]["completion"]["test"]["conditions"][-1]
    decoded = unwrap_reply(wire, sensor=False)
    assert decoded["waypoint"] == canonical["waypoint"]
    wire["waypoint"]["motion"]["anchor_policy"] = "follow_frame"
    with pytest.raises(ValueError, match="conflicts"):
        unwrap_reply(wire, sensor=False)
    del decoded["waypoint"]["subtasks"][0]["done_when"]["position_tolerance_m"]
    with pytest.raises(ValueError, match="position_tolerance_m"):
        parse_proposal(decoded, spec, set())
    with pytest.raises(ValueError, match="status"):
        unwrap_reply({"plan": {"status": []}}, sensor=True)
    with pytest.raises(ValueError, match="conflicts"):
        unwrap_reply({"plan": {"status": "task_complete", "blocking_reason": "contradicts status"}}, sensor=True)
    blocked = parse_proposal(unwrap_reply({"status": "blocked", "blocking_reason": "x" * 1600}, sensor=False), spec, set())
    assert len(blocked.summary) == 1500 and len(blocked.blocking_reason) == 1600


def test_no_stale_facts_or_mesh_to_box_conversion():
    current = dict(episode_id="new", physics_step=4)
    snapshot = dict(common_metadata=current, values={
        key: dict(availability="known", value=42, **info)
        for key, info in (("current", {}), ("past", dict(physics_step=1)), ("other", dict(episode_id="old")))})
    snapshot["values"]["missing"] = dict(availability="stale", value=33)
    assert _values(snapshot, current=current) == dict(current=42, past=None, other=None, missing=None)
    vertices = np.array([[x, y, z] for x in (0., .1) for y in (0., .2) for z in (0., .3)])
    part = dict(vertex_range_half_open=[0, 8], joint_refs=["joint:hinge"], mesh=False)
    shape = dict(local_collision_vertices_m=vertices.tolist(), collision_parts=[part])
    box = _truth_geometry(shape)
    assert box["joint_refs_by_box_index"] == {"0": ["joint:hinge"]}
    assert box["local_boxes_center_and_half_edges_m"][0][0] == [.05, .1, .15]
    part["mesh"] = True
    assert _truth_geometry(shape) == shape
    spec = scene()
    original = observe(spec)
    original["facts"]["cup.left_contact"]["availability"] = "stale"
    assert planner_context(dict(task_spec=spec.model_dump(), observation=original))["observation"]["facts"]["cup.left_contact"] is None


@pytest.mark.parametrize("sensor", [True, False])
def test_short_pose_arrays_preserve_partial_axes_modes_and_validation(sensor):
    spec = scene()
    canonical = plan().model_dump()
    motion = canonical["waypoint"]["motion"]
    motion["position"]["axes"] = ["x", "z"]
    motion["orientation"] = dict(mode="target", quaternion_xyzw=[0., 0., 0., 1.])
    original = deepcopy(canonical)
    wire = wire_answer(canonical, sensor=sensor, expand=False)
    assert wire["waypoint"]["motion"]["position"] == motion["position"]
    assert wire["waypoint"]["motion"]["orientation"] == [0., 0., 0., 1.]
    assert wire_answer(wire, sensor=sensor, expand=True)["waypoint"]["motion"] == motion
    wire["waypoint"]["motion"]["orientation"] = [0., 0., 0., 0.]
    assert canonical == original
    with pytest.raises(ValueError, match="Quaternion"):
        parse_proposal(wire_answer(wire, sensor=sensor, expand=True), spec, set())
    motion["position"] = dict(mode="hold_activation", value_m=None, axes=["x", "y", "z"])
    motion["orientation"] = dict(mode="unconstrained", quaternion_xyzw=None)
    wire = wire_answer(canonical, sensor=sensor, expand=False)
    assert wire["waypoint"]["motion"]["position"] == "hold_activation"
    assert wire["waypoint"]["motion"]["orientation"] == "unconstrained"
    assert wire_answer(wire, sensor=sensor, expand=True)["waypoint"]["motion"] == motion


def test_sensor_fact_shortcut_only_omits_equal_values():
    from jev_robot.waypoint_context import sensor_facts

    facts = {"block.position": [.2, .3, .4], "block.x_m": .2, "block.y_m": .300001, "block.z_m": None,
             "marker.position": None, "marker.x_m": .5, "robot.tcp_position": [.2, .3, .4]}
    assert sensor_facts(facts) == {k: v for k, v in facts.items() if k != "block.x_m"}
