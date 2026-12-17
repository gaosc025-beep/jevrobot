"""Jev's local input is independent of planner geometry and archived trajectories."""
import json
from types import SimpleNamespace

import httpx
import pytest

from jev_robot.client import JevClient
from jev_robot.waypoint_control import ActiveWaypoint, channels
from jev_robot.waypoint_controller import execute
from jev_robot.waypoint_prompts import subtask_question
from jev_robot.waypoint_report import WaypointTraceView
from jev_robot.waypoint_schema import FactEquals, PlannerAnswer
from jev_robot.waypoint_task import Entity, Metric, base_spec
from jev_robot.waypoint_jev_context import channel_state, judgment_state


def scene():
    spec = base_spec("test", "Move the cup onto the shelf", "libero/test",
        {name: Entity(id=name, kind="rigid_body", interactive=True) for name in ("cup", "shelf", "distractor")},
        {"id": "goal", "kind": "predicate"}, {})
    for name in ("cup.left_contact", "shelf.supported", "distractor.right_contact"):
        spec.metrics[name] = Metric(entity_id=name.split(".")[0], kind="bool", unit="1", source="sim/contact")
    spec.events["support_started"] = "shelf.supported"
    spec.constraints = [FactEquals(kind="fact_equals", fact_ref="safety.clear", value=True)]
    return spec


def observe(spec, step=0, **changes):
    stamp = {"episode_id": "episode", "physics_step": step}
    values = {"robot.tcp_position": [0., 0., 0.], "robot.tcp_orientation": [0., 0., 0., 1.],
        "robot.gripper_command": "open", "safety.clear": True, "task.success": False,
        "cup.left_contact": False, "shelf.supported": False, "shelf.z_m": .123456789123,
        "distractor.right_contact": True, **changes}
    return {**stamp, "task_spec_hash": spec.fingerprint, "observation_id": step + 1,
        "sim_seconds": step * .05, "monitor_interval_seconds": .05, "events": [],
        "facts": {key: {**stamp, "availability": "known", "value": value} for key, value in values.items()},
        "robot": {"gripper_positions": [.03, -.03]}, "evaluation": {"task_success": values["task.success"]},
        "geometry": {"cup": {"local_collision_vertices_m": [[1., 2., 3.]] * 1000}}}


def plan():
    reached = dict(kind="pose_reached", motion_ref="motion", position_tolerance_m=.005, orientation_tolerance_rad=.1)
    closed = dict(kind="fact_equals", fact_ref="robot.gripper_command", value="closed")
    common = dict(entry_when=None, maintain=[], repeat_policy="until_done", limits=dict(max_decisions=5))
    return PlannerAnswer.model_validate(dict(
        status="waypoint", summary="Approach and close", evidence_refs=[], observation_request=None, blocking_reason=None,
        waypoint=dict(command="Approach the cup and close the jaws", goal_links=["goal"], focus_entity_ids=["cup"],
            motion=dict(kind="pose", frame_id="world", anchor_policy="freeze_at_activation",
                position=dict(mode="target", value_m=[.04, -.01, 0.]),
                orientation=dict(mode="hold_activation", quaternion_xyzw=None)),
            subtasks=[
                dict(**common, id="approach", mode="translate", command="Approach the cup", motion_ref="motion",
                     axes=["x", "y", "z"], gripper_target=None, done_when=reached, after=[]),
                dict(**common, id="pinch", mode="gripper", command="Close the jaws", motion_ref=None,
                     axes=[], gripper_target="close", done_when=closed, after=["approach"])],
            completion=dict(test=dict(kind="all", conditions=[reached, closed]),
                            temporal=dict(mode="current", hold_seconds=0.)),
            invariants=[], expected_effects=[], required_capabilities=[])))


def test_only_referenced_facts_and_events_are_exposed_with_current_validity():
    spec = scene()
    current = observe(spec)
    proposal = plan().model_dump()
    wp = proposal["waypoint"]
    wp["completion"]["test"] = dict(kind="all", conditions=[
        dict(kind="event_observed", event_ref="support_started", since="waypoint_activation"),
        dict(kind="not", condition=dict(kind="metric_compare", metric_ref="shelf.z_m",
                                       op="lt", value=.1, unit="m"))])
    wp["invariants"] = [dict(kind="fact_equals", fact_ref="shelf.supported", value=True)]
    wp["expected_effects"] = [dict(metric_ref="cup.z_m", trend="increase")]
    current["events"] = [dict(event_ref="support_started", sequence=1, episode_id="episode")]
    active = ActiveWaypoint.activate(PlannerAnswer.model_validate(proposal), spec, current, 1)
    current["facts"]["cup.left_contact"].update(availability="stale", value=True)
    current["facts"]["shelf.supported"].update(physics_step=-1, value=True)
    state = judgment_state(active, current, active.enabled(current), active.execution_evidence(current))
    assert state["facts"]["shelf.z_m"] == .123456789123
    assert state["facts"]["cup.left_contact"] is None
    assert state["facts"]["shelf.supported"] is None
    assert state["facts"]["cup.z_m"] is None
    assert state["events_since_activation"] == {"support_started": False}
    assert "distractor" not in json.dumps(state)
    assert state["execution_evidence"]["waypoint_invariants"] == [None]
    assert state["enabled_subtasks"] == []
    current["events"].append(dict(event_ref="support_started", sequence=2, episode_id="episode"))
    active.refresh(current)
    state = judgment_state(active, current, [], active.execution_evidence(current))
    assert state["events_since_activation"] == {"support_started": True}
    assert state["local_completion_result"] is True
    assert state["finish_eligible"] is None


def test_gripper_only_gets_current_command_and_focus_contact():
    spec = scene()
    current = observe(spec)
    active = ActiveWaypoint.activate(plan(), spec, current, 1)
    task = active.plan.subtasks[1]
    current["facts"]["robot.gripper_command"].update(episode_id="old", value="closed")
    questions, errors = channels(active, task, current)
    state = channel_state(active, task, current, errors)
    assert state["facts"] == {"robot.gripper_command": None, "cup.left_contact": False}
    assert state["gripper_positions"] == [.03, -.03]
    assert state["selected_subtask"] == {"id": "pinch", "mode": "gripper", "gripper_target": "close"}
    assert set(questions["gripper"]["criteria"]) == {"close", "hold"}
    assert "closed" not in json.dumps(state)
    assert "distractor" not in json.dumps(questions)
    assert "channel_errors" not in state


def test_wait_keeps_temporal_acceptance_and_has_no_channel_request():
    spec = scene()
    proposal = plan().model_dump()
    proposal["waypoint"].update(motion={"kind": "none"}, command="Wait for support",
        completion=dict(test=dict(kind="fact_equals", fact_ref="shelf.supported", value=True),
                        temporal=dict(mode="continuous", hold_seconds=.1)),
        subtasks=[dict(id="settle", command="Wait for support", mode="wait", motion_ref=None, axes=[],
                       gripper_target=None, entry_when=None, maintain=[], done_when=dict(kind="local_completion"),
                       after=[], repeat_policy="until_done", limits=dict(max_decisions=5))])
    active = ActiveWaypoint.activate(PlannerAnswer.model_validate(proposal), spec, observe(spec), 1)
    for step, supported, expected in [(1, True, False), (2, False, False), (3, True, False),
                                      (4, True, False), (5, True, True)]:
        current = observe(spec, step, **{"shelf.supported": supported})
        active.refresh(current)
        offered = active.enabled(current)
        state = judgment_state(active, current, offered, active.execution_evidence(current))
        assert state["finish_eligible"] is expected
        assert state["execution_evidence"]["test_result"] is supported
        assert "segment" not in state
        assert state["enabled_subtasks"] == ([] if expected else ["settle"])
        if offered:
            assert channels(active, offered[0], current) == ({}, {})
    assert state["execution_evidence"]["observed_hold_seconds"] == pytest.approx(.1)


def test_reference_hold_error_and_options_are_preserved():
    spec = scene()
    proposal = plan()
    proposal.waypoint.subtasks[0].axes = ["x", "y"]
    active = ActiveWaypoint.activate(proposal, spec, observe(spec), 1)
    current = observe(spec, 1, **{"robot.tcp_position": [0., 0., .004]})
    task = active.plan.subtasks[0]
    questions, errors = channels(active, task, current)
    state = channel_state(active, task, current, errors)
    assert state["channel_errors"]["z"]["reference_hold"] is True
    assert state["channel_errors"]["z"]["error"] == -.004
    assert set(questions["z"]["criteria"]) == {"negative", "hold"}
    assert task.axes == ["x", "y"]


def test_sensor_questions_use_measured_command_and_skip_unchanged_axis():
    spec = scene()
    spec.source = "robot_sensors/test"
    current = observe(spec, **{"robot.gripper_aperture_m": .038, "robot.bilateral_contact": False})
    active = ActiveWaypoint.activate(plan(), spec, current, 1)
    evidence = active.execution_evidence(current, waypoint_only=True, ignore_sensor_effects=True)
    state = judgment_state(active, current, active.enabled(current), evidence)
    question = subtask_question(active, active.enabled(current), False, allow_snapshot=False)
    assert "reobserve" not in question["criteria"]
    assert state["acceptance_basis"] == "measured_tcp_pose_and_robot_commands"
    assert "task.success" not in state["facts"]
    assert state["facts"]["robot.gripper_aperture_m"] == .038
    assert state["facts"]["robot.bilateral_contact"] is False
    task = active.plan.subtasks[0]
    questions, errors = channels(active, task, current)
    assert set(questions) == {"x", "y"}
    assert errors["z"]["error_class"] == "within_tolerance"
    assert set(channel_state(active, task, current, errors)["channel_errors"]) == set(questions)
    assert spec.instruction not in json.dumps(questions)


@pytest.mark.parametrize("stale_on", [None, 2, 3])
def test_truth_wire_and_replay_are_independent(tmp_path, monkeypatch, stale_on):
    """Run both layers, reject a premature finish, then verify a real local finish."""
    monkeypatch.setenv("JEV_ROBOT_RUN_DIR", str(tmp_path))
    monkeypatch.setenv("TYPESAFE_API_KEY", "test")
    monkeypatch.setenv("TYPESAFE_MODEL", "jev-latest")
    spec = scene()
    current = observe(spec)
    calls, planning = [], []

    class Planner:
        calls = requests = 0

        def plan(self, state, **kwargs):
            planning.append(state)
            self.calls += 1
            self.requests += 1
            return plan()

        def summary(self):
            return {"calls": self.calls}

        def close(self):
            pass

    def execute_motion(motion):
        nonlocal current
        current = observe(spec, current["physics_step"] + 1, **{
            "robot.tcp_position": motion.target,
            "robot.gripper_command": "closed" if motion.gripper == "close" else "open"})
        return {"actual_seconds": .05, "stop_reason": motion.monitor(), "ik": {"private": "IK debug data"}}

    def reply(request):
        nonlocal current
        assert len(request.content) < 5000
        assert b"distractor" not in request.content and b"IK debug data" not in request.content
        body = json.loads(request.content)
        assert body.keys() == {"model", "questions", "state"}
        calls.append(body)
        if len(calls) == stale_on:
            current = observe(spec, **{"distractor.right_contact": False})
        answers = {}
        for key, question in body["questions"].items():
            options = question["criteria"]
            choice = "finish" if len(calls) == 1 else next(iter(options))
            answers[key] = {"choice": choice, "type": "choice",
                            "probabilities": {opt: float(opt == choice) for opt in options}}
        return httpx.Response(200, json={"model": "jev-test", "answers": answers,
                                     "usage": {"input_tokens": 12, "output_tokens": 1}})

    robot = SimpleNamespace(bind_waypoint_task=lambda **kwargs: spec.model_dump(),
        set_waypoint_contact_profile=lambda profile: None,
        read_waypoint_observation=lambda: current, execute_waypoint_motion=execute_motion)
    report = execute(robot, None, {"instruction": spec.instruction, "use_simulator_truth": True,
        "max_calls": 6, "max_gpt_calls": 1, "max_context_bytes": 5000},
        client_factory=lambda **opts: JevClient(transport=httpx.MockTransport(reply), **opts),
        planner_factory=lambda **opts: Planner())

    assert report["finish_rejections"] == 1
    if stale_on:
        assert report["last_failure"]["kind"] == ("stale_jev_answer" if stale_on == 2 else "stale_motor_answer")
        assert report["executed_actions"] == 0
        return
    assert report["calls"] == 6 and report["executed_actions"] == 2
    assert report["waypoints"][0]["status"] == "completed"
    assert report["completion"] is None  # The official task is still unfinished.
    assert len(planning) == 1 and "distractor" in planning[0]["task_spec"]["entities"]
    assert len(planning[0]["observation"]["geometry"]["cup"]["local_collision_vertices_m"]) == 1000
    assert report["history"][0]["execution"]["ik"]["private"] == "IK debug data"
    start, retry, motor, handoff, grip, finish = calls
    assert start["state"]["finish_eligible"] is False
    assert retry["state"]["feedback"]["kind"] == "finish_rejected"
    assert start["state"]["enabled_subtasks"] == retry["state"]["enabled_subtasks"] == ["approach"]
    assert {k: list(q["criteria"]) for k, q in motor["questions"].items()} == {
        "x": ["positive", "hold"], "y": ["negative", "hold"]}
    assert motor["state"]["channel_errors"]["y"]["error"] == -.01
    assert "facts" not in motor["state"] and "objective" not in motor["state"]
    assert handoff["state"]["feedback"]["subtask"] == "approach"
    assert handoff["state"]["enabled_subtasks"] == ["pinch"]
    assert grip["state"]["selected_subtask"]["gripper_target"] == "close"
    assert finish["state"]["finish_eligible"] is True
    assert finish["state"]["enabled_subtasks"] == []
    assert set(finish["questions"]["action"]["criteria"]) == {"finish", "reobserve", "replan"}
    trace = WaypointTraceView(tmp_path / "jev" / "trace.jsonl")
    events, _ = trace.read()
    last = next(e["data"] for e in events if e["type"] == "waypoint_jev_state")
    assert last["state"] == finish["state"] and last["questions"] == finish["questions"]
    record, = trace.waypoint_records()
    assert record["snapshot"]["subtask_states"] == {"approach": "completed", "pinch": "completed"}
    assert record["execution_evidence"]["local_completion"]["verified"]
    assert record["requests"][3]["context"]["channel_errors"] == motor["state"]["channel_errors"]
