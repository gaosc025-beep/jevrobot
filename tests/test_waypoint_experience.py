"""Episode scoring, bounded evidence and one-step recovery attribution."""

import json

import pytest

from jev_robot.waypoint_experience import extract_episode, failure_signal
from jev_robot.waypoint_schema import CONTROL_MODE, PROTOCOL
from jev_robot.waypoint_sensors import SENSOR_PROFILE


def episode(*records):
    summary = {"mode": "run", "status": "succeeded", "observation_mode": "rgbd",
               "result": {"program_status": "completed", "task_success": True}}
    report = {"protocol": PROTOCOL, "control_mode": CONTROL_MODE, "status": "completed",
              "observation_profile": SENSOR_PROFILE, "use_simulator_truth": False,
              "independent_task_success": True, "waypoint_records": list(records)}
    return summary, report


def failed(kind="no_local_motion_progress", /, **details):
    return {"status": "invalidated", "failure": {"kind": kind, "details": details}}


@pytest.mark.parametrize("source,field,value", [
    (0, "mode", "preview"), (0, "status", "running"), (0, "observation_mode", "rgb"),
    (1, "protocol", "different"), (1, "status", "running"), (1, "control_mode", "vlm-direct"),
    (1, "use_simulator_truth", True), (1, "observation_profile", "other"),
])
def test_ignore_nonterminal_and_incompatible_archives(source, field, value):
    args = episode()
    args[source][field] = value
    assert extract_episode(*args) is None


def test_only_independent_score_can_confirm_or_disprove_completion():
    summary, report = episode()
    assert extract_episode(summary, report)["outcome"] == "success"
    report["independent_task_success"] = False
    assert extract_episode(summary, report)["outcome"] == "unscored"
    summary.update(status="failed", result={"task_success": False, "program_status": "completed"})
    report.update(completion={"verified": True, "source": "robot_sensor_verifier"}, false_completion=True)
    evidence = extract_episode(summary, report)
    assert evidence["outcome"] == "failure" and evidence["false_completion"]


def test_controller_stops_distinguish_task_limits_from_service_and_unknown_errors():
    summary, report = episode(failed())
    summary.update(status="failed", result={"task_success": False, "program_status": "stopped"})
    report.update(status="stopped", independent_task_success=False, error="Waypoint GPT request budget exhausted")
    assert extract_episode(summary, report)["outcome"] == "failure"
    for error in ("Jev ReadTimeout: response timed out", "Unexpected model output", None):
        report["error"] = error
        assert extract_episode(summary, report)["outcome"] == "unscored"
    summary["result"]["task_success"] = report["independent_task_success"] = True
    assert extract_episode(summary, report)["outcome"] == "unscored"


def test_cancelled_attempt_retains_measured_progress_without_an_episode_score():
    summary, report = episode({"id": "wp_0000", "status": "observation_only"}, failed(),
                              {"status": "completed"}, {"status": "cancelled"})
    summary.update(status="cancelled", result={"task_success": None})
    report.update(status="cancelled", independent_task_success=None)
    row = extract_episode(summary, report)
    assert row["outcome"] == "unscored" and not row["false_completion"]
    assert row["wp_count"] == 2 and row["completed"] == 1
    assert row["failures"] == row["recoveries"] == {"motion_stall": 1}
    assert not row["strategies"]


def test_grip_loss_needs_closed_command_and_failed_mandatory_aperture_minimum():
    closed = {"condition": {"kind": "fact_equals", "fact_ref": "robot.gripper_command",
                            "value": "closed"}, "result": True}
    low = {"condition": {"kind": "metric_compare", "metric_ref": "robot.gripper_aperture_m",
                         "op": "ge", "value": .02}, "result": False}
    checks = [closed, low]
    guard = failed("local_guard_failed", guard_failure={"subtask_maintenance": checks})["failure"]
    replan = failed("jev_requested_replan",
                    execution_evidence={"local_completion": {"condition_results": checks}})["failure"]
    assert failure_signal(guard) == failure_signal(replan) == "grip_loss"
    for result in (None, True):
        low["result"] = result
        assert failure_signal(guard) is None
    low["result"] = False
    low["condition"]["op"] = "le"
    assert failure_signal(guard) is None
    low["condition"]["op"] = "ge"
    checks.append({"condition": {"kind": "any"}, "result": False})
    assert failure_signal(replan) is None
    checks[:] = [low]  # An open-hand descent can also miss an aperture minimum.
    assert failure_signal(guard) is None


@pytest.mark.parametrize("kind,details,signal", [
    ("plan_rejected", {"stage": "protocol"}, "protocol"),
    ("plan_rejected", {"stage": "admission"}, "preflight"),
    ("plan_rejected", {"stage": "admission", "kind": "pickup_descent_conflict"}, "pickup_clearance"),
    ("plan_rejected", {"stage": "preflight", "pickup_sweep_conflict": {"part": "palm"}}, "pickup_clearance"),
    ("pickup_descent_conflict", {}, "pickup_clearance"),
    ("pickup_lift_guard", {"reason": "payload_lost_during_lift"}, "grip_loss"),
    ("container_placement_guard", {"reason": "suspected_payload_slip"}, "grip_loss"),
    ("container_placement_guard", {"reason": "destination_reference_moved"}, "placement"),
    ("motion_channels_cannot_reach_reference", {}, "motion_axes"),
    ("jev_requested_replan", {}, None),
    ("request_failed", {"error": "motion_channels_cannot_reach_reference"}, None),
])
def test_online_and_archived_feedback_use_the_same_labels(kind, details, signal):
    record = failed(kind, **details)
    assert failure_signal(record["failure"]) == signal
    row = extract_episode(*episode(record, {"status": "superseded_by_task_completion"}))
    assert row["failures"] == row["recoveries"] == ({signal: 1} if signal else {})
    assert row["completed"] == 0 and not row["strategies"]


@pytest.mark.parametrize("strategy,plan", [
    ("inspect", {"wrist_pickup_target": "target", "subtasks": [{"mode": "rotate"}]}),
    ("regrasp", {"subtasks": [{"mode": "gripper", "gripper_target": command} for command in ("open", "close")]}),
    ("release", {"subtasks": [{"mode": "gripper", "gripper_target": "open"}]}),
    ("turn", {"subtasks": [{"mode": "pose", "axes": ["z", "ry"]}]}),
    ("reposition", {"subtasks": [{"mode": "translate", "axes": ["z"]}]}),
])
def test_recovery_belongs_only_to_the_latest_interruption_and_the_next_local_completion(strategy, plan):
    done = {"status": "completed", "snapshot": {"plan": plan}}
    row = extract_episode(*episode(failed(), failed("pickup_descent_conflict"), failed("pickup_descent_conflict"),
                                   {"status": "observation_only"}, done, done))
    assert row["failures"] == {"motion_stall": 1, "pickup_clearance": 2}
    assert row["recoveries"] == {"pickup_clearance": 1}
    assert row["strategies"] == {"pickup_clearance": {strategy: 1}}
    assert not extract_episode(*episode(failed(), failed("unknown"), done))["recoveries"]


def test_only_successful_planner_requests_with_known_ids_count_as_exposure():
    request = {"provider": "gpt", "status": "succeeded",
               "metrics": {"recovery_review_signal": "motion_stall", "changed_experience_signal": "grip_loss"},
               "loaded_skills": [{"id": key} for key in (
                   "placing", "experience_grip_loss", "experience_protocol", "unknown text", "experience_unknown")]}
    other = {**request, "metrics": {"recovery_review_signal": "motion_axes", "changed_experience_signal": "protocol"},
             "loaded_skills": [{"id": "experience_motion_axes"}, {"id": "turning"}]}
    requests = [request, request, dict(other, provider="jev"), dict(other, status="failed"),
                dict(request, metrics={"recovery_review_signal": "untrusted", "changed_experience_signal": "unknown"})]
    row = extract_episode(*episode({"status": "completed", "requests": requests,
                                    "command": "untrusted", "snapshot": {"plan": {"poses": [[.21, .22, .23]]}}}))
    assert row["skills"] == ["placing"] and row["exposures"] == ["grip_loss", "protocol"]
    assert row["review_exposures"] == ["motion_stall"]
    assert row["changed_exposures"] == ["grip_loss"]
    assert not row["strategies"]
    assert "untrusted" not in json.dumps(row) and "0.21" not in json.dumps(row)
