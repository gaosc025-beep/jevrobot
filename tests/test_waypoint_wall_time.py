from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from jev_robot.app import StartRequest, start_waypoint
from jev_robot.runtime import JevRunService, task_wall_seconds
from jev_robot.waypoint_progress import WaypointProgress
from jev_robot.waypoint_report import ui_report
from jev_robot.waypoint_schema import CONTROL_MODE
from skillfactory.robolab.catalog import tasks
from skillfactory.workbench import WorkbenchRunService


@pytest.mark.parametrize("tier,minutes", [("simple", 15), ("moderate", 25), ("complex", 45)])
def test_run_limits_follow_catalog(tier, minutes, monkeypatch, tmp_path):
    task = next(task for task in tasks() if task["benchmark"]["difficulty_label"] == tier)
    runs = object.__new__(JevRunService)
    runs.plugin = SimpleNamespace(task=lambda _: task)
    monkeypatch.setattr(runs, "_run_dir", lambda _: tmp_path)
    start = Mock(return_value={"id": "test"})
    monkeypatch.setattr(WorkbenchRunService, "start", start)
    monkeypatch.setattr("jev_robot.app.planner_config", lambda **kwargs: SimpleNamespace(supports_images=True))
    monkeypatch.setattr("jev_robot.app.api_key", lambda: "test")
    monkeypatch.setattr("jev_robot.app.require_sensor_adapter", lambda: None)
    for mode in (CONTROL_MODE, "vlm-direct"):
        start_waypoint(runs, StartRequest(task_id=task["id"], consent=True, control_mode=mode))
        kwargs = start.call_args.kwargs
        assert kwargs["run_timeout_seconds"] == minutes * 60 + 120
        assert f"'timeout': {minutes * 60}" in kwargs["program"].source
    assert task_wall_seconds({"dataset": "libero"}) == 1500


def test_initial_verification_closes_without_a_waypoint():
    start, end, later = [f"2026-12-08T08:{stamp}+00:00" for stamp in ("00:00", "00:06", "22:00")]
    progress = WaypointProgress()
    data = dict(waypoint_id="wp_0000", request_id="jev:1", provider="jev", phase="waypoint_sensor_verifier")
    progress.apply(dict(type="waypoint_request_started", timestamp=start, data=dict(data, started_at=start)))
    assert progress.public(now=start)[0]["finished_at"] is None
    progress.apply(dict(type="waypoint_request_finished", timestamp=end, data=dict(
        data, elapsed_seconds=6., finished_at=end, status="succeeded")))
    progress.apply(dict(type="waypoint_stopped", timestamp=later, data={"error": "unrelated stop"}))
    record, = progress.public(now=later)
    assert (record["status"], record["elapsed_seconds"], record["finished_at"]) == ("observation_only", 6., end)
    assert "failure" not in record
    legacy = dict(record, status="unknown", finished_at=None, elapsed_seconds=1320., task_seconds=1320.)
    report = ui_report(dict(control_mode=CONTROL_MODE, status="stopped", waypoint_records=[legacy]))
    repaired, = report["waypoint_records"]
    assert (repaired["status"], repaired["task_seconds"], repaired["gpt_task_seconds"]) == ("observation_only", 6., 0.)
