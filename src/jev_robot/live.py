"""Run a Waypoint hierarchy task through the native simulator worker."""
from __future__ import annotations

import json
import time
from pathlib import Path

from cap_policy.runtime.service import ACTIVE
from jev_robot.app import StartRequest, start_waypoint
from jev_robot.runtime import create_service
from jev_robot.waypoint_report import effective_report
from jev_robot.waypoint_schema import DEFAULT_WALL_SECONDS, WORKER_GRACE_SECONDS


def run_task(directory: Path, request: StartRequest, *, timeout=None):
    if not request.consent or request.preview:
        raise ValueError("A live task requires explicit API consent and cannot be a preview.")
    if timeout is None:
        timeout = DEFAULT_WALL_SECONDS + WORKER_GRACE_SECONDS + 30
    if timeout <= 0:
        raise ValueError("Live task timeout must be positive.")
    service = create_service(directory)
    try:
        identifier = start_waypoint(service, request)["id"]
        deadline = time.monotonic() + timeout
        while (run := service.get_run(identifier))["status"] in ACTIVE:
            if time.monotonic() >= deadline:
                service.stop(identifier)
                raise TimeoutError(f"Waypoint run timed out. Run files: {service._run_dir(identifier)}")
            time.sleep(.2)
        evidence = service._run_dir(identifier) / "jev"
        report_path = evidence / "report.json"
        report = json.loads(report_path.read_text()) if report_path.is_file() else {}
        summary = {"task_id": request.task_id, "control_mode": request.control_mode,
                   "run_id": identifier, "run_status": run["status"], "result": run.get("result"),
                   "report": effective_report(report, run), "artifacts": str(evidence)}
        (directory / "live-run.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        return summary
    finally:
        service.close()
