"""Run a Waypoint hierarchy task through the native simulator worker."""
from __future__ import annotations

import json
import time
from pathlib import Path

from cap_policy.runtime.service import ACTIVE
from jev_robot.app import StartRequest, check_codex_login, start_waypoint
from jev_robot.runtime import create_service
from jev_robot.waypoint_report import effective_report


def run_task(directory: Path, request: StartRequest, *, timeout=None, experience_root=None):
    if not request.consent or request.preview:
        raise ValueError("A live task requires explicit API consent and cannot be a preview.")
    if timeout is not None and timeout <= 0:
        raise ValueError("Live task timeout must be positive.")
    request = check_codex_login(request)
    service = create_service(directory)
    service.experience_root = experience_root
    try:
        started = start_waypoint(service, request)
        identifier = started["id"]
        deadline = time.monotonic() + (started["wall_timeout_seconds"] + 30 if timeout is None else timeout)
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
