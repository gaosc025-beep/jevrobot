"""Do not present a killed worker's last checkpoint as a running controller."""
import json
import threading
from collections import deque
from functools import lru_cache
from pathlib import Path

from jev_robot.vlm_direct import CONTROL_MODE as VLM_MODE
from jev_robot.waypoint_progress import WaypointProgress, seconds, workflow_timing
from jev_robot.waypoint_schema import CONTROL_MODE
from jev_robot.waypoint_task_timing import WaypointTaskTiming


def effective_report(report, run):
    if (report.get("control_mode") not in {CONTROL_MODE, VLM_MODE, 'codex-tools'} or report.get("status") != "running"
            or run.get("status") != "infra_failed"):
        return report
    result = run.get("result") or {}
    active = report.get("active_waypoint")
    if active and active.get("status") == "active":
        active = {**active, "status": "interrupted", "last_checkpoint_status": "active"}
    return {**report, "status": "interrupted", "last_checkpoint_status": "running",
            "error": result.get("reason", "Native worker interrupted; final scene state is unknown"),
            "completion": None, "active_waypoint": active,
            "usage_checkpoint_only": True, "infrastructure_result": result}


def ui_report(report, *, progress=(), run=None, observation=None, task_timing=None):
    records = report.get("history", [])
    result = {**report, "history_entries_total": len(records),
        "history_view": "last 30 execution summaries; full facts remain in the unchanged archived report",
        "history": [{key: value for key, value in record.items() if key not in {"facts", "actual_facts", "events"}}
                    for record in records[-30:]]}
    if report.get("control_mode") != CONTROL_MODE:
        return result
    view = WaypointProgress()
    for record in [*progress, *report.get("waypoint_records", [])]:
        previous = view.records.get(record["id"], {})
        requests = {item["id"]: item for item in previous.get("requests", [])}
        for item in record.get("requests", []):
            requests[item["id"]] = {**requests.get(item["id"], {}), **item}
        decisions = {item["step"]: item for item in previous.get("decisions", [])}
        for item in record.get("decisions", []):
            decisions[item["step"]] = item
        view.records[record["id"]] = {**previous, **record, "requests": list(requests.values()),
                                     "decisions": list(decisions.values())}
    for snapshot in [*report.get("waypoints", []), report.get("active_waypoint")]:
        if snapshot:
            view.snapshot(snapshot)
            entry = view.record(snapshot["id"])
            if snapshot.get("status") == "interrupted":
                entry.update(status="interrupted", failure={"kind": "infrastructure_interrupted",
                                                           "error": report.get("error")})
            elif snapshot.get("status") == "failed" and not entry.get("failure"):
                entry["failure"] = {"kind": "task_stopped", "error": report.get("error")}
    result["waypoint_records"] = view.public()
    if report.get("status") not in {None, "running"}:
        for record in result["waypoint_records"]:
            if record["status"] in {"active", "planning", "unknown"}:
                record["status"] = {"cancelled": "cancelled", "interrupted": "interrupted"}.get(
                    report["status"], "failed")
                record.setdefault("failure", {"kind": "task_stopped", "error": report.get("error")})
            for request in record["requests"]:
                if request.get("status") == "running":
                    request["status"] = "cancelled" if report["status"] == "cancelled" else "interrupted"
    timing = {**report.get("timing", {})}
    for provider, calls in (("gpt", report.get("gpt", {}).get("calls")), ("jev", report.get("calls"))):
        entries = result["waypoint_records"]
        values = [record.get(provider + "_seconds") for record in entries]
        if provider + "_seconds" not in timing:
            timing[provider + "_seconds"] = (sum(value for value in values if value is not None)
                if any(value is not None for value in values) else 0. if calls == 0 else None)
        timing[provider + "_timing_complete"] = (
            all(record.get(provider + "_timing_complete", False) for record in entries)
            and (bool(entries) or calls == 0 or "waypoint_records" in report))
    if "physics_seconds" not in timing:
        initial = seconds(report.get("initial_sim_seconds"))
        final = seconds((observation or {}).get("sim_seconds"))
        timing["physics_seconds"] = max(0., final - initial) if final is not None and initial is not None else None
    timing["controller_seconds"] = seconds(report.get("elapsed_seconds"))
    timing["workflow_seconds"] = workflow_timing(run or {})
    if task_timing is not None:
        timing.update(task_timing.snapshot(run or {}, report, result["waypoint_records"]))
    result["timing"] = timing
    return result


class WaypointTraceView:
    def __init__(self, path):
        self.path = Path(path)
        self.lock = threading.RLock()
        self.identity = None
        self.offset = self.sequence = 0
        self.recent = deque(maxlen=100)
        self.latest = {}
        self.progress = WaypointProgress()
        self.task_timing = WaypointTaskTiming()

    def read(self):
        with self.lock:
            stat = self.path.stat()
            if self.identity != stat.st_ino or stat.st_size < self.offset:
                self.identity = stat.st_ino
                self.offset = self.sequence = 0
                self.recent.clear()
                self.latest.clear()
                self.progress = WaypointProgress()
                self.task_timing = WaypointTaskTiming()
            with self.path.open("rb") as stream:
                stream.seek(self.offset)
                while line := stream.readline():
                    if not line.endswith(b"\n"):
                        break
                    self.offset = stream.tell()
                    try:
                        event = json.loads(line)
                    except (ValueError, UnicodeError):
                        continue
                    if not isinstance(event, dict):
                        continue
                    self.sequence += 1
                    kind = event.get("type", "")
                    if not isinstance(kind, str):
                        continue
                    self.progress.apply(event)
                    self.task_timing.apply(event)
                    if kind in {"jev_request", "jev_answer"}:
                        data = event.get("data")
                        if isinstance(data, dict) and isinstance(data.get("model"), str) and data["model"].strip():
                            # Preserve billing identity without retaining duplicate state or answers.
                            summary = {key: value for key, value in data.items()
                                       if key in {"model", "call", "phase", "usage", "backend"}}
                            self.latest[kind] = (self.sequence, {**event, "data": summary})
                    elif kind in {"waypoint_observation", "waypoint_jev_state"}:
                        self.latest[kind] = (self.sequence, event)
                    elif (kind.startswith("vlm_") or (kind.startswith("waypoint_") and kind != "waypoint_display_timing")
                          or kind in {"jev_api_error", "jev_request_retry"}):
                        if kind == "waypoint_feedback":
                            data = event.get("data")
                            data = data if isinstance(data, dict) else {}
                            event = {**event, "data": {key: value for key, value in data.items()
                                if key not in {"facts", "events"}}}
                        self.recent.append((self.sequence, event))
            events = sorted([*self.recent, *self.latest.values()], key=lambda item: item[0])
            return [event for _, event in events], {"kind": "bounded_incremental_waypoint_ui",
                "offset_bytes": self.offset, "raw_trace_bytes": stat.st_size,
                "retained_events": len(events), "full_trace": "archive/trace.jsonl"}

    def waypoint_records(self):
        with self.lock:
            return self.progress.public()

    def report(self, report, *, run, observation):
        with self.lock:
            return ui_report(report, progress=self.progress.checkpoint(), run=run,
                             observation=observation, task_timing=self.task_timing)


@lru_cache(maxsize=8)
def trace_view(path):
    return WaypointTraceView(path)
