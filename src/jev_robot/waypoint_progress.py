"""Display-only waypoint lifecycle and request accounting, independent of model state."""
from __future__ import annotations

import copy
import math
from datetime import datetime, timedelta, timezone


def seconds(value):
    return (float(value) if isinstance(value, (float, int)) and not isinstance(value, bool)
            and math.isfinite(value) and value >= 0 else None)


def timestamp(value):
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        return parsed if parsed.tzinfo is not None else None
    except (AttributeError, TypeError, ValueError):
        return None


def interval(start, end):
    start, end = timestamp(start), timestamp(end)
    return max(0., (end - start).total_seconds()) if start and end else None


def initial_verification(record):
    requests = record["requests"]
    return (record["id"] == "wp_0000" and not record.get("activated_at") and requests
            and all(item.get("phase") == "waypoint_sensor_verifier" for item in requests))


def finish_initial_verification(record, request):
    record.update(command="初始视觉检查", finished_at=request["finished_at"],
                  status={"succeeded": "observation_only", "cancelled": "cancelled"}.get(request.get("status"), "failed"))


def request_context(state):
    return {key: state[key] for key in (
        "step", "observation_id", "enabled_subtasks", "selected_subtask", "channel_errors",
        "motor_frame", "local_completion_result", "finish_eligible",
    ) if key in state}


class WaypointProgress:
    def __init__(self):
        self.records = {}
        self.calls = {}
        self.request_ids = {}
        self.retries = {}
        self.current_id = None

    def record(self, identifier):
        if identifier not in self.records:
            self.records[identifier] = {
                "id": identifier, "status": "unknown", "requests": [], "events": [],
                "started_at": None, "activated_at": None, "finished_at": None,
            }
        return self.records[identifier]

    def request(self, record, key, **values):
        entry = next((item for item in record["requests"] if item["id"] == key), None)
        if entry is None:
            entry = {"id": key, "status": "running", "elapsed_seconds": None}
            record["requests"].append(entry)
        entry.update(values)
        return entry

    def model_request(self, record, provider, *, call=None, phase=None, request=None):
        key = (self.request_ids.get(call) if provider == "jev" else
               f"gpt:{request}" if request is not None else None)
        if key is not None:
            return self.request(record, key, provider=provider)
        return next((item for item in reversed(record["requests"])
                     if item.get("provider") == provider and item.get("status") == "running"
                     and (phase is None or item.get("phase") == phase)), None)

    def apply(self, event):
        kind, data, stamp = event.get("type"), event.get("data") or {}, event.get("timestamp")
        if not isinstance(data, dict):
            return
        previous = data.get("previous_waypoint") or {}
        state = data.get("state") or {}
        previous = previous if isinstance(previous, dict) else {}
        state = state if isinstance(state, dict) else {}
        identifier = (data.get("waypoint_id") or previous.get("id") or state.get("waypoint_id")
                      or (state.get("active_waypoint") or {}).get("id"))
        if kind == "waypoint_activated":
            identifier = data.get("id")
        if identifier is None and kind in {
            "waypoint_request_started", "waypoint_request_finished", "waypoint_gpt_request",
            "waypoint_gpt_metrics", "waypoint_gpt_answer", "waypoint_gpt_error",
        } and isinstance(data.get("revision"), int):
            identifier = f'wp_{data["revision"]:04d}'
        if kind in {"jev_answer", "jev_api_error", "jev_request_retry"}:
            identifier = self.calls.get(data.get("call"), identifier)
        if kind == "jev_request" and identifier is None:
            # Sensor judgment state omits the execution graph; use its timed envelope.
            pending = self.records.get(self.current_id, {}).get("requests", [])
            if any(item.get("provider") == "jev" and item.get("status") == "running"
                   and item.get("phase") == data.get("phase") for item in pending):
                identifier = self.current_id
        if identifier is None and kind in {
            "waypoint_stopped", "waypoint_error", "waypoint_task_completed", "waypoint_cancelled",
            "waypoint_plan_rejected", "waypoint_finish_rejected",
        }:
            identifier = self.current_id
        if not isinstance(identifier, str):
            return
        record = self.record(identifier)
        if kind in {"waypoint_request_started", "waypoint_gpt_request", "waypoint_activated"}:
            self.current_id = identifier

        if kind in {"waypoint_request_started", "waypoint_request_finished"}:
            provider = data["provider"]
            record[provider + "_timing_source"] = "measured"
            entry = self.request(record, data["request_id"], **{
                key: value for key, value in data.items()
                if key not in {"request_id", "waypoint_id"}
            })
            if kind == "waypoint_request_started":
                record["started_at"] = record["started_at"] or data.get("started_at") or stamp
                if provider == "gpt" and record["status"] == "unknown":
                    record["status"] = "planning"
            elif entry.get("status") == "failed":
                record["failure"] = {"kind": "request_failed", "error": entry.get("error")}
            if initial_verification(record):
                record["command"] = "初始视觉检查"
                if kind == "waypoint_request_finished" and entry.get("finished_at"):
                    finish_initial_verification(record, entry)
                    self.current_id = None
        elif kind == "waypoint_gpt_request":
            record["started_at"] = record["started_at"] or stamp
            if record["status"] == "unknown":
                record["status"] = "planning"
            if record.get("gpt_timing_source") != "measured":
                key = f'gpt:{data.get("request")}'
                entry = self.request(record, key, provider="gpt", phase="planning",
                                     request=data.get("request"))
                entry["started_at"] = entry.get("started_at") or stamp
            entry = self.model_request(record, "gpt", request=data.get("request"))
            if entry is not None:
                entry["context"] = {key: data[key] for key in ("reason", "reasoning_effort") if key in data}
        elif kind == "waypoint_gpt_metrics":
            if record.get("gpt_timing_source") != "measured":
                elapsed = seconds(data.get("elapsed_seconds"))
                end = timestamp(stamp)
                self.request(record, f'gpt:{data.get("request")}', provider="gpt", phase="planning",
                             request=data.get("request"), status=data.get("status", "unknown"),
                             elapsed_seconds=elapsed, finished_at=stamp,
                             started_at=(end - timedelta(seconds=elapsed)).isoformat()
                             if end and elapsed is not None else None)
            record["gpt_metrics"] = data
            entry = self.model_request(record, "gpt", request=data.get("request"))
            if entry is not None:
                entry["metrics"] = data
        elif kind == "waypoint_gpt_answer":
            answer = data.get("answer") or {}
            entry = self.model_request(record, "gpt", request=data.get("request"))
            if entry is not None:
                entry.update(answer=answer, usage=data.get("usage"))
            record["command"] = (answer.get("waypoint") or {}).get("command") or answer.get("summary")
            if answer.get("status") in {"blocked", "need_observation", "task_complete"}:
                record["status"] = {"blocked": "blocked", "need_observation": "observation_only",
                                    "task_complete": "unverified_claim"}[answer["status"]]
                record["finished_at"] = stamp
                if answer.get("blocking_reason"):
                    record["failure"] = {"kind": "planner_blocked", "error": answer["blocking_reason"]}
        elif kind == "jev_request":
            self.calls[data.get("call")] = identifier
            if record.get("jev_timing_source") != "measured":
                retry = self.retries.pop(identifier, None)
                if retry is not None:
                    previous_request = self.request(record, retry)
                    previous_request["retry_wait_seconds"] = interval(previous_request.get("finished_at"), stamp)
                self.request(record, f'jev:{data.get("call")}', provider="jev", phase=data.get("phase"),
                             first_call=data.get("call"), last_call=data.get("call"), started_at=stamp)
            entry = self.model_request(record, "jev", phase=data.get("phase"))
            if entry is not None:
                self.request_ids[data.get("call")] = entry["id"]
                entry.update(questions=data.get("questions", {}), context=request_context(state),
                             requested_model=data.get("model"), images=data.get("images"),
                             last_call=data.get("call"))
        elif kind == "jev_request_retry" and record.get("jev_timing_source") != "measured":
            key = f'jev:{data.get("call")}'
            self.retries[identifier] = key
            self.request(record, key, retry_wait_seconds=None)
        elif kind in {"jev_answer", "jev_api_error"}:
            if record.get("jev_timing_source") != "measured":
                key = f'jev:{data.get("call")}'
                entry = self.request(record, key, provider="jev", phase=data.get("phase"))
                duration = seconds(data.get("elapsed_seconds"))
                self.request(record, key, finished_at=stamp,
                             elapsed_seconds=duration if duration is not None else interval(entry.get("started_at"), stamp),
                             status="succeeded" if kind == "jev_answer" else "failed", error=data.get("error"))
            entry = self.model_request(record, "jev", call=data.get("call"), phase=data.get("phase"))
            if entry is not None and kind == "jev_answer":
                entry.update(answers=data.get("answers", {}), model=data.get("model"), usage=data.get("usage"))
        elif kind == "waypoint_activated":
            record.update(snapshot=data, status=data.get("status", "active"), activated_at=stamp,
                          command=(data.get("plan") or {}).get("command"))
            record["started_at"] = record["started_at"] or stamp
        elif kind == "waypoint_jev_state":
            # Older truth traces stored the replay snapshot in the model state.
            source = data if "active_waypoint" in data else state
            if isinstance(source.get("active_waypoint"), dict):
                self.snapshot(source["active_waypoint"], evidence=source.get("execution_evidence"))
        elif kind == "waypoint_feedback" and data.get("step") is not None:
            execution = data.get("execution") or {}
            summary = {key: data[key] for key in ("step", "selected_subtask") if key in data}
            summary["execution"] = {key: execution[key] for key in (
                "target_tcp", "actual_rotation_delta_rad", "stop_reason", "actual_seconds",
            ) if key in execution}
            decisions = record.setdefault("decisions", [])
            previous = next((item for item in decisions if item["step"] == data["step"]), None)
            if previous is None:
                decisions.append(summary)
            else:
                previous.update(summary)
        elif kind == "waypoint_invalidated":
            record.update(snapshot=previous, status="invalidated", finished_at=stamp,
                          failure={"kind": data.get("kind"), "details": data.get("details")})
            self.current_id = None
        elif kind == "waypoint_plan_rejected":
            record.update(status="rejected", finished_at=stamp,
                          failure={"kind": data.get("kind"), "details": data.get("details")})
            self.current_id = None
        elif kind == "waypoint_completed":
            record.update(status="completed", finished_at=stamp)
            self.current_id = None
        elif kind == "waypoint_task_completed":
            if record["status"] in {"active", "planning", "unknown"}:
                record.update(status="superseded_by_task_completion", finished_at=stamp)
        elif kind in {"waypoint_stopped", "waypoint_error", "waypoint_cancelled"}:
            if record["status"] in {"active", "planning", "unknown", "unverified_claim"}:
                record.update(status="cancelled" if kind == "waypoint_cancelled" else "failed",
                              finished_at=stamp)
            record.setdefault("failure", {"kind": kind, "error": data.get("error")})
        if kind in {"waypoint_invalidated", "waypoint_completed", "waypoint_finish_rejected",
                    "waypoint_motor_rejected", "waypoint_stopped", "waypoint_error",
                    "waypoint_cancelled", "waypoint_plan_rejected"}:
            record["events"].append({"type": kind, "timestamp": stamp, "message": event.get("message"),
                                     "kind": data.get("kind"), "error": data.get("error")})

    def snapshot(self, snapshot, *, checks=None, evidence=None):
        record = self.record(snapshot["id"])
        record.update(snapshot=snapshot, command=(snapshot.get("plan") or {}).get("command"))
        if record["status"] in {"unknown", "planning", "active"}:
            record["status"] = snapshot.get("status", "unknown")
        if checks is not None:
            record["completion_checks"] = checks
        if evidence is not None:
            record["execution_evidence"] = evidence

    def public(self, *, now=None):
        return copy.deepcopy(self.checkpoint(now=now))

    def checkpoint(self, *, now=None):
        """For synchronous serialization. Only derived top-level fields are modified."""
        records = [record.copy() for record in self.records.values()]
        for record in records:
            if initial_verification(record):
                last = record["requests"][-1]
                if last.get("finished_at") and record.get("finished_at") != last["finished_at"]:
                    finish_initial_verification(record, last)
                    elapsed = interval(record.get("started_at"), record["finished_at"])
                    record.update(task_seconds=elapsed, jev_task_seconds=elapsed, gpt_task_seconds=0.)
            elapsed = interval(record.get("started_at"), record.get("finished_at") or now)
            if elapsed is not None or "elapsed_seconds" not in record:
                record["elapsed_seconds"] = elapsed
            snapshot = record.get("snapshot") or {}
            physics = snapshot.get("physics_seconds")
            record["physics_seconds"] = sum(physics.values()) if isinstance(physics, dict) else None
            for provider in ("gpt", "jev"):
                requests = [item for item in record["requests"] if item.get("provider") == provider]
                durations, waits = [], []
                for item in requests:
                    durations.append(seconds(item.get("elapsed_seconds")))
                    waits.append(seconds(item.get("retry_wait_seconds", 0.)))
                record[provider + "_seconds"] = sum(value for value in [*durations, *waits] if value is not None)
                record[provider + "_timing_complete"] = all(value is not None for value in [*durations, *waits])
                if not requests and snapshot and record.get("gpt_timing_source") != "measured":
                    record[provider + "_seconds"] = None
                    record[provider + "_timing_complete"] = False
        return records


def workflow_timing(run, *, now=None):
    duration = seconds(run.get("duration_s"))
    if duration is None:
        end = run.get("finished_at")
        if not end and run.get("status") in {"initializing", "queued", "running", "stopping", "preview_ready"}:
            end = now or datetime.now(timezone.utc).isoformat()
        duration = interval(run.get("created_at"), end)
    return duration
