"""Worker-side subtask gate: persist sensor evidence, then await a parent verdict.

The worker has no model credentials and gives the Verifier no simulator or
independent evaluator state. An explicit pass is the only continuation signal;
this gate never edits a program, retries an action, or resets the environment.
"""
from __future__ import annotations

import fcntl
import json
import math
import queue
import time
import uuid
from pathlib import Path
from typing import Any

from cap_policy.runtime.runtime_support import _check_stop, _emit, _jsonable, _write_json
from cap_policy.verification.verification_schema import report_allows_advancement
from cap_policy.verification.verifier_output import MAX_VERIFICATION_TIMEOUT_SECONDS


class VerificationStopped(RuntimeError):
    """A completed verification gate prevents the next subtask from starting."""

    def __init__(self, step_id: str, response: dict, execution: dict):
        report = response["report"]
        super().__init__(report["summary"])
        execution_error = execution["status"] == "error"
        self.result = {
            "status": "failed", "task_success": None,
            "program_status": "error" if execution_error else "completed",
            "reason": report["summary"], "failed_step_id": step_id,
            "verification_ref": response["report_ref"],
            "verification_verdict": report["verdict"],
            "termination_reason": ("verification_error" if report.get('verification_error') else
                                   "program_error" if execution_error else
                                   "subtask_failed" if report["verdict"] == "fail" else
                                   "verification_failed"),
        }


def _worker_write_json(path: Path, value: dict) -> dict:
    """Commit one worker decision under the lock shared with parent writers."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with (path.parent / "report.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        try:
            existing = {}
            if path.is_file():
                existing = json.loads(path.read_text(encoding="utf-8"))
                if existing.get("finalized_by_worker") is True:
                    return existing
            # A timeout may race a parent record already holding hashed evidence
            # and model accounting. Preserve that material for later review.
            committed = {**existing, **value, "finalized_by_worker": True}
            if value.get("source") == "worker_verification_gate":
                if isinstance(existing.get("execution"), dict):
                    committed["execution"] = {**existing["execution"], **value.get("execution", {})}
                if "evidence" in existing:
                    committed["evidence"] = existing["evidence"]
            temporary = path.with_name(f".{path.name}.worker-{uuid.uuid4().hex}.tmp")
            try:
                temporary.write_text(json.dumps(_jsonable(committed), ensure_ascii=False, indent=2),
                                     encoding="utf-8")
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
            return committed
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


class VerificationGate:
    def __init__(self, run_path: Path, event_queue: Any, stop_event: Any,
                 config: dict, responses: Any, program_count: int):
        if (not isinstance(config, dict) or config.get("enabled") is not True
                or config.get("version") != 1):
            raise ValueError("Verification requires enabled=true and version=1.")
        timeout = config.get("timeout_seconds")
        if timeout is not None and (type(timeout) not in (int, float) or not math.isfinite(timeout)
                                    or not 0 < timeout <= MAX_VERIFICATION_TIMEOUT_SECONDS):
            raise ValueError(f'Verification timeout must be None or within (0, {MAX_VERIFICATION_TIMEOUT_SECONDS}] seconds.')
        steps = config.get("steps")
        if not isinstance(steps, list) or len(steps) != program_count:
            raise ValueError("Verification must describe every program in execution order.")
        ids: set[str] = set(config.get('satisfied_dependencies', []))
        for step in steps:
            if (not isinstance(step, dict) or not isinstance(step.get("id"), str)
                    or not step["id"] or step["id"] in ids
                    or not isinstance(step.get("goal"), str) or not step["goal"].strip()
                    or not isinstance(step.get("depends_on", []), list)
                    or any(not isinstance(item, str) or item not in ids
                           for item in step.get("depends_on", []))):
                raise ValueError("Verification steps require unique IDs, goals and earlier dependencies.")
            ids.add(step["id"])
        instruction = config.get("task_instruction")
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("Verification requires the complete task instruction.")
        if not callable(getattr(responses, "get", None)):
            raise TypeError("Verification requires a parent response queue.")
        self.run_path, self.events, self.stop = run_path, event_queue, stop_event
        self.timeout, self.responses = float(timeout) if timeout is not None else None, responses
        self.steps = [{"id": step["id"], "goal": step["goal"],
                       "depends_on": list(step.get("depends_on", []))} for step in steps]
        self.instruction = instruction

    def make_request(self, index: int, program: Any, execution: dict,
                     before_ref: str, after_ref: str) -> dict:
        request_id = f"step-{index + 1:03d}"
        request = {
            "version": 1, "request_id": request_id, "step_index": index,
            "step": self.steps[index], "task_instruction": self.instruction,
            "program": {"id": program.id, "source_hash": program.source_hash,
                        "source": program.source},
            "execution": execution, "before_ref": before_ref, "after_ref": after_ref,
        }
        _write_json(self.run_path / "verification" / request_id / "request.json", request)
        return request

    def _fallback(self, request: dict, category: str, reason: str,
                  *, verdict=None) -> dict:
        execution_error = request["execution"].get("error")
        if category == "execution_error" and execution_error:
            reason = f"Subtask execution failed: {execution_error['type']}: {execution_error['message']}"
        return {
            "verdict": verdict, "summary": reason, "observations": [],
            "failure": None,
            **({"verification_error": category} if category != "execution_error" else {}),
            "uncertainties": [] if category == "execution_error" else [reason],
            "source": "worker_verification_gate", "request_id": request["request_id"],
            "schema_version": 3, 'result_validated': False,
            "status": "error", "step": request["step"],
            "step_index": request["step_index"], "execution": request["execution"],
            "binding": {"run_id": self.run_path.name, "step_id": request["step"]["id"],
                        "program_id": request["program"]["id"],
                        "source_hash": request["program"]["source_hash"]},
            "report_ref": f"verification/{request['request_id']}/report.json",
            "request_ref": f"verification/{request['request_id']}/request.json",
            "before_ref": request["before_ref"], "after_ref": request["after_ref"],
            "execution_feedback_used_for_repair": False,
        }

    def await_verdict(self, request: dict) -> dict:
        """Poll cooperatively; only the response for this exact request is usable."""
        _check_stop(self.stop)
        request_id = request["request_id"]
        request_ref = f"verification/{request_id}/request.json"
        report_ref = f"verification/{request_id}/report.json"
        _emit(self.events, "verification_requested", "等待 Verifier 检查子任务证据",
              phase="verifying", data={"request_id": request_id, "request_ref": request_ref})
        deadline = time.monotonic() + self.timeout if self.timeout is not None else None
        report = None
        while report is None:
            _check_stop(self.stop)
            remaining = deadline - time.monotonic() if deadline is not None else None
            if remaining is not None and remaining <= 0:
                report = self._fallback(request, "verification_timeout",
                                        "Verifier timed out; no task decision was produced.")
                break
            try:
                response = self.responses.get(timeout=min(0.1, remaining) if remaining is not None else 0.1)
            except queue.Empty:
                continue
            except (EOFError, OSError, ValueError):
                report = self._fallback(request, "verification_unavailable",
                                        "Verifier response channel is unavailable; execution is stopped.")
                break
            _check_stop(self.stop)
            if deadline is not None and time.monotonic() >= deadline:
                report = self._fallback(request, "verification_timeout",
                                        "Verifier timed out; no task decision was produced.")
                break
            if not isinstance(response, dict) or response.get("request_id") != request_id:
                continue  # A stale verdict can never authorize a different step.
            candidate = response.get("report")
            valid = (isinstance(candidate, dict)
                     and (candidate.get('verdict') in {'pass', 'fail'} or
                          (candidate.get('verdict') is None and candidate.get('status') == 'error'
                           and bool(candidate.get('verification_error'))))
                     and isinstance(candidate.get('summary'), str)
                     and bool(candidate['summary'].strip())
                     and response.get('report_ref') == report_ref
                     and candidate.get('request_id') == request_id
                     and candidate.get('binding') == {
                         'run_id': self.run_path.name, 'step_id': request['step']['id'],
                         'program_id': request['program']['id'],
                         'source_hash': request['program']['source_hash']})
            if valid and candidate['verdict'] == 'pass':
                # Physical success with an execution error remains visible, but
                # it can never authorize continuing the program sequence.
                if request['execution']['status'] != 'completed' or request['execution'].get('error'):
                    valid = candidate.get('result_validated') is True
                else:
                    valid = report_allows_advancement(candidate)
            if not valid:
                report = self._fallback(request, "verification_invalid",
                                        "Verifier returned an invalid response; execution is stopped.")
            else:
                report = dict(candidate)
        _check_stop(self.stop)
        report['advancement_allowed'] = bool(
            report_allows_advancement(report)
            and request['execution']['status'] == 'completed' and not request['execution'].get('error'))
        report = _worker_write_json(self.run_path / report_ref, report)
        response = {"request_id": request_id, "report": report, "report_ref": report_ref}
        _emit(self.events, "subtask_verification", report["summary"], phase="verifying",
              data={"step_id": request["step"]["id"], "index": request["step_index"],
                    "request_id": request_id, "verdict": report["verdict"],
                    "report_ref": report_ref, "summary": report["summary"]})
        return response
