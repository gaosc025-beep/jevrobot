"""Task latency from the successful wire request to the controller's decision."""
from bisect import bisect_left
from dataclasses import dataclass, field
from datetime import datetime, timezone

from cap_policy.agents.agent_client import TRANSIENT_UPSTREAM_CODES
from jev_robot.waypoint_progress import seconds, timestamp

TERMINAL = {"waypoint_task_completed", "waypoint_cancelled", "waypoint_error", "waypoint_stopped"}
ACTIVE = {"initializing", "queued", "running", "stopping"}
TRANSPORT_ERRORS = {
    "ConnectError", "ConnectTimeout", "PoolTimeout", "ProxyError", "ReadError", "WriteError",
    "ReadTimeout", "WriteTimeout", "RemoteProtocolError", "CloseError", "system_overloaded",
}


def epoch(value):
    value = timestamp(value)
    return value.timestamp() if value is not None else None


def spans(value):
    for item in value if isinstance(value, list) else ():
        if isinstance(item, list) and len(item) == 2:
            start, end = map(seconds, item)
            if start is not None and end is not None and end > start:
                yield start, end


class Pauses:
    """Union pauses once for the task, waypoint, and individual request queries."""
    def __init__(self, intervals):
        self.starts, self.ends, self.totals = [], [], [0.]
        for start, end in sorted(intervals):
            if end <= start:
                continue
            if self.ends and start <= self.ends[-1]:
                self.ends[-1] = max(self.ends[-1], end)
            else:
                self.starts.append(start)
                self.ends.append(end)
        for start, end in zip(self.starts, self.ends):
            self.totals.append(self.totals[-1] + (end - start))

    def before(self, stamp):
        index = bisect_left(self.starts, stamp) - 1
        if index < 0:
            return 0.
        return self.totals[index] + (min(stamp, self.ends[index]) - self.starts[index])

    def between(self, start, end):
        return max(0., self.before(end) - self.before(start))


def transport_failure(response, progress):
    code, error, status = (response.get(key) for key in ("error_code", "error_type", "http_status"))
    idle_without_response = (error == "TimeoutError" and response.get("timeout_kind") == "idle"
                             and progress.get("received_bytes") == 0)
    return (response.get("transport_failure") is True
            or idle_without_response
            or isinstance(error, str) and error in TRANSPORT_ERRORS
            or isinstance(code, str) and code in TRANSIENT_UPSTREAM_CODES | {"incomplete_stream"}
            or response.get("finish_reason") == "service_error"
            or type(status) is int and (status in {408, 429} or 500 <= status < 600))


@dataclass
class Attempt:
    provider: str
    request: int | None
    start: float
    end: float | None = None
    succeeded: bool = False
    retry: bool = False
    failure: bool = False
    transport: list = field(default_factory=list)


class WaypointTaskTiming:
    def __init__(self):
        self.attempts = {}
        self.latest = {}
        self.retry_gaps = []
        self.display = []
        self.display_instrumented = False
        self.end = None

    def apply(self, event):
        kind, data = event.get("type"), event.get("data") or {}
        if not isinstance(kind, str) or not isinstance(data, dict):
            return
        if kind in TERMINAL:
            if self.end is None:
                self.end = epoch(event.get("timestamp"))
            return
        if kind == "waypoint_display_timing":
            self.display_instrumented = True
            self.display.extend(spans(data.get("spans")))
            return
        if kind in {"understanding_request", "waypoint_gpt_request"}:
            # Historical reports group grounding and planning under gpt_task_seconds.
            self._wire(kind, "gpt", data.get("status"), data,
                       event.get("timestamp"), data.get("response") or {}, data.get("progress") or {})
        elif kind in {"jev_request", "jev_answer", "jev_api_error"}:
            status = {"jev_request": "started", "jev_answer": "succeeded", "jev_api_error": "failed"}[kind]
            self._wire("jev", "jev", status, data, event.get("timestamp"), data, data)
        elif kind in {"jev_request_retry", "waypoint_gpt_wire_retry", "waypoint_gpt_timeout"}:
            stream = "jev" if kind == "jev_request_retry" else "waypoint_gpt_request"
            call = data.get("call")
            attempt = self.attempts.get((stream, call)) if type(call) is int else None
            if attempt is not None and data.get("retrying", True):
                attempt.retry = True
                if data.get("transport_failure") is True or data.get("error_type") == "JSONDecodeError":
                    attempt.failure = True

    def _wire(self, stream, provider, status, data, stamp, response, progress):
        call = data.get("call")
        if type(call) is not int or status not in ("started", "succeeded", "failed", "cancelled"):
            return
        key = stream, call
        attempt = self.attempts.get(key)
        start = epoch(data.get("started_at"))
        if status == "started":
            start = start if start is not None else epoch(stamp)
        if attempt is None and start is not None:
            previous = self.latest.get(stream)
            request = data.get("request")
            if type(request) is not int:
                request = None
            if previous is not None and previous.end is not None and start > previous.end:
                same_request = previous.request == request if request is not None else any(
                    type(value) is int and value > 1 for value in (data.get("attempt"), data.get("request_number")))
                if previous.retry or previous.failure and same_request:
                    self.retry_gaps.append((previous.end, start))
            attempt = self.latest[stream] = self.attempts[key] = Attempt(provider, request, start)
        if attempt is None or status == "started":
            return
        end = epoch(data.get("finished_at") or stamp)
        if end is None or end < attempt.start:
            return
        attempt.end = end
        attempt.succeeded = status == "succeeded"
        progress = progress if isinstance(progress, dict) else {}
        attempt.failure = (status != "succeeded" and isinstance(response, dict)
                           and transport_failure(response, progress))
        offsets = progress.get("transport_spans")
        attempt.transport = [(attempt.start + left, min(end, attempt.start + right))
                             for left, right in spans(offsets)]

    def snapshot(self, run, report, records, *, now=None):
        now = now or datetime.now(timezone.utc).isoformat()
        active = (self.end is None and report.get("status") == "running"
                  and (not run or run.get("status") in ACTIVE))
        end = self.end
        if end is None:
            end = epoch(now if active else report.get("timing", {}).get("finished_at") or run.get("finished_at"))
        attempts = list(self.attempts.values())
        start = min((attempt.start for attempt in attempts if attempt.succeeded), default=None)
        result = {"task_seconds": None, "task_timing_source": None}
        if start is None or end is None or end < start:
            return result

        transport = [*self.retry_gaps]
        for attempt in attempts:
            if attempt.failure or attempt.end is None:
                transport.append((attempt.start, end if attempt.end is None else attempt.end))
            else:
                transport.extend(attempt.transport)
        last_attempt = max(attempts, key=lambda attempt: attempt.start)
        if active and (last_attempt.retry or last_attempt.failure) and last_attempt.end is not None:
            transport.append((last_attempt.end, end))
        pauses = Pauses([*transport, *self.display])
        excluded_transport = Pauses(transport).between(start, end)

        def compute(left, right):
            return max(0., right - left - pauses.between(left, right))

        def model_seconds(provider, left, right):
            return sum(compute(max(left, attempt.start), min(right, attempt.end))
                       for attempt in attempts if attempt.provider == provider and attempt.end is not None)

        def durations(left, right):
            return {"task_seconds": compute(left, right), **{
                f"{provider}_task_seconds": model_seconds(provider, left, right) for provider in ("gpt", "jev")}}

        result.update(durations(start, end),
                      task_timing_source="measured" if self.display_instrumented and (active or self.end is not None)
                      else "estimated",
                      excluded_transport_seconds=excluded_transport,
                      excluded_display_seconds=max(0., pauses.between(start, end) - excluded_transport))
        for record in records:
            left = epoch(record.get("started_at"))
            right = epoch(record.get("finished_at"))
            if left is not None and left <= end:
                record.update(durations(max(start, left), end if right is None else min(right, end)))
        return result
