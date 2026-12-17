"""Small synchronous adapter for the official TypeSafe HTTP contract."""
from __future__ import annotations

import base64
import gzip
import io
import json
import math
import os
import random
import time
import uuid
from collections.abc import Callable
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path

import httpx
from PIL import Image

from cap_policy import PROJECT_ROOT
from cap_policy.agents.agent_client import MODEL_REQUEST_ATTEMPTS
from cap_policy.agents.transport_timing import TransportTiming
from cap_policy.agents.usage import token_usage

MODEL = "jev-1.14.0"
API_URL = "https://api.typesafe.ai"
# Allow nine standard backoffs, including jitter, while still bounding Retry-After.
MAX_OVERLOAD_WAIT_SECONDS = 120.0
MAX_CONNECT_WAIT_SECONDS = 120.0
REQUEST_GZIP_MIN_BYTES = 64 * 1024
REQUEST_BODY_LIMIT = 32 * 1024 * 1024  # TypeSafe limit before AND after decompression.


def _wire_body(payload):
    # TypeSafe accepts Content-Encoding: gzip. Keep the original JSON in archives
    # and prepare the exact wire bytes once for all attempts at this judgment.
    body = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
    if REQUEST_GZIP_MIN_BYTES <= len(body) <= REQUEST_BODY_LIMIT:
        compressed = gzip.compress(body, compresslevel=1, mtime=0)
        if len(compressed) < len(body):
            return compressed, {"Content-Encoding": "gzip"}
    return body, {}


class JevError(RuntimeError):
    """Transport, schema, or bounded-budget failure; never a negative judgment."""


def api_key() -> str:
    value = os.environ.get("TYPESAFE_API_KEY", "").strip()
    if not value:
        path = PROJECT_ROOT / "config/jev/apikey.txt"
        try:
            value = path.read_text(encoding="utf-8").strip()
        except FileNotFoundError:
            pass
    if not value or any(character.isspace() for character in value):
        raise JevError("Configure TYPESAFE_API_KEY or config/jev/apikey.txt (one key only).")
    return value


def probability(value) -> float:
    if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
        raise JevError("Jev returned an invalid probability.")
    return float(value)


def validate_response(payload: dict, response: dict, *, require_highest=True) -> dict:
    requested = payload.get("model", MODEL)
    returned = response.get("model") if isinstance(response, dict) else None
    matched_model = (isinstance(returned, str) and bool(returned.strip())
                     and (returned == requested or requested == "jev-latest"))
    if (not isinstance(response, dict) or not matched_model
            or not isinstance(response.get("usage"), dict)
            or not isinstance(response.get("answers"), dict)
            or set(response["answers"]) != set(payload["questions"])):
        raise JevError("Jev response is missing model, usage, or named answers.")
    for key, question in payload["questions"].items():
        answer = response["answers"][key]
        kind = question["type"]
        if not isinstance(answer, dict) or answer.get("type") != kind:
            raise JevError("Jev answer type does not match its question.")
        if kind == "noul":
            probability(answer.get("noul"))
        elif kind == "choice":
            options = question["criteria"]
            probabilities = answer.get("probabilities")
            if (answer.get("choice") not in options or not isinstance(probabilities, dict)
                    or set(probabilities) != set(options)):
                raise JevError("Jev returned an unknown choice or incomplete distribution.")
            values = {name: probability(value) for name, value in probabilities.items()}
            if (abs(sum(values.values()) - 1) > .02
                    or (require_highest and values[answer["choice"]] + 1e-6 < max(values.values()))):
                raise JevError("Jev returned an inconsistent choice distribution.")
        elif kind == "box":
            box = answer.get("box")
            if not isinstance(box, dict) or set(box) != {"top", "bottom", "left", "right"}:
                raise JevError("Jev returned an invalid box.")
            for value in box.values():
                probability(value)
            if not (box["left"] < box["right"] and box["top"] < box["bottom"]):
                raise JevError("Jev returned an empty or inverted box.")
        else:
            raise JevError("Unsupported question type.")
    for field in ("input_tokens", "output_tokens"):
        value = response["usage"].get(field)
        if type(value) is not int or value < 0:
            raise JevError("Jev returned invalid usage.")
    return response


class JevClient:
    def __init__(self, *, max_calls=12,
                 archive: Path | None = None, emit: Callable | None = None,
                 check_stop: Callable | None = None, transport=None, require_highest=True, model=MODEL,
                 long_context=False, local_model=None, max_connect_attempts=MODEL_REQUEST_ATTEMPTS,
                 max_overload_attempts=MODEL_REQUEST_ATTEMPTS,
                 max_connect_wait_seconds=MAX_CONNECT_WAIT_SECONDS):
        if type(max_connect_attempts) is not int or max_connect_attempts < 1:
            raise ValueError("max_connect_attempts must be a positive integer")
        if type(max_overload_attempts) is not int or max_overload_attempts < 1:
            raise ValueError("max_overload_attempts must be a positive integer")
        if (type(max_connect_wait_seconds) not in (int, float)
                or not math.isfinite(max_connect_wait_seconds) or max_connect_wait_seconds <= 0):
            raise ValueError("max_connect_wait_seconds must be finite and positive")
        if local_model is None:
            base_url = API_URL
            self.key = api_key()
            self.backend = "typesafe_api" if transport is None else "injected_transport"
        else:
            from jev_robot.decision_models import decision_model

            spec = decision_model(local_model)
            base_url = spec.url
            self.key = "local-only"
            self.backend = "local/" + spec.repo
            model = "jev-latest"
            max_connect_attempts = 1
        self.max_calls = max_calls
        self.max_connect_attempts = max_connect_attempts
        self.max_overload_attempts = max_overload_attempts
        self.max_connect_wait_seconds = max_connect_wait_seconds
        self.calls = 0
        self.require_highest = require_highest
        self.model = model
        self.resolved_model = None
        self.long_context = long_context
        self.successful_calls = 0
        self.fully_reported_calls = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.archive = archive
        self.emit = emit or (lambda *args, **kwargs: None)
        self.check_stop = check_stop or (lambda: None)
        limits = httpx.Limits(keepalive_expiry=300.)
        if transport is None and local_model is None:
            proxy = os.environ.get("TYPESAFE_HTTP_PROXY", "").strip() or None
            if proxy:
                transport = httpx.HTTPTransport(proxy=proxy, limits=limits, trust_env=False)
        self.http = httpx.Client(base_url=base_url, timeout=httpx.Timeout(40, connect=10, pool=10),
                                 transport=transport, limits=limits, follow_redirects=False, trust_env=False)

    def close(self):
        self.http.close()

    @property
    def usage_complete(self):
        return self.fully_reported_calls == self.calls

    def ask(self, state, questions, *, rgb=None, phase="judgment"):
        self.check_stop()
        if self.calls >= self.max_calls:
            raise JevError("Jev experiment budget exhausted; no more requests will be sent.")
        payload = {"model": self.model, "state": state, "questions": questions}
        headers = {"Authorization": f"Bearer {self.key}", "Content-Type": "application/json"}
        if self.long_context:
            headers["TypeSafe-Danger-Zone-Long-Context"] = "true"
        if rgb is not None:
            image = Image.fromarray(rgb).convert("RGB")
            if not (280 <= image.width <= 1568 and 280 <= image.height <= 1568):
                raise JevError("Camera image must be between 280 and 1568 pixels per side.")
            stream = io.BytesIO()
            image.save(stream, format="JPEG", quality=90)
            image_bytes = stream.getvalue()
            reference = uuid.uuid4().hex
            payload["state"] = {**state, "camera": reference}
            payload["assets"] = {reference: {
                "type": "image", "format": "jpg",
                "data_base64": base64.b64encode(image_bytes).decode("ascii")}}
            headers["TypeSafe-Danger-Zone-Images"] = "true"
        body, encoding = _wire_body(payload)
        headers.update(encoding)
        connection_failures = overload_failures = 0
        connection_waited = 0.0
        overload_waited = 0.0
        max_attempts = min(MODEL_REQUEST_ATTEMPTS, self.max_calls - self.calls,
                           self.max_connect_attempts + self.max_overload_attempts - 1)
        for attempt in range(1, max_attempts + 1):
            self.check_stop()
            self.calls += 1
            number = self.calls
            self._save(f"{number:03d}-request.json", payload)
            image_filename = f"{number:03d}-image.jpg" if rgb is not None else None
            if image_filename is not None and self.archive is not None:
                (self.archive / image_filename).write_bytes(image_bytes)
            timestamp = datetime.now(timezone.utc).isoformat()
            started = time.monotonic()
            transport = TransportTiming(started)

            def wire_timing():
                return {"started_at": timestamp, "finished_at": datetime.now(timezone.utc).isoformat(),
                        "transport_spans": transport.spans}

            self.emit("jev_request", "Jev request", {"phase": phase, "call": number,
                      "model": self.model, "images": rgb is not None,
                      "long_context": self.long_context,
                      "attempt": attempt, "max_attempts": max_attempts,
                      "started_at": timestamp,
                      "image_filename": image_filename,
                      "questions": questions, "state": payload["state"]})
            try:
                response = self.http.post("/v1/systemone", content=body, headers=headers,
                                          extensions={"trace": transport.trace})
            except httpx.HTTPError as exc:
                timing = wire_timing()
                # Only connect failures can be retried without an ambiguous completed request.
                connection_failures += 1
                retry = (isinstance(exc, (httpx.ConnectError, httpx.ConnectTimeout))
                         and connection_failures < self.max_connect_attempts
                         and attempt < max_attempts)
                delay = 2.0 ** min(connection_failures, 4) + random.uniform(0, 1)
                wait_exhausted = retry and connection_waited + delay > self.max_connect_wait_seconds
                if wait_exhausted:
                    retry = False
                message, diagnostics = self._network_failure(exc)
                if wait_exhausted:
                    message += " Retry stopped: connection backoff wait limit exceeded."
                self._error(number, phase, message, **diagnostics, attempt=connection_failures,
                            max_attempts=self.max_connect_attempts, will_retry=retry,
                            delay_seconds=delay if retry else None,
                            elapsed_seconds=round(time.monotonic() - started, 3), **timing)
                if not retry:
                    raise JevError(message) from None
                self.emit("jev_request_retry", "Jev connection failed; retrying the same model", {
                    "call": number, "next_call": number + 1, "phase": phase,
                    "attempt": connection_failures, "max_attempts": self.max_connect_attempts,
                    "error_type": type(exc).__name__, "delay_seconds": delay})
                self._wait(delay)
                connection_waited += delay
                continue
            timing = wire_timing()
            try:
                response_body = response.json()
                valid_json = True
            except (ValueError, RecursionError):
                response_body = None
                valid_json = False
            usage = token_usage(response_body.get("usage") if isinstance(response_body, dict) else None)
            self.input_tokens += usage.get("input_tokens", 0)
            self.output_tokens += usage.get("output_tokens", 0)
            self.fully_reported_calls += "input_tokens" in usage and "output_tokens" in usage
            if response.is_success or usage:
                self._save(f"{number:03d}-response.json", {
                    "http_status": response.status_code, "request_id": response.headers.get("x-request-id"),
                    "call": number, "phase": phase, "usage": usage,
                    **({"raw_body": response.text} if response.is_success else {})})
            self.check_stop()
            if response.is_success:
                break
            message, diagnostics = self._http_failure(response)
            if response.status_code != 529:
                self._error(number, phase, message, **diagnostics, **timing)
                raise JevError(message)
            overload_failures += 1
            delay = self._overload_delay(response, overload_failures)
            stop_reason = None
            if self.calls >= self.max_calls:
                stop_reason = "Jev call budget exhausted"
            elif overload_failures >= self.max_overload_attempts:
                stop_reason = "overload attempt limit reached"
            elif attempt >= max_attempts:
                stop_reason = "request attempt limit reached"
            elif overload_waited + delay > MAX_OVERLOAD_WAIT_SECONDS:
                stop_reason = "overload backoff wait limit exceeded"
            retry = stop_reason is None
            if stop_reason:
                message += f" Retry stopped: {stop_reason}."
            self._error(number, phase, message, **diagnostics, error_type="system_overloaded",
                        attempt=overload_failures, max_attempts=self.max_overload_attempts,
                        will_retry=retry, delay_seconds=delay, retry_stop_reason=stop_reason,
                        elapsed_seconds=round(time.monotonic() - started, 3), **timing)
            if not retry:
                raise JevError(message)
            self.emit("jev_request_retry", "Jev overloaded; waiting before retrying the same model", {
                "call": number, "next_call": number + 1, "phase": phase,
                "attempt": overload_failures, "max_attempts": self.max_overload_attempts,
                "http_status": 529, "error_type": "system_overloaded", "delay_seconds": delay})
            self._wait(delay)
            overload_waited += delay
        self.check_stop()
        try:
            if not valid_json:
                raise JevError("Jev returned malformed JSON or an invalid response schema.")
            result = validate_response(payload, response_body, require_highest=self.require_highest)
        except (ValueError, TypeError, KeyError, JevError) as exc:
            message = (str(exc) if isinstance(exc, JevError) else
                       "Jev returned malformed JSON or an invalid response schema.")
            self._error(number, phase, message, http_status=response.status_code,
                        request_id=response.headers.get("x-request-id"), **timing)
            raise JevError(message) from None
        self.successful_calls += 1
        if result["model"] not in {"jev-latest", "jev-preview"}:
            self.resolved_model = result["model"]
        result = {**result, "request_id": response.headers.get("x-request-id"),
                  "call": number, "phase": phase, "http_status": response.status_code,
                  "backend": self.backend}
        self._save(f"{number:03d}-response.json", result)
        self.emit("jev_answer", "Jev typed answers", {**result, **timing})
        return result["answers"]

    def _wait(self, delay):
        while delay > 0:
            self.check_stop()
            interval = min(delay, .25)
            time.sleep(interval)
            delay -= interval
        self.check_stop()

    @staticmethod
    def _overload_delay(response, attempt):
        delay = 2.0 ** min(attempt, 4) + random.uniform(0, 1)
        retry_after = response.headers.get("retry-after")
        if retry_after is None:
            return delay
        try:
            seconds = float(retry_after)
        except ValueError:
            try:
                date = parsedate_to_datetime(retry_after)
                if date.tzinfo is None:
                    return delay
                seconds = max(0.0, date.timestamp() - time.time())
            except (ValueError, TypeError, OverflowError):
                return delay
        return max(delay, seconds) if math.isfinite(seconds) and seconds >= 0 else delay

    def _http_failure(self, response):
        reason = {401: "API key missing or invalid", 403: "API access denied",
                  429: "rate limit or quota exceeded",
                  451: "TypeSafe is not available in this region",
                  529: "TypeSafe is temporarily overloaded"}.get(
                      response.status_code, "check API availability, request schema or image access")
        detail = response.text.replace(self.key, "[redacted]")[:16_384]
        message = f"Jev HTTP {response.status_code}: {reason}; no fallback model was used."
        if detail:
            message += " Service detail: " + detail[:1000]
        return message, {"http_status": response.status_code,
                         "request_id": response.headers.get("x-request-id"), "response_detail": detail}

    def _network_failure(self, exc):
        chain, cause = [], exc
        while cause is not None and len(chain) < 8:
            chain.append({"type": type(cause).__name__,
                          "message": str(cause).replace(self.key, "[redacted]")[:2048]})
            cause = cause.__cause__
        kind = type(exc).__name__
        reason = {
            "ConnectError": "could not establish a connection; check DNS, TLS and network access",
            "ConnectTimeout": f"connection timed out (connect timeout: {self.http.timeout.connect}s)",
            "ReadTimeout": f"response timed out (read timeout: {self.http.timeout.read}s); not retried",
            "WriteTimeout": "request upload timed out; not retried",
            "PoolTimeout": "timed out waiting for a local connection; not retried",
        }.get(kind, "network transport failed; not retried")
        endpoint = str(self.http.base_url).rstrip("/")
        message = f"Jev {kind}: {reason} at {endpoint}; no fallback model was used."
        detail = chain[-1]["message"]
        if detail:
            message += " Network detail: " + detail[:500]
        return message, {"error_type": kind, "endpoint": endpoint + "/v1/systemone",
                         "exception_chain": chain}

    def _error(self, number, phase, message, **details):
        error = {"call": number, "phase": phase, "backend": self.backend,
                 "error": message, **details}
        self._save(f"{number:03d}-error.json", error)
        self.emit("jev_api_error", message, error)

    def _save(self, filename, payload):
        if self.archive is not None:
            self.archive.mkdir(parents=True, exist_ok=True)
            (self.archive / filename).write_text(
                json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
