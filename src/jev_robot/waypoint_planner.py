"""Independent bounded VLM transport for one local interaction graph per request."""
from __future__ import annotations

import asyncio
import io
import json
import os
import time
from dataclasses import replace
from pathlib import Path

from pydantic import ValidationError
from PIL import Image

from cap_policy.agents.agent_client import (
    MODEL_REQUEST_ATTEMPTS,
    MODEL_SERVICE_RETRY_DELAYS,
    AgentError,
    RelayClient,
)
from cap_policy.runtime.display_timing import display_work
from cap_policy.runtime.runtime_support import _write_json, _write_text_atomic
from jev_robot.client import JevError
from jev_robot.gpt_usage import response_usage, usage_totals
from jev_robot.understanding import provider_model_options, understanding_config
from jev_robot.waypoint_context import planner_context
from jev_robot.waypoint_control import UnexecutedActionError, stationary_action_claim
from jev_robot.waypoint_experience import failure_signal
from jev_robot.waypoint_lessons import learned_skills
from jev_robot.waypoint_prompts import PROMPT_VERSION
from jev_robot.waypoint_path_wire import path_stage_schema
from jev_robot.waypoint_pickup_routes import expand_pickup_choice, offer_pickup_routes
from jev_robot.waypoint_recovery_review import recovery_review
from jev_robot.waypoint_skills import build_system_prompt, load_applicable_skills
from jev_robot.waypoint_reply import apply_correction, correction_schema, parse_proposal, read_reply, unwrap_reply
from jev_robot.waypoint_sensor_wire import sensor_wire_schema, truth_wire_schema
from jev_robot.waypoint_schema import PROTOCOL, output_schema
from jev_robot.waypoint_task import NATIVE_MODEL_SAFETY, TaskSpec

DEFAULT_REASONING_EFFORT = "medium"
MAX_SENSOR_JSON_WHITESPACE_CHARACTERS = 4096


class SensorJSONProgressError(AgentError):
    """Sensor transport is alive without model events or substantive JSON."""


class PlannerProtocolError(ValueError):
    """Carry an unexecuted proposal and exact violations into the next bounded replan."""

    def __init__(self, message, *, proposed, violations):
        super().__init__(message)
        self.proposed = proposed
        self.violations = violations


def _missing_executor_violations(proposed):
    """Recover the repair executor, never infer a target or supply an action."""
    waypoint = proposed.get("waypoint") if isinstance(proposed, dict) else None
    if not isinstance(waypoint, dict) or not isinstance(waypoint.get("subtasks"), list):
        return []
    motion, command = waypoint.get("motion"), waypoint.get("command")
    kind = motion.get("kind") if isinstance(motion, dict) else None
    if waypoint["subtasks"]:
        if kind in (None, "none") and any(isinstance(task, dict) and task.get("mode") in ("translate", "rotate", "pose")
                                           for task in waypoint["subtasks"]):
            return UnexecutedActionError("Cartesian movement", executor="cartesian").violations
        return []
    action = stationary_action_claim(kind, [command] if isinstance(command, str) else [])
    return UnexecutedActionError(action[0], executor=action[1]).violations if action else []


def planner_model_options(*, provider="gpt", require_images=False):
    options = provider_model_options(provider, require_images=require_images)
    selected = next((item for item in options["models"] if item["slug"] == options["selected_model"]), {})
    levels = {item["effort"] for item in selected.get("supported_reasoning_levels", [])}
    if (DEFAULT_REASONING_EFFORT in levels
            and options["selected_reasoning_effort"] not in {None, "none", "low", "medium"}):
        options = {**options, "selected_reasoning_effort": DEFAULT_REASONING_EFFORT}
    return options


def planner_config(*, provider="gpt", model=None, reasoning_effort=None, require_images=False):
    config = understanding_config(provider, model=model, reasoning_effort=reasoning_effort)
    if reasoning_effort is None and config.reasoning_effort not in {None, "none", "low", "medium"}:
        options = provider_model_options(provider, require_images=require_images)
        selected = next((item for item in options["models"] if item["slug"] == config.model), {})
        if DEFAULT_REASONING_EFFORT in {item["effort"] for item in selected.get("supported_reasoning_levels", [])}:
            config = replace(config, reasoning_effort=DEFAULT_REASONING_EFFORT)
    return config


def planner_output_schema(state, *, spec=None):
    if spec is None and "task_spec" in state:
        spec = TaskSpec.model_validate(state["task_spec"])
    refs = (set(spec.entities) | set(spec.metrics) | set(spec.events) | set(spec.capabilities)
            | set(spec.contact_profiles) | spec.goal_ids()) if spec is not None else None
    cameras = [view["camera"] for view in state.get("sensor_views", {}).get("views", [])
               if view.get("camera") in {"fixed", "wrist"}] if spec and "segment_surface" in spec.capabilities else []
    available = state.get("controller_contract", {}).get("surface_cameras_available", cameras)
    schema = output_schema(evidence_refs=refs, capabilities=spec.capabilities if spec is not None else None,
                           events=spec.events if spec is not None else None,
                           surface_cameras=[camera for camera in cameras if camera in available],
                           wrist_pickup="wrist" in cameras and "wrist" in available,
                           concise=True, native_model_safety=(spec is not None and
                               spec.tool.get("safety_policy") == NATIVE_MODEL_SAFETY))
    if spec is not None:
        numbers = sorted(name for name, metric in spec.metrics.items() if metric.kind == "number")
        facts = sorted(name for name, metric in spec.metrics.items() if metric.kind in {"bool", "str"})
        for definition, field, names in (("MetricCompare", "metric_ref", numbers), ("FactEquals", "fact_ref", facts)):
            if names:
                schema["$defs"][definition]["properties"][field]["enum"] = names
    if spec is not None and spec.source.startswith("robot_sensors/"):
        from jev_robot.waypoint_sensor_prompts import planner_envelope_schema

        official_terminal = (state.get("observation", {}).get("evaluation", {}).get("official_evaluator_access")
                             == "task_success_boolean_only")
        schema = planner_envelope_schema(schema, official_terminal=official_terminal,
            snapshot_available=state.get("controller_contract", {}).get("snapshot_available", True),
            allow_blocked="plate_carry" in state.get("planning_guidance", {}))
        feedback = state.get("feedback") or {}
        if feedback.get("kind") == "plan_rejected":
            violations = (feedback.get("details") or {}).get("violations", [])
            executors = {item.get("required_executor") for item in violations
                         if item.get("type") == "unexecuted_physical_action"}
            definitions = schema["$defs"]
            if "cartesian" in executors:
                # Keep observation/blocked envelopes available; never invent a target locally.
                definitions["Waypoint"] = {"$ref": "#/$defs/MotionWaypoint"}
            elif "gripper" in executors:
                definitions["Waypoint"] = {"$ref": "#/$defs/StationaryWaypoint"}
                definitions["StationaryWaypoint"]["properties"]["subtasks"]["items"] = {
                    "$ref": "#/$defs/SensorStationaryGripperSubtask"}
        return schema
    return schema


class WaypointPlanner:
    def __init__(self, *, archive, emit, check_stop, max_calls, provider="gpt", model=None, reasoning_effort=None,
                 config=None, transport=None, timeout=120, max_context_bytes=700_000):
        # Retry stalled connections, while allowing an active stream to finish.
        # check_stop still enforces the task deadline across all attempts.
        self.provider = provider
        self.config = replace(config or planner_config(provider=provider, model=model, reasoning_effort=reasoning_effort),
                              timeout_seconds=timeout)
        if not self.config.enabled:
            raise JevError("Waypoint mode requires an enabled VLM profile")
        self.client = RelayClient(self.config, transport=transport, response_observer=self._wire_response,
                                  timeout_mode='idle', reuse_connections=transport is None)
        self._loop = None
        self.archive = Path(archive) / "waypoint" / "gpt"
        self.archive.mkdir(parents=True, exist_ok=True)
        self.emit, self.check_stop = emit, check_stop
        self.max_calls, self.timeout, self.max_context_bytes = max_calls, timeout, max_context_bytes
        self.calls = self.requests = self.input_tokens = self.output_tokens = 0
        self.backend = "injected_transport" if transport is not None else "model_api"
        self.latencies = []
        self.last_metrics = None
        self.wire_usages = {}
        self.request_reasons = {}
        self.partial_output = None
        self.last_loaded_skills = []
        self.compact_output = os.getenv("JEV_COMPACT_PLANNER_OUTPUT", "1") != "0"
        self.previous_proposal = None

    def _wire_response(self, response):
        usage = response_usage(response)
        if usage is not None:
            self.wire_usages[self.calls] = usage
        _write_json(self.archive / f"{self.requests:04d}-wire-{self.calls:04d}.json", response)

    def _stream_progress(self, event):
        partial = self.partial_output
        if event["event_type"].startswith("response."):
            partial["last_model_event"] = time.monotonic()
            partial["model_events"] += 1
        if event["event_type"] != "response.output_text.delta" or not event["delta"]:
            return
        delta = event["delta"]
        now = time.monotonic()
        substantive = delta.strip(" \t\r\n")
        if not partial["characters"] or substantive:
            partial["last_json_progress"] = now
        partial["consecutive_json_whitespace_characters"] = (
            len(delta) - len(delta.rstrip(" \t\r\n")) if substantive
            else partial["consecutive_json_whitespace_characters"] + len(delta))
        partial["characters"] += len(delta)
        partial["prefix"] = self.config.redact(partial["prefix"] + delta)[:2048]
        partial["tail"] = self.config.redact(partial["tail"] + delta)[-4096:]
        if time.monotonic() - partial["last_saved"] >= 2.:
            self._save_stream_progress()
        oversized = partial["consecutive_json_whitespace_characters"] >= MAX_SENSOR_JSON_WHITESPACE_CHARACTERS
        if oversized or now - partial["last_json_progress"] >= self.timeout:
            self._save_stream_progress()
            detail = (f"{partial['consecutive_json_whitespace_characters']} consecutive characters"
                      if oversized else f"{self.timeout:g} seconds")
            raise SensorJSONProgressError(
                f"Sensor planner emitted only JSON whitespace for {detail}; no plan or motion was activated")

    @display_work()
    def _save_stream_progress(self):
        if self.partial_output is None:
            return
        partial = self.partial_output
        _write_json(self.archive / f"{self.requests:04d}-stream-{self.calls:04d}.json", {
            "request": self.requests, "call": self.calls, "characters": partial["characters"],
            "prefix": self.config.redact(partial["prefix"]), "tail": self.config.redact(partial["tail"]),
            "seconds_without_non_whitespace": max(0., time.monotonic() - partial["last_json_progress"]),
            "model_events": partial["model_events"],
            "seconds_without_model_events": max(0., time.monotonic() - partial["last_model_event"]),
            "consecutive_json_whitespace_characters": partial["consecutive_json_whitespace_characters"],
            "maximum_consecutive_json_whitespace_characters": MAX_SENSOR_JSON_WHITESPACE_CHARACTERS,
            "scope": "bounded partial output diagnostic; never a validated plan or motion permission"})
        partial["last_saved"] = time.monotonic()

    def summary(self):
        return {"provider": self.provider, "model": self.config.model,
            "api_source": self.config.api_source,
            "reasoning_effort": self.config.reasoning_effort, "backend": self.backend,
            "calls": self.calls, "requests": self.requests, "max_calls": self.max_calls,
            "input_tokens": self.input_tokens, "output_tokens": self.output_tokens,
            "average_seconds": sum(self.latencies) / len(self.latencies) if self.latencies else None,
            "total_seconds": sum(self.latencies),
            "request_reasons": dict(self.request_reasons),
            "last_request_metrics": self.last_metrics}

    def plan(self, state, *, revision, replan=False, images=None):
        self.last_loaded_skills = []
        self.last_pickup = None
        self.check_stop()
        if self.calls >= self.max_calls or self.requests >= self.max_calls:
            raise JevError("Waypoint VLM request budget exhausted")
        self.requests += 1
        reason = self.config.redact(str((state.get("feedback") or {}).get("kind", "initial")))
        self.request_reasons[reason] = self.request_reasons.get(reason, 0) + 1
        prefix = f"{self.requests:04d}"
        task = state.get("task_spec", {})
        sensor_mode = task.get("source", "").startswith("robot_sensors/")
        spec = TaskSpec.model_validate(task) if task else None
        obs = state.get("observation", {})
        # Sensor sample sequence advances on read-only observations, even at the same physical instant.
        tick = obs.get("sim_seconds", obs.get("physics_step")) if sensor_mode else obs.get("physics_step")
        capture = (state.get("task_spec_hash"), obs.get("episode_id"), tick,
                   obs.get("sensor_capture_sha256") if sensor_mode else None)
        schema = planner_output_schema(state, spec=spec)
        feedback = state.get("feedback") or {}
        details = feedback.get("details") if feedback.get("kind") == "plan_rejected" else None
        correction = base_proposal = None
        previous = self.previous_proposal
        self.previous_proposal = None
        if (previous and previous[0] in (revision - 1, revision) and previous[1] == capture
                and all(value is not None for value in capture[:3])
                and (not sensor_mode or capture[3]) and isinstance(details, dict)
                and details.get("stage") == "protocol" and details.get("consecutive_rejections") == 1
                and previous[2] == details.get("proposed")):
            base_proposal = previous[2]
            correction = correction_schema(schema, details)
        skills = load_applicable_skills(state, sensor_mode=sensor_mode)
        policy = state.get("evolution") or {}
        lessons = learned_skills(state, skills, sensor_mode=sensor_mode)
        changed = None
        if sensor_mode and "control_rules" in policy:
            # Count exposure only if this frame's actual advice differs from the incumbent.
            control = {**state, "evolution": {**policy, "rules": policy["control_rules"]}}
            if lessons != learned_skills(control, skills, sensor_mode=True):
                changed = policy.get("signal")
        skills.extend(lessons)
        compact_output = self.compact_output and correction is None
        system, loaded_skills = build_system_prompt(
            sensor_mode=sensor_mode, skills=skills, replan=replan, compact_output=compact_output)
        if correction is not None:
            schema = correction
            system += ("\nFor this reply use the repair envelope in the supplied schema. Replace only its named "
                       "fields in feedback.details.proposed.waypoint. The other fields are retained. "
                       "Ground every correction in the current capture.")
        self.last_loaded_skills = loaded_skills
        self.client.stream_observer = self._stream_progress if sensor_mode else None
        if images and (not sensor_mode or not self.config.supports_images):
            raise JevError("Only image-capable sensor waypoint planning accepts uploaded images")
        encoded_images, image_records = [], []
        for index, rgb in enumerate(images or []):
            image = Image.fromarray(rgb).convert("RGB")
            stream = io.BytesIO()
            image.save(stream, format="JPEG", quality=92, optimize=True)
            encoded_images.append(stream.getvalue())
            filename = f"{prefix}-image-{index:02d}.jpg"
            (self.archive / filename).write_bytes(encoded_images[-1])
            image_records.append({"filename": filename, "size_wh": list(image.size)})
        source = json.dumps(state, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        compact = planner_context(state)
        self.wire_usages = {}
        if compact_output:
            schema = (sensor_wire_schema(schema, contact_profiles=bool(spec.contact_profiles))
                      if sensor_mode else truth_wire_schema(schema, contact_profiles=bool(spec and spec.contact_profiles)))
        routes, review = {}, None
        if sensor_mode and correction is None:
            schema = path_stage_schema(schema)
            routes = offer_pickup_routes(state, compact, schema)
            if review := recovery_review(state, routes, skills):
                compact.setdefault("planning_guidance", {})["recovery_review"] = review
            if routes:
                system += ("\nFor an eligible, reachable pickup with a suitable route_id, use status=pickup. "
                           "Select its ID directly without rewriting poses. It includes approach, guarded close "
                           "and test lift. Check placement status first.")
        user = json.dumps(compact, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        sizes = {"source_state_bytes": len(source.encode("utf-8")), "input_state_bytes": len(user.encode("utf-8"))}
        sizes["state_reduction_fraction"] = 1. - sizes["input_state_bytes"] / max(1, sizes["source_state_bytes"])
        output_format = ("waypoint_field_repair" if correction else
                         "compact_stage_paths_v3" if sensor_mode and compact_output else
                         "compact_truth_v2" if compact_output else
                         "stage_paths_v1" if sensor_mode else "canonical")
        sizes.update(planner_output_format=output_format, system_prompt_bytes=len(system.encode("utf-8")),
                     output_schema_bytes=len(json.dumps(schema, separators=(",", ":")).encode("utf-8")),
                     input_image_count=len(image_records), input_jpeg_bytes=sum(map(len, encoded_images)),
                     input_image_pixels=sum(width * height for width, height in
                                            (record["size_wh"] for record in image_records)))
        if sensor_mode:
            sizes["pickup_routes_offered"] = len(routes)
            if review:
                sizes["recovery_review_signal"] = failure_signal(feedback)
            if changed:
                sizes["changed_experience_signal"] = changed
        payload = {"protocol": PROTOCOL, "prompt_version": PROMPT_VERSION, "revision": revision,
            "request": self.requests, "model": self.config.model, "system": system,
            "loaded_skills": loaded_skills,
            "state": compact, "schema": schema, "images": image_records,
            "reason": reason, "reasoning_effort": self.config.reasoning_effort, "context_metrics": sizes}
        if any(secret in source or secret in user or secret in system for secret in self.config.secret_values()):
            raise JevError("Credential material in waypoint input was rejected")
        if len(user.encode()) > self.max_context_bytes:
            raise JevError("Waypoint context exceeds capacity; no safety/current evidence was truncated")
        _write_text_atomic(self.archive / f"{prefix}-source-state.json", source)
        _write_json(self.archive / f"{prefix}-request.json", payload, compact=True)

        wire_events, timeout_events, wire_retries = [], [], []
        calls_before = self.calls
        wire_attempt_limit = min(MODEL_REQUEST_ATTEMPTS, self.max_calls - calls_before)
        wire_active = False
        request_cancelled = False

        def request_event(event):
            nonlocal request_cancelled, wire_active
            if event["status"] == "cancelled":
                request_cancelled = True
            if event["status"] == "started":
                self.check_stop()
                if self.calls >= self.max_calls:
                    raise JevError("Waypoint VLM network-call budget exhausted before retry")
                # Relay retries and stream recovery share one logical request limit.
                if self.calls - calls_before >= wire_attempt_limit:
                    raise JevError(f"Waypoint VLM logical request exhausted {wire_attempt_limit} network attempts")
                self.calls += 1
                wire_active = True
                if sensor_mode:
                    self.partial_output = {"characters": 0, "prefix": "", "tail": "", "last_saved": 0.,
                                           "last_json_progress": time.monotonic(),
                                           "last_model_event": time.monotonic(), "model_events": 0,
                                           "consecutive_json_whitespace_characters": 0}
            else:
                wire_active = False
                if sensor_mode:
                    self._save_stream_progress()
            wire_events.append(event)
            self.emit("waypoint_gpt_request", "VLM local waypoint request", {
                "request": self.requests, "call": self.calls, "revision": revision,
                "reason": reason, "reasoning_effort": self.config.reasoning_effort, **sizes, **event})

        def timeout_event(event):
            event = {**event, "retrying": event["retrying"] and self.calls < self.max_calls
                     and self.calls - calls_before < wire_attempt_limit}
            timeout_events.append(event)
            self.emit("waypoint_gpt_timeout", "VLM attempt timed out", {
                "request": self.requests, "call": self.calls, "revision": revision,
                "timeout_seconds": self.timeout, **event})

        async def generate():
            nonlocal request_cancelled

            async def attempt():
                arguments = dict(on_request=request_event, on_timeout=timeout_event, output_schema=schema)
                if not sensor_mode:
                    return await self.client.generate(system, user, encoded_images, **arguments)
                pending = asyncio.create_task(self.client.generate(system, user, encoded_images, **arguments))
                try:
                    while not pending.done():
                        await asyncio.wait({pending}, timeout=min(.1, self.timeout))
                        if (not pending.done() and wire_active and self.partial_output is not None
                                and time.monotonic() - self.partial_output["last_model_event"] >= self.timeout):
                            self._save_stream_progress()
                            raise SensorJSONProgressError(
                                f"Sensor planner received no model events for {self.timeout:g} seconds; "
                                "transport heartbeats are not model progress; no plan or motion was activated")
                    return await pending
                finally:
                    if not pending.done():
                        pending.cancel()
                    await asyncio.gather(pending, return_exceptions=True)

            async def request():
                for _ in range(wire_attempt_limit):
                    try:
                        return await attempt()
                    except AgentError as exc:
                        stalled_json = isinstance(exc, SensorJSONProgressError)
                        attempts = self.calls - calls_before
                        if (not (stalled_json or isinstance(exc.__cause__, json.JSONDecodeError))
                                or attempts >= wire_attempt_limit
                                or self.calls >= self.max_calls):
                            raise
                        self.check_stop()
                        delay = MODEL_SERVICE_RETRY_DELAYS[attempts - 1]
                        retry = {
                            "request": self.requests, "call": self.calls,
                            "error_type": "SensorJSONProgressError" if stalled_json else "JSONDecodeError",
                            "error": self.config.redact(str(exc))[:1024],
                            "attempt": attempts, "max_attempts": wire_attempt_limit,
                            "retry_delay_seconds": delay,
                            "transport_failure": (stalled_json and self.partial_output is not None
                                                  and self.partial_output["model_events"] == 0),
                            "input_unchanged": True, "motion_applied": False}
                        wire_retries.append(retry)
                        self.emit("waypoint_gpt_wire_retry", "Stalled sensor stream; budgeted retry without motion"
                            if stalled_json else "Malformed relay JSON; budgeted retry without motion", retry)
                        await asyncio.sleep(delay)

            job = asyncio.create_task(request())
            try:
                while not job.done():
                    self.check_stop()
                    await asyncio.wait({job}, timeout=.1)
                self.check_stop()
                return await job
            finally:
                if not job.done():
                    request_cancelled = True
                    job.cancel()
                await asyncio.gather(job, return_exceptions=True)

        request_started = time.monotonic()
        usage, status, text = {}, "failed", None
        changes = set()
        proposal = None
        try:
            if self.backend == "model_api":
                if self._loop is None:
                    self._loop = asyncio.new_event_loop()
                response = self._loop.run_until_complete(generate())
            else:
                response = asyncio.run(generate())
            text = response.get("text")
            if not isinstance(text, str):
                raise TypeError("VLM returned no JSON text")
            if any(secret in json.dumps(response) for secret in self.config.secret_values()):
                raise JevError("Credential material in waypoint response was rejected")
            _write_json(self.archive / f"{prefix}-response.json", response)
            usage = response.get("usage", {})
            reply = read_reply(text)
            if correction is not None:
                proposal = apply_correction(reply, correction, base_proposal)
            else:
                if sensor_mode:
                    expanded = expand_pickup_choice(reply, routes)
                    if expanded is not reply:
                        changes.add("selected_pickup_route")
                        self.last_pickup = routes[next(iter(reply.values()))["route_id"]]
                        reply = expanded
                proposal = unwrap_reply(reply, sensor=sensor_mode)
            answer = parse_proposal(proposal, spec, changes)
            self.previous_proposal = (revision, capture, answer.model_dump())
            status = "succeeded"
        except (ValidationError, ValueError, TypeError, RecursionError) as exc:
            try:
                proposed = proposal if proposal is not None else read_reply(text) if isinstance(text, str) else None
                json.dumps(proposed, allow_nan=False)
                if sensor_mode and isinstance(proposed, dict) and proposed.keys() in ({"answer"}, {"plan"}):
                    proposed = next(iter(proposed.values()))
            except (ValueError, RecursionError):
                proposed = None
            if isinstance(proposed, dict):
                self.previous_proposal = (revision, capture, proposed)
            violations = ([{"path": list(error["loc"]), "type": error["type"],
                            "message": self.config.redact(error["msg"])}
                           for error in exc.errors(include_url=False, include_input=False)]
                          if isinstance(exc, ValidationError) else
                          [{"path": [], "type": type(exc).__name__, "message": self.config.redact(str(exc))}])
            if sensor_mode:
                violations.extend(_missing_executor_violations(proposed))
            message = self.config.redact(str(exc))
            _write_json(self.archive / f"{prefix}-error.json", {
                "error": message, "error_type": type(exc).__name__,
                "request": self.requests, "calls": self.calls, "revision": revision,
                "elapsed_seconds": time.monotonic() - request_started,
                "proposed": proposed, "violations": violations,
                "phase": "protocol_validation", "output_not_activated": True})
            raise PlannerProtocolError(f"Invalid waypoint protocol: {message}",
                                       proposed=proposed, violations=violations) from exc
        except JevError as exc:
            diagnostics = {"error": self.config.redact(str(exc)), "error_type": type(exc).__name__,
                "request": self.requests, "calls": self.calls, "revision": revision,
                "timeout_seconds": self.timeout, "timeout_mode": self.client.timeout_mode,
                "timeout_attempts": len(timeout_events),
                "wire_attempt_limit": wire_attempt_limit, "wire_retry_attempts": len(wire_retries),
                "elapsed_seconds": time.monotonic() - request_started,
                "phase": "bounded_request", "local_request_cancelled": request_cancelled,
                "upstream_cancellation_confirmed": False, "output_not_activated": True}
            _write_json(self.archive / f"{prefix}-error.json", diagnostics)
            self.emit("waypoint_gpt_error", "VLM request stopped without activating output", diagnostics)
            raise
        except AgentError as exc:
            chain, cause = [], exc
            while cause is not None and len(chain) < 8:
                chain.append({"type": type(cause).__name__, "message": self.config.redact(str(cause))})
                cause = cause.__cause__
            _write_json(self.archive / f"{prefix}-error.json", {"error": self.config.redact(str(exc)),
                "exception_chain": chain, "diagnostics": getattr(exc, "diagnostics", None),
                "request": self.requests, "calls": self.calls, "revision": revision,
                "timeout_seconds": self.timeout, "timeout_mode": self.client.timeout_mode,
                "timeout_attempts": len(timeout_events),
                "wire_attempt_limit": wire_attempt_limit, "wire_retry_attempts": len(wire_retries),
                "elapsed_seconds": time.monotonic() - request_started,
                "local_request_cancelled": request_cancelled,
                "upstream_cancellation_confirmed": False, "output_not_activated": True})
            raise JevError(self.config.redact(str(exc))) from None
        finally:
            if sensor_mode:
                self._save_stream_progress()
            elapsed = time.monotonic() - request_started
            self.latencies.append(elapsed)
            reported = usage_totals(self.wire_usages.values() if self.wire_usages else [usage])
            self.input_tokens += reported["input_tokens"]
            self.output_tokens += reported["output_tokens"]
            wire_calls = sum(event["status"] == "started" for event in wire_events)
            wire_timings = [{"status": event["status"], "duration_seconds": event["duration_s"],
                "error_type": event["response"].get("error_type"),
                **{key: event["progress"].get(key) for key in (
                    "headers_seconds", "first_byte_seconds", "first_model_event_seconds", "first_text_delta_seconds")}}
                for event in wire_events if event["status"] != "started"]
            self.last_metrics = {**sizes, "request": self.requests, "revision": revision,
                "reason": reason, "elapsed_seconds": elapsed, "status": status, "wire_calls": wire_calls,
                "local_reply_normalizations": sorted(changes),
                "wire_seconds": sum(event.get("duration_s", 0) for event in wire_events),
                "wire_timings": wire_timings,
                "timeout_seconds": self.timeout, "timeout_mode": self.client.timeout_mode,
                "timeout_attempts": len(timeout_events),
                "wire_attempt_limit": wire_attempt_limit, "wire_retry_attempts": len(wire_retries),
                "reasoning_effort": self.config.reasoning_effort, "usage": usage,
                "reported_usage": reported,
                "wire_usages": list(self.wire_usages.values()) or ([usage] if usage else []),
                "usage_complete": wire_calls > 0 and reported["fully_reported_wire_calls"] == wire_calls,
                "cached_tokens": reported["cached_tokens"],
                "reasoning_tokens": reported["reasoning_tokens"],
                "local_request_cancelled": request_cancelled,
                "upstream_cancellation_confirmed": False, "output_not_activated": status != "succeeded"}
            _write_json(self.archive / f"{prefix}-metrics.json", self.last_metrics)
            self.emit("waypoint_gpt_metrics", "VLM request metrics, including failed attempts", self.last_metrics)
        self.emit("waypoint_gpt_answer", "VLM proposed one bounded interaction graph", {
            "request": self.requests, "revision": revision, "answer": answer.model_dump(), "usage": usage,
            "metrics": self.last_metrics})
        return answer

    def close(self):
        if self._loop is not None:
            try:
                self._loop.run_until_complete(self.client.aclose())
                self._loop.run_until_complete(self._loop.shutdown_asyncgens())
            finally:
                self._loop.close()
                self._loop = None
