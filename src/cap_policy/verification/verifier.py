"""Evidence-grounded subtask verification, independent of scoring and repair.

The plugin makes two model calls, validates references against supplied sensor
artifacts, and reports uncertainty explicitly. It never executes or edits code.
"""
from __future__ import annotations

import hashlib
import json
import math

from cap_policy.agents.agent_client import AgentError, RelayClient
from cap_policy.agents.prompts import (
    VERIFIER_PROMPT_VERSION,
    verifier_messages,
    verifier_spec_messages,
)
from cap_policy.coding.object_appearances import object_appearance_context
from cap_policy.verification.verification_schema import (
    Diagnosis,
    RetrySuggestion,
    SimpleRetrySuggestion,
    SimpleVerificationResult,
    VerificationResult,
    condition_outcome,
    condition_verdict,
    parse_model,
    parse_verifier_json,
    report_output_format,
    specification_output_format,
    validate_spec,
)
from cap_policy.verification.verifier_output import MAX_STAGE_CALLS, request_json_output

_STATE_FIELDS = {
    "control_steps", "joint_positions", "joint_velocities", "gripper_positions",
    "gripper_velocities", "eef_position", "eef_quaternion_xyzw", "gripper_command",
    "robot_state_source", "coordinate_frame",
}
_EVIDENCE_KINDS = {"rgb", "depth", "robot_state", "execution"}
_PHASES = {"before", "after", "during"}
_STATE_LENGTHS = {
    "joint_positions": 7, "joint_velocities": 7, "gripper_positions": 2,
    "gripper_velocities": 2, "eef_position": 3, "eef_quaternion_xyzw": 4,
}


def _numeric_data(value):
    """Sensor values must remain numbers, never nested metadata or handles."""
    if type(value) in {int, float}:
        return math.isfinite(value)
    return isinstance(value, list) and len(value) <= 16 and all(_numeric_data(item) for item in value)


def verification_context(context: dict) -> dict:
    """Keep task intent, static appearance references, execution and sensor evidence.

    This function has no environment, evaluator or artifact-store access. The
    caller is responsible for loading sensor images and their provenance; the
    projection excludes binding metadata and unexpected nested state fields.
    """
    if not isinstance(context, dict):
        raise TypeError("Verifier context must be a dictionary.")
    # Older callers may still supply the complete instruction alongside the
    # selected step; project only the selected goal onto the model boundary.
    step = context.get("step")
    task = step.get("goal") if isinstance(step, dict) else context.get("task")
    if not isinstance(task, str) or not task.strip():
        raise ValueError("Verifier requires an English task description.")
    execution = context.get("execution")
    if not isinstance(execution, dict) or not isinstance(execution.get("status"), str):
        raise TypeError("Verifier requires the actual program execution status.")
    program = context.get("program", {})
    if not isinstance(program, dict):
        raise TypeError("Verifier program must be a source descriptor.")
    if any(not isinstance(value, str) for key, value in program.items()
           if key in {"id", "source", "entrypoint", "source_hash"}):
        raise TypeError("Program source metadata must contain strings.")
    snapshots = {}
    for phase in ("before", "after"):
        snapshot = context.get(phase, {})
        if not isinstance(snapshot, dict):
            raise TypeError("Verifier snapshots must be sensor dictionaries.")
        state = snapshot.get("robot_state", snapshot)
        if not isinstance(state, dict):
            raise TypeError("Robot state must be a sensor dictionary.")
        snapshots[phase] = {"robot_state": {
            name: value for name, value in state.items() if name in _STATE_FIELDS
        }}
        for name, value in snapshots[phase]["robot_state"].items():
            if name in _STATE_LENGTHS:
                if not isinstance(value, list) or len(value) != _STATE_LENGTHS[name] or not _numeric_data(value):
                    raise ValueError("Verifier robot readings must have finite calibrated dimensions.")
            elif name == "control_steps":
                if type(value) is not int or value < 0:
                    raise ValueError("Control steps must be a nonnegative integer.")
            elif not isinstance(value, str):
                raise TypeError("Robot sensor metadata must be strings.")
        if "control_steps" in snapshot:
            if type(snapshot["control_steps"]) is not int or snapshot["control_steps"] < 0:
                raise ValueError("Snapshot control steps must be nonnegative integers.")
            snapshots[phase]["control_steps"] = snapshot["control_steps"]
    evidence = context.get("evidence")
    if not isinstance(evidence, list) or len(evidence) > 64:
        raise ValueError("Verifier requires a bounded evidence manifest.")
    manifest = []
    seen = set()
    for item in evidence:
        if not isinstance(item, dict):
            raise TypeError("Each evidence entry must be a dictionary.")
        identifier, kind, phase = item.get("id"), item.get("kind"), item.get("phase")
        if not isinstance(identifier, str) or not identifier or identifier in seen:
            raise ValueError("Evidence IDs must be nonempty and unique.")
        if kind not in _EVIDENCE_KINDS or phase not in _PHASES:
            raise ValueError("Evidence must identify its sensor kind and temporal phase.")
        clean = {"id": identifier, "kind": kind, "phase": phase}
        if "image_index" in item:
            if kind not in {"rgb", "depth"}:
                raise ValueError("Only visual evidence can identify an image attachment.")
            if type(item["image_index"]) is not int or item["image_index"] < 0:
                raise ValueError("Image evidence indices must be nonnegative integers.")
            clean["image_index"] = item["image_index"]
        if "camera" in item:
            import re
            camera = item['camera']
            if not isinstance(camera, str) or not re.fullmatch(r'[A-Za-z0-9_]{1,80}', camera):
                raise ValueError('Evidence camera must be a bounded sensor identifier.')
            clean['camera'] = camera
        if "description" in item:
            if not isinstance(item["description"], str):
                raise TypeError("Evidence descriptions must be English strings.")
            clean["description"] = item["description"]
        for name in ("control_steps", "frame_index", "width", "height"):
            if name in item:
                if type(item[name]) is not int or item[name] < 0:
                    raise ValueError("Evidence coordinates/ticks must be nonnegative integers.")
                clean[name] = item[name]
        for name in ("sim_time_s",):
            if name in item:
                if type(item[name]) not in (int, float) or not math.isfinite(item[name]) or item[name] < 0:
                    raise ValueError("Evidence times must be finite and nonnegative.")
                clean[name] = item[name]
        if "available" in item:
            if type(item["available"]) is not bool:
                raise ValueError("Evidence availability must be boolean.")
            clean["available"] = item["available"]
        if kind == "robot_state" and phase == "during" and isinstance(item.get("readings"), dict):
            clean["readings"] = sensor_readings(item["readings"])
        seen.add(identifier)
        manifest.append(clean)
    projected_execution = {key: execution[key] for key in (
        "status", "control_steps_before", "control_steps_after",
    ) if key in execution}
    error = execution.get("error")
    if isinstance(error, dict):
        projected_execution["error"] = {
            key: error[key] for key in ("type", "message", "line", "program_line", "source_line") if key in error and error[key] is not None
        }
    elif error is None or isinstance(error, str):
        projected_execution["error"] = error
    else:
        raise TypeError("Execution errors must contain only type and message data.")
    for key, value in projected_execution.items():
        if key in {"control_steps_before", "control_steps_after"} and (type(value) is not int or value < 0):
            raise ValueError("Execution control steps must be nonnegative integers.")
    if isinstance(error, dict):
        if any(not isinstance(value, str) for key, value in projected_execution["error"].items() if key not in {"line", "program_line", "source_line"}):
            raise TypeError("Execution error descriptions must be strings.")
        for key in ("line", "program_line", "source_line"):
            if key in projected_execution["error"] and (type(error[key]) is not int or error[key] < 1):
                raise TypeError("Execution error lines must be positive integers.")
    event_types = {"primitive_start", "primitive_end", "perception", "skill", "motion_progress", "motion_stalled"}
    event_fields = {
        "name", "status", "skill", "skill_version", "control_steps", "steps", "max_steps",
        "tolerance", "position", "target", "perception_status", "perception_error",
        "program_line", "source_line", "eef_position", "distance_m", "tolerance_m",
    }
    perception_fields = {
        "position", "table_height", "top_height", "estimated_height", "confidence",
        "skill", "skill_version", "coordinate_frame", "perception_status",
    }
    events = execution.get("events", [])
    if not isinstance(events, list) or len(events) > 512:
        raise ValueError("Verifier execution trace must be a bounded event list.")
    projected_execution["events"] = []
    for event in events:
        if not isinstance(event, dict) or event.get("type") not in event_types:
            continue
        data = event.get("data", {})
        if not isinstance(data, dict):
            raise TypeError("Execution event data must be a dictionary.")
        clean = {key: value for key, value in data.items() if key in event_fields}
        if isinstance(data.get("perception"), dict):
            clean["perception"] = {key: value for key, value in data["perception"].items()
                                   if key in perception_fields}
        for key, value in clean.items():
            values = value.items() if key == "perception" else [(key, value)]
            for field, scalar in values:
                if not isinstance(scalar, str) and not _numeric_data(scalar):
                    raise TypeError("Execution trace fields must contain scalar metadata or numeric sensor data.")
        projected_execution["events"].append({"type": event["type"], "data": clean})
    result = {
        "task": task,
        # Preserve the explicit scope through repeated evidence projections.
        # compact_review_context omits it from the model-facing payload.
        'dataset': 'libero' if context.get('dataset') == 'libero' else None,
        **object_appearance_context(task, dataset=context.get('dataset')),
        "execution": projected_execution,
        **snapshots, "evidence": manifest,
    }
    if "robot_description" in context:
        result["robot_description"] = robot_description(context["robot_description"])
    return json.loads(json.dumps(result, allow_nan=False))


def sensor_readings(value):
    """Allowlisted measured channels; no simulator/object-state dictionaries."""
    clean = {}
    for key, item in value.items():
        numeric_channel = key in _STATE_LENGTHS and isinstance(item, list) and _numeric_data(item)
        tick = key == "control_steps" and type(item) is int and item >= 0
        metadata = key in {"coordinate_frame", "robot_state_source", "gripper_command"} and isinstance(item, str)
        if numeric_channel or tick or metadata:
            clean[key] = item
    return clean


def robot_description(value, *, include_calls=False):
    """Deployment-provided capability/geometry data, independent of task scoring."""
    if not isinstance(value, dict):
        raise TypeError("Robot description must be a dictionary.")
    clean = {"capabilities": []}
    fields = {"name", "purpose", "returns"}
    if include_calls:
        fields.update({"call", "example"})
    for entry in value.get("capabilities", []):
        clean["capabilities"].append({k: v for k, v in entry.items()
                                      if k in fields and isinstance(v, str)})
    # Generic named measurements/frames; each adapter supplies its own fixed geometry.
    geometry = value.get("geometry", [])
    if not isinstance(geometry, list) or len(geometry) > 64:
        raise ValueError("Robot geometry must be a bounded deployment description.")
    clean["geometry"] = []
    for entry in geometry:
        if not isinstance(entry, dict):
            raise TypeError("Geometry entries must be named deployment measurements.")
        item = {k: v for k, v in entry.items()
                if k in {"name", "description", "frame", "units"} and isinstance(v, str)}
        if "values" in entry:
            if not _numeric_data(entry["values"]):
                raise ValueError("Geometry values must be finite measurements.")
            item["values"] = entry["values"]
        clean["geometry"].append(item)
    return clean


def prepare_model_input(context: dict, images: list[bytes], *, supports_images=True):
    """The exact sanitized context and image order used for the model call."""
    projected = verification_context(context)
    visual = [item for item in projected["evidence"] if item["kind"] in {"rgb", "depth"}]
    indices = [item["image_index"] for item in visual if "image_index" in item]
    if len(indices) != len(set(indices)):
        raise ValueError("Each visual evidence entry must identify a distinct sensor image.")
    if images and any(index >= len(images) for index in indices):
        raise ValueError("Evidence image index does not identify a supplied sensor image.")
    supplied = []
    counts = {}
    for item in sorted(visual, key=lambda entry: (
            {'before': 0, 'during': 1, 'after': 2}[entry['phase']],
            entry.get('image_index', len(images)))):
        index = item.pop("image_index", None)
        is_wrist = item.get('camera') == 'wrist'
        # All original non-wrist RGB share the old slot. Arbitrary camera names
        # cannot multiply the fixed-camera limit.
        slot = (item['phase'], item['kind'], 'wrist' if is_wrist else 'fixed')
        limit = (1 if is_wrist and item['kind'] in {'rgb', 'depth'} and item['phase'] in {'before', 'after'}
                 else 4 if is_wrist and item['kind'] == 'rgb' and item['phase'] == 'during'
                 else 0 if is_wrist
                 else 4 if item['phase'] == 'during' and item['kind'] == 'rgb'
                 else 1 if item['phase'] in {'before', 'after'} else 0)
        item["available"] = bool(supports_images and images and index is not None
                                 and item.get("available", True) and counts.get(slot, 0) < limit)
        if item["available"]:
            counts[slot] = counts.get(slot, 0) + 1
            item["image_index"] = len(supplied)
            supplied.append(images[index])
    for item in projected["evidence"]:
        if item["kind"] == "robot_state":
            # Readings stay in the archive, but are not supplied to this model.
            item["available"] = False
        elif item["kind"] == "execution":
            item["available"] = True
    projected["visual_evidence_available"] = bool(supplied)
    return projected, supplied


def compact_review_context(context: dict) -> dict:
    """Keep the task, appearance references, execution outcome and bounded image labels."""
    execution = context['execution']
    images = [{key: item[key] for key in ('id', 'image_index', 'kind', 'phase', 'control_steps', 'camera')
               if key in item}
              for item in context['evidence'] if item.get('available') and 'image_index' in item]
    images.sort(key=lambda item: item['image_index'])
    return {'task': context['task'],
            'objects': context['objects'],
            'execution': {'id': 'execution', 'status': execution['status'], 'error': execution.get('error')},
            'images': images}


def _sensor_times(items, context):
    times = set()
    for item in items:
        tick = item.get("control_steps", context.get(item["phase"], {}).get("control_steps"))
        if tick is not None:
            times.add(tick)
    return times


def _expand_simple_report(raw: dict, task: str) -> dict:
    """Adapt the short reply to existing archives and Recovery, without new claims."""
    if set(raw) != {'verdict', 'summary', 'conditions', 'suggestion'}:
        return raw  # Existing full reports remain readable and validated as before.
    core = parse_model(SimpleVerificationResult, {**raw, 'suggestion': None}, 'report')
    suggestion = raw['suggestion']
    if suggestion is not None:
        try:
            item = parse_model(SimpleRetrySuggestion, suggestion, 'suggestion')
        except AgentError:
            pass  # The advice validator records this without losing the verdict.
        else:
            suggestion = {
                **item,
                # The short reply does not assert independently proven causality.
                'certainty': 'hypothesis',
                'basis': 'execution' if 'execution' in item['evidence_ids'] else 'state',
                'missing_evidence': ['Confirm the proposed cause during the next attempt.'],
                'mode': 'adjust_behavior',
                'expected_observation': task[:1000],
            }
    return {
        **core,
        'observations': [{'claim': item['reason'], 'evidence_ids': item['evidence_ids']}
                         for item in core['conditions'] if item['evidence_ids']],
        'conditions': [{**item,
                        'status': 'unconfirmed' if item['status'] == 'violated' and not item['evidence_ids'] else item['status'],
                        'missing_evidence': [item['reason']] if item['status'] == 'violated' and not item['evidence_ids'] else []}
                       for item in core['conditions']],
        'diagnosis': [], 'uncertainties': [], 'specification_issues': [],
        'suggestion': suggestion,
    }


def validate_verification(text: str, context: dict, specification: dict) -> dict:
    """Validate cited evidence and derive the physical outcome from condition logic."""
    # Optional advice must never invalidate an independently supported verdict.
    raw = parse_verifier_json(text, 'report')
    raw = _expand_simple_report(raw, context['task'])
    output = parse_model(VerificationResult, {**raw, 'diagnosis': [], 'suggestion': None}, 'report')
    spec = validate_spec(specification, context["task"])
    verdict = condition_verdict(spec, output["conditions"])
    if output["specification_issues"]:
        verdict = "fail"
    if output["verdict"] != verdict:
        raise AgentError("Verifier verdict contradicts the condition results.")
    evidence = {item["id"]: item for item in context["evidence"]}

    def references(ids):
        if len(ids) != len(set(ids)) or any(key not in evidence for key in ids):
            raise AgentError("Verifier referenced unknown or duplicate evidence IDs.")
        items = [evidence[key] for key in ids]
        if any(not item.get("available") for item in items):
            raise AgentError("Verifier cited evidence not supplied to the model.")
        return items

    for observation in output["observations"]:
        references(observation["evidence_ids"])
    definitions = {condition["id"]: condition for condition in spec["conditions"]}
    for result in output["conditions"]:
        items = references(result["evidence_ids"])
        definition = definitions[result["condition_id"]]
        if result["status"] == "unconfirmed":
            if not result["missing_evidence"]:
                raise AgentError("Unconfirmed conditions must identify missing or conflicting evidence.")
            continue
        if result["missing_evidence"]:
            raise AgentError("Decisive conditions cannot have unresolved evidence requirements.")
        sensor = [item for item in items if item["kind"] in {"rgb", "depth", "robot_state"}]
        relevant = [item for item in sensor if item['kind'] in {'rgb', 'depth'}]
        if not relevant:
            raise AgentError("A decisive condition requires relevant sensor evidence, not execution alone.")
        kind = definition["kind"]
        phase = definition.get('phase', 'after')
        if kind in {"state", "spatial", "count"} and not any(item["phase"] == phase for item in relevant):
            raise AgentError("Final-state conditions require after-step sensor evidence.")
        if kind in {"transition", "duration", "sequence", "event_count"}:
            # No movement is itself useful failure evidence. It cannot prove a
            # successful transition, but should not invalidate an observed fail.
            execution = context['execution']
            zero_action_failure = (result['status'] == 'violated' and
                (execution.get('status') == 'error' or execution.get('error')) and
                type(execution.get('control_steps_before')) is int and
                execution.get('control_steps_before') == execution.get('control_steps_after') and
                {'before', 'after'} <= {item['phase'] for item in relevant})
            if len(_sensor_times(relevant, context)) < 2 and not zero_action_failure:
                raise AgentError("Temporal conditions require distinct sensor times.")
            if kind in {"duration", "sequence", "event_count"} and not zero_action_failure and not any(item["phase"] == "during" for item in relevant):
                raise AgentError("Duration, sequence and event-count conditions require during-step sensor evidence.")
    execution_failed = context["execution"].get("status") == "error" or bool(context["execution"].get("error"))
    advice_errors = []

    def advice(value, schema, label):
        try:
            item = parse_model(schema, value, label)
            items = references(item['evidence_ids'])
            if not items:
                raise AgentError('Advice requires available evidence references.')
            if item['certainty'] == 'observed' and item['missing_evidence']:
                item['certainty'] = 'hypothesis'
                advice_errors.append(label + ': observed cause with missing evidence marked hypothesis.')
            if item['certainty'] == 'hypothesis':
                if not item['missing_evidence']:
                    raise AgentError('Unproven causes must disclose the evidence needed to establish them.')
            else:
                sensor = [e for e in items if e['kind'] in {'rgb', 'depth', 'robot_state'}]
                if item['basis'] == 'execution':
                    if not any(e['kind'] == 'execution' for e in items):
                        raise AgentError('Execution diagnoses require an execution record.')
                elif not sensor:
                    raise AgentError('Physical diagnoses require sensor evidence.')
                elif item['basis'] == 'temporal' and len(_sensor_times(sensor, context)) < 2:
                    raise AgentError('Observed temporal causes require distinct sensor times.')
            if schema is RetrySuggestion:
                if verdict == 'pass' and not execution_failed:
                    raise AgentError('Successful completed attempts must not request repairs.')
                if output['specification_issues'] and item['mode'] != 'gather_evidence':
                    raise AgentError('Specification issues require evidence gathering.')
            return item
        except AgentError as exc:
            advice_errors.append(label + ': ' + str(exc))
            return None

    diagnoses = raw.get('diagnosis', [])
    if isinstance(diagnoses, list) and len(diagnoses) <= 8:
        for index, value in enumerate(diagnoses):
            item = advice(value, Diagnosis, f'diagnosis-{index + 1}')
            if item:
                output['diagnosis'].append(item)
    else:
        advice_errors.append('Diagnosis must be a bounded list.')
    if raw.get('suggestion') is not None:
        output['suggestion'] = advice(raw['suggestion'], RetrySuggestion, 'suggestion')
    if (verdict == 'fail' or execution_failed) and output['suggestion'] is None:
        advice_errors.append('No valid Verifier suggestion; Recovery will analyze the failed attempt independently.')
    outcome = condition_outcome(spec, output['conditions'])
    confirmed = outcome in {'satisfied', 'violated'} and not output['specification_issues']
    if confirmed and not output["observations"]:
        raise AgentError("Decisive reports require cited observations.")
    failed = [item for item in output["conditions"] if item["status"] == "violated"]
    failure = None if verdict == "pass" else {
        "category": "goal_not_reached" if confirmed else "completion_not_confirmed",
        "reason": output["summary"],
        "evidence_ids": sorted({key for item in failed for key in item["evidence_ids"]}),
        "certainty": "observed" if confirmed else "hypothesis",
    }
    return {**output, 'advice_errors': advice_errors, 'outcome_confirmed': confirmed,
            "failure": failure, "specification": spec, "result_validated": True}


class VerifierPlugin:
    id = "sensor_subtask_verifier"
    version = "13-wrist-depth-before-after"
    max_model_calls = 2 * MAX_STAGE_CALLS

    def specification_input(self, context):
        return verifier_spec_messages(
            {"task": context["task"]},
            specification_output_format(),
        )

    def review_input(self, context, specification):
        return verifier_messages(compact_review_context(context), specification, report_output_format())

    async def verify(self, context: dict, images: list[bytes], client: RelayClient,
                     *, on_event=None, specification_client=None, specification=None) -> dict:
        """Intent-only conditions, then review; malformed JSON can reissue each stage.

        on_event persists inputs/raw replies before parsing, including failures.
        Retries preserve the exact prompt/evidence; no physical actions are performed.
        """
        projected, supplied = prepare_model_input(context, images, supports_images=bool(
            getattr(getattr(client, "config", None), "supports_images", True)))
        usage, calls = {}, 0

        async def generate(stage, system, user, stage_images, attempt):
            nonlocal calls
            if on_event:
                on_event("input", {"stage": stage, "attempt": attempt, "system": system, "user": user,
                                   "image_evidence_ids": [item["id"] for item in sorted(
                                       projected["evidence"], key=lambda item: item.get("image_index", 999))
                                       if "image_index" in item] if stage_images else []})
            calls += 1
            stage_client = specification_client if stage == 'specification' and specification_client else client
            def timed_out(event):
                if on_event:
                    on_event('model_timeout', {'stage': stage, 'json_attempt': attempt, **event})
            def requested(event):
                if on_event:
                    on_event('model_request', {'stage': stage, 'json_attempt': attempt, **event})
            options = {'on_timeout': timed_out, 'on_request': requested} if isinstance(stage_client, RelayClient) else {}
            response = await stage_client.generate(system, user, stage_images, **options)
            if on_event:
                on_event("response", {"stage": stage, "attempt": attempt, "response": response})
            for key, value in response.get("usage", {}).items():
                if type(value) in (int, float):
                    usage[key] = usage.get(key, 0) + value
            return response

        if specification is None:
            system, user = self.specification_input(projected)
            _, decoded = await request_json_output(
                lambda attempt: generate('specification', system, user, [], attempt),
                'specification', on_event=on_event)
            specification = validate_spec(decoded, projected["task"])
        else:
            specification = validate_spec(specification, projected['task'])
        if on_event:
            on_event("specification", specification)
        system, user = self.review_input(projected, specification)
        response, decoded = await request_json_output(
            lambda attempt: generate('review', system, user, supplied, attempt),
            'review', on_event=on_event)
        result = validate_verification(decoded, projected, specification)
        return {**result, "model_output": decoded,
                "usage": usage, "model": response["model"], "model_calls": calls,
                "prompt_version": VERIFIER_PROMPT_VERSION,
                "prompt_sha256": hashlib.sha256((system + "\n" + user).encode()).hexdigest()}
