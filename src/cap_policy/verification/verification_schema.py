"""Binary task decisions with evidence certainty and legacy report support.

These schemas describe intent and observations, never simulator predicates. The
parent validates evidence; the worker only accepts a validated, completed pass.
"""
from __future__ import annotations

import json
import math
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from cap_policy.agents.agent_client import AgentError
from cap_policy.agents.prompts import contains_cjk


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class VerificationCondition(StrictModel):
    id: str = Field(min_length=1, max_length=40)
    requirement: str = Field(min_length=1, max_length=1500)
    source_quote: str = Field(min_length=1, max_length=1500)
    kind: Literal["state", "spatial", "transition", "duration", "sequence", "count", "event_count"]
    sensor: Literal["visual"]
    phase: Literal['before', 'after'] | None = None


class ConditionGroup(StrictModel):
    operator: Literal["all", "any"]
    children: list[str | ConditionGroup] = Field(min_length=1, max_length=16)


class VerificationSpec(StrictModel):
    conditions: list[VerificationCondition] = Field(min_length=1, max_length=16)
    success: ConditionGroup


class VerificationObservation(StrictModel):
    claim: str = Field(min_length=1, max_length=2000)
    evidence_ids: list[str] = Field(min_length=1, max_length=24)


class ConditionResult(StrictModel):
    condition_id: str = Field(min_length=1, max_length=40)
    status: Literal["satisfied", "violated", "unconfirmed"]
    reason: str = Field(min_length=1, max_length=2000)
    evidence_ids: list[str] = Field(max_length=24)
    missing_evidence: list[str] = Field(max_length=8)


class Diagnosis(StrictModel):
    cause: str = Field(min_length=1, max_length=2000)
    certainty: Literal["observed", "hypothesis"]
    basis: Literal["state", "temporal", "execution"]
    evidence_ids: list[str] = Field(max_length=24)
    missing_evidence: list[str] = Field(max_length=8)


class RetrySuggestion(Diagnosis):
    """One evidence-grounded behavioral recommendation, never a code patch."""
    mode: Literal["adjust_behavior", "gather_evidence"]
    adjustment: str = Field(min_length=1, max_length=1600)
    expected_observation: str = Field(min_length=1, max_length=1000)


class VerificationResult(StrictModel):
    verdict: Literal["pass", "fail"]
    summary: str = Field(min_length=1, max_length=3000)
    observations: list[VerificationObservation] = Field(max_length=24)
    conditions: list[ConditionResult] = Field(min_length=1, max_length=16)
    diagnosis: list[Diagnosis] = Field(max_length=8)
    uncertainties: list[str] = Field(max_length=16)
    suggestion: RetrySuggestion | None = None
    specification_issues: list[str] = Field(default_factory=list, max_length=8)


class SimpleConditionResult(StrictModel):
    condition_id: str = Field(min_length=1, max_length=40)
    status: Literal['satisfied', 'violated']
    reason: str = Field(min_length=1, max_length=2000)
    evidence_ids: list[str] = Field(max_length=24)


class SimpleRetrySuggestion(StrictModel):
    cause: str = Field(min_length=1, max_length=2000)
    adjustment: str = Field(min_length=1, max_length=1600)
    evidence_ids: list[str] = Field(max_length=24)


class SimpleVerificationResult(StrictModel):
    """The four fields requested from the current Verifier prompt."""
    verdict: Literal['pass', 'fail']
    summary: str = Field(min_length=1, max_length=3000)
    conditions: list[SimpleConditionResult] = Field(min_length=1, max_length=16)
    suggestion: SimpleRetrySuggestion | None


def specification_output_format() -> dict:
    """Compact model-facing format; strict local validation remains unchanged."""
    return {
        'conditions': [{'id': 'string', 'requirement': 'string', 'source_quote': 'task excerpt',
                        'kind': 'state|spatial|transition|duration|sequence|count|event_count',
                        'sensor': 'visual',
                        'phase': 'before for initial target identity; after for requested outcome'}],
        'success': {'operator': 'all|any', 'children': ['condition id or nested group']},
    }


def report_output_format() -> dict:
    """Minimal outcome, condition checks and one actionable recommendation."""
    return {
        'verdict': 'pass|fail', 'summary': 'brief outcome explanation',
        'conditions': [{'condition_id': 'specification condition id',
                        'status': 'satisfied|violated', 'reason': 'brief evidence-based explanation',
                        'evidence_ids': ['supplied image id']}],
        'suggestion': {
            'cause': 'most likely failure cause; suggestion=null on pass without execution error',
            'adjustment': 'specific next-attempt change',
            'evidence_ids': ['supplied image id or execution'],
        },
    }


class VerifierJSONError(AgentError):
    """A reply has no unambiguous JSON object; distinct from schema/evidence errors."""


def parse_verifier_json(value, label='report') -> dict:
    """Decode one JSON object, tolerating prose/BOM/Markdown around it.

    This removes wrappers only: it never repairs JSON syntax, fills fields or
    chooses between multiple objects. In particular, arrays and broken outer
    objects cannot be bypassed by selecting a valid nested object.
    """
    def object_pairs(pairs):
        result = {}
        for key, item in pairs:
            if key in result:
                raise ValueError('Duplicate JSON key')
            result[key] = item
        return result

    def reject_constant(_):
        raise ValueError('Non-finite JSON constant')

    def finite_float(text):
        number = float(text)
        if not math.isfinite(number):
            raise ValueError('Non-finite JSON number')
        return number

    decoder = json.JSONDecoder(object_pairs_hook=object_pairs, parse_constant=reject_constant,
                               parse_float=finite_float)
    try:
        if isinstance(value, dict):
            return value
        if not isinstance(value, str) or len(value) > 200_000:
            raise ValueError('Response must be bounded JSON text')
        text = value.lstrip('\ufeff').strip()
        try:
            decoded = decoder.decode(text)
        except (ValueError, RecursionError):
            # raw_decode respects nested containers, escaped quotes and braces
            # inside strings; a regex slicing the first/last brace does not.
            cursor, objects = 0, []
            while cursor < len(text):
                starts = [index for marker in '{[' if (index := text.find(marker, cursor)) >= 0]
                if not starts:
                    break
                decoded, cursor = decoder.raw_decode(text, min(starts))
                if not isinstance(decoded, dict):
                    raise TypeError('Response must contain a JSON object, not an array')
                objects.append(decoded)
                if len(objects) > 1:
                    raise ValueError('Response contains multiple JSON objects')
            if len(objects) != 1:
                raise ValueError('Response contains no complete JSON object')
            decoded = objects[0]
        if not isinstance(decoded, dict):
            raise TypeError('Response must be a JSON object')
        return decoded
    except (TypeError, ValueError, RecursionError) as exc:
        raise VerifierJSONError(f'Verifier {label} does not contain one complete JSON object.') from exc


def parse_model(schema, value, label):
    try:
        model = schema.model_validate(parse_verifier_json(value, label))
    except (TypeError, ValueError, ValidationError, RecursionError) as exc:
        raise AgentError(f"Verifier {label} does not match the required JSON schema.") from exc
    data = model.model_dump()
    if contains_cjk(json.dumps(data, ensure_ascii=False)):
        raise AgentError(f"Verifier {label} must use English.")

    def check_strings(item):
        if isinstance(item, str) and not item.strip():
            raise AgentError(f"Verifier {label} contains empty text.")
        if isinstance(item, dict):
            for child in item.values():
                check_strings(child)
        if isinstance(item, list):
            for child in item:
                check_strings(child)
    check_strings(data)
    return data


def validate_spec(value, goal: str) -> dict:
    # Old condition generators may still name robot_state. The current review
    # only receives images; normalize that known legacy value before validation.
    decoded = parse_verifier_json(value, 'specification')
    if isinstance(decoded, dict) and isinstance(decoded.get('conditions'), list):
        value = {**decoded, 'conditions': [
            {**condition, 'sensor': 'visual'}
            if isinstance(condition, dict) and condition.get('sensor') == 'robot_state'
            else condition for condition in decoded['conditions']]}
    spec = parse_model(VerificationSpec, value, "specification")
    ids = [condition["id"] for condition in spec["conditions"]]
    if len(set(ids)) != len(ids):
        raise AgentError("Verification condition IDs must be unique.")
    for condition in spec["conditions"]:
        if condition["source_quote"] not in goal:
            raise AgentError("Every verification condition must quote the supplied task intent.")
        # Existing generators may classify initial target selection as spatial.
        # Only an explicit initial-state requirement may use before evidence;
        # final outcomes retain the normal after-evidence requirement.
        if condition.get('phase') is None:
            condition.pop('phase', None)
            if (condition['kind'] in {'state', 'spatial', 'count'} and
                    re.search(r'\binitial(?:ly)?\b', condition['requirement'], re.IGNORECASE)):
                condition['phase'] = 'before'
        elif condition['phase'] == 'before':
            # The intent model declares the phase. Do not reject valid identity
            # descriptions using brittle English phrase matching. The success
            # expression below independently requires a task-outcome branch.
            if condition['kind'] not in {'state', 'spatial', 'count'}:
                raise AgentError('Temporal task outcomes cannot be checked using before evidence alone.')
    if all(condition.get('phase') == 'before' for condition in spec['conditions']):
        raise AgentError('Initial identity alone cannot establish the requested task outcome.')
    references = []

    def visit(node, depth=0):
        if depth > 4 or len(references) > 64:
            raise AgentError("Verification condition logic is too complex.")
        if isinstance(node, str):
            references.append(node)
        else:
            for child in node["children"]:
                visit(child, depth + 1)
    visit(spec["success"])
    if set(references) != set(ids):
        raise AgentError("Success logic must reference all and only declared conditions.")
    before_ids = {condition['id'] for condition in spec['conditions'] if condition.get('phase') == 'before'}
    def identity_only_pass(node):
        if isinstance(node, str):
            return node in before_ids
        values = [identity_only_pass(child) for child in node['children']]
        return all(values) if node['operator'] == 'all' else any(values)
    if identity_only_pass(spec['success']):
        raise AgentError('Initial identity alone cannot establish the requested task outcome.')
    return spec


def condition_outcome(spec: dict, results: list[dict]) -> str:
    states = {item["condition_id"]: item["status"] for item in results}
    expected = {item["id"] for item in spec["conditions"]}
    if len(states) != len(results) or set(states) != expected:
        raise AgentError("Verifier must assess every declared condition exactly once.")
    if any(state not in {'satisfied', 'violated', 'unconfirmed', 'unknown'} for state in states.values()):
        raise AgentError('Invalid condition status.')

    def evaluate(node):
        if isinstance(node, str):
            return states[node]
        values = [evaluate(child) for child in node["children"]]
        pending = 'unknown' if 'unknown' in values else 'unconfirmed'
        if node["operator"] == "all":
            return ("violated" if "violated" in values else
                    "satisfied" if all(v == "satisfied" for v in values) else pending)
        return ("satisfied" if "satisfied" in values else
                "violated" if all(v == "violated" for v in values) else pending)
    return evaluate(spec['success'])


def condition_verdict(spec: dict, results: list[dict]) -> str:
    # Preserve historical unknown reports; new model output cannot select unknown.
    return {'satisfied': 'pass', 'violated': 'fail', 'unconfirmed': 'fail',
            'unknown': 'unknown'}[condition_outcome(spec, results)]


def report_allows_advancement(report: dict) -> bool:
    """One contract for parent, worker and run finalization; legacy bits cannot pass."""
    if (report.get("schema_version") not in {2, 3} or report.get("result_validated") is not True
            or report.get("verdict") != "pass" or report.get("verification_error")
            or report.get("specification_issues")
            or report.get("status") != "complete"
            or report.get("execution", {}).get("status") != "completed"
            or report.get("execution", {}).get("error")):
        return False
    try:
        return condition_verdict(report["specification"], report["conditions"]) == "pass"
    except (AgentError, KeyError, TypeError, RecursionError):
        return False
