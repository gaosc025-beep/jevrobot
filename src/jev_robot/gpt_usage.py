"""Account for reported usage from every completed or failed GPT wire attempt."""

from __future__ import annotations

import json


def response_usage(response):
    if response.get("phase") not in {
        "json_response", "http_error", "response.completed", "response.failed", "response.incomplete"
    }:
        return None
    try:
        body = json.loads(response["body"])
        usage = body.get("response", body).get("usage")
        return usage if isinstance(usage, dict) else None
    except (KeyError, ValueError, TypeError, AttributeError):
        return None


def _count(value, *names):
    if isinstance(value, dict):
        for name in names:
            count = value.get(name)
            if type(count) is int and count >= 0:
                return count
    return None


def usage_totals(usages):
    result = {"input_tokens": 0, "output_tokens": 0,
              "reported_wire_calls": 0, "fully_reported_wire_calls": 0}
    cached, reasoning = [], []
    for usage in usages:
        inputs = _count(usage, "input_tokens", "prompt_tokens")
        outputs = _count(usage, "output_tokens", "completion_tokens")
        if inputs is None and outputs is None:
            continue
        result["input_tokens"] += inputs or 0
        result["output_tokens"] += outputs or 0
        result["reported_wire_calls"] += 1
        result["fully_reported_wire_calls"] += inputs is not None and outputs is not None
        for aliases, field, values in (
            (("input_tokens_details", "prompt_tokens_details"), "cached_tokens", cached),
            (("output_tokens_details", "completion_tokens_details"), "reasoning_tokens", reasoning),
        ):
            for name in aliases:
                count = _count(usage.get(name), field)
                if count is not None:
                    values.append(count)
                    break
    result["cached_tokens"] = sum(cached) if cached else None
    result["reasoning_tokens"] = sum(reasoning) if reasoning else None
    return result
