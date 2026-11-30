"""Program-owned JSON output retries, independent of prompts and task recovery."""
from __future__ import annotations

import asyncio

from cap_policy.agents.agent_client import MODEL_TIMEOUT_ATTEMPTS
from cap_policy.verification.verification_schema import VerifierJSONError, parse_verifier_json

JSON_OUTPUT_RETRIES = 2
MAX_STAGE_CALLS = 1 + JSON_OUTPUT_RETRIES
MAX_VERIFICATION_TIMEOUT_SECONDS = 2 * MAX_STAGE_CALLS * MODEL_TIMEOUT_ATTEMPTS * 300 + 10


def verification_timeout_seconds(request_timeout):
    """No overall deadline when model waiting is unlimited."""
    return None if request_timeout is None else request_timeout * 2 * MAX_STAGE_CALLS * MODEL_TIMEOUT_ATTEMPTS


async def request_json_output(generate, stage, *, on_event=None):
    """Reissue the same stage only when no complete JSON object can be parsed.

    generate(attempt) owns transport and raw logging. Schema/evidence validation
    happens after this helper; transport errors and cancellation pass through.
    An explicitly configured overall verifier deadline can still bound requests.
    """
    for attempt in range(1, MAX_STAGE_CALLS + 1):
        await asyncio.sleep(0)  # Cancellation may arrive between two replies.
        response = await generate(attempt)
        try:
            output = parse_verifier_json(response.get('text'), stage)
        except VerifierJSONError:
            if attempt == MAX_STAGE_CALLS:
                raise VerifierJSONError(
                    f'Verifier {stage} produced no usable JSON after {MAX_STAGE_CALLS} attempts.') from None
            if on_event:
                on_event('json_output_retry', {'stage': stage, 'failed_attempt': attempt,
                                              'next_attempt': attempt + 1,
                                              'reason': 'no_usable_json'})
        else:
            return response, output
    raise AssertionError('JSON retry loop exhausted unexpectedly')
