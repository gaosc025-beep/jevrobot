"""Keep billable token counts without retaining arbitrary provider payloads."""
from __future__ import annotations


def token_usage(value):
    value = value if isinstance(value, dict) else {}
    counts = {key: count for key, count in value.items()
              if key in {'input_tokens', 'output_tokens', 'prompt_tokens', 'completion_tokens',
                         'total_tokens', 'cached_tokens', 'reasoning_tokens'}
              and type(count) is int and count >= 0}
    for target, aliases in (
        ('cached_tokens', ('input_tokens_details', 'prompt_tokens_details')),
        ('reasoning_tokens', ('output_tokens_details', 'completion_tokens_details')),
    ):
        for alias in aliases:
            details = value.get(alias)
            count = details.get(target) if isinstance(details, dict) else None
            if type(count) is int and count >= 0:
                counts[target] = count
                break
    return counts
