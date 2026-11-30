"""Collect synchronous display work during the current controller run."""
import time
from contextlib import contextmanager
from contextvars import ContextVar

_DISPLAY_SPANS = ContextVar('runtime_display_spans', default=None)


@contextmanager
def collect_display_spans():
    spans = []
    token = _DISPLAY_SPANS.set(spans)
    try:
        yield spans
    finally:
        _DISPLAY_SPANS.reset(token)


@contextmanager
def display_work():
    spans = _DISPLAY_SPANS.get()
    if spans is None:
        yield
        return
    start = time.time()
    measured = time.monotonic()
    try:
        yield
    finally:
        spans.append([start, start + (time.monotonic() - measured)])
