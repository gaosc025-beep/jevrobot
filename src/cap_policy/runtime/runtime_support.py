"""Shared cancellation, budgets and artifact helpers; no task or simulator policy."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

CONTROL_HZ = 20
WORKSPACE_LOW = np.array([-0.3, -0.3, 0.81])
WORKSPACE_HIGH = np.array([0.3, 0.3, 1.25])


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return value.item()
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def _write_text_atomic(path: Path, data: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(data, encoding="utf-8")
    temporary.replace(path)


def _write_json(path: Path, value: Any, *, compact: bool = False) -> None:
    # Checkpoints contain mostly native JSON. Convert numpy leaves on demand instead
    # of rebuilding the entire growing history in Python before each atomic write.
    if compact:
        data = json.dumps(value, default=_jsonable, ensure_ascii=False, separators=(",", ":"))
    else:
        data = json.dumps(_jsonable(value), ensure_ascii=False, indent=2)
    _write_text_atomic(path, data)


def _finish_timing(record: dict, timestamp: str) -> None:
    """Capture the first observed ending; later record edits must not move it."""
    if record.get('finished_at'):
        return
    record['finished_at'] = timestamp
    try:
        duration = (datetime.fromisoformat(timestamp) -
                    datetime.fromisoformat(record['created_at'])).total_seconds()
        record['duration_s'] = round(duration, 3) if duration >= 0 else None
    except (ValueError, TypeError, KeyError):
        record['duration_s'] = None


def _record_physics(record: dict, event: dict) -> None:
    """Calibration and execution use separate counters; a reused probe adds no time."""
    kind = event.get('type')
    if kind == 'calibration_reused':
        return
    data = event.get('data') or {}
    counters = record.setdefault('physics_counters', {})
    if kind in {'calibration_start', 'calibration_progress', 'calibration_passed', 'calibration_failed'}:
        counters['phase'] = 'calibration'
    ticks = [data.get('control_steps'), data.get('control_steps_after'),
             (data.get('metrics') or {}).get('control_steps')]
    valid = [value for value in ticks if type(value) is int and value >= 0]
    if valid:
        phase = counters.get('phase', 'execution')
        counters[phase] = max(counters.get(phase, 0), max(valid))
        record['physics_seconds'] = (counters.get('calibration', 0)
                                     + counters.get('execution', 0)) / CONTROL_HZ
    if kind in {'calibration_passed', 'calibration_failed'}:
        counters['phase'] = 'execution'


def _emit(event_queue: Any, event_type: str, message: str, **fields: Any) -> None:
    try:
        event_queue.put(_jsonable({"type": event_type, "message": message, **fields}))
    except (BrokenPipeError, EOFError, OSError):
        # A disappearing live channel should not prevent local artifacts.
        return


class _StopRequested(RuntimeError):
    pass


class _ActionTimeout(TimeoutError):
    """A known primitive budget failure, distinct from infrastructure timeouts."""


class _MotionStalled(RuntimeError):
    """Measured motion did not converge; distinct from driver or sensor failures."""


def _check_stop(stop_event: Any) -> None:
    if stop_event.is_set():
        raise _StopRequested("用户请求停止")


def _bounded_steps(value: Any, name: str, maximum: int = 200) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} 必须是整数")
    if not 1 <= int(value) <= maximum:
        raise ValueError(f"{name} 必须在 1–{maximum} 之间")
    return int(value)
