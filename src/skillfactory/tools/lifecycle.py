"""Start the installed local model on demand and share it across policy workers."""
from __future__ import annotations

import fcntl
import math
import time
from urllib.parse import urlsplit

import httpx

from skillfactory.tools.segmentation import ToolError


def _local_port(url):
    endpoint = urlsplit(url)
    if (endpoint.scheme != 'http' or endpoint.hostname not in {'127.0.0.1', 'localhost'}
            or endpoint.path.rstrip('/') or endpoint.query or endpoint.fragment
            or endpoint.username is not None or endpoint.password is not None):
        return None
    return endpoint.port or 80


def _service_state(client, url, timeout, *, model_id, model_revision, name,
                   require_box=False, require_tracking=False):
    try:
        response = client.get(url + '/health', timeout=max(.001, min(2, timeout)))
    except httpx.ConnectError:
        return 'offline'
    try:
        response.raise_for_status()
        data = response.json()
        if (not isinstance(data, dict) or data.get('model') != model_id
                or data.get('model_revision') != model_revision
                or data.get('schema_version') != 1 or type(data.get('ready')) is not bool
                or (require_box and data.get('box_prompt_available') is not True)
                or (require_tracking and data.get('video_tracking_available') is not True)):
            raise ValueError('Unexpected model or health response')
    except (httpx.HTTPError, ValueError) as exc:
        raise ToolError(
            f'{name} health check failed at {url}; the endpoint must serve the '
            f'registered {name} model. No additional service was started.'
        ) from exc
    return 'ready' if data['ready'] else 'starting'


def _log_tail(log):
    if not log.is_file():
        return ''
    with log.open('rb') as stream:
        stream.seek(0, 2)
        stream.seek(max(0, stream.tell() - 2048))
        return '\n'.join(stream.read().decode(errors='replace').splitlines()[-8:])


def _ensure_service(url, *, timeout, root, name, check, state, start):
    """Shared locking/startup mechanics for separately deployed segmentation models."""
    port = _local_port(url)
    if port is None:
        return False
    if not math.isfinite(timeout) or timeout <= 0:
        raise ToolError(f'{name} startup_timeout must be a finite positive number')
    deadline = time.monotonic() + timeout
    logs = root / 'logs'
    log = logs / f'service-{port}.log'
    lock = process = None
    owns_lock = False
    try:
        with httpx.Client(trust_env=False) as client:
            while time.monotonic() < deadline:
                if process is not None and process.poll() is not None:
                    raise ToolError(
                        f'{name} service exited during startup (code {process.returncode}). '
                        f'See {log}\n{_log_tail(log)}')
                status = state(client, url, deadline - time.monotonic())
                if status == 'ready':
                    return True
                if status == 'offline' and process is None:
                    if lock is None:
                        check()
                        logs.mkdir(parents=True, exist_ok=True)
                        lock = (logs / f'service-{port}.lock').open('a+b')
                    if not owns_lock:
                        try:
                            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                            owns_lock = True
                        except BlockingIOError:
                            pass
                    # Recheck after acquiring the lock: another caller may
                    # have brought the service online since our first probe.
                    if (owns_lock and state(client, url, deadline - time.monotonic())
                            == 'offline'):
                        process = start(port, lock, log)
                remaining = deadline - time.monotonic()
                if remaining > 0:
                    time.sleep(min(.2, remaining))
        raise ToolError(
            f'{name} did not become ready at {url} within {timeout:g}s. '
            f'See {log}. A still-loading service will be reused by the next call.')
    except (OSError, httpx.HTTPError) as exc:
        raise ToolError(f'{name} could not start at {url}: {exc}. See {log}') from exc
    finally:
        if lock is not None:
            # Do not LOCK_UN: the child shares this open file description and
            # keeps the lock until it exits, including after caller cancellation.
            lock.close()
