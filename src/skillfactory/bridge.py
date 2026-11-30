"""Bridge the existing RunService queues to an isolated Isaac Python process."""
from __future__ import annotations

import os
import queue
import signal
import subprocess
import tempfile
import threading
import time
from multiprocessing.connection import Listener
from pathlib import Path

from cap_policy import PACKAGE_ROOT
from cap_policy.runtime.runtime_support import _emit

_NATIVE_EXIT_TIMEOUT = 15.0


def _serial_config(config):
    return {key: value for key, value in config.items()
            if key not in {'_scene_commands', '_verification_responses'}}


def isaac_worker(config, run_dir, event_queue, stop_event, *, python, headless=True,
                 worker_module='skillfactory.robolab.worker', python_paths=()):
    """One subprocess per physical world, retained across CaP steps if requested."""
    process = connection = listener = socket_directory = None
    finished = False
    pending_finished = None
    finishing_at = None
    stopping_at = None
    commands = config.get('_scene_commands')
    responses = config.get('_verification_responses')
    directory = Path(run_dir)
    directory.mkdir(parents=True, exist_ok=True)
    try:
        socket_directory = tempfile.TemporaryDirectory(prefix='m3-isaac-')
        socket_dir = socket_directory.name
        address = str(Path(socket_dir) / 'worker.sock')
        auth = os.urandom(32)
        listener = Listener(address, family='AF_UNIX', authkey=auth)
        accepted = queue.Queue()

        def accept():
            try:
                accepted.put(listener.accept())
            except (OSError, EOFError) as exc:  # return IPC errors to the supervisor
                accepted.put(exc)

        threading.Thread(target=accept, daemon=True).start()
        env = dict(os.environ)
        env['PYTHONPATH'] = os.pathsep.join([
            str(PACKAGE_ROOT.parent), *(str(path) for path in python_paths),
            env.get('PYTHONPATH', ''),
        ])
        env['OMNI_KIT_ACCEPT_EULA'] = 'YES'
        with (directory / 'isaac-worker.log').open('wb') as log:
            process = subprocess.Popen(
                [python, '-u', '-m', worker_module, address, auth.hex(),
                 'headless' if headless else 'gui'],
                env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            # Parent death must not leave a GPU process behind. On Linux
            # the child also watches the IPC connection for disconnects.
            deadline = time.monotonic() + 30
            while connection is None:
                if stop_event.is_set():
                    raise InterruptedError('Isaac startup cancelled')
                if process.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError('Isaac worker could not connect; see isaac-worker.log')
                try:
                    connection = accepted.get(timeout=0.1)
                except queue.Empty:
                    continue
                if isinstance(connection, Exception):
                    raise connection
            connection.send({'kind': 'start', 'config': _serial_config(config),
                             'run_dir': run_dir, 'retained': commands is not None})
            while True:
                if finishing_at is not None and time.monotonic() - finishing_at > _NATIVE_EXIT_TIMEOUT:
                    raise RuntimeError('Isaac did not exit after completion; see isaac-worker.log')
                if stop_event.is_set() and stopping_at is None:
                    connection.send({'kind': 'stop'})
                    stopping_at = time.monotonic()
                if stopping_at is not None and time.monotonic() - stopping_at > 4:
                    break
                if commands is not None and not stop_event.is_set():
                    try:
                        command = commands.get_nowait()
                    except queue.Empty:
                        pass
                    else:
                        if command is not None:
                            finished = False
                        connection.send({'kind': 'command', 'command': None if command is None else
                                         {'config': _serial_config(command['config']),
                                          'run_dir': command['run_dir']}})
                if responses is not None and not stop_event.is_set():
                    try:
                        response = responses.get_nowait()
                    except queue.Empty:
                        pass
                    else:
                        connection.send({'kind': 'verification', 'response': response})
                if connection.poll(0.05):
                    try:
                        message = connection.recv()
                    except EOFError:
                        break
                    if message['kind'] == 'event':
                        event = message['event']
                        if event.get('type') == 'finished':
                            finished = True
                            if not event.get('data', {}).get('scene_retained'):
                                # The service expects its worker to exit promptly
                                # after a terminal event. Kit cleanup takes longer,
                                # so publish only after the native process exits.
                                pending_finished = event
                                finishing_at = time.monotonic()
                                continue
                        event_queue.put(event)
                    elif message['kind'] == 'closed':
                        break
                elif process.poll() is not None:
                    break
            if pending_finished is not None:
                try:
                    process.wait(timeout=_NATIVE_EXIT_TIMEOUT)
                except subprocess.TimeoutExpired:
                    raise RuntimeError('Isaac did not exit after completion; see isaac-worker.log') from None
                if process.returncode != 0:
                    raise RuntimeError(f'Isaac exited with code {process.returncode}; see isaac-worker.log')
                event_queue.put(pending_finished)
            elif not finished:
                status = 'cancelled' if stop_event.is_set() else 'infra_failed'
                _emit(event_queue, 'finished', 'Isaac 进程停止', phase='finished', data={
                    'status': status, 'task_success': None, 'program_status': 'not_run',
                    'reason': 'Isaac worker stopped; see isaac-worker.log', 'metrics': {}})
    except Exception as exc:  # noqa: BLE001 - process boundary always reports a terminal result
        _emit(event_queue, 'finished', str(exc), phase='finished', data={
            'status': 'cancelled' if stop_event.is_set() else 'infra_failed',
            'task_success': None, 'program_status': 'not_run', 'reason': str(exc), 'metrics': {}})
    finally:
        if connection is not None:
            connection.close()
        if listener is not None:
            listener.close()
        if socket_directory is not None:
            socket_directory.cleanup()
        if process is not None and process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=1)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=1)
