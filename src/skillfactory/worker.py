"""Isaac subprocess entry point. No numpy/Omni imports before SimulationApp."""
from __future__ import annotations

import os
import queue
import signal
import sys
import threading
from importlib.metadata import version
from multiprocessing.connection import Client


def main(*, launch_app, run_worker, isaacsim_version=None, pass_app=False):
    address, auth, display = sys.argv[1:]
    connection = Client(address, family='AF_UNIX', authkey=bytes.fromhex(auth))
    send_lock = threading.Lock()
    stop = threading.Event()
    commands, responses = queue.Queue(), queue.Queue()
    start = connection.recv()

    def send(value):
        with send_lock:
            connection.send(value)

    class Events:
        def put(self, event):
            send({'kind': 'event', 'event': event})

    def receive():
        try:
            while True:
                message = connection.recv()
                if message['kind'] == 'stop':
                    stop.set()
                elif message['kind'] == 'command':
                    commands.put(message['command'])
                elif message['kind'] == 'verification':
                    responses.put(message['response'])
        except (EOFError, OSError):
            # Supervisor was cancelled/killed: do not leave Isaac running.
            stop.set()
            os.kill(os.getpid(), signal.SIGTERM)

    threading.Thread(target=receive, daemon=True).start()
    app = None
    try:
        from skillfactory.runtime_profile import runtime_versions
        expected = isaacsim_version or runtime_versions()['isaacsim']
        supported = (expected,) if isinstance(expected, str) else expected
        actual = version('isaacsim')
        if actual not in supported:
            raise RuntimeError(f'Expected Isaac Sim {" or ".join(supported)}; installed {actual}')
        app = launch_app(display == 'headless')
        config = start['config']
        config['_verification_responses'] = responses
        if start['retained']:
            config['_scene_commands'] = commands
        run_worker(config, start['run_dir'], Events(), stop, **({'app': app} if pass_app else {}))
    except Exception as exc:  # noqa: BLE001 - preserve initialization failures for the supervisor
        import traceback
        traceback.print_exc()
        send({'kind': 'event', 'event': {'type': 'finished', 'message': str(exc),
              'phase': 'finished', 'data': {'status': 'infra_failed', 'task_success': None,
              'program_status': 'not_run', 'reason': str(exc), 'metrics': {}}}})
    finally:
        if app is not None:
            app.close()
        try:
            send({'kind': 'closed'})
        except (OSError, EOFError):
            pass
