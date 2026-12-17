"""One workbench owns all selected datasets and routes each task to its worker."""
from __future__ import annotations

import copy
import threading
from contextlib import ExitStack
from dataclasses import replace
from functools import partial
from pathlib import Path

from cap_policy import PROJECT_ROOT
from cap_policy.robotics.observation import ObservationSettings
from cap_policy.runtime.plugins import ExperimentPlugin
from cap_policy.runtime.service import RunService
from cap_policy.verification.verification_service import VerificationService

DEFAULT_DATA_DIR = PROJECT_ROOT / '.artifacts/runtime/workbench'
DATASET_LABELS = {'libero': 'LIBERO', 'robolab': 'RoboLab', 'robodojo': 'RoboDojo'}


def native_worker(config, run_dir, event_queue, stop_event, *, options):
    """Resolve installations only when the selected native task is actually opened."""
    try:
        from skillfactory.robolab.plugin import make_plugin
        plugin = make_plugin(**options)
        task = plugin.task(config['task_id'])
        task['environment'].update(config['task'].get('environment', {}))
        config = {**config, 'task': task}
        plugin.worker(config, run_dir, event_queue, stop_event)
    except Exception as exc:
        from cap_policy.runtime.runtime_support import _emit
        _emit(event_queue, 'finished', 'Native environment could not start', data={
            'status': 'infra_failed', 'task_success': None, 'program_status': 'not_run',
            'reason': str(exc), 'metrics': {}})


def dataset_plugins(*, suites=None, robolab_python=None,
                    source=None, headless=True, instruction_type='default', include_libero_pro=False):
    """Read catalog metadata without loading physics or requiring native installations."""
    from skillfactory.libero import make_plugin as libero_plugin
    from skillfactory.robolab.catalog import tasks
    from skillfactory.robolab.plugin import interface_context

    libero = libero_plugin(suites, include_pro=include_libero_pro)
    robolab = ExperimentPlugin(
        id='robolab_franka', version='1', tasks=tasks(instruction_type=instruction_type),
        primitives=interface_context(wrist_rgb=True, wrist_rgbd=True)['primitives'],
        source='def run(robot):\n    pass\n',
        worker=partial(native_worker, options={
            'python': robolab_python, 'source': source, 'headless': headless,
            'instruction_type': instruction_type}),
        observation_mode='rgbd', record_video=True,
        program_factory=libero.program_factory)
    plugins = {'libero': libero, 'robolab': robolab}
    for dataset, plugin in plugins.items():
        for task in plugin.tasks:
            task['dataset'] = dataset
    return plugins


def interface_for_dataset(dataset, **kwargs):
    if dataset == 'robolab':
        from skillfactory.robolab.plugin import interface_context
    else:
        from skillfactory.tools.integration import interface_context
    return interface_context(**kwargs)


def robot_description(dataset, **kwargs):
    return interface_for_dataset(dataset, **kwargs)['robot_description']


class WorkbenchRunService:
    """Share execution slots while preserving each dataset's storage and geometry."""

    def __init__(self, data_dir=None, *, plugins=None, max_parallel_runs=1, **options):
        self.data_dir = Path(data_dir or DEFAULT_DATA_DIR).resolve()
        self._lock = threading.RLock()
        self._closed = False
        self.services = {}
        self._owners = {}
        self.max_parallel_runs = max_parallel_runs
        self.plugins = plugins if plugins is not None else dataset_plugins(**options)
        self.observations = ObservationSettings()
        roots = {'libero': PROJECT_ROOT / 'runs/libero',
                 'robolab': PROJECT_ROOT / 'runs/robolab',
                 'robodojo': PROJECT_ROOT / 'runs/robodojo',
                 'isaac': PROJECT_ROOT / '.artifacts/runtime/isaac'}
        try:
            for dataset, plugin in self.plugins.items():
                root = self.data_dir / dataset if self.data_dir != DEFAULT_DATA_DIR else roots[dataset]
                verifier = VerificationService(
                    robot_description_loader=partial(robot_description, dataset))
                service = RunService(root, plugin=plugin, run_timeout=1800 if dataset == 'robolab'
                                     else 600, observation_settings=self.observations,
                                     verification_service=verifier,
                                     max_parallel_runs=max_parallel_runs)
                self.services[dataset] = service
                for run in service.list_runs():
                    if run['id'] in self._owners:
                        raise ValueError('Duplicate run ID across dataset histories: ' + run['id'])
                    self._owners[run['id']] = service
            if not self.services:
                raise ValueError('At least one dataset is required')
        except Exception:
            self.close()
            raise
        self.storage_dirs = tuple(service.data_dir for service in self.services.values())
        self.verifier = next(iter(self.services.values())).verifier
        first = next(iter(self.plugins.values()))
        self.plugin = replace(first, id='milestone2_workbench',
                              tasks=[task for plugin in self.plugins.values() for task in plugin.tasks])
        self._tasks = {task['id']: dataset for dataset, plugin in self.plugins.items()
                       for task in plugin.tasks}
        if len(self._tasks) != len(self.plugin.tasks):
            self.close()
            raise ValueError('Dataset task IDs must be unique')

    def catalog(self):
        return copy.deepcopy({
            'plugin': {'id': self.plugin.id, 'version': self.plugin.version},
            'tasks': self.plugin.tasks, 'primitives': self.plugin.primitives,
            'datasets': [{'id': name, 'label': DATASET_LABELS.get(name, name),
                          'primitives': plugin.primitives} for name, plugin in self.plugins.items()]})

    def interface_for_task(self, task_id, **kwargs):
        self.plugin.task(task_id)
        return interface_for_dataset(self._tasks[task_id], **kwargs)

    def start(self, task_id, *args, **kwargs):
        with self._lock:
            if self._closed:
                raise RuntimeError('运行服务已经关闭')
            self.plugin.task(task_id)
            target = self.services[self._tasks[task_id]]
            if self.occupied_run_count() >= self.max_parallel_runs:
                raise RuntimeError('已有运行正在执行或释放环境，请先停止并等待结束')
            for service in self.services.values():
                if service is not target:
                    scene = service.live_scene()
                    if scene:
                        service.stop(scene['run_id'])
            run = target.start(task_id, *args, **kwargs)
            self._owners[run['id']] = target
            return run

    def occupied_run_count(self):
        with self._lock:
            return sum(service.occupied_run_count() for service in self.services.values())

    def list_runs(self):
        return sorted((run for service in self.services.values() for run in service.list_runs()),
                      key=lambda run: run['created_at'], reverse=True)

    def live_scene(self, source_run_id=None, plan_id=None):
        if source_run_id is not None and source_run_id not in self._owners:
            return None
        services = ([self._owners[source_run_id]] if source_run_id is not None
                    else self.services.values())
        for service in services:
            scene = service.live_scene(source_run_id, plan_id)
            if scene:
                return scene
        return None

    def _execution_checkpoint(self, reference, trial, task_id, seed, init_state_id):
        return self.services[self._tasks[task_id]]._execution_checkpoint(
            reference, trial, task_id, seed, init_state_id)

    def __getattr__(self, name):
        if name in {'get_run', 'task_dir', 'events', 'frames', 'live_frame', 'verifications',
                    'video_info', 'artifact', 'code', 'stop', '_run_dir', 'bind_preview_scene'}:
            def route(run_id, *args, **kwargs):
                return getattr(self._owners[run_id], name)(run_id, *args, **kwargs)
            return route
        raise AttributeError(name)

    def close(self):
        with self._lock:
            self._closed = True
            with ExitStack() as cleanup:
                for service in self.services.values():
                    cleanup.callback(service.close)


