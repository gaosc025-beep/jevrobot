"""Explicit trusted plugin boundary; no arbitrary module loading from web requests."""
from __future__ import annotations

import copy
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from cap_policy.catalog import PRIMITIVES, TASKS
from cap_policy.coding.examples import EXAMPLE_SOURCE, demo_program
from cap_policy.coding.programs import ProgramArtifact


def _physics_worker(config, run_dir, event_queue, stop_event):
    # This module is safe to import without OpenGL. Physics loads in its worker.
    from cap_policy.runtime.simulation import worker_main
    worker_main(config, run_dir, event_queue, stop_event)


@dataclass(frozen=True)
class ExperimentPlugin:
    """A versioned experiment supplies tasks, capabilities and a bounded worker.

    worker(config, run_dir, event_queue, stop_event) must poll cancellation and
    publish event dictionaries with type, message and data fields. It owns its
    environment, while RunService alone owns run state and artifact indexing.
    """
    id: str
    version: str
    tasks: list[dict[str, Any]]
    primitives: list[dict[str, Any]]
    source: str
    worker: Callable
    api_version: int = 1
    observation_mode: str = "unspecified"
    record_video: bool = False
    video_fps: float = 20.0
    program_factory: Callable[[dict[str, Any]], ProgramArtifact] | None = None

    def task(self, task_id: str) -> dict[str, Any]:
        for task in self.tasks:
            if task["id"] == task_id:
                return copy.deepcopy(task)
        raise ValueError(f"未知任务: {task_id}")


class PluginRegistry:
    def __init__(self):
        self._plugins: dict[str, ExperimentPlugin] = {}

    def register(self, plugin: ExperimentPlugin) -> None:
        if plugin.api_version != 1:
            raise ValueError("不支持的插件接口版本")
        if plugin.id in self._plugins:
            raise ValueError(f"插件已注册: {plugin.id}")
        ids = [task["id"] for task in plugin.tasks]
        if not ids or len(ids) != len(set(ids)) or not callable(plugin.worker):
            raise ValueError("插件需要唯一任务ID和可调用的worker")
        self._plugins[plugin.id] = plugin

    def get(self, plugin_id: str) -> ExperimentPlugin:
        try:
            return self._plugins[plugin_id]
        except KeyError as exc:
            raise ValueError(f"未知插件: {plugin_id}") from exc


def workbench_program(task):
    if task.get("requires_program"):
        # Preview artifact only. RunService rejects execution without a supplied program.
        return ProgramArtifact(id="environment_preview", source="def run(robot):\n    pass\n",
                               origin="preview_only")
    return demo_program(task)


def builtin_registry() -> PluginRegistry:
    registry = PluginRegistry()
    registry.register(ExperimentPlugin(
        id="robosuite_lift", version="3", tasks=TASKS, primitives=PRIMITIVES,
        source=EXAMPLE_SOURCE, worker=_physics_worker, observation_mode="rgbd", record_video=True,
        program_factory=demo_program))
    from cap_policy.runtime.libero_benchmark import resources_available, tasks
    registry.register(ExperimentPlugin(
        id="workbench", version="4", tasks=TASKS + (tasks() if resources_available() else []),
        primitives=PRIMITIVES, source=EXAMPLE_SOURCE, worker=_physics_worker,
        observation_mode="rgbd", record_video=True, program_factory=workbench_program))
    return registry
