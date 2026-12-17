"""Reuse the shared LIBERO and RoboLab dataset workers."""
from __future__ import annotations

from dataclasses import replace

from cap_policy import PROJECT_ROOT
from jev_robot.waypoint_schema import DEFAULT_WALL_SECONDS, WORKER_GRACE_SECONDS
from skillfactory.workbench import WorkbenchRunService, dataset_plugins

DEFAULT_DATA_DIR = PROJECT_ROOT / ".artifacts/runtime/jev-robot"
DEFAULT_MAX_PARALLEL_RUNS = 4
RESUMABLE_STATUSES = {"cancelled", "failed", "infra_failed"}
ROBOLAB_WALL_MINUTES = {"simple": 15, "moderate": 25, "complex": 45}


def task_wall_seconds(task):
    if task["dataset"] == "robolab":
        return 60 * ROBOLAB_WALL_MINUTES[task["benchmark"]["difficulty_label"]]
    return DEFAULT_WALL_SECONDS


class JevRunService(WorkbenchRunService):
    def start(self, task_id, *args, **kwargs):
        if kwargs.get("mode", "run") != "preview" and "run_timeout_seconds" not in kwargs:
            kwargs["run_timeout_seconds"] = task_wall_seconds(self.plugin.task(task_id)) + WORKER_GRACE_SECONDS
        return super().start(task_id, *args, **kwargs)

    def delete_run(self, run_id):
        with self._lock:
            self._owners[run_id].delete_run(run_id)
            del self._owners[run_id]


class JevOnlyBoundary:
    def prepare(self):
        raise RuntimeError("The generated-policy verifier is disabled in Jev Robot.")

    def process(self, *args, **kwargs):
        raise RuntimeError("The generated-policy verifier is disabled in Jev Robot.")


def create_service(data_dir=DEFAULT_DATA_DIR, *, max_parallel_runs=DEFAULT_MAX_PARALLEL_RUNS):
    from jev_robot.robodojo import plugin as robodojo_plugin

    plugins = dataset_plugins(include_libero_pro=True)
    plugins['robodojo'] = robodojo_plugin()
    service = JevRunService(data_dir, plugins=plugins,
                            max_parallel_runs=max_parallel_runs)
    service.plugin = replace(service.plugin, id="jev_robot", version="4")
    service.verifier = JevOnlyBoundary()
    for child in service.services.values():
        child.verifier = service.verifier
    return service
