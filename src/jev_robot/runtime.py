"""Reuse the shared LIBERO and RoboLab dataset workers."""
from __future__ import annotations

from dataclasses import replace

from cap_policy import PROJECT_ROOT
from skillfactory.workbench import WorkbenchRunService, dataset_plugins

DEFAULT_DATA_DIR = PROJECT_ROOT / ".artifacts/runtime/jev-robot"
DEFAULT_MAX_PARALLEL_RUNS = 4
RESUMABLE_STATUSES = {"cancelled", "failed", "infra_failed"}


class JevRunService(WorkbenchRunService):
    def start(self, task_id, *args, **kwargs):
        if kwargs.get("mode", "run") != "preview":
            from jev_robot.waypoint_schema import DEFAULT_WALL_SECONDS, WORKER_GRACE_SECONDS
            kwargs.setdefault("run_timeout_seconds", DEFAULT_WALL_SECONDS + WORKER_GRACE_SECONDS)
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
    service = JevRunService(data_dir, plugins=dataset_plugins(include_libero_pro=True),
                            max_parallel_runs=max_parallel_runs)
    service.plugin = replace(service.plugin, id="jev_robot", version="4")
    service.verifier = JevOnlyBoundary()
    for child in service.services.values():
        child.verifier = service.verifier
    return service
