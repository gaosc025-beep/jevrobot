"""One run owner shared by HTTP and CLI; child processes own physical worlds."""
from __future__ import annotations

import copy
import fcntl
import hashlib
import json
import logging
import math
import multiprocessing as mp
import queue
import shutil
import tempfile
import threading
import time
import uuid
from collections.abc import Callable
from datetime import datetime, timezone
from errno import ENOENT, ENOTEMPTY
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from cap_policy import PROJECT_ROOT
from cap_policy.coding.programs import ProgramArtifact
from cap_policy.robotics.observation import (
    ObservationSettings,
    observation_config,
    requested_visual_mode,
)
from cap_policy.runtime.plugins import ExperimentPlugin, builtin_registry
from cap_policy.runtime.runtime_support import _finish_timing, _record_physics
from cap_policy.verification.verification_schema import (
    parse_verifier_json,
    report_allows_advancement,
)
from cap_policy.verification.verification_service import VerificationService
from cap_policy.verification.verifier_output import verification_timeout_seconds

logger = logging.getLogger(__name__)

TERMINAL = {"succeeded", "failed", "cancelled", "preview_ready", "infra_failed"}
ACTIVE = {"initializing", "running", "stopping"}
DEFAULT_DATA_DIR = PROJECT_ROOT / ".artifacts/runtime/codeaspolicy"
TASK_SORT_LIMIT_MS = 9_999_999_999_999


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _task_folder_name(run_id: str, created_at: datetime) -> str:
    # Smaller names sort first, so file explorers show newer tasks at the top.
    reverse_ms = TASK_SORT_LIMIT_MS - int(created_at.timestamp() * 1000)
    return f"{reverse_ms:013d}-{run_id}"


def _safe_rel(root: Path, rel: str) -> Path:
    candidate = (root / rel).resolve()
    if root.resolve() not in candidate.parents:
        raise ValueError("artifact path escapes run directory")
    return candidate


def _atomic_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    temporary.replace(path)


class RunService:
    """Persisted worker lifecycles, with acknowledged or bounded cancellation.

    Demos and CodeAgent trials execute ordinary Python in the worker process.
    No arbitrary source-upload endpoint is exposed.
    """

    def __init__(self, data_dir: str | Path = DEFAULT_DATA_DIR,
                 worker_target: Callable[..., Any] | None = None, *,
                 stop_timeout: float = 6.0, shutdown_timeout: float = 2.0,
                 run_timeout: float = 120.0, plugin: ExperimentPlugin | None = None,
                 verification_service: VerificationService | None = None,
                 observation_settings: ObservationSettings | None = None,
                 max_parallel_runs: int = 1):
        if type(max_parallel_runs) is not int or max_parallel_runs < 1:
            raise ValueError("max_parallel_runs must be a positive integer")
        self.max_parallel_runs = max_parallel_runs
        self.data_dir = Path(data_dir).resolve()
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.plugin = plugin or builtin_registry().get("workbench")
        if self.plugin.api_version != 1:
            raise ValueError("不支持的插件接口版本")
        self.worker_target = worker_target or self.plugin.worker
        self._record_video = self.plugin.record_video and worker_target is None
        self._latest_frames: dict[str, tuple[int, bytes]] = {}
        self._frame_index: dict[str, list[dict[str, Any]]] = {}
        self._ownership = (self.data_dir / ".service.lock").open("a+")
        try:
            fcntl.flock(self._ownership.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            self._ownership.close()
            raise RuntimeError("该记录目录已有运行服务占用，请关闭另一实例或选择其他目录") from exc
        self.stop_timeout = stop_timeout
        self.shutdown_timeout = shutdown_timeout
        self.run_timeout = run_timeout
        self.verifier = verification_service or VerificationService()
        self.observations = observation_settings or ObservationSettings()
        self._lock = threading.RLock()
        self._runs: dict[str, dict[str, Any]] = {}
        self._run_dirs: dict[str, Path] = {}
        self._workers: dict[str, dict[str, Any]] = {}
        self._scene = None
        self._jev_scenes: dict[str, dict[str, Any]] = {}
        self._closed = False
        self._preview_storage = None
        try:
            self._load_runs()
        except Exception:
            self._release_ownership()
            raise

    def _release_ownership(self) -> None:
        if not self._ownership.closed:
            fcntl.flock(self._ownership.fileno(), fcntl.LOCK_UN)
            self._ownership.close()

    def catalog(self) -> dict[str, Any]:
        return copy.deepcopy({"plugin": {"id": self.plugin.id, "version": self.plugin.version},
                              "tasks": self.plugin.tasks, "primitives": self.plugin.primitives})

    def occupied_run_count(self) -> int:
        with self._lock:
            return len(self._workers.keys() | {key for key, run in self._runs.items()
                                              if run['status'] in ACTIVE})

    def _load_runs(self) -> None:
        paths = (*self.data_dir.glob("run-*/summary.json"),
                 *self.data_dir.glob("tasks/*/runs/run-*/summary.json"))
        for path in paths:
            try:
                summary = json.loads(path.read_text(encoding="utf-8"))
                if (not isinstance(summary, dict) or summary.get("id") != path.parent.name
                    or summary.get("status") not in ACTIVE | TERMINAL
                    or not isinstance(summary.get("created_at"), str)
                    or not isinstance(summary.get("event_count"), int)):
                    logger.warning("Skipping malformed history, preserved on disk: %s", path)
                    continue
                if summary.get("status") in ACTIVE:
                    summary.update(status="infra_failed", updated_at=_now(), result={
                        "status": "infra_failed", "task_success": None,
                        "state_known": False, "reason": "服务重启时运行中断，旧现场不可续跑。"})
                    if path.parent.parent != self.data_dir:
                        _atomic_json(path, summary)
                self._runs[summary["id"]] = summary
                self._run_dirs[summary["id"]] = path.parent
            except (OSError, json.JSONDecodeError, KeyError, TypeError):
                logger.warning("Cannot load history; original file preserved: %s", path)
                continue

    def start(self, task_id: str, seed: int | None = None, mode: str = "run",
              realtime: bool = True, *, program: ProgramArtifact | None = None,
              init_state_id: int | None = None,
              program_sequence: list[ProgramArtifact] | None = None,
              code_trial: dict | None = None,
              verification: dict | None = None, live_scene: bool = False,
              continue_from: str | None = None,
              restore_checkpoint: dict | None = None, resume_from: str | None = None,
              retain_jev_scene: bool = False,
              record_preview: bool = False, motion_preflight: bool = False,
              run_timeout_seconds: float | None = None) -> dict[str, Any]:
        if self.max_parallel_runs > 1 and (live_scene or continue_from):
            raise ValueError("Retained scenes require a single-run service")
        if (retain_jev_scene or resume_from is not None) and (
                not retain_jev_scene or mode != 'run' or program is None or program.origin != 'jev_robot'
                or live_scene or continue_from or restore_checkpoint is not None or code_trial is not None):
            raise ValueError('仅 Jev 仿真任务可以沿用保留的现场。')
        timeout = self.run_timeout if run_timeout_seconds is None else run_timeout_seconds
        if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("Run wall-clock timeout must be a positive finite number")
        if program_sequence is not None:
            if not 1 <= len(program_sequence) <= 12 or program != program_sequence[0]:
                raise ValueError("试运行需要一到十二个按顺序绑定的程序。")
            for candidate in program_sequence:
                if candidate.origin != "code_agent":
                    raise ValueError("试运行程序必须来自 CodeAgent。")
        task = self.plugin.task(task_id)
        if task.get("requires_program") and mode == "run" and program is None:
            raise ValueError("该 benchmark 任务需要独立任务程序；可先预览，执行时通过 CLI --program 提供代码")
        if "init_state_count" in task:
            initial = task.get("default_init_state_id", 0) if init_state_id is None else init_state_id
            if type(initial) is not int or not 0 <= initial < task["init_state_count"]:
                raise ValueError(f"init_state_id 必须在 0–{task['init_state_count'] - 1} 之间")
            task["environment"]["init_state_id"] = initial
        elif init_state_id is not None:
            raise ValueError("当前任务通过 seed 初始化，不支持 init_state_id")
        else:
            initial = None
        selected_program = program
        if selected_program is None and self.plugin.program_factory is not None:
            selected_program = self.plugin.program_factory(task)
        if selected_program is not None:
            if not isinstance(selected_program, ProgramArtifact):
                raise ValueError("program 必须是 ProgramArtifact")
            selected_program.validate()
        source = selected_program.source if selected_program is not None else self.plugin.source
        if program_sequence:
            source = "\n\n".join(f"# Subtask {i + 1}: {p.id} (fresh local scope)\n{p.source}"
                                   for i, p in enumerate(program_sequence))
        if mode not in {"run", "preview"}:
            raise ValueError("mode 必须是 run 或 preview")
        actual_seed = task["default_seed"] if seed is None else seed
        if type(actual_seed) is not int or not 0 <= actual_seed <= 2**31 - 1:
            raise ValueError("seed 必须是非负 32 位整数")
        verification_config = None
        verified_programs = program_sequence or ([selected_program] if selected_program is not None else [])
        if mode == "run" and any(p.origin == "code_agent" for p in verified_programs):
            verification = copy.deepcopy(verification or {
                "task_instruction": task.get("language", ""),
                "steps": [{"id": "step-1", "goal": task.get("language", ""), "depends_on": []}],
            })
            steps = verification.get("steps")
            if (not isinstance(steps, list) or len(steps) != len(verified_programs)
                    or any(not isinstance(step, dict) or set(step) != {"id", "goal", "depends_on"}
                           or not isinstance(step["id"], str) or not step["id"]
                           or not isinstance(step["goal"], str) or not step["goal"]
                           or not isinstance(step["depends_on"], list) for step in steps)
                    or len({step["id"] for step in steps}) != len(steps)
                    or not isinstance(verification.get("task_instruction"), str)
                    or not verification["task_instruction"]):
                raise ValueError("Verifier 需要与每段代码严格对应的子任务和目标。")
            verification_config = self.verifier.prepare()
            verification_deadline = verification_timeout_seconds(verification_config.timeout_seconds)
            verification.update(enabled=True, version=1,
                                timeout_seconds=verification_deadline + 10 if verification_deadline is not None else None)
        elif verification is not None:
            raise ValueError("逐子任务 Verifier 只用于 CodeAgent 生成的程序。")
        restore_path = None
        if restore_checkpoint is not None:
            if not live_scene or code_trial is None:
                raise ValueError('场景恢复仅用于绑定代码记录的执行。')
            restore_path = self._execution_checkpoint(restore_checkpoint, code_trial,
                                                       task_id, actual_seed, initial)
        with self._lock:
            if self._closed:
                raise RuntimeError("运行服务已经关闭")
            if self.occupied_run_count() >= self.max_parallel_runs:
                raise RuntimeError("已有运行正在执行或释放环境，请先停止并等待结束")
            scene = self._scene
            if resume_from is not None:
                scene = self._jev_scenes.get(resume_from)
                source_run = self._runs.get(resume_from, {})
                if (scene is None or not scene['process'].is_alive()
                        or (source_run.get('task_id'), source_run.get('seed'), source_run.get('init_state_id'))
                        != (task_id, actual_seed, initial)):
                    raise RuntimeError('停止时的仿真现场已不可用。')
                stop_signal = scene.get('stop_signal')
                if stop_signal is not None:
                    stop_signal.join(self.shutdown_timeout)
                    if stop_signal.is_alive():
                        raise RuntimeError('仿真进程仍在处理停止请求。')
            if continue_from:
                if (not live_scene or scene is None or scene['run_id'] != continue_from
                        or not scene['process'].is_alive()
                        or scene['source_run_id'] != (code_trial or {}).get('source_run_id')
                        or scene['plan_id'] != (code_trial or {}).get('plan_id')):
                    raise ValueError('当前现场不存在或已改变；请重新预览并从第一步建立现场。')
            elif resume_from is None and scene is not None:
                self._release_scene()
            created_at = datetime.now(timezone.utc)
            run_id = f"run-{created_at.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:8]}"
            source_run_id = (code_trial or {}).get("source_run_id")
            if source_run_id is not None and source_run_id not in self._runs:
                raise ValueError("试运行缺少有效的初始预览记录")
            bound_config = observation_config(self._runs[source_run_id].get('observation_config')) if source_run_id else self.observations.get()
            if (code_trial and 'observation_config' in code_trial
                    and observation_config(code_trial['observation_config']) != bound_config):
                raise ValueError('代码起点与实验观测配置不一致。')
            transient = mode == 'preview' and not record_preview
            if transient:
                # Scene loading needs artifacts, but it does not create experiment history.
                for old_id, old in list(self._runs.items()):
                    if old.get('transient') and old['status'] not in ACTIVE:
                        shutil.rmtree(self._run_dirs.pop(old_id), ignore_errors=True)
                        self._runs.pop(old_id)
                        self._frame_index.pop(old_id, None)
                        self._latest_frames.pop(old_id, None)
                if self._preview_storage is None:
                    self._preview_storage = tempfile.TemporaryDirectory(prefix='cap-scene-preview-')
                task_directory = Path(self._preview_storage.name) / _task_folder_name(run_id, created_at)
            else:
                task_directory = (self.task_dir(source_run_id) if source_run_id else
                                  self.data_dir / "tasks" / _task_folder_name(run_id, created_at))
            if restore_checkpoint is not None:
                # Archiving a temporary preview moves its checkpoint; resolve the
                # validated reference again before passing a path to the worker.
                restore_path = self._execution_checkpoint(restore_checkpoint, code_trial,
                                                         task_id, actual_seed, initial)
            run_dir = task_directory / "runs" / run_id
            (run_dir / "keyframes").mkdir(parents=True)
            (run_dir / "observations").mkdir()
            if verification is not None:
                (run_dir / "verification").mkdir()
                agent_view = task_directory / "verifier"
                agent_view.mkdir(exist_ok=True)
                (agent_view / run_id).symlink_to(Path('..') / 'runs' / run_id / 'verification',
                                               target_is_directory=True)
            stamp = created_at.isoformat()
            summary = {"id": run_id, "task_id": task_id, "task_title": task["title"],
                       "seed": actual_seed, "init_state_id": initial, "suite": task.get("suite", "demo"),
                       "camera_name": task.get("camera_name", "sideview"),
                       "mode": mode, "realtime": realtime,
                       "status": "initializing", "created_at": stamp, "updated_at": stamp,
                       "finished_at": None, "duration_s": None,
                       "result": None, "last_frame": None, "event_count": 0,
                       "wall_timeout_seconds": timeout,
                       "observation_mode": self.plugin.observation_mode,
                       "observation_config": bound_config,
                       "requested_visual_mode": requested_visual_mode(bound_config),
                       "video": {"available": False,
                                 "status": "recording" if self._record_video else "unavailable",
                                 "fps": self.plugin.video_fps, "frame_count": 0,
                                 "duration_s": 0, "path": None}}
            if transient:
                summary['transient'] = True
            if resume_from is not None:
                summary['resumed_from'] = resume_from
            if retain_jev_scene:
                summary['scene'] = {'kind': 'jev_live', 'continued_from': resume_from}
            if code_trial is not None:
                summary["code_trial"] = copy.deepcopy(code_trial)
                summary["program_origin"] = "code_agent"
            if live_scene:
                summary['scene'] = {'source_run_id': source_run_id or run_id, 'continued_from': continue_from}
            if verification is not None:
                summary["verification_enabled"] = True
                summary["verification_count"] = 0
            self._runs[run_id] = summary
            self._run_dirs[run_id] = run_dir
            self._frame_index[run_id] = []
            event_queue = None
            verification_queue = None
            process = None
            try:
                self._save(run_id)
                versions = {}
                for package in ("mycodeaspolicy", "robosuite", "mujoco", "numpy"):
                    try:
                        versions[package] = version(package)
                    except PackageNotFoundError:
                        versions[package] = "not installed"
                config = {"task_id": task_id, "seed": actual_seed, "mode": mode,
                          "realtime": realtime, "render_backend": "egl",
                          "max_steps": task.get("max_steps", 800),
                          "task": task, "observation_config": bound_config,
                          "motion_preflight": motion_preflight}
                if restore_path is not None:
                    config["_restore_checkpoint"] = str(restore_path)
                if retain_jev_scene:
                    config['retain_jev_scene'] = True
                    if resume_from is not None:
                        config['scene_from'] = resume_from
                if selected_program is not None:
                    config["program"] = selected_program.to_dict()
                    _atomic_json(run_dir / "program.json", selected_program.to_dict())
                if program_sequence:
                    config["program_sequence"] = [p.to_dict() for p in program_sequence]
                    config["code_trial"] = copy.deepcopy(code_trial)
                    _atomic_json(run_dir / "program_sequence.json", config["program_sequence"])
                if verification is not None:
                    config["verification"] = verification
                _atomic_json(run_dir / "manifest.json", {
                    "schema_version": 1, "run_id": run_id, "episode_id": run_id,
                    "task": task, "config": config, "observation_mode": self.plugin.observation_mode,
                    "plugin": {"id": self.plugin.id, "version": self.plugin.version},
                    "policy_origin": selected_program.origin if selected_program else "plugin supplied", "created_at": stamp,
                    "versions": versions,
                    "source_sha256": hashlib.sha256(source.encode()).hexdigest(),
                    "environment_details": "environment.json", "code_trial": code_trial})
                (run_dir / "source.py").write_text(source, encoding="utf-8")
                (run_dir / "events.jsonl").touch()
                ctx = mp.get_context("spawn")
                if continue_from or resume_from is not None:
                    event_queue, stop_event = scene['queue'], scene['stop']
                    verification_queue, process = scene['verification_queue'], scene['process']
                    config['_verification_responses'] = verification_queue
                    # Queue handles already belong to the child; only JSON-like config crosses here.
                    command_config = {k: v for k, v in config.items()
                                      if not k.startswith('_') or k == '_restore_checkpoint'}
                    commands = scene['commands']
                    if resume_from is None:
                        self._scene = None
                    else:
                        self._jev_scenes.pop(resume_from)
                        stop_event.clear()
                    commands.put({'config': command_config, 'run_dir': str(run_dir)})
                else:
                    event_queue, stop_event = ctx.Queue(), ctx.Event()
                    commands = ctx.Queue() if live_scene or retain_jev_scene else None
                    if commands is not None:
                        config['_scene_commands'] = commands
                    if verification is not None or live_scene:
                        verification_queue = ctx.Queue()
                        config["_verification_responses"] = verification_queue
                    process = ctx.Process(target=self.worker_target,
                        args=(config, str(run_dir), event_queue, stop_event), name=f"cap-policy-{run_id}")
                    process.start()
                worker = {"process": process, "queue": event_queue, "stop": stop_event,
                          "retain_jev_scene": retain_jev_scene,
                          "run_timeout": timeout,
                          "run_dir": run_dir, "started": time.monotonic(), "stop_at": None,
                          "verification_queue": verification_queue, "verification": verification,
                          "verification_config": verification_config,
                          "verification_programs": [p.to_dict() for p in verified_programs],
                          "verification_requests": set(), "verification_thread": None, "verification_stop": threading.Event(),
                          "verification_waited": 0.0, "verification_wait_start": None}
                worker.update(commands=commands, source_run_id=source_run_id or run_id,
                              plan_id=(code_trial or {}).get('plan_id'), parked=False)
                self._workers[run_id] = worker
                monitor = threading.Thread(target=self._consume, args=(run_id, worker), daemon=True,
                                           name=f"events-{run_id}")
                worker["monitor"] = monitor
                monitor.start()
            except Exception as exc:
                if process is not None and process.pid and process.is_alive():
                    process.terminate()
                    process.join(1)
                self._workers.pop(run_id, None)
                summary.update(status="infra_failed", result={"status": "infra_failed",
                    "task_success": None, "reason": f"无法启动环境: {exc}"})
                summary['updated_at'] = _now()
                _finish_timing(summary, summary['updated_at'])
                try:
                    self._save(run_id)
                except OSError:
                    logger.exception("Cannot persist startup failure for %s", run_id)
                if event_queue is not None:
                    event_queue.close()
                if verification_queue is not None:
                    verification_queue.close()
                raise RuntimeError(str(summary["result"]["reason"])) from exc
            return copy.deepcopy(summary)

    def _save(self, run_id: str) -> None:
        _atomic_json(self._run_dir(run_id) / "summary.json", self._runs[run_id])

    def _record(self, run_id: str, event: dict[str, Any]) -> None:
        """Called under the run lock. Sequence numbers always belong to the parent."""
        summary = self._runs[run_id]
        record = {**event, "seq": summary["event_count"] + 1, "timestamp": _now()}
        with (self._run_dir(run_id) / "events.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
        summary.update(event_count=record["seq"], updated_at=record["timestamp"])
        _record_physics(summary, record)
        if record.get("frame_path"):
            frame_path = record["frame_path"]
            path = _safe_rel(self._run_dir(run_id), frame_path)
            index = len(self._frame_index.setdefault(run_id, []))
            frame = {"path": frame_path, "index": index}
            self._frame_index[run_id].append(frame)
            self._latest_frames[run_id] = (index, path.read_bytes())
            summary["last_frame"] = frame_path
            summary["video"]["frame_count"] = index + 1
            summary["video"]["duration_s"] = (index + 1) / self.plugin.video_fps
        if record.get("type") == "status" and summary["status"] != "stopping":
            status = (record.get("data") or {}).get("status")
            if status in ACTIVE:
                summary["status"] = status
        if record.get("type") == "camera_capabilities":
            summary["camera_capabilities"] = copy.deepcopy(record.get("data") or {})
        if record.get('type') == 'task_instruction':
            summary['instruction'] = record['data']['instruction']
        if record.get("type") == "verification_requested":
            summary["phase"] = "verifying"
        elif record.get('type') in {'calibration_start', 'calibration_progress'}:
            summary['phase'] = 'calibrating'
        elif record.get('type') in {'calibration_passed', 'calibration_failed'}:
            summary['motion_calibration'] = copy.deepcopy(record.get('data') or {})
            summary['phase'] = 'calibration_complete'
        elif record.get('type') == 'calibration_reused':
            summary['motion_calibration'] = copy.deepcopy(record.get('data') or {})
        elif record.get("type") == "subtask_start":
            summary["phase"] = "executing"
            summary["current_step_id"] = (record.get("data") or {}).get("step_id")
        elif record.get("type") == "subtask_verification":
            summary["phase"] = "verified"
            summary["verification_count"] = summary.get("verification_count", 0) + 1
        self._save(run_id)

    def _launch_verification(self, run_id, worker, event):
        """Bind trusted worker request to the immutable run config before model I/O."""
        verification = worker.get("verification")
        data = event.get("data") or {}
        request_id = data.get("request_id")
        index = len(worker["verification_requests"])
        expected_id = f"step-{index + 1:03d}"
        if (verification is None or request_id != expected_id
                or index >= len(verification["steps"])
                or data.get("request_ref") != f"verification/{expected_id}/request.json"):
            raise ValueError("Invalid or repeated Verifier request.")
        thread = worker.get("verification_thread")
        if thread is not None and thread.is_alive():
            thread.join(0.2)
        if thread is not None and thread.is_alive():
            raise ValueError("A second Verifier request arrived before the prior result.")
        path = _safe_rel(worker["run_dir"], data["request_ref"])
        if path.stat().st_size > 200_000:
            raise ValueError("Verifier request is too large.")
        request = json.loads(path.read_text())
        program = worker["verification_programs"][index]
        if (request.get("request_id") != expected_id or request.get("step_index") != index
                or request.get("step") != verification["steps"][index]
                or request.get("task_instruction") != verification["task_instruction"]
                or any(request.get("program", {}).get(key) != program[key]
                       for key in ("id", "source_hash", "source"))
                or request.get("execution", {}).get("status") not in {"completed", "error"}
                or request.get("before_ref") != f"observations/{expected_id}-before.json"
                or request.get("after_ref") != f"observations/{expected_id}-after.json"):
            raise ValueError("Verifier request does not match the bound subtask or code.")
        if index:
            prior = json.loads((worker["run_dir"] / f"verification/step-{index:03d}/report.json").read_text())
            if not report_allows_advancement(prior):
                raise ValueError("Cannot verify the next step without a prior passing report.")
        worker["verification_requests"].add(request_id)
        worker["verification_wait_start"] = time.monotonic()
        events = self.events(run_id)
        def verify():
            try:
                response = self.verifier.process(worker["run_dir"], request, events,
                                               worker["verification_stop"], worker["verification_config"])
                if not worker["verification_stop"].is_set():
                    worker["verification_queue"].put(response)
            except Exception:  # noqa: BLE001 - never expose model credentials in run logs
                # The worker's own bounded gate persists an unknown report if
                # storage or the verifier infrastructure cannot return safely.
                logger.error("Verifier could not persist a report for %s/%s", run_id, request_id)
        thread = threading.Thread(target=verify, daemon=True, name=f"verify-{run_id}-{request_id}")
        worker["verification_thread"] = thread
        thread.start()

    def _consume(self, run_id: str, worker: dict[str, Any]) -> None:
        try:
            self._consume_events(run_id, worker)
        except Exception as exc:
            logger.exception("Run monitor failed for %s", run_id)
            worker['parked'] = False
            with self._lock:
                if self._scene is worker:
                    self._scene = None
                if self._jev_scenes.get(run_id) is worker:
                    self._jev_scenes.pop(run_id)
                self._runs[run_id].update(status="stopping")
            self._reap(worker["process"])
            with self._lock:
                result = {"status": "infra_failed", "task_success": None,
                          "state_known": False, "reason": f"运行记录或插件事件异常: {exc}"}
                self._runs[run_id].update(status="infra_failed", result=result, updated_at=_now())
                _finish_timing(self._runs[run_id], self._runs[run_id]['updated_at'])
                try:
                    self._save(run_id)
                except OSError:
                    logger.exception("Storage unavailable; run failure retained in memory")
        finally:
            # A terminated child may leave its multiprocessing Event condition
            # locked; parent model cancellation must use an independent event.
            worker["verification_stop"].set()
            verification_thread = worker.get("verification_thread")
            if verification_thread is not None:
                verification_thread.join(2)
            if not worker.get('parked'):
                self._reap(worker["process"])
                with self._lock:
                    self._workers.pop(run_id, None)
                self._close_worker_queues(worker)

    @staticmethod
    def _close_worker_queues(worker):
        for key in ('queue', 'verification_queue', 'commands'):
            channel = worker.get(key)
            if channel is not None:
                channel.cancel_join_thread()
                channel.close()

    def _release_scene(self):
        scene, self._scene = self._scene, None
        if scene is not None:
            self._release_parked_worker(scene)

    def _release_parked_worker(self, scene):
        if scene['process'].is_alive():
            scene['commands'].put(None)
            scene['process'].join(self.shutdown_timeout)
        self._reap(scene['process'])
        self._close_worker_queues(scene)

    def _execution_checkpoint(self, reference, trial, task_id, seed, init_state_id):
        kind = reference.get('checkpoint')
        if kind not in {'initial', 'retained'}:
            raise ValueError('代码记录的起始场景类型无效。')
        try:
            run = self.get_run(reference['run_id'])
        except KeyError as exc:
            raise ValueError('代码记录的起始场景不存在。') from exc
        if any(run.get(key) != value for key, value in
               {'task_id': task_id, 'seed': seed, 'init_state_id': init_state_id}.items()):
            raise ValueError('起始场景与代码记录的任务或初始布局不一致。')
        source = run.get('code_trial') or {}
        if run['id'] == trial.get('source_run_id'):
            if kind != 'initial' or run.get('status') != 'preview_ready':
                raise ValueError('代码记录的初始预览快照无效。')
            passed = []
        else:
            if any(source.get(key) != trial.get(key) for key in ('source_run_id', 'plan_id')):
                raise ValueError('起始场景不属于这份计划。')
            passed = list(source.get('satisfied_dependencies', []))
            if kind == 'retained' and (run.get('result') or {}).get('stage_passed'):
                passed.append(source['step_id'])
        if not set(reference.get('passed_steps', [])) <= set(passed):
            raise ValueError('起始场景的前序步骤记录不一致。')
        path = self._run_dir(run['id']) / 'checkpoints' / (kind + '.json')
        if not path.is_file():
            raise ValueError('这条历史代码没有保存完整的起始场景快照，无法恢复后执行。'
                             '请重新建立所需场景并生成代码。')
        return path

    def live_scene(self, source_run_id=None, plan_id=None):
        """Return only the identity/verified steps of the currently paused world."""
        with self._lock:
            scene = self._scene
            if (scene is None or not scene['process'].is_alive()
                    or (source_run_id is not None and source_run_id != scene['source_run_id'])
                    or (plan_id is not None and plan_id != scene['plan_id'])):
                return None
            return {key: copy.deepcopy(scene[key]) for key in
                    ('run_id', 'source_run_id', 'plan_id', 'passed_steps', 'checkpoint_run_id')}

    def bind_preview_scene(self, source_run_id, plan_id):
        """Bind the calibrated world to its plan before any generated code runs."""
        with self._lock:
            scene = self._scene
            run = self._runs.get(source_run_id, {})
            calibration = (run.get('result') or {}).get('motion_calibration') or {}
            if (scene is None or not scene['process'].is_alive()
                    or scene['run_id'] != source_run_id or scene['plan_id'] is not None
                    or run.get('mode') != 'preview' or run.get('status') != 'preview_ready'
                    or calibration.get('status') != 'passed'
                    or not calibration.get('initial_scene_restored')):
                raise ValueError('任务前校准现场已丢失，请重新执行整个任务。')
            scene['plan_id'] = plan_id

    @staticmethod
    def _reap(process) -> None:
        if process.is_alive():
            process.terminate()
            process.join(1)
        if process.is_alive():
            process.kill()
            process.join(1)

    def _consume_events(self, run_id: str, worker: dict[str, Any]) -> None:
        q, process = worker["queue"], worker["process"]
        pending = None
        finished_at = None
        forced_reason = None
        while True:
            now = time.monotonic()
            run_timeout = worker.get("run_timeout", self.run_timeout)
            stop_at = worker["stop_at"]
            # A synchronous model response may take longer than the usual stop grace period.
            stop_timeout = max(55.0, self.stop_timeout) if worker['retain_jev_scene'] and not self._closed else self.stop_timeout
            if stop_at is not None and now - stop_at > stop_timeout:
                forced_reason = "环境没有及时确认停止，已强制终止；现场状态未知。"
            elif (now - worker["started"] - worker["verification_waited"]
                  - (now - worker["verification_wait_start"] if worker["verification_wait_start"] else 0)
                  > run_timeout):
                forced_reason = "环境运行超过墙钟上限，已强制终止；现场状态未知。"
            elif (worker.get("verification") and worker["verification"].get("timeout_seconds") is not None
                  and now - worker["started"] > run_timeout
                  + len(worker["verification"]["steps"]) * (worker["verification"]["timeout_seconds"] + 5)):
                forced_reason = "逐子任务执行与验证超过总墙钟上限，已强制终止。"
            elif finished_at is not None and now - finished_at > self.shutdown_timeout:
                forced_reason = "任务返回结果后环境未正常退出，已强制清理。"
            if forced_reason:
                process.terminate()
                process.join(1)
                if process.is_alive():
                    process.kill()
                    process.join(1)
                break
            try:
                event = q.get(timeout=0.1)
            except queue.Empty:
                if not process.is_alive():
                    break
                continue
            except (EOFError, OSError):
                break
            if not isinstance(event, dict) or not isinstance(event.get("type"), str):
                raise TypeError("插件事件必须包含type字符串")
            if "data" in event and not isinstance(event["data"], dict):
                raise TypeError("插件事件data必须是对象")
            if event.get("type") == "finished":
                pending = event
                finished_at = time.monotonic()
                if worker.get('commands') is not None and (event.get('data') or {}).get('scene_retained'):
                    worker['parked'] = True
                    break
            else:
                with self._lock:
                    self._record(run_id, event)
                if event["type"] == "verification_requested":
                    self._launch_verification(run_id, worker, event)
                elif event["type"] == "subtask_verification" and worker["verification_wait_start"]:
                    worker["verification_waited"] += time.monotonic() - worker["verification_wait_start"]
                    worker["verification_wait_start"] = None
        if not worker.get('parked'):
            process.join(timeout=0.5)
        if self._record_video:
            from cap_policy.runtime.media import encode_recording
            try:
                ready = worker["run_dir"] / 'video.json'
                video = (json.loads(ready.read_text()) if ready.exists() else
                         encode_recording(worker["run_dir"], self.frames(run_id), self.plugin.video_fps))
            except (OSError, ValueError, RuntimeError) as exc:
                # Recording is presentation, never task-success evidence.
                video = {"available": False, "status": "unavailable", "reason": str(exc)}
            with self._lock:
                self._runs[run_id]["video"] = video
        with self._lock:
            if forced_reason or pending is None or (not worker.get('parked') and process.exitcode != 0):
                evidence = (pending or {}).get("data")
                result = {"status": "infra_failed", "task_success": None,
                          "state_known": False, "program_status": "interrupted",
                          "reason": forced_reason or f"环境 worker 意外退出 (exitcode={process.exitcode})",
                          "exitcode": process.exitcode}
                if evidence:
                    result["reported_result"] = evidence
                pending = {"type": "finished", "message": result["reason"], "data": result}
            result = pending.get("data") or {}
            if (result.get("status") not in TERMINAL or
                (result.get("status") == "succeeded" and
                 ((result.get("task_success") is not True and not (worker.get('parked') and result.get('stage_passed'))) or
                  result.get("program_status") != "completed"))):
                result = {"status": "infra_failed", "task_success": None,
                          "reason": "worker 返回无效结束状态或缺少任务成功证据"}
                pending = {"type": "finished", "message": result["reason"], "data": result}
            if result.get("status") == "succeeded" and worker.get("verification"):
                reports = self.verifications(run_id)
                if (len(reports) != len(worker["verification"]["steps"])
                        or any(not report_allows_advancement(r) for r in reports)):
                    result = {"status": "infra_failed", "task_success": None,
                              "reason": "缺少逐子任务验证通过的记录，不能报告任务成功。"}
                    pending = {"type": "finished", "message": result["reason"], "data": result}
            if result.get('status') == 'infra_failed' or self._closed and worker['retain_jev_scene']:
                worker['parked'] = False
            self._record(run_id, pending)
            self._runs[run_id].update(status=result["status"], result=result, updated_at=_now())
            _finish_timing(self._runs[run_id], self._runs[run_id]['updated_at'])
            if worker.get('parked') and worker['retain_jev_scene']:
                self._jev_scenes[run_id] = worker
                if len(self._jev_scenes) > self.max_parallel_runs:
                    oldest = next(iter(self._jev_scenes))
                    self._release_parked_worker(self._jev_scenes.pop(oldest))
            elif worker.get('parked'):
                trial = self._runs[run_id].get('code_trial') or {}
                passed = list(trial.get('satisfied_dependencies', []))
                if result.get('stage_passed'):
                    passed.append(trial['step_id'])
                worker.update(run_id=run_id, passed_steps=list(dict.fromkeys(passed)),
                              checkpoint_run_id=run_id if result.get('stage_passed') else trial.get('checkpoint_run_id'))
                self._scene = worker
                self._runs[run_id]['scene'].update(available=True, passed_steps=worker['passed_steps'],
                                                  checkpoint_run_id=worker['checkpoint_run_id'])
            self._save(run_id)
            self._workers.pop(run_id, None)

    def _public_run(self, record: dict[str, Any]) -> dict[str, Any]:
        """Include a validated historical review without changing the run verdict."""
        value = copy.deepcopy(record)
        if 'scene' in value:
            scene = (self._jev_scenes.get(record['id']) if value['scene'].get('kind') == 'jev_live' else
                     self._scene if self._scene and self._scene['run_id'] == record['id'] else None)
            value['scene']['available'] = bool(scene and scene['process'].is_alive())
        result = value.get("result") or {}
        if (value.get("status") == "failed"
                and result.get("termination_reason") == "verification_unknown"):
            for report in self.verifications(value["id"]):
                review = report.get("post_run_review")
                if (report.get("step", {}).get("id") == result.get("failed_step_id")
                        and review is not None):
                    value["post_run_review"] = {"step_id": report["step"]["id"], **review}
                    break
        return value

    def list_runs(self) -> list[dict[str, Any]]:
        with self._lock:
            return sorted((self._public_run(item) for item in self._runs.values()),
                          key=lambda item: item["created_at"], reverse=True)

    def get_run(self, run_id: str) -> dict[str, Any]:
        with self._lock:
            return self._public_run(self._runs[run_id])

    def delete_run(self, run_id: str) -> None:
        with self._lock:
            run = self._runs[run_id]
            if run['status'] not in TERMINAL or run_id in self._workers:
                raise RuntimeError('任务尚未结束，请等待任务停止后再删除。')
            if any(self._runs[worker_id].get('resumed_from') == run_id for worker_id in self._workers):
                raise RuntimeError('此记录正在续跑，请等待续跑任务结束。')
            if self._scene and run_id in (self._scene.get('run_id'), self._scene.get('source_run_id'),
                                          self._scene.get('checkpoint_run_id')):
                raise RuntimeError('当前仿真场景正在使用此记录。')

            directory = self._run_dir(run_id)
            transient = run.get('transient', False)
            if transient and self._preview_storage is None:
                raise ValueError('临时预览目录无效。')
            root = Path(self._preview_storage.name) if transient else self.data_dir
            relative = directory.relative_to(root)
            nested = directory.parent.name == 'runs' and (
                len(relative.parts) == 3 if transient else
                len(relative.parts) == 4 and relative.parts[0] == 'tasks'
            )
            if (directory.name != run_id or directory.resolve() != directory
                    or not (nested or directory.parent == root)):
                raise ValueError('运行记录目录无效。')

            scene = self._jev_scenes.get(run_id)
            if scene is not None:
                self._release_parked_worker(scene)
                del self._jev_scenes[run_id]
            if directory.exists():
                shutil.rmtree(directory)
            del self._runs[run_id]
            del self._run_dirs[run_id]
            self._frame_index.pop(run_id, None)
            self._latest_frames.pop(run_id, None)
            if nested:
                for parent in (directory.parent, directory.parent.parent):
                    try:
                        parent.rmdir()
                    except OSError as exc:
                        if exc.errno not in {ENOENT, ENOTEMPTY}:
                            logger.warning('Could not remove empty run parent: %s', parent)
                        break

    def _run_dir(self, run_id: str) -> Path:
        if run_id not in self._runs:
            raise KeyError(run_id)
        return getattr(self, '_run_dirs', {}).get(run_id, self.data_dir / run_id)

    def task_dir(self, source_run_id: str, *, archive_preview: bool = True) -> Path:
        """Resolve task storage; optionally archive a completed temporary scene."""
        with self._lock:
            run_dir = self._run_dir(source_run_id)
            summary = self._runs[source_run_id]
            if summary.get('transient'):
                task = self.data_dir / 'tasks' / _task_folder_name(
                    source_run_id, datetime.fromisoformat(summary['created_at']))
                if not archive_preview:
                    return task
                if summary['status'] != 'preview_ready' or source_run_id in self._workers:
                    raise ValueError('场景预览尚未完成，不能开始任务记录。')
                destination = task / 'runs' / source_run_id
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(run_dir), str(destination))
                self._run_dirs[source_run_id] = destination
                summary.pop('transient', None)
                self._save(source_run_id)
                return task
            if run_dir.parent.name == 'runs' and run_dir.parent.parent.parent == self.data_dir / 'tasks':
                return run_dir.parent.parent
            return self.data_dir / 'tasks' / source_run_id

    def events(self, run_id: str, after: int = 0) -> list[dict[str, Any]]:
        with self._lock:
            path = self._run_dir(run_id) / "events.jsonl"
            values = []
            for line in path.read_text(encoding="utf-8").splitlines():
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if (isinstance(item, dict) and isinstance(item.get("seq"), int)
                    and item["seq"] > after):
                    values.append(item)
            return values

    def frames(self, run_id: str) -> list[dict[str, Any]]:
        with self._lock:
            self._run_dir(run_id)
            # Active lists are cached; legacy/reloaded runs are rebuilt only once.
            if run_id not in self._frame_index:
                records = self.events(run_id)
                self._frame_index[run_id] = [
                    {"path": event["frame_path"], "index": index}
                    for index, event in enumerate(e for e in records if e.get("frame_path"))]
            return copy.deepcopy(self._frame_index[run_id])

    def live_frame(self, run_id: str) -> tuple[int, bytes | None, bool]:
        """Latest committed JPEG and liveness, with no disk reads on the hot path."""
        with self._lock:
            summary = self._runs[run_id]
            value = self._latest_frames.get(run_id)
            return (value[0], value[1], summary["status"] in ACTIVE) if value else (
                -1, None, summary["status"] in ACTIVE)

    def verifications(self, run_id: str) -> list[dict[str, Any]]:
        with self._lock:
            directory = self._run_dir(run_id)
            records = []
            for path in sorted(directory.glob("verification/step-???/report.json")):
                try:
                    record = json.loads(path.read_text())
                    if record.get("request_id") == path.parent.name:
                        if record.get('verification_error') and not isinstance(record.get('model_output'), dict):
                            for response in reversed(record.get('model_responses', [])):
                                if response.get('stage') != 'review':
                                    continue
                                try:
                                    offset, length = response['byte_offset'], response['byte_length']
                                    if type(offset) is not int or type(length) is not int or offset < 0 or not 0 < length <= 64_000:
                                        break
                                    with _safe_rel(directory, response['artifact_ref']).open('rb') as stream:
                                        stream.seek(offset)
                                        raw = stream.read(length)
                                    if hashlib.sha256(raw).hexdigest() != response['sha256']:
                                        break
                                    output = parse_verifier_json(raw.decode('utf-8'))
                                    if isinstance(output, dict):
                                        record['model_output'] = output
                                except (OSError, RuntimeError, ValueError, TypeError, KeyError):
                                    pass
                                break
                        review_path = path.parent / "post-run-review-1.json"
                        if (record.get("finalized_by_worker") and record.get("verdict") == "unknown"
                                and record.get("execution", {}).get("status") == "completed"
                                and review_path.is_file()):
                            try:
                                review = json.loads(review_path.read_text())
                                result = review.get("result", {})
                                if (review.get("kind") == "post_run_review"
                                        and review.get("run_id") == run_id
                                        and review.get("original_report_ref") == path.relative_to(directory).as_posix()
                                        and review.get("input_sha256") == record.get("input_sha256")
                                        and review.get("original_verdict") == "unknown"
                                        and result.get("verdict") in ("pass", "fail")
                                        and isinstance(result.get("summary"), str)
                                        and result["summary"].strip()
                                        and review.get("evidence_sha256", {}).get("after-rgb") == next(
                                            (e["sha256"] for e in record.get("evidence", [])
                                             if e.get("id") == "after-rgb"), None)):
                                    record["post_run_review"] = {
                                        "verdict": result["verdict"], "summary": result["summary"],
                                        "report_ref": review_path.relative_to(directory).as_posix(),
                                        "model": result.get("model"),
                                    }
                            except (OSError, ValueError, TypeError, AttributeError, KeyError):
                                pass
                        records.append(record)
                except (OSError, ValueError, AttributeError):
                    continue
            return records

    def video_info(self, run_id: str) -> dict[str, Any]:
        with self._lock:
            summary = self._runs[run_id]
            info = copy.deepcopy(summary.get("video") or {
                "available": False, "status": "unavailable", "fps": None,
                "reason": "此记录未保存连续录像，可以逐帧检查"})
            if info.get("available"):
                info["url"] = f"/api/runs/{run_id}/artifacts/video.mp4"
            return info

    def artifact(self, run_id: str, rel_path: str) -> Path:
        with self._lock:
            path = _safe_rel(self._run_dir(run_id), rel_path)
            if not path.is_file():
                raise FileNotFoundError(rel_path)
            return path

    def code(self, run_id: str) -> str:
        return self.artifact(run_id, "source.py").read_text(encoding="utf-8")

    def stop(self, run_id: str) -> dict[str, Any]:
        with self._lock:
            summary = self._runs[run_id]
            if self._scene is not None and self._scene['run_id'] == run_id:
                self._release_scene()
                summary['scene']['available'] = False
                self._save(run_id)
            worker = self._workers.get(run_id)
            if worker is not None and worker["stop_at"] is None:
                summary.update(status="stopping", updated_at=_now())
                worker["stop_at"] = time.monotonic()
                worker["verification_stop"].set()
                # A crashed process may die holding the multiprocessing Event
                # condition. Never wait for that lock on the API/service thread;
                # the monitor's independent hard stop deadline remains active.
                if worker["process"].is_alive():
                    worker['stop_signal'] = threading.Thread(target=worker["stop"].set, daemon=True,
                                                              name=f"stop-signal-{run_id}")
                    worker['stop_signal'].start()
                try:
                    self._save(run_id)
                except OSError:
                    # Cancellation must reach the worker even if the disk is full.
                    logger.exception("Stop requested; cannot persist status for %s", run_id)
            return copy.deepcopy(summary)

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._release_scene()
            for scene in self._jev_scenes.values():
                self._release_parked_worker(scene)
            self._jev_scenes.clear()
            workers = list(self._workers.items())
            for run_id, _ in workers:
                self.stop(run_id)
        for _, worker in workers:
            worker["monitor"].join(self.stop_timeout + self.shutdown_timeout + 30)
            if worker["process"].is_alive():
                worker["process"].kill()
                worker["process"].join(1)
                worker["monitor"].join(2)
        if self._preview_storage is not None:
            self._preview_storage.cleanup()
            self._preview_storage = None
        self._release_ownership()
