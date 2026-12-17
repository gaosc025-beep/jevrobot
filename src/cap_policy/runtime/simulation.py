"""Task-independent simulation execution lifecycle.

The caller supplies a TaskSpec dictionary and a separate ProgramArtifact.
Environment adapters own device setup and goal scoring. Task programs call
Primitive functions; this module never chooses a grasp sequence or demo code.
"""
from __future__ import annotations

import copy
import os
import platform
import queue
import time
import traceback
from importlib.metadata import version
from pathlib import Path
from typing import Any

from cap_policy.coding.programs import ProgramArtifact, ProgramError
from cap_policy.robotics.capabilities import PolicySkills as PolicySkills  # noqa: PLC0414 - Keep the compatibility export.
from cap_policy.robotics.capabilities import runtime_skills
from cap_policy.robotics.motion_calibration import (
    MotionCalibrationError,
    calibrate_move_to,
    preflight_move_to,
)
from cap_policy.robotics.perception import PerceptionError
from cap_policy.robotics.primitives import PolicyRobot, RobotPrimitives
from cap_policy.robotics.task_finalization import TaskFinalizationError, finalize_task
from cap_policy.runtime.environments import get_environment
from cap_policy.runtime.media import StreamingRecording
from cap_policy.runtime.runtime_support import (
    _ActionTimeout,
    _bounded_steps,
    _check_stop,
    _emit,
    _jsonable,
    _StopRequested,
    _write_json,
)
from cap_policy.verification.verification_gate import VerificationGate, VerificationStopped
from cap_policy.verification.verification_schema import report_allows_advancement


def _infra_failure(result: dict[str, Any], reason: str) -> None:
    """Keep any task/cancellation result as evidence while reporting infra failure."""
    if result["status"] != "infra_failed":
        result["reported_result"] = {
            key: value for key, value in result.items() if key not in {"metrics", "reported_result"}
        }
    elif result.get("reason") and result["reason"] != "环境初始化未完成":
        reason = f"{result['reason']}; {reason}"
    result.update(status="infra_failed", task_success=None, program_status="error", reason=reason)



def _snapshot(robot: RobotPrimitives, name: str) -> dict:
    """Record generic device readings; object perception belongs to task code."""
    robot._render(force=True)
    state = robot.get_robot_state()
    _, _, state["camera"] = robot._capture_sensor_evidence()
    additional = robot._capture_additional_cameras() if hasattr(robot, "_capture_additional_cameras") else {}
    if additional:
        state["additional_cameras"] = additional
    state["frame_index"] = robot.frame_index
    _write_json(robot.run_dir / "observations" / f"{name}.json", state)
    _emit(robot.event_queue, "sensor_snapshot", "记录相机与机器人自身状态",
          phase="observation", data=state)
    return state


def _evaluate_task(adapter: Any, env: Any, run_path: Path) -> dict[str, Any]:
    """Task-specific scorer supplied by the adapter, after policy completion."""
    report = adapter.evaluate(env)
    _write_json(run_path / "evaluation" / "result.json", report)
    return report




def _subtask_snapshot(robot: RobotPrimitives, name: str, *, retain_error: bool):
    """Retain unavailable sensor evidence without fabricating a camera reading."""
    try:
        _snapshot(robot, name)
    except _StopRequested:
        raise
    except Exception as exc:
        if not retain_error:
            raise
        evidence = {"control_steps": robot.control_steps, "sensor_status": "unavailable",
                    "error": {"type": type(exc).__name__, "message": str(exc)}}
        _write_json(robot.run_dir / "observations" / f"{name}.json", evidence)
        _emit(robot.event_queue, "sensor_snapshot", "子任务传感器证据不可用",
              phase="observation", data=evidence)
        return exc
    return None

def _source_line_offset(programs: list[ProgramArtifact], index: int) -> int:
    """Lines preceding a program inside the archived combined source.py."""
    preceding = [f"# Subtask {i + 1}: {p.id} (fresh local scope)\n{p.source}"
                 for i, p in enumerate(programs[:index])]
    return sum(part.count('\n') + 2 for part in preceding) + 1


def _line_reporter(event_queue, stop_event, step_id, source_offset):
    """Keep short traces exact; sample dense loops without flooding the parent."""
    emitted = 0
    skipped = 0
    next_sample = 0.0
    pending = None

    def send(line, now):
        nonlocal emitted, skipped, next_sample, pending
        _check_stop(stop_event)
        _emit(event_queue, 'code_line', f'{step_id} · 源码第 {line + source_offset} 行',
              phase='program', data={'step_id': step_id, 'program_line': line,
                                     'source_line': line + source_offset,
                                     'skipped_lines': skipped})
        emitted += 1
        skipped = 0
        next_sample = now + 0.05
        pending = None

    def on_line(line):
        nonlocal skipped, pending
        now = time.monotonic()
        if emitted >= 200 and now < next_sample:
            skipped += 1
            pending = line
            return
        send(line, now)

    def flush():
        if pending is not None:
            send(pending, time.monotonic())

    on_line.flush = flush
    return on_line


def _execute_generated_sequence(robot: RobotPrimitives, programs: list[ProgramArtifact],
                                config: dict, event_queue: Any, stop_event: Any,
                                gate: VerificationGate | None, result: dict) -> None:
    """Execute each program once; keep physics frozen while the parent verifies."""
    completed_verifications = []
    for index, item in enumerate(programs):
        _check_stop(stop_event)
        step_ids = (config.get("code_trial") or {}).get("step_ids", [])
        step_id = (gate.steps[index]["id"] if gate else
                   step_ids[index] if index < len(step_ids) else str(index + 1))
        step = gate.steps[index] if gate else {"id": step_id, "goal": "", "depends_on": []}
        before_name, after_name = f"step-{index + 1:03d}-before", f"step-{index + 1:03d}-after"
        _emit(event_queue, "subtask_start", f"开始子任务 {step_id}", phase="program",
              data={"step_id": step_id, "index": index, "goal": step["goal"],
                    "program_id": item.id, "source_hash": item.source_hash,
                    "control_steps_before": robot.control_steps})
        snapshot_error = _subtask_snapshot(robot, before_name, retain_error=gate is not None)
        execution = {"status": "completed", "error": None,
                     "control_steps_before": robot.control_steps}
        execution_error = None
        source_offset = _source_line_offset(programs, index)

        on_line = _line_reporter(event_queue, stop_event, step_id, source_offset)

        try:
            if snapshot_error is not None:
                raise snapshot_error
            item.execute(PolicyRobot(robot),
                         runtime_skills(event_queue=event_queue, evidence_dir=robot.run_dir,
                                        step_id=step_id), on_line=on_line)
        except _StopRequested:
            # Cancellation never queues a new model request or waits for one.
            raise
        except Exception as exc:  # noqa: BLE001 - retain all ordinary execution failures as evidence
            execution_error = exc
            line = getattr(exc, 'source_line', None)
            source_line = line + source_offset if line is not None else None
            execution.update(status="error", error={"type": type(exc).__name__, "message": str(exc),
                                                     "program_line": line, "source_line": source_line})
            _emit(event_queue, 'code_error',
                  f'{step_id} · 源码第 {source_line} 行出错：{exc}' if source_line else f'{step_id} · {exc}',
                  phase='program', data={'step_id': step_id, 'program_line': line,
                                         'source_line': source_line, 'error': str(exc)})
        execution["control_steps_after"] = robot.control_steps
        after_error = _subtask_snapshot(robot, after_name, retain_error=gate is not None)
        evidence_errors = [{"phase": phase, "type": type(error).__name__, "message": str(error)}
                           for phase, error in (("before", snapshot_error), ("after", after_error))
                           if error is not None]
        if evidence_errors:
            execution["sensor_errors"] = evidence_errors
        if after_error is not None and execution_error is None:
            execution_error = after_error
            execution.update(status="error", error={"type": type(after_error).__name__,
                                                      "message": str(after_error)})
        _check_stop(stop_event)
        if gate is None:
            # Direct/manual fixtures retain the old unverified trial behavior.
            _emit(event_queue, "subtask_end", f"子任务程序 {step_id} 返回；尚未验证子任务目标",
                  phase="program", data={"step_id": step_id, "index": index,
                  "program_status": execution["status"], "verified": False,
                  "control_steps_before": execution["control_steps_before"],
                  "control_steps_after": execution["control_steps_after"]})
            if execution_error is not None:
                raise execution_error
            continue
        request = gate.make_request(index, item, execution,
                                    f"observations/{before_name}.json",
                                    f"observations/{after_name}.json")
        waiting_started = time.monotonic()
        try:
            response = gate.await_verdict(request)
        finally:
            paused = time.monotonic() - waiting_started
            # Verification is not policy compute time or simulated physics time.
            if hasattr(robot, "_clock_origin"):
                robot._clock_origin += paused
        report = response["report"]
        verified = report_allows_advancement(report) and execution_error is None
        _emit(event_queue, "subtask_end",
              f"子任务 {step_id} 验证通过" if verified else f"子任务 {step_id} 未通过验证，停止执行",
              phase="program", data={"step_id": step_id, "index": index,
              "program_status": execution["status"], "verified": verified,
              "verdict": report["verdict"], "report_ref": response["report_ref"],
              "control_steps_before": execution["control_steps_before"],
              "control_steps_after": execution["control_steps_after"]})
        completed_verifications.append({"step_id": step_id, "verdict": report["verdict"],
                                        "report_ref": response["report_ref"]})
        result["subtask_verifications"] = list(completed_verifications)
        result["verification_ref"] = response["report_ref"]
        if not verified:
            raise VerificationStopped(step_id, response, execution)
    result["subtasks_verified"] = gate is not None

def worker_main(config: dict, run_dir: str, event_queue: Any, stop_event: Any) -> None:
    """Keep one physical world frozen between explicitly submitted commands."""
    commands = config.get('_scene_commands')
    responses = config.get('_verification_responses')
    retain_jev_scene = config.get('retain_jev_scene', False)
    retained = {} if commands is not None else None
    try:
        while True:
            _worker_episode(config, run_dir, event_queue, stop_event, retained)
            if retained is None or 'env' not in retained:
                return
            while retain_jev_scene or not stop_event.is_set():
                try:
                    command = commands.get(timeout=0.1)
                    break
                except queue.Empty:
                    continue
            else:
                return
            if command is None:
                return
            config, run_dir = command['config'], command['run_dir']
            config['_verification_responses'] = responses
    finally:
        if retained and retained.get('env') is not None:
            retained['env'].close()


def _worker_episode(config: dict, run_dir: str, event_queue: Any, stop_event: Any,
                    retained: dict | None = None) -> None:
    """Bounded spawn worker. Publishes a terminal event even on setup failure."""
    run_path = Path(run_dir)
    env = None
    robot = None
    continuing = False
    retain_jev_scene = config.get('retain_jev_scene', False)
    started = time.monotonic()
    result: dict[str, Any] = {
        "status": "infra_failed",
        "task_success": None,
        "program_status": "not_run",
        "reason": "环境初始化未完成",
        "metrics": {},
    }
    try:
        (run_path / "keyframes").mkdir(parents=True, exist_ok=True)
        (run_path / "observations").mkdir(parents=True, exist_ok=True)
        config = dict(config or {})
        task = config.get("task")
        if not isinstance(task, dict) or not task.get("id"):
            raise ValueError("simulation 需要调用方提供 task，不负责选择具体任务")
        task_id = task["id"]
        program = ProgramArtifact.from_dict(config.get("program"))
        adapter = get_environment(task.get("environment"))
        sequence = [ProgramArtifact.from_dict(value) for value in config.get("program_sequence", [])]
        if sequence and (sequence[0] != program or len(sequence) > 12
                         or any(p.origin != "code_agent" for p in sequence)):
            raise ProgramError("Invalid generated program sequence.")
        source = "\n\n".join(f"# Subtask {i + 1}: {p.id} (fresh local scope)\n{p.source}"
                              for i, p in enumerate(sequence)) if sequence else program.source
        (run_path / "source.py").write_text(source, encoding="utf-8")
        _write_json(run_path / "program.json", program.to_dict())
        mode = str(config.get("mode", "run"))
        if mode not in {"run", "preview"}:
            raise ValueError("mode 必须是 run 或 preview")
        jev_control = program.origin == "jev_robot"
        if jev_control:
            os.environ['JEV_ROBOT_RUN_DIR'] = str(run_path)
        waypoint_control = jev_control and program.id.startswith("jev_robot_waypoint_hierarchical_")
        sensor_waypoint = waypoint_control and program.id.startswith("jev_robot_waypoint_hierarchical_sensors_")
        libero_control = getattr(adapter, "id", None) == "libero"
        unlimited_control = mode == "run" and jev_control and not libero_control
        vlm_control = False
        policy_motion = None
        if jev_control:
            from jev_robot.vlm_direct import MOTION as VLM_MOTION, PROGRAM_PREFIX as VLM_PROGRAM_PREFIX

            vlm_control = program.id.startswith(VLM_PROGRAM_PREFIX)
            if waypoint_control:
                from jev_robot.embodied_motion import motion_contract

                policy_motion = motion_contract()
            elif vlm_control:
                policy_motion = VLM_MOTION
            else:
                raise ValueError("Unsupported Jev Robot program")
            result["motion_executor"] = policy_motion["method"]
        verification = config.get("verification")
        gate = None
        if mode == "run" and verification is not None and verification.get("enabled"):
            if not (sequence or program.origin == "code_agent"):
                raise ValueError("Subtask verification requires independently supplied generated programs.")
            gate = VerificationGate(run_path, event_queue, stop_event, verification,
                                    config.get("_verification_responses"), len(sequence or [program]))
        seed = int(config.get("seed", task["default_seed"]))
        if seed < 0 or seed > 2**31 - 1:
            raise ValueError("seed 必须是非负 32 位整数")
        if libero_control:
            from cap_policy.runtime.libero_benchmark import evaluation_step_limit
            max_steps = evaluation_step_limit(task["suite"])
        else:
            max_steps = _bounded_steps(config.get("max_steps", 800), "max_steps", 10000)
        max_control_steps = None if unlimited_control else max_steps
        backend = str(config.get("render_backend", "egl"))
        _emit(
            event_queue,
            "status",
            "初始化物理环境",
            phase="initializing",
            data={"status": "initializing", "task_id": task_id, "seed": seed, "mode": mode},
        )
        continuing = bool(retained and retained.get('env') is not None)
        if config.get('scene_from') and not continuing:
            raise RuntimeError('继续任务时现场已丢失，未重置仿真。')
        if continuing:
            env, adapter, env_options = retained['env'], retained['adapter'], retained['options']
            _check_stop(stop_event)
            rng_before_reset = rng_after_reset = _jsonable(env.rng.bit_generator.state)
            if retain_jev_scene:
                # Re-arm the MuJoCo episode budget without resetting or advancing physics.
                env.timestep = 0
                env.done = False
                result['scene_from'] = config['scene_from']
        else:
            _check_stop(stop_event)
            env, env_options = adapter.make_env(seed, max_steps, backend)
            _check_stop(stop_event)
            rng_before_reset = _jsonable(env.rng.bit_generator.state)
            adapter.reset(env)
            _check_stop(stop_event)
            rng_after_reset = _jsonable(env.rng.bit_generator.state)
        if (retained is not None or unlimited_control) and not jev_control and not libero_control:
            # Keep non-LIBERO lifecycle behavior; LIBERO uses its benchmark budget.
            env.ignore_done = True
        if libero_control:
            env.ignore_done = False
        # Jev Robot's policies do not use the legacy move_to primitive.
        if not jev_control and not continuing and (mode == 'run' or config.get('motion_preflight')):
            result['motion_calibration'] = preflight_move_to(
                adapter, env, env_options['controller_configs'], run_path, event_queue, stop_event,
                robot_factory=RobotPrimitives, calibrator=calibrate_move_to,
                context={'seed': seed, 'run_id': run_path.name})
            _check_stop(stop_event)
            if retained is not None:
                retained['motion_calibration'] = copy.deepcopy(result['motion_calibration'])
                retained['calibration_run_id'] = run_path.name
        elif not jev_control and mode == 'run' and continuing:
            calibration = retained.get('motion_calibration') or {}
            if calibration.get('status') != 'passed' or not calibration.get('initial_scene_restored'):
                raise MotionCalibrationError('当前现场缺少任务前校准通过记录，请重新执行整个任务')
            result['motion_calibration'] = {**copy.deepcopy(calibration), 'reused': True,
                                          'source_run_id': retained['calibration_run_id']}
            _write_json(run_path / 'calibration' / 'report.json', result['motion_calibration'])
            _emit(event_queue, 'calibration_reused', '沿用任务开始前的 move_to 校准记录',
                  phase='ready', data=result['motion_calibration'])
        from cap_policy.robotics.observation import camera_capabilities, observation_config
        obs_config = observation_config(config.get('observation_config'))
        if sensor_waypoint or vlm_control:
            obs_config = {**obs_config, 'wrist_rgb_enabled': True}
        capabilities = camera_capabilities(adapter, env)
        sensor_options = {'observation_config': obs_config, 'camera_capabilities': capabilities,
                          'source_run_id': run_path.name}
        _emit(event_queue, 'camera_capabilities', '记录相机能力', phase='initializing',
              data=capabilities)
        primitive_options = adapter.primitive_options()
        if waypoint_control:
            # Policy reads and forced snapshots still request the enabled camera.
            sensor_options['capture_wrist_keyframes'] = config.get('capture_wrist_keyframes', False)
        if sensor_waypoint:
            from jev_robot.waypoint_sensor_views import sensor_camera_options
            camera_min_dimension = getattr(adapter, "waypoint_camera_min_dimension", 1024)
            primitive_options = sensor_camera_options(
                primitive_options, min_dimension=camera_min_dimension)
        display_options = {'wide': True} if jev_control and libero_control else {}
        robot = RobotPrimitives(
            adapter.create_sensors(env),
            run_path,
            event_queue,
            stop_event,
            step_action=lambda action: adapter.step_action(env, action),
            render_frame=lambda: adapter.render_frame(env, **display_options),
            max_steps=max_control_steps,
            realtime=bool(config.get("realtime", True)),
            video_writer=StreamingRecording(run_path),
            **sensor_options,
            **primitive_options,
        )
        # Object placement is reset by the simulator; settling advances physics
        # through the adapter before publishing the initial task observation.
        if continuing:
            robot._gripper = retained['gripper']
            robot._initial_orientation = retained['orientation']
        elif waypoint_control and not config.get('_restore_checkpoint'):
            from cap_policy.runtime.scene_preparation import settle_waypoint_scene
            result['scene_initialization'] = settle_waypoint_scene(robot, adapter, env)
        elif not waypoint_control:
            robot._hold_physics(adapter.settle_steps)
        from cap_policy.runtime.scene_checkpoint import SceneCheckpoint
        restore_path = config.get('_restore_checkpoint')
        if restore_path:
            _emit(event_queue, 'status', '恢复所选代码的起始场景', phase='initializing')
            checkpoint = SceneCheckpoint.load(restore_path, env, robot)
            checkpoint.restore()
            robot._gripper = checkpoint.gripper
            robot._initial_orientation = checkpoint.orientation.copy()
            if libero_control:
                env.ignore_done = False
            elif retained is not None and not jev_control:
                env.ignore_done = True
            result['restored_execution_start'] = True

        initial = _snapshot(robot, "initial")
        if (retained is not None and not retain_jev_scene) or mode == 'preview':
            checkpoint = SceneCheckpoint(env, robot)
            checkpoint.save(run_path / 'checkpoints' / 'initial.json')
            if retained is not None:
                retained['checkpoint'] = checkpoint
        _write_json(
            run_path / "environment.json",
            {
                "environment": task["environment"],
                "versions": {
                    "python": platform.python_version(),
                    "robosuite": version("robosuite"),
                    "mujoco": version("mujoco"),
                    "numpy": version("numpy"),
                },
                "config": env_options,
                "render_backend": backend,
                "camera": {"name": adapter.camera_name, "width": 512, "height": 512, "vertical_flip": True},
                "controller": env_options["controller_configs"],
                **({"policy_motion": policy_motion} if policy_motion is not None else {}),
                **({"scene_initialization": result["scene_initialization"]}
                   if "scene_initialization" in result else {}),
                "rng": {
                    "seed": seed,
                    "implementation": "numpy.random.default_rng → env.rng",
                    "layout_sampling": "environment adapter reset with seeded RNG",
                    "reset_sequence": "suite.make, then one explicit env.reset, then 50 control steps",
                    "before_reset": rng_before_reset,
                    "after_reset": rng_after_reset,
                    **getattr(adapter, "reset_metadata", {}),
                    **({"reset_sequence": "adapter reset, then measured-pose/finger hold until fixed RGB-D is stable"}
                       if "scene_initialization" in result else {}),
                    **({'reset_sequence': 'none; continued in the same simulator',
                        'layout_sampling': 'none; preserved live layout'}
                       if continuing and retain_jev_scene else {}),
                },
                "initial_observation": initial,
                "observation_config": obs_config, "camera_capabilities": capabilities,
                "source_run_id": run_path.name,
                **({'scene_from': result['scene_from']} if 'scene_from' in result else {}),
                "max_control_steps": max_control_steps,
                "policy_observation_mode": ("privileged_simulator_state" if waypoint_control and not sensor_waypoint
                                            else "sensor_only_rgbd_and_encoders"),
                "sensor_assumptions": "ideal RGB-D, fixed camera/base calibration, no added noise",
                "evaluation_artifacts": "evaluation/ (never passed to policy)",
                "success_condition": {
                    "description": task.get("success_description", "adapter evaluator"),
                    "state_assisted": True,
                    "policy_access": False,
                },
                "primitive_source": "project platform wrappers over robosuite; no learned skills",
                "workspace_m": {"enforced": False,
                                "legacy_low": robot.workspace_low, "legacy_high": robot.workspace_high},
            },
        )
        _emit(event_queue, "status", "环境已准备", phase="ready", data={"status": "running"})
        if mode == "preview":
            _snapshot(robot, "final")
            result.update(
                status="preview_ready",
                task_success=None,
                program_status="not_run",
                reason=("场景初始化与 move_to 校准通过；未执行任务程序。"
                        if result.get('motion_calibration', {}).get('status') == 'passed'
                        else "预览只初始化、静置并渲染，没有执行任务程序。"),
            )
        else:
            result["program_status"] = "running"
            _emit(
                event_queue,
                "status",
                "开始执行任务程序",
                phase="running",
                data={"status": "running", "program": program.id},
            )
            policy_result = None
            if sequence or program.origin == "code_agent":
                _execute_generated_sequence(robot, sequence or [program], config, event_queue,
                                            stop_event, gate, result)
            else:
                facade = PolicyRobot(robot)
                if program.origin == "jev_robot":
                    from jev_robot.simulation_state import policy_robot
                    facade = policy_robot(robot, adapter, env, program)
                skills = None if vlm_control else runtime_skills(event_queue=event_queue, evidence_dir=run_path)
                policy_result = program.execute(facade, skills)
                if jev_control and (stop_event.is_set() or (run_path / 'jev' / 'cancel').is_file()):
                    raise _StopRequested('用户请求停止')
            evaluation = _evaluate_task(adapter, env, run_path)
            if waypoint_control:
                from jev_robot.waypoint_sensors import SENSOR_PROGRAM_PREFIX, record_sensor_evaluation
                if program.id.startswith(SENSOR_PROGRAM_PREFIX):
                    record_sensor_evaluation(run_path, evaluation)
            task_success = evaluation["task_success"]
            if vlm_control:
                policy_result["independent_task_success"] = task_success
                _write_json(run_path / "jev" / "report.json", policy_result)
            reason = (
                "任务程序执行完成，独立评测满足任务目标。"
                if task_success
                else "程序执行完成，但独立评测未满足任务目标。"
            )
            policy_stopped = (jev_control and (not isinstance(policy_result, dict)
                                              or policy_result.get("status") != "completed"))
            if waypoint_control and policy_stopped:
                reason = "Waypoint 控制器未完成或已停止；官方任务评分独立保留。"
            elif vlm_control and policy_stopped:
                reason = policy_result.get("error") or {
                    "request_budget": "达到 VLM 请求上限，任务目标未达成。",
                    "tool_budget": "达到 Codex 工具调用上限。",
                    "wall_budget": "达到 Codex 运行时限。",
                    "physics_budget": "达到仿真步数上限，任务目标未达成。",
                }.get(policy_result.get("reason"), "纯 VLM 控制未完成。")
            elif vlm_control and not task_success and policy_result.get("reason") == "model_finished":
                reason = "VLM 声明完成，但官方评测未通过。"
            if not task_success and evaluation.get("timed_out") and evaluation.get("episode_length_s") is not None:
                reason = f"达到官方任务的 {evaluation['episode_length_s']:g} 秒仿真时限，任务目标未达成。"
            _emit(
                event_queue,
                "verification",
                reason,
                phase="verification",
                data={
                    "task_success": task_success,
                    "success_condition": task.get("success_description", "adapter evaluator"),
                    "evaluation_ref": "evaluation/result.json",
                    "policy_access": False,
                    "state_assisted": True,
                },
            )
            result.update(
                status="succeeded" if task_success and not policy_stopped else "failed",
                task_success=task_success,
                program_status="stopped" if policy_stopped else "completed",
                reason=reason,
            )
            home = (config.get('code_trial') or {}).get('task_finalization')
            if home is not None and not jev_control:
                # The final stage has passed verification. Score its task outcome
                # before releasing a held object or moving away from the goal.
                _snapshot(robot, 'task-completed')
                finalization_action = getattr(adapter, 'step_finalization', adapter.step_action)
                result['task_finalization'] = finalize_task(
                    robot, home, step_action=lambda action: finalization_action(env, action))
            _snapshot(robot, "final")
            if retained is not None and result.get('subtasks_verified'):
                result.update(status='succeeded', reason='当前阶段验证通过，现场已保留。',
                              stage_passed=True)
    except TaskFinalizationError as exc:
        result['task_finalization'] = exc.report
        _infra_failure(result, str(exc))
    except MotionCalibrationError as exc:
        result.update(status='failed', task_success=None, program_status='not_run',
                      reason=f'move_to 校准失败，任务未执行：{exc}',
                      termination_reason='motion_calibration_failed',
                      motion_calibration={'status': 'failed', 'report_ref': 'calibration/report.json'})
    except VerificationStopped as exc:
        result.update(exc.result)
    except _StopRequested as exc:
        result.update(
            status="cancelled", task_success=None, program_status="cancelled", reason=str(exc)
        )
    except PerceptionError as exc:
        result.update(status="failed", task_success=None, program_status="error", reason=str(exc))
        _emit(
            event_queue,
            "error",
            str(exc),
            phase="error",
            data={"error": str(exc), "kind": "perception_unavailable"},
        )
    except ProgramError as exc:
        result.update(status="failed", task_success=None, program_status="error", reason=str(exc))
        _emit(event_queue, "error", str(exc), phase="program", data={"kind": "program_error"})
    except _ActionTimeout as exc:
        if result["program_status"] == "running":
            result.update(
                status="failed", task_success=False, program_status="error", reason=str(exc)
            )
        else:
            _infra_failure(result, f"初始化未完成: {exc}")
        _emit(
            event_queue,
            "error",
            str(exc),
            phase="error",
            data={"error": str(exc), "kind": "controlled_timeout"},
        )
    except Exception as exc:  # noqa: BLE001 - isolate worker errors and always publish a result
        _infra_failure(result, str(exc))
        _emit(
            event_queue,
            "error",
            f"运行失败: {exc}",
            phase="error",
            data={"error": str(exc), "traceback": traceback.format_exc()},
        )
    finally:
        # Score the attempted world before rollback, including failed policies.
        # Evaluation remains diagnostic: it never authorizes stage advancement
        # and is never passed to CodeAgent, Verifier or Recovery.
        if (env is not None and adapter is not None and
                result.get('status') == 'failed' and result.get('program_status') in {'error', 'completed'}):
            try:
                evaluation = _evaluate_task(adapter, env, run_path)
                result['failed_attempt_evaluation'] = {
                    'task_success': evaluation['task_success'],
                    'artifact_ref': 'evaluation/result.json', 'before_rollback': True,
                }
            except Exception:  # noqa: BLE001 - diagnostic failure preserves the policy error.
                result['failed_attempt_evaluation'] = {'task_success': None, 'before_rollback': True}
        if robot is not None and not (run_path / "observations" / "final.json").exists():
            try:
                _snapshot(robot, "final")
            except _StopRequested:
                # Wrist capture checks cancellation; it must not overwrite a cancelled result.
                if result['status'] != 'cancelled':
                    _infra_failure(result, '保存最终画面时收到停止请求。')
            except Exception as exc:  # noqa: BLE001 - preserve original result as reported_result
                _infra_failure(result, f"无法保存最终画面: {exc}")
                _emit(event_queue, "error", f"无法保存最终画面: {exc}", phase="cleanup")
        result["metrics"] = {
            "control_steps": robot.control_steps if robot is not None else 0,
            "frame_count": robot.frame_index + 1 if robot is not None else 0,
            "elapsed_seconds": time.monotonic() - started,
        }
        if robot is not None and robot.video_writer is not None:
            robot.video_writer.close()
        keep_jev_scene = (retain_jev_scene and retained is not None and env is not None
                          and (robot is not None or continuing) and result['status'] in {'cancelled', 'failed'})
        keep_scene = (not retain_jev_scene and retained is not None and env is not None and robot is not None
                      and not stop_event.is_set() and (
                          (result['status'] in {'succeeded', 'failed'}
                           and result.get('program_status') != 'not_run')
                          or (result['status'] == 'preview_ready'
                              and result.get('motion_calibration', {}).get('status') == 'passed')))
        if keep_jev_scene:
            if robot is not None:
                retained.update(env=env, adapter=adapter, options=env_options,
                                gripper=robot._gripper, orientation=robot._initial_orientation)
            result['scene_retained'] = True
        elif keep_scene:
            from cap_policy.runtime.scene_checkpoint import SceneCheckpoint
            if result.get('stage_passed') or mode == 'preview':
                retained['checkpoint'] = SceneCheckpoint(env, robot)
            else:
                retained['checkpoint'].restore()
                robot._gripper = retained['checkpoint'].gripper
                robot._initial_orientation = retained['checkpoint'].orientation
                result['rolled_back'] = True
            # Preserve failed-run sensors; the resumed-scene readings use a separate namespace.
            resume_path = run_path / 'retained'
            (resume_path / 'observations').mkdir(parents=True, exist_ok=True)
            resume_robot = RobotPrimitives(
                adapter.create_sensors(env), resume_path, event_queue, stop_event,
                step_action=lambda action: adapter.step_action(env, action),
                render_frame=lambda: adapter.render_frame(env), max_steps=max_control_steps,
                realtime=False, record_frames=False, sensor_namespace='retained/sensors',
                **sensor_options, **adapter.primitive_options())
            resume_robot._gripper = robot._gripper
            _snapshot(resume_robot, 'final')
            retained['checkpoint'].save(run_path / 'checkpoints' / 'retained.json')
            retained.update(env=env, adapter=adapter, options=env_options,
                            gripper=robot._gripper, orientation=robot._initial_orientation)
            result['scene_retained'] = True
        elif env is not None:
            if retained is not None:
                retained.clear()
            try:
                env.close()
            except Exception as exc:  # noqa: BLE001 - cleanup failure cannot masquerade as success
                _infra_failure(result, f"环境关闭异常: {exc}")
                _emit(event_queue, "error", f"环境关闭异常: {exc}", phase="cleanup")
        _emit(
            event_queue,
            "finished",
            {
                "succeeded": "任务成功",
                "failed": "任务执行失败",
                "infra_failed": "环境或记录服务异常",
                "cancelled": "运行已取消",
                "preview_ready": "预览已准备",
            }[result["status"]],
            phase="finished",
            data=result,
        )
