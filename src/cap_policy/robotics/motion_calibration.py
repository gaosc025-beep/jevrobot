"""Pre-task commissioning check using encoder/FK feedback, never object truth.

This verifies the existing controller contract and local XYZ motion. It does not
fit new camera calibration, tune gains, or certify the whole workspace.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from cap_policy.runtime.runtime_support import _check_stop, _emit, _StopRequested, _write_json


class MotionCalibrationError(RuntimeError):
    """Preflight failed; no task program may be started."""


def preflight_move_to(adapter, env, controller_config, run_dir, event_queue, stop_event,
                      *, robot_factory=None, calibrator=None, context=None):
    """Check a fresh, empty-gripper scene with a separate budget, then reset it.

    Call before each episode, before creating its recorder or restoring a held
    object checkpoint. A failure (including reset failure) blocks task execution.
    """
    from cap_policy.robotics.primitives import RobotPrimitives

    path = Path(run_dir) / 'calibration' / 'report.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    if event_queue is None:
        class CalibrationEvents:
            def put(self, event):
                with (path.parent / 'events.jsonl').open('a') as file:
                    file.write(json.dumps(event, ensure_ascii=False) + '\n')
        event_queue = CalibrationEvents()
    report = {'status': 'checking', 'kind': 'local_motion_validation',
              'report_ref': 'calibration/report.json', 'initial_scene_restored': False}
    _write_json(path, {**report, 'context': context or {}})
    try:
        _check_stop(stop_event)
        robot = (robot_factory or RobotPrimitives)(
            adapter.create_sensors(env), path.parent, event_queue, stop_event,
            step_action=lambda action: adapter.step_action(env, action),
            render_frame=lambda: adapter.render_frame(env), max_steps=600,
            realtime=False, record_frames=False, **adapter.primitive_options())
        robot._hold_physics(adapter.settle_steps)
        report = (calibrator or calibrate_move_to)(robot, controller_config)
        if report.get('status') != 'passed':
            raise MotionCalibrationError('任务前运动对齐检查未通过')
        _check_stop(stop_event)
        # No task actions, recording, or episode time may inherit probe motion.
        adapter.reset(env)
        report['initial_scene_restored'] = True
        return report
    except BaseException as exc:
        # calibrate_move_to streams target/error evidence before raising.
        report = json.loads(path.read_text())
        report.update(status='cancelled' if isinstance(exc, _StopRequested) else 'failed',
                      initial_scene_restored=False, error=str(exc))
        if isinstance(exc, (_StopRequested, KeyboardInterrupt, SystemExit)):
            raise
        _emit(event_queue, 'calibration_failed', f'任务前对齐检查失败，任务未执行：{exc}',
              phase='calibration', data=report)
        raise MotionCalibrationError(str(exc)) from exc
    finally:
        report['context'] = context or {}
        _write_json(path, report)


def controller_contract(controller_config: dict) -> dict:
    arm = controller_config['body_parts']['right']
    expected = {'type': 'OSC_POSE', 'input_ref_frame': 'world',
                'input_type': 'delta', 'impedance_mode': 'fixed'}
    for key, value in expected.items():
        if arm.get(key) != value:
            raise MotionCalibrationError(f'move_to 控制接口不匹配：{key}={arm.get(key)!r}，要求 {value!r}')
    for key, value in {'input_max': np.ones(6), 'input_min': -np.ones(6),
                       'output_max': np.array([.05, .05, .05, .5, .5, .5]),
                       'output_min': -np.array([.05, .05, .05, .5, .5, .5])}.items():
        if not np.allclose(np.asarray(arm.get(key, [])), value):
            raise MotionCalibrationError(f'move_to 动作缩放不匹配：{key}')
    return {key: arm[key] for key in (*expected, 'input_max', 'input_min', 'output_max', 'output_min')}


def calibrate_move_to(robot, controller_config: dict) -> dict:
    """Move in a small commissioning region and verify a return to start.

    Intended only for a freshly initialized, empty-gripper simulation. The
    caller resets the environment afterwards to preserve the task's initial
    scene, and uses a separate control-step budget for this check.
    """
    root = robot.run_dir
    root.mkdir(parents=True, exist_ok=True)
    report = {'status': 'checking', 'kind': 'local_motion_validation',
              'tolerance_m': .004, 'command_increment_limit_m_per_axis': .02,
              'tests': [], 'policy_visible': False,
              'scope': 'Initial-pose neighborhood only; not global reachability or collision clearance.',
              'report_ref': 'calibration/report.json'}
    path = root / 'report.json'
    _write_json(path, report)
    _emit(robot.event_queue, 'calibration_start', '任务前 move_to 校准检查开始；尚未执行任务代码',
          phase='calibration', data={'report_ref': report['report_ref']})
    try:
        report['controller_contract'] = controller_contract(controller_config)
        start = np.asarray(robot.get_robot_state()['eef_position'], dtype=float)
        if start.shape != (3,) or not np.isfinite(start).all():
            raise MotionCalibrationError('末端编码器反馈无效')
        report['start_position'] = start.tolist()
        raised = start + [0, 0, .03]
        targets = [('z_up', raised), ('x_plus', raised + [.02, 0, 0]),
                   ('x_minus', raised - [.02, 0, 0]), ('x_return', raised),
                   ('y_plus', raised + [0, .02, 0]), ('y_minus', raised - [0, .02, 0]),
                   ('y_return', raised), ('z_return', start)]
        for name, target in targets:
            test = {'name': name, 'target': target.tolist(), 'status': 'running',
                    'control_steps_before': robot.control_steps}
            report['tests'].append(test)
            _write_json(path, report)
            _emit(robot.event_queue, 'calibration_progress', f'move_to 校准：{name}',
                  phase='calibration', data=test)
            try:
                robot.move_to(target, tolerance=report['tolerance_m'])
                actual = np.asarray(robot.get_robot_state()['eef_position'])
                distance = float(np.linalg.norm(target - actual))
                test.update(actual=actual.tolist(), distance_m=distance,
                            control_steps_after=robot.control_steps)
                if not np.isfinite(distance) or distance > report['tolerance_m']:
                    raise MotionCalibrationError('move_to 返回后仍未达到校准容差')
                test['status'] = 'passed'
            except Exception as exc:
                test.update(status='failed', error=str(exc))
                raise
            _write_json(path, report)
        report.update(status='passed', control_steps=robot.control_steps,
                      max_error_m=max(t['distance_m'] for t in report['tests']))
        _emit(robot.event_queue, 'calibration_passed',
              'move_to 局部校准检查通过；将恢复初始场景后执行任务',
              phase='calibration', data=report)
        return report
    except _StopRequested:
        report.update(status='cancelled', error='用户取消了校准检查')
        raise
    except Exception as exc:
        report.update(status='failed', error=str(exc), control_steps=robot.control_steps)
        _emit(robot.event_queue, 'calibration_failed', f'move_to 校准未通过：{exc}；任务未执行',
              phase='calibration', data=report)
        raise MotionCalibrationError(str(exc)) from exc
    finally:
        _write_json(path, report)
