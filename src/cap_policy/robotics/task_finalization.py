"""Release and park the robot after the complete task, using physical actions."""
from __future__ import annotations

import numpy as np

from cap_policy.runtime.runtime_support import _check_stop, _emit, _StopRequested, _write_json

FINALIZATION_MAX_STEPS = 600


class TaskFinalizationError(RuntimeError):
    def __init__(self, report):
        super().__init__('任务收尾失败：' + report['error'])
        self.report = report


def finalize_task(robot, home_state, *, step_action=None):
    """Keep task scoring separate; append cancellable cleanup to the same recording."""
    start = robot.control_steps
    budget, action = robot.max_steps, robot._step_action
    report = {'status': 'running', 'control_steps_before': start,
              'max_steps': FINALIZATION_MAX_STEPS}
    try:
        _check_stop(robot.stop_event)
        position = np.asarray(home_state['eef_position'], dtype=float)
        quaternion = np.asarray(home_state['eef_quaternion_xyzw'], dtype=float)
        if (position.shape != (3,) or not np.isfinite(position).all() or
                quaternion.shape != (4,) or not np.isfinite(quaternion).all() or
                np.linalg.norm(quaternion) < 1e-8):
            raise ValueError('缺少有效的任务初始末端位姿。')
        quaternion = quaternion / np.linalg.norm(quaternion)
        report.update(home_position=position.tolist(), home_quaternion_xyzw=quaternion.tolist())
        _emit(robot.event_queue, 'task_finalization_start', '完整任务执行完成，松开夹爪并复位机械臂',
              phase='cleanup', data=report.copy())
        # Cleanup has its own bounded budget; generated code cannot consume it.
        robot.max_steps = start + FINALIZATION_MAX_STEPS
        if step_action is not None:
            robot._step_action = step_action
        robot.open_gripper()
        current, orientation = robot._pose()
        retreat = np.array(current, dtype=float, copy=True)
        retreat[2] = max(retreat[2], position[2]) + .05
        robot.move_to(retreat, quaternion_xyzw=robot._rotation.from_matrix(orientation).as_quat())
        above_home = position.copy()
        above_home[2] = retreat[2]
        robot.move_to(above_home, quaternion_xyzw=quaternion)
        robot.move_to(position, quaternion_xyzw=quaternion)
        robot.hold(steps=10)
        report.update(status='completed', robot_state=robot.get_robot_state(),
                      control_steps_after=robot.control_steps)
        _emit(robot.event_queue, 'task_finalization_complete', '夹爪已松开，机械臂已返回初始位姿',
              phase='cleanup', data=report.copy())
        return report
    except _StopRequested:
        report.update(status='cancelled')
        raise
    except Exception as exc:
        report.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        raise TaskFinalizationError(report) from exc
    finally:
        robot.max_steps, robot._step_action = budget, action
        report['control_steps_after'] = robot.control_steps
        _write_json(robot.run_dir / 'finalization' / 'report.json', report)
