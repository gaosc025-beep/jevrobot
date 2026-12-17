"""Finish reset-time physics before publishing a waypoint scene to perception."""
from __future__ import annotations

from contextlib import nullcontext
import math

import numpy as np
from scipy.spatial.transform import Rotation

from cap_policy.runtime.runtime_support import CONTROL_HZ, _StopRequested, _check_stop, _emit, _write_json


def settle_waypoint_scene(robot, adapter, env):
    """Hold measured pose/fingers until consecutive fixed-view depth frames settle."""
    from jev_robot.waypoint_control import WaypointMotion
    from jev_robot.waypoint_sensor_motion import SensorJointMotion
    from jev_robot.waypoint_sensor_views import validate_capture

    block_steps = 2
    minimum_steps = max(10, adapter.settle_steps)
    maximum_steps = max(minimum_steps + CONTROL_HZ * 2, CONTROL_HZ * 3)
    required_stable_blocks = 3
    tolerance_m = .001
    prepare = getattr(adapter, 'scene_preparation', None)
    motion = SensorJointMotion(robot, adapter, env)
    state = motion.get_robot_state()
    start_steps = robot.control_steps
    target = state["eef_position"]
    orientation = Rotation.from_quat(state["eef_quaternion_xyzw"]).as_matrix()
    report = {"status": "settling", "source": "fixed_rgbd_and_encoders",
              "minimum_control_steps": minimum_steps, "maximum_control_steps": maximum_steps,
              "depth_tolerance_m": tolerance_m, "required_stable_blocks": required_stable_blocks,
              "control_steps_before": start_steps, "task_actions": False}
    if prepare is not None:
        report.update(source="fixed_rgbd_encoders_and_rigid_body_state", evaluation_paused=True)
    _emit(robot.event_queue, "scene_initialization", "等待环境物体沉降后再开始视觉感知",
          phase="initializing", data=dict(report))

    def depth_frame():
        _check_stop(robot.stop_event)
        frame = robot.read_camera()
        validate_capture(frame)
        depth = np.asarray(frame["depth_m"], dtype=float)
        if np.count_nonzero(np.isfinite(depth) & (depth > 0)) < 100:
            raise ValueError("Scene initialization requires valid fixed-camera depth")
        return depth.copy()

    try:
        with (prepare(env) if prepare is not None else nullcontext()) as rigid_stability:
            previous = depth_frame()
            stable_blocks = 0
            while robot.control_steps - start_steps < maximum_steps:
                _check_stop(robot.stop_event)
                steps = min(block_steps, maximum_steps - (robot.control_steps - start_steps))
                before_steps = robot.control_steps
                motion.execute(WaypointMotion("scene_initialization", "Hold loaded scene pose and fingers",
                                             target, orientation, None, steps / CONTROL_HZ))
                if robot.control_steps <= before_steps:
                    raise RuntimeError("Scene initialization hold did not advance physics")
                elapsed_steps = robot.control_steps - start_steps
                report.update(control_steps_after=robot.control_steps, control_steps=elapsed_steps,
                              actual_seconds=elapsed_steps / CONTROL_HZ)
                rigid = rigid_stability() if rigid_stability is not None else None
                if rigid is not None:
                    report["rigid_body_stability"] = rigid
                current = depth_frame()
                if current.shape != previous.shape:
                    raise ValueError("Fixed-camera depth dimensions changed during scene initialization")
                valid = np.isfinite(current) & (current > 0)
                before_valid = np.isfinite(previous) & (previous > 0)
                changed = valid ^ before_valid
                both = valid & before_valid
                changed[both] |= np.abs(current[both] - previous[both]) > tolerance_m
                changed_pixels = int(np.count_nonzero(changed))
                # A small bottle must not disappear inside a whole-frame median/quantile.
                allowed_pixels = max(4, math.ceil(current.size * .0001))
                stable = changed_pixels <= allowed_pixels and (rigid is None or rigid["stable"])
                stable_blocks = stable_blocks + 1 if stable else 0
                report.update(stable_blocks=stable_blocks, changed_depth_pixels=changed_pixels,
                              allowed_changed_depth_pixels=allowed_pixels)
                previous = current
                if elapsed_steps >= minimum_steps and stable_blocks >= required_stable_blocks:
                    report["status"] = "ready"
                    break
            else:
                raise RuntimeError("Scene did not settle before the initialization timeout; perception was not started")
    except _StopRequested as exc:
        report.update(status="cancelled", error=str(exc))
        raise
    except Exception as exc:
        report.update(status="failed", error=str(exc))
        raise
    finally:
        motion.close_self_filter()
        _write_json(robot.run_dir / "scene-initialization.json", report)
        _emit(robot.event_queue, "scene_initialization",
              "环境已稳定，可以开始视觉感知" if report["status"] == "ready" else "环境初始化未完成",
              phase="initializing", data=report)
    return report
