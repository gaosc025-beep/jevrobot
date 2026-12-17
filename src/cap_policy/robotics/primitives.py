"""Robot capabilities called by task programs, separate from simulation lifecycle.

RobotPrimitives contains the actual function implementations; PolicyRobot exposes
only task-independent sensor/control capabilities to trusted policy code.
observe() reads sensors only; object perception belongs to separate tools. No task order, environment creation or evaluator
belongs here. Device sensors and control/render callbacks are injected.
"""
from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from cap_policy.robotics.kinematics import PandaKinematics
from cap_policy.robotics.perception import CameraCalibration
from cap_policy.runtime.display_timing import display_work
from cap_policy.runtime.media import DISPLAY_JPEG_QUALITY
from cap_policy.runtime.runtime_support import (
    CONTROL_HZ,
    WORKSPACE_HIGH,
    WORKSPACE_LOW,
    _ActionTimeout,
    _bounded_steps,
    _check_stop,
    _emit,
    _jsonable,
    _MotionStalled,
    _StopRequested,
    _write_json,
)


class PolicyRobot:
    """Capability facade passed to policy code, containing documented control and sensor capabilities.

    No env, driver, run directory, task evaluator or raw observation is exposed.
    This interface limits ordinary policy inputs; it is not a Python sandbox
    against malicious introspection (programs must come from trusted local sources).

    Primitives are categorized as:
    - Action Primitives: cause physical changes or movements (move_to, rotate_to, open_gripper, close_gripper, hold)
    - Other Primitives: sensor reading and state observation without motion (get_robot_state, observe, read_camera, read_agentview_rgbd, read_wrist_rgbd)
    """

    # Action primitives: cause physical changes or movements
    _ACTION_PRIMITIVES = ("move_to", "rotate_to", "open_gripper", "close_gripper", "hold")

    # Other primitives: sensor reading and state observation
    _OTHER_PRIMITIVES = ("get_robot_state", "observe", "read_camera", "read_agentview_rgbd", "read_wrist_rgbd")

    __slots__ = _ACTION_PRIMITIVES + _OTHER_PRIMITIVES

    def __init__(self, primitives: Any):
        def capability(function: Any) -> Any:
            def call(*args: Any, **kwargs: Any) -> Any:
                return function(*args, **kwargs)

            return call

        for name in self.__slots__:
            if name in {'read_agentview_rgbd', 'read_wrist_rgbd'} and not hasattr(primitives, name):
                continue
            setattr(self, name, capability(getattr(primitives, name)))


class RobotPrimitives:
    """Trusted runtime; policy gets PolicyRobot instead of this object."""

    def __init__(
        self,
        sensors: Any,
        run_dir: Path,
        event_queue: Any,
        stop_event: Any,
        *,
        step_action: Callable[[np.ndarray], Any],
        render_frame: Callable[[], np.ndarray],
        max_steps: int | None,
        realtime: bool,
        kinematics: Any = None,
        camera_calibration: CameraCalibration | None = None,
        wrist_camera_model: Any = None,
        workspace_low: Any = WORKSPACE_LOW,
        workspace_high: Any = WORKSPACE_HIGH,
        record_frames: bool = True,
        video_writer: Any = None,
        observation_config: dict | None = None,
        capture_wrist_keyframes: bool = True,
        camera_capabilities: dict | None = None,
        source_run_id: str | None = None,
        sensor_namespace: str = "sensors",
    ):
        from scipy.spatial.transform import Rotation

        self._sensors = sensors
        self._step_action = step_action
        self._render_frame = render_frame
        self._kinematics = kinematics if kinematics is not None else PandaKinematics()
        self._camera_calibration = camera_calibration or CameraCalibration.load_default("agentview")
        self.workspace_low = np.asarray(workspace_low, dtype=float)
        self.workspace_high = np.asarray(workspace_high, dtype=float)
        self.run_dir = run_dir
        self.event_queue = event_queue
        self.stop_event = stop_event
        self.max_steps = max_steps
        self.realtime = realtime
        self.record_frames = record_frames
        self.video_writer = video_writer
        self._last_keyframe_step = -1
        self._last_frame_rgb = None
        self._motion_id = 0
        self.control_steps = 0
        self.frame_index = -1
        self._last_render_step = -1
        self._gripper = -1.0
        self._rotation = Rotation
        self._initial_orientation = self._pose()[1]
        self._clock_origin = time.monotonic()
        self._camera_step = -1
        self._camera_reading: tuple[np.ndarray, np.ndarray, dict[str, str]] | None = None
        from cap_policy.robotics.observation import observation_config as normalize_config
        from cap_policy.robotics.observation import wrist_supported
        self._observation_config = normalize_config(observation_config)
        self._capture_wrist_keyframes = capture_wrist_keyframes
        self._wrist_supported = wrist_supported(camera_capabilities)
        self._source_run_id = source_run_id or run_dir.name
        self._sensor_namespace = sensor_namespace
        self._wrist_step = -1
        self._wrist_reading = None
        self._wrist_depth_reading = None
        self._wrist_camera_model = wrist_camera_model

    def _pose(self) -> tuple[np.ndarray, np.ndarray]:
        return self._kinematics.forward(self._sensors.read_encoders()["joint_positions"])

    def get_robot_state(self) -> dict[str, Any]:
        """Basic state capability: encoder feedback plus fixed robot kinematics."""
        encoders = self._sensors.read_encoders()
        position, rotation = self._kinematics.forward(encoders["joint_positions"])
        return _jsonable(
            {
                "control_steps": self.control_steps,
                **encoders,
                "eef_position": position,
                "eef_quaternion_xyzw": self._rotation.from_matrix(rotation).as_quat(),
                "gripper_command": "closed" if self._gripper > 0 else "open",
                "robot_state_source": "joint_encoders_and_fixed_robot_kinematics",
                "coordinate_frame": "calibrated_world",
                "motion_limits": {"workspace_low": getattr(self, "workspace_low", None),
                                  "workspace_high": getattr(self, "workspace_high", None),
                                  "source": "configured_runtime_bounds_not_collision_guarantee"},
            }
        )

    def _capture_sensor_evidence(self) -> tuple[np.ndarray, np.ndarray, dict[str, str]]:
        if self._camera_step == self.control_steps and self._camera_reading is not None:
            return self._camera_reading
        from PIL import Image

        rgb, depth = self._sensors.read_rgbd(self._camera_calibration)
        directory = self.run_dir / "sensors"
        directory.mkdir(parents=True, exist_ok=True)
        prefix = f"{self.control_steps:06d}"
        rgb_path = directory / f"{prefix}_rgb.jpg"
        depth_path = directory / f"{prefix}_depth_m.npy"
        preview_path = directory / f"{prefix}_depth.jpg"
        calibration_path = directory / "camera_calibration.json"
        Image.fromarray(rgb).save(rgb_path, quality=92)
        np.save(depth_path, depth.astype(np.float32), allow_pickle=False)
        finite = np.isfinite(depth) & (depth > 0)
        preview = np.zeros_like(depth, dtype=np.uint8)
        if finite.any():
            near, far = np.percentile(depth[finite], [2, 98])
            preview[finite] = np.clip(
                (far - depth[finite]) / max(float(far - near), 1e-6) * 255, 0, 255
            ).astype(np.uint8)
        Image.fromarray(preview).save(preview_path, quality=88)
        if not calibration_path.exists():
            _write_json(calibration_path, self._camera_calibration.to_dict())
        refs = {
            "name": self._camera_calibration.name,
            "rgb_ref": rgb_path.relative_to(self.run_dir).as_posix(),
            "depth_ref": depth_path.relative_to(self.run_dir).as_posix(),
            "depth_preview_ref": preview_path.relative_to(self.run_dir).as_posix(),
            "calibration_ref": calibration_path.relative_to(self.run_dir).as_posix(),
        }
        self._camera_step = self.control_steps
        self._camera_reading = (rgb, depth, refs)
        return self._camera_reading

    def _clear_sensor_cache(self):
        self._camera_step = self._wrist_step = -1
        self._camera_reading = self._wrist_reading = None
        self._wrist_depth_reading = None

    def _capture_wrist_evidence(self):
        import hashlib
        import uuid

        from PIL import Image

        from cap_policy.robotics.observation import WRIST_SENSOR, WRIST_SIZE, CameraSensorError

        _check_stop(self.stop_event)
        if not self._observation_config["wrist_rgb_enabled"]:
            raise CameraSensorError("camera_disabled", "Wrist RGB is disabled for this experiment.")
        if not self._wrist_supported:
            raise CameraSensorError("camera_unsupported", "This environment does not support wrist RGB.")
        if self._wrist_step == self.control_steps and self._wrist_reading is not None:
            return self._wrist_reading
        temporary = None
        try:
            depth = calibration = None
            depth_error = None
            if self._wrist_camera_model is not None:
                try:
                    calibration = self._wrist_camera_model.at_pose(*self._pose())
                    rgb, depth = self._sensors.read_rgbd(calibration)
                except _StopRequested:
                    raise
                except Exception:  # noqa: BLE001 - Optional depth must not discard valid RGB.
                    depth_error = "Wrist RGB-D capture failed; only RGB is available."
                    rgb = self._sensors.read_wrist_rgb()
            else:
                rgb = self._sensors.read_wrist_rgb()
            if (not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8
                    or rgb.shape != (WRIST_SIZE, WRIST_SIZE, 3)):
                raise ValueError("Invalid wrist RGB shape or dtype")
            _check_stop(self.stop_event)
            directory = self.run_dir / "sensors"
            directory.mkdir(parents=True, exist_ok=True)
            path = directory / f"{self.control_steps:06d}_wrist_rgb.jpg"
            temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
            Image.fromarray(rgb).save(temporary, format="JPEG", quality=92)
            with Image.open(temporary) as image:
                image.verify()
            sha256 = hashlib.sha256(temporary.read_bytes()).hexdigest()
            _check_stop(self.stop_event)
            temporary.replace(path)
            refs = {"status": "available", "name": "wrist", "sensor_name": WRIST_SENSOR,
                    "width": WRIST_SIZE, "height": WRIST_SIZE, "control_steps": self.control_steps,
                    "source_run_id": self._source_run_id, "sensor_namespace": self._sensor_namespace,
                    "rgb_ref": path.relative_to(self.run_dir).as_posix(), "sha256": sha256}
            self._wrist_depth_reading = None
            if depth is not None:
                try:
                    refs.update(self._save_wrist_depth(depth, calibration))
                    self._wrist_depth_reading = (depth.copy(), calibration.to_dict())
                except _StopRequested:
                    raise
                except Exception:  # noqa: BLE001 - Optional depth must not discard valid RGB.
                    depth_error = "Wrist depth capture or save failed validation."
            if depth_error:
                refs['depth_status'] = 'unavailable'
                refs['depth_reason'] = depth_error
            self._wrist_step = self.control_steps
            self._wrist_reading = (rgb.copy(), refs)
            return self._wrist_reading
        except _StopRequested:
            raise
        except Exception as exc:
            raise CameraSensorError("camera_read_failed", "Wrist RGB capture or save failed.") from exc
        finally:
            if temporary is not None:
                try:
                    temporary.unlink(missing_ok=True)
                except OSError:
                    pass  # Best-effort temporary cleanup must not mask cancellation.

    def _save_wrist_depth(self, depth, calibration):
        import hashlib
        import uuid

        from PIL import Image

        from cap_policy.robotics.observation import WRIST_SIZE

        if (not isinstance(depth, np.ndarray) or depth.shape != (WRIST_SIZE, WRIST_SIZE)
                or depth.dtype.kind != 'f' or np.isinf(depth).any()
                or not (np.isfinite(depth) & (depth > 0)).any()
                or (np.isfinite(depth) & (depth <= 0)).any()):
            raise ValueError('Invalid wrist metric depth')
        finite = np.isfinite(depth)
        near, far = np.percentile(depth[finite], [2, 98])
        preview = np.zeros(depth.shape, dtype=np.uint8)
        preview[finite] = np.clip((far - depth[finite]) / max(float(far - near), 1e-6) * 255,
                                  0, 255).astype(np.uint8)
        directory = self.run_dir / 'sensors'
        prefix = f'{self.control_steps:06d}_wrist'
        records = [('depth_preview', directory / f'{prefix}_depth.jpg'),
                   ('depth', directory / f'{prefix}_depth_m.npy'),
                   ('calibration', directory / f'{prefix}_calibration.json')]
        temporary = []
        refs = {'depth_status': 'available'}
        try:
            for kind, path in records:
                _check_stop(self.stop_event)
                temp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
                temporary.append((temp, path))
                if kind == 'depth_preview':
                    Image.fromarray(preview).save(temp, format='JPEG', quality=88)
                elif kind == 'depth':
                    with temp.open('wb') as stream:
                        np.save(stream, depth.astype(np.float32), allow_pickle=False)
                else:
                    _write_json(temp, {'control_steps': self.control_steps,
                                       'source_run_id': self._source_run_id,
                                       'sensor_namespace': self._sensor_namespace,
                                       'pose_source': 'joint_encoders_and_fixed_eye_in_hand_mount',
                                       'calibration': calibration.to_dict()})
                refs[kind + '_ref'] = path.relative_to(self.run_dir).as_posix()
                refs[kind + '_sha256'] = hashlib.sha256(temp.read_bytes()).hexdigest()
            _check_stop(self.stop_event)
            for temp, path in temporary:
                temp.replace(path)
            return refs
        finally:
            for temp, _ in temporary:
                try:
                    temp.unlink(missing_ok=True)
                except OSError:
                    pass

    def _capture_additional_cameras(self):
        from cap_policy.robotics.observation import WRIST_SENSOR, WRIST_SIZE, CameraSensorError
        if (not getattr(self, "_observation_config", {}).get("wrist_rgb_enabled", False)
                or not self._wrist_supported):
            return {}
        try:
            _, refs = self._capture_wrist_evidence()
            return {"wrist": dict(refs)}
        except CameraSensorError as exc:
            entry = {"status": "unavailable", "name": "wrist", "sensor_name": WRIST_SENSOR,
                     "width": WRIST_SIZE, "height": WRIST_SIZE, "control_steps": self.control_steps,
                     "source_run_id": self._source_run_id, "sensor_namespace": self._sensor_namespace,
                     "error": {"code": exc.code, "message": "Wrist RGB capture or save failed."}}
            _emit(self.event_queue, "wrist_camera_unavailable", "腕部 RGB 不可用，保留固定相机证据",
                  phase="observation", data=entry)
            return {"wrist": entry}

    def read_camera(self, camera=None) -> dict[str, Any]:
        """Default fixed RGB-D, or enabled calibrated eye-in-hand RGB-D."""
        if camera == "wrist":
            rgb, refs = self._capture_wrist_evidence()
            result = {"rgb": rgb.copy(), "width": refs["width"], "height": refs["height"],
                      "control_steps": refs["control_steps"], "camera": dict(refs)}
            if self._wrist_depth_reading is not None:
                import copy
                depth, calibration = self._wrist_depth_reading
                result.update(depth_m=depth.copy(), calibration=copy.deepcopy(calibration))
            return result
        if camera is not None:
            raise ValueError("camera must be None or 'wrist'")
        rgb, depth, refs = self._capture_sensor_evidence()
        return {"rgb": rgb.copy(), "depth_m": depth.copy(),
                "calibration": self._camera_calibration.to_dict(), "camera": dict(refs)}

    def read_agentview_rgbd(self) -> dict[str, Any]:
        """Read aligned fixed RGB, metric depth and calibration."""
        return self.read_camera()

    def read_wrist_rgbd(self) -> dict[str, Any]:
        """Read aligned wrist RGB-D and same-tick dynamic calibration; no RGB-only fallback."""
        frame = self.read_camera(camera='wrist')
        if 'depth_m' not in frame or 'calibration' not in frame:
            raise RuntimeError('Calibrated wrist RGB-D is unavailable.')
        return frame

    def observe(self) -> dict[str, Any]:
        """Read RGB-D and proprioception without recognizing or locating objects.

        The contract is identical across tasks and environments. Arrays are
        copies; logging stores evidence references rather than pixel arrays.
        """
        state = self.get_robot_state()
        frame = self.read_camera()
        _emit(self.event_queue, "observation", "读取 RGB-D 与机器人本体状态",
              phase="observation", data={**state, "camera": frame["camera"]})
        return {**state, **frame}

    def _action(self, target: np.ndarray) -> np.ndarray:
        current = self._pose()[0]
        # OSC maps [-1,1] to +/-5 cm. Limit each commanded increment to 2 cm:
        # a 5 cm descent drove Panda toward joint-4's straight-arm limit in
        # the reproduced LIBERO approach, despite a reachable target pose.
        translation = np.clip(target - current, -0.02, 0.02) / 0.05
        rotation_error = self._initial_orientation @ self._pose()[1].T
        # Correct orientation drift instead of assuming zero rotation delta
        # keeps the initial orientation forever. OSC input is world-frame.
        rotation = np.clip(self._rotation.from_matrix(rotation_error).as_rotvec() / 0.5, -1, 1)
        return np.r_[translation, rotation, self._gripper]

    def read_display_camera(self) -> dict:
        """Local display only; do not replace the cached calibrated policy capture."""
        reader = getattr(self._sensors, "read_display_rgb", None)
        if reader is None:
            return self.read_camera()
        calibration = self._camera_calibration
        rgb = reader(calibration)
        height, width = rgb.shape[:2]
        intrinsics = calibration.intrinsics.copy()
        intrinsics[0] *= width / calibration.width
        intrinsics[1] *= height / calibration.height
        display_calibration = replace(calibration, width=width, height=height, intrinsics=intrinsics)
        return {"rgb": rgb, "calibration": display_calibration.to_dict()}

    @display_work()
    def _render(self, *, force: bool = False) -> None:
        if not getattr(self, 'record_frames', False):
            return
        if self.control_steps == self._last_render_step and (
                not force or self._last_keyframe_step == self.control_steps):
            return
        from PIL import Image

        if self.control_steps != self._last_render_step:
            # MuJoCo returns bottom-up RGB; standard display images are top-down.
            frame = np.ascontiguousarray(np.asarray(self._render_frame(), dtype=np.uint8)[::-1])
            self._last_frame_rgb = frame
            self.frame_index += 1
            self._last_render_step = self.control_steps
            if self.video_writer is not None:
                self.video_writer.add(frame)
        else:
            frame = self._last_frame_rgb
        # Save one live/evidence candidate per second, plus exact snapshot/action boundaries.
        if self.video_writer is not None and not force and self.control_steps % CONTROL_HZ:
            return
        if self._last_keyframe_step == self.control_steps:
            return
        self._last_keyframe_step = self.control_steps
        path = self.run_dir / "keyframes" / f"{self.frame_index:06d}.jpg"
        Image.fromarray(frame).save(path, format="JPEG", quality=DISPLAY_JPEG_QUALITY, subsampling=0)
        _emit(
            self.event_queue,
            "frame",
            f"保存画面 {self.frame_index}",
            phase="frame",
            frame_path=path.relative_to(self.run_dir).as_posix(),
            frame_index=self.frame_index,
            data={
                "control_steps": self.control_steps,
                "width": frame.shape[1],
                "height": frame.shape[0],
                "sim_time_s": self.control_steps / CONTROL_HZ,
                "fps": CONTROL_HZ,
                "additional_cameras": self._capture_additional_cameras() if (
                    force or self._capture_wrist_keyframes or self._wrist_step == self.control_steps) else {},
            },
        )

    def _step(self, action: np.ndarray) -> None:
        _check_stop(self.stop_event)
        if self.max_steps is not None and self.control_steps >= self.max_steps:
            raise _ActionTimeout(f"超过最大控制步数 {self.max_steps}")
        self._step_action(np.asarray(action, dtype=np.float64))
        self.control_steps += 1
        self._render()
        if self.realtime:
            remaining = self._clock_origin + self.control_steps / CONTROL_HZ - time.monotonic()
            if remaining > 0:
                # Event.wait makes even the pacing interval cancellable.
                self.stop_event.wait(remaining)
        _check_stop(self.stop_event)

    def _boundary_state(self) -> dict:
        """Best-effort encoder evidence must never replace an action exception."""
        try:
            return {"control_steps": self.control_steps, "robot_state": self.get_robot_state()}
        except Exception:  # noqa: BLE001 - leave missing evidence explicit
            return {"control_steps": self.control_steps}

    def _primitive(self, name: str, fn: Any, *args: Any) -> None:
        _check_stop(self.stop_event)
        _emit(
            self.event_queue,
            "primitive_start",
            f"开始 {name}",
            phase="primitive",
            data={"name": name, **self._boundary_state()},
        )
        try:
            fn(*args)
        except Exception as exc:
            self._render(force=True)
            _emit(
                self.event_queue,
                "primitive_end",
                f"{name} 中断: {exc}",
                phase="primitive",
                data={
                    "name": name,
                    "status": "cancelled" if isinstance(exc, _StopRequested) else "failed",
                    "error": str(exc),
                    **self._boundary_state(),
                },
            )
            raise
        self._render(force=True)
        _emit(
            self.event_queue,
            "primitive_end",
            f"完成 {name}",
            phase="primitive",
            data={"name": name, "status": "succeeded", **self._boundary_state()},
        )

    def _hold_physics(self, steps: int) -> None:
        target = self._pose()[0]
        for _ in range(steps):
            self._step(self._action(target))

    def _set_gripper(self, command: float, steps: int) -> None:
        self._gripper = command
        self._hold_physics(steps)

    def open_gripper(self, *, steps: int = 20) -> None:
        """Open the fingers for bounded control steps while holding the tool pose."""
        self._primitive("open_gripper", self._set_gripper, -1.0, _bounded_steps(steps, "steps"))

    def close_gripper(self, *, steps: int = 30) -> None:
        """Close the fingers; completion is not evidence of a successful grasp."""
        self._primitive("close_gripper", self._set_gripper, 1.0, _bounded_steps(steps, "steps"))

    def move_to(self, position: Any, *, tolerance: float = 0.008, max_steps: int | None = None,
                quaternion_xyzw: Any = None, orientation_tolerance: float = 0.08) -> None:
        """Translate while preserving the commanded orientation.

        Quaternion arguments remain accepted for historical programs. New policy
        code sets orientation separately with rotate_to. Legacy max_steps is ignored;
        run-wide cancellation and control budgets still apply through _step.
        """
        self._move_to(position, tolerance=tolerance, quaternion_xyzw=quaternion_xyzw,
                      orientation_tolerance=orientation_tolerance, primitive_name='move_to')

    def rotate_to(self, quaternion_xyzw: Any, *, orientation_tolerance: float = 0.08,
                  position_tolerance: float = 0.008) -> None:
        """Set an absolute world orientation while holding the measured EEF position."""
        if quaternion_xyzw is None:
            raise ValueError('quaternion_xyzw must be a valid quaternion [x,y,z,w]')
        position = np.asarray(self._pose()[0], dtype=np.float64).copy()
        self._move_to(position, tolerance=position_tolerance, quaternion_xyzw=quaternion_xyzw,
                      orientation_tolerance=orientation_tolerance, primitive_name='rotate_to')

    def _move_to(self, position: Any, *, tolerance: float, quaternion_xyzw: Any,
                 orientation_tolerance: float, primitive_name: str) -> None:
        target = np.asarray(position, dtype=np.float64)
        if target.shape != (3,) or not np.isfinite(target).all():
            raise ValueError("position 必须是 3 个有限数值组成的 [x, y, z]")
        if not np.isfinite(tolerance) or not 0.001 <= tolerance <= 0.03:
            raise ValueError("tolerance 必须在 0.001–0.03 米之间")
        orient = quaternion_xyzw is not None
        if orient:
            q = np.asarray(quaternion_xyzw, dtype=np.float64)
            if q.shape != (4,) or not np.isfinite(q).all() or np.linalg.norm(q) < 1e-8:
                raise ValueError('quaternion_xyzw 必须是有效的四元数 [x,y,z,w]')
            if not np.isfinite(orientation_tolerance) or not 0.01 <= orientation_tolerance <= 0.3:
                raise ValueError('orientation_tolerance 必须在 0.01–0.3 弧度之间')
            desired_orientation = self._rotation.from_quat(q / np.linalg.norm(q)).as_matrix()

        self._motion_id = getattr(self, '_motion_id', 0) + 1

        def feedback(current, error, move_steps, angle):
            data = {'move_id': self._motion_id, 'primitive': primitive_name, 'target': target.tolist(),
                    'eef_position': current.tolist(), 'distance_m': error,
                    'tolerance_m': tolerance, 'move_steps': move_steps,
                    'control_steps': self.control_steps}
            if orient:
                data.update(orientation_error_rad=angle,
                            orientation_tolerance_rad=orientation_tolerance,
                            target_quaternion_xyzw=(q / np.linalg.norm(q)).tolist())
            if hasattr(self, '_sensors'):
                joints = np.asarray(self._sensors.read_encoders()['joint_positions'])
                data['joint_positions'] = joints.tolist()
                limits = getattr(self._kinematics, 'joint_limits', np.empty((0, 2)))
                if limits.shape == (7, 2):
                    margins = np.minimum(joints - limits[:, 0], limits[:, 1] - joints)
                    data['near_joint_limits'] = [
                        {'joint': i + 1, 'position_rad': float(joints[i]),
                         'limits_rad': limits[i].tolist(), 'margin_rad': float(margins[i])}
                        for i in range(7) if margins[i] < 0.01]
            if hasattr(self, 'run_dir'):
                with (self.run_dir / 'motion.jsonl').open('a', encoding='utf-8') as stream:
                    stream.write(json.dumps(data, allow_nan=False) + '\n')
            return data

        def move() -> None:
            if orient:
                self._initial_orientation = desired_orientation
            window_start_error = None
            window_steps = 0
            move_steps = 0
            while True:
                current = self._pose()[0]
                error = float(np.linalg.norm(target - current))
                angle = (float(np.linalg.norm(self._rotation.from_matrix(
                    desired_orientation @ self._pose()[1].T).as_rotvec())) if orient else 0.)
                progress_error = error + (0.1 * angle if orient else 0.)
                data = feedback(current, error, move_steps, angle)
                if move_steps % 20 == 0:
                    _emit(self.event_queue, 'motion_progress',
                          f'{primitive_name}：误差 {error * 1000:.1f} mm / 容差 {tolerance * 1000:.1f} mm',
                          phase='primitive', data=data)
                if error <= tolerance and (not orient or angle <= orientation_tolerance):
                    return
                if window_start_error is None:
                    window_start_error = progress_error
                if window_steps >= 200:
                    # This checks encoder/FK feedback, not proximity to the object.
                    # It does not impose a fixed duration on a moving arm.
                    if window_start_error - progress_error < 0.001:
                        message = (f"{primitive_name} 未收敛：目标 {target.tolist()}，"
                                   f"末端 {current.tolist()}，距离 {error:.4f} 米，"
                                   f"容差 {tolerance:.4f} 米；最近 {window_steps} 控制步"
                                   "进展小于 0.001 米")
                        if data.get('near_joint_limits'):
                            message += '；关节接近限位：' + ', '.join(
                                str(item['joint']) for item in data['near_joint_limits'])
                        if orient:
                            message += f'；朝向误差 {angle:.4f} 弧度'
                        _emit(self.event_queue, "motion_stalled", message,
                              phase="primitive", data=data)
                        raise _MotionStalled(message)
                    window_start_error = progress_error
                    window_steps = 0
                self._step(self._action(target))
                window_steps += 1
                move_steps += 1

        self._primitive(primitive_name, move)

    def hold(self, *, steps: int = 30) -> None:
        """Continue physics and hold the current pose/gripper command for bounded steps."""
        self._primitive("hold", self._hold_physics, _bounded_steps(steps, "steps"))
