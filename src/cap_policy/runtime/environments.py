"""Registered simulation adapters: setup, sensor transport and independent scoring.

These configure a world and goals, never a robot task program. Currently only
Panda in the robosuite Lift tabletop scene is calibrated and supported.
"""
from __future__ import annotations

import os
from typing import Any

import numpy as np

from cap_policy.robotics.perception import CameraCalibration, normalized_depth_to_meters
from cap_policy.runtime.media import DISPLAY_FRAME_SIZE
from cap_policy.runtime.runtime_support import CONTROL_HZ, _jsonable


class SensorDriver:
    """Allowlisted simulated device readings; no scene observation dictionary.

    Only this trusted device adapter owns the simulator. Reading qpos/qvel at
    robot joint indexes models encoder access; the whole arrays are never read.
    RGB and depth are camera pixels, not segmentation or object coordinates.
    """

    def __init__(self, env: Any):
        self.__env = env
        robot = env.robots[0]
        self.__joint_positions = tuple(robot._ref_joint_pos_indexes)
        self.__joint_velocities = tuple(robot._ref_joint_vel_indexes)
        self.__gripper_positions = tuple(robot._ref_gripper_joint_pos_indexes["right"])
        self.__gripper_velocities = tuple(robot._ref_gripper_joint_vel_indexes["right"])

    def read_encoders(self) -> dict[str, np.ndarray]:
        data = self.__env.sim.data
        return {
            "joint_positions": np.array([data.qpos[i] for i in self.__joint_positions]),
            "joint_velocities": np.array([data.qvel[i] for i in self.__joint_velocities]),
            "gripper_positions": np.array([data.qpos[i] for i in self.__gripper_positions]),
            "gripper_velocities": np.array([data.qvel[i] for i in self.__gripper_velocities]),
        }

    def read_wrist_rgb(self) -> np.ndarray:
        """Optional RGB sensor; the adapter/runtime controls access to this view."""
        from cap_policy.robotics.observation import WRIST_SENSOR, WRIST_SIZE
        rgb = self.__env.sim.render(width=WRIST_SIZE, height=WRIST_SIZE,
                                   camera_name=WRIST_SENSOR)
        return np.asarray(rgb, dtype=np.uint8)[::-1].copy()

    def read_rgbd(self, calibration: CameraCalibration) -> tuple[np.ndarray, np.ndarray]:
        rgb, depth = self.__env.sim.render(
            width=calibration.width,
            height=calibration.height,
            camera_name=calibration.name,
            depth=True,
        )
        return (
            np.asarray(rgb, dtype=np.uint8)[::-1].copy(),
            normalized_depth_to_meters(np.asarray(depth)[::-1], calibration),
        )

    def read_display_rgb(self, calibration: CameraCalibration) -> np.ndarray:
        """Render the calibrated view at display resolution, without changing RGB-D input."""
        scale = max(1.0, DISPLAY_FRAME_SIZE / max(calibration.width, calibration.height))
        rgb = self.__env.sim.render(
            width=round(calibration.width * scale), height=round(calibration.height * scale),
            camera_name=calibration.name,
        )
        return np.ascontiguousarray(np.asarray(rgb, dtype=np.uint8)[::-1])


def make_panda_tabletop(seed: int, max_steps: int, backend: str) -> tuple[Any, dict[str, Any]]:
    # This worker is the sole owner of its GL context. Honor an explicit
    # configuration rather than accidentally inheriting a different backend.
    if backend not in {"egl", "osmesa", "glfw"}:
        raise ValueError("render_backend 必须是 egl、osmesa 或 glfw")
    os.environ["MUJOCO_GL"] = backend
    if backend in {"egl", "osmesa"}:
        os.environ["PYOPENGL_PLATFORM"] = backend

    import robosuite as suite
    from robosuite.controllers.composite.composite_controller_factory import (
        load_composite_controller_config,
    )

    controller = load_composite_controller_config(robot="Panda")
    controller["body_parts"]["right"]["input_ref_frame"] = "world"
    kwargs = {
        "robots": ["Panda"],
        "controller_configs": controller,
        "has_renderer": False,
        "has_offscreen_renderer": True,
        "use_camera_obs": False,
        "use_object_obs": False,
        "camera_names": "sideview",
        "camera_heights": 512,
        "camera_widths": 512,
        "renderer": "mujoco",
        "control_freq": CONTROL_HZ,
        "horizon": max_steps,
        "reward_shaping": False,
        "seed": seed,
    }
    # Freeze our requested options before robosuite decorates controller data.
    metadata = _jsonable(kwargs)
    return suite.make("Lift", **kwargs), metadata


class PandaTabletopEnvironment:
    id = "panda_tabletop"
    camera_name = "sideview"
    settle_steps = 50

    def reset(self, env):
        env.reset()

    def primitive_options(self):
        return {}

    def __init__(self, specification: dict):
        if specification.get("scene", "Lift") != "Lift":
            raise ValueError("当前标定只支持 Panda/Lift 桌面场景；新场景需独立适配")
        self.specification = dict(specification)
        self.evaluator = specification.get("evaluator", "lift")
        if self.evaluator not in {"lift", "reach_above_cube"}:
            raise ValueError("未注册的任务评测条件")

    def make_env(self, seed: int, max_steps: int, backend: str):
        return make_panda_tabletop(seed, max_steps, backend)

    def create_sensors(self, env):
        return SensorDriver(env)

    def step_action(self, env, action):
        # Reward and object state returned by the simulator are not policy inputs.
        env.step(action)

    def render_frame(self, env):
        return env.sim.render(width=DISPLAY_FRAME_SIZE, height=DISPLAY_FRAME_SIZE,
                              camera_name=self.camera_name)

    def evaluate(self, env) -> dict:
        # Called only after the policy returns; never supplied to primitives.
        if self.evaluator == "lift":
            passed = bool(env._check_success())
        else:
            env.sim.forward()
            robot = env.robots[0]
            eef = env.sim.data.site_xpos[robot.eef_site_id["right"]]
            cube = env.sim.data.body_xpos[env.cube_body_id]
            delta = eef - cube
            passed = bool(np.linalg.norm(delta[:2]) < 0.025 and 0.08 < delta[2] < 0.20)
        return {"task_success": passed, "source": f"panda_tabletop/{self.evaluator}",
                "policy_access": False, "state_assisted": True,
                "note": "仅独立评测使用真值；不提供给执行程序。"}


_ENVIRONMENTS = {"panda_tabletop": PandaTabletopEnvironment}


def get_environment(specification: dict):
    if not isinstance(specification, dict):
        raise TypeError("task.environment 必须是环境描述对象")
    if specification.get("adapter") == "libero":
        from cap_policy.runtime.libero_environment import LiberoEnvironment
        return LiberoEnvironment(specification)
    try:
        factory = _ENVIRONMENTS[specification["adapter"]]
    except KeyError as exc:
        raise ValueError("未注册的环境适配器") from exc
    return factory(specification)
