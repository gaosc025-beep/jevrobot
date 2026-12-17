"""Closed-loop visual control through native Cartesian delta actions."""
from __future__ import annotations

import asyncio
import io
import json
import os
import time
from dataclasses import replace
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from cap_policy.agents.agent_client import AgentError, RelayClient
from cap_policy.agents.usage import token_usage
from cap_policy.robotics.observation import CameraSensorError
from cap_policy.runtime.runtime_support import CONTROL_HZ, _check_stop, _StopRequested, _write_json
from jev_robot.client import JevError
from jev_robot.gpt_usage import response_usage, usage_totals
from jev_robot.waypoint_planner import planner_config
from jev_robot.waypoint_schema import DEFAULT_WALL_SECONDS

CONTROL_MODE = "vlm-direct"
PROGRAM_PREFIX = "jev_robot_vlm_direct_"
DATASETS = ("libero", "robolab")
DEFAULT_MAX_GPT_CALLS = 50

MOTION = {"method": "native_cartesian_delta", "frame": "world", "control_hz": CONTROL_HZ,
          "translation_scale_m": .05, "rotation_scale_rad": .5}
SYSTEM = """You directly control a robot in a simulator. Complete the user's instruction using the latest
camera images and robot feedback. Return the next short chunk of actions, in execution order, and a brief
intent. An empty actions list declares the task complete based on the observed scene.

Each action is a normalized world-frame translation [x,y,z] and axis-angle rotation vector [x,y,z], each
component in [-1,1]. Each tick applies the command relative to the current pose. A unit of translation
requests 0.05 m; a unit of rotation requests 0.5 rad. Z is up. Use zero rotation to avoid commanding a turn.
The gripper command applies from the first tick: open, close, or keep the previous command. Repeat is the
number of consecutive 20 Hz ticks with this exact command, not a duration at a fixed target pose.
Use short, small commands near contact. Estimate motion from the camera views, then correct using the next
capture and measured end-effector pose. Include a zero-motion action if the gripper or scene needs time to settle.

Images are listed by name in image_order. The fixed depth preview aligns with fixed RGB. Nonzero grayscale
values encode optical depth from depth_white_m (white) to depth_dark_m (intensity 1), clipped to that range.
Black is missing depth.
Camera transforms map optical axes (+x right, +y down, +z forward) into world coordinates. End-effector
positions are in meters and orientation quaternions are in xyzw order. Wrist RGB, when present, is a close view."""

Axis = Annotated[float, Field(ge=-1, le=1, allow_inf_nan=False)]
Vector = Annotated[list[Axis], Field(min_length=3, max_length=3)]


class Action(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    translation: Vector
    rotation: Vector
    gripper: Literal["open", "close", "keep"]
    repeat: int = Field(ge=1, le=20)


class Decision(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    intent: str = Field(min_length=1, max_length=240)
    actions: list[Action] = Field(max_length=4)


class DirectRobot:
    def __init__(self, robot, adapter, env):
        self.robot = robot
        self.episode_ended = (lambda: env.terminal is not None) if adapter.id == "robolab" else (
            lambda: env.done or adapter.evaluate(env)["task_success"])

    def check_stop(self):
        _check_stop(self.robot.stop_event)

    def steps(self):
        return self.robot.control_steps

    def remaining_steps(self):
        limit = self.robot.max_steps
        return limit - self.steps() if limit is not None else None

    def state(self):
        state = self.robot.get_robot_state()
        return {key: state[key] for key in ("eef_position", "eef_quaternion_xyzw",
                "gripper_positions", "gripper_command")}

    def observe(self):
        frame = self.robot.read_camera()
        images = {"fixed_rgb": frame["rgb"]}
        state = {"robot": self.state(), "fixed_camera": frame["calibration"]}
        depth = frame["depth_m"]
        valid = np.isfinite(depth) & (depth > 0)
        if valid.any():
            near, far = np.percentile(depth[valid], [2, 98])
            far = max(far, near + .001)
            preview = np.zeros(depth.shape, dtype=np.uint8)
            preview[valid] = 1 + np.rint(254 * np.clip((far - depth[valid]) / (far - near), 0, 1))
            images["fixed_depth"] = preview
            state.update(depth_white_m=float(near), depth_dark_m=float(far))
        if self.robot._wrist_supported:
            try:
                images["wrist_rgb"] = self.robot.read_camera("wrist")["rgb"]
            except CameraSensorError:
                pass  # The fixed camera is the primary view.
        return state, images

    def step(self, action):
        if action.gripper != "keep":
            self.robot._gripper = 1.0 if action.gripper == "close" else -1.0
        self.robot._step(np.r_[action.translation, action.rotation, self.robot._gripper])


def execute(robot, options, *, transport=None):
    return asyncio.run(_execute(robot, options, transport))


async def _execute(robot, options, transport):
    directory = Path(os.environ["JEV_ROBOT_RUN_DIR"]) / "jev"
    directory.mkdir(parents=True, exist_ok=True)
    provider = options.get("vlm_provider", "gpt")
    config = replace(planner_config(provider=provider, model=options.get("gpt_model"),
                     reasoning_effort=options.get("gpt_reasoning_effort"), require_images=True),
                     timeout_seconds=120)
    if not config.supports_images:
        raise JevError("Direct VLM requires an image-capable model")
    started, initial_steps = time.monotonic(), robot.steps()
    remaining = robot.remaining_steps()
    max_steps = int(options["max_physics_seconds"] * CONTROL_HZ)
    if remaining is not None:
        max_steps = min(max_steps, remaining)
    max_calls = options["max_gpt_calls"]
    calls = 0
    model_seconds = 0.0
    usages = {}
    schema = Decision.model_json_schema()
    report = {"control_mode": CONTROL_MODE, "instruction": options["instruction"],
              "use_simulator_truth": False, "motion_executor": MOTION["method"],
              "status": "running", "calls": 0, "decisions": 0, "executed_actions": 0,
              "max_gpt_calls": max_calls, "max_physics_seconds": options["max_physics_seconds"],
              "max_wall_seconds": options.get("timeout", DEFAULT_WALL_SECONDS)}

    def emit(kind, message, data):
        with (directory / "trace.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"type": kind, "message": message, "data": data},
                                    ensure_ascii=False, allow_nan=False) + "\n")

    def checkpoint():
        totals = usage_totals(usages.values())
        steps = robot.steps() - initial_steps
        report.update(control_steps=steps, physics_seconds=steps / CONTROL_HZ,
                      elapsed_seconds=time.monotonic() - started,
                      gpt={"provider": provider, "model": config.model, "reasoning_effort": config.reasoning_effort,
                           "api_source": config.api_source, "calls": calls, **totals,
                           "total_seconds": model_seconds,
                           "wire_usages": list(usages.values()),
                           "usage_complete": totals["fully_reported_wire_calls"] == calls})
        _write_json(directory / "report.json", report)

    def check_stop():
        robot.check_stop()
        if (directory / "cancel").is_file():
            raise _StopRequested("User requested stop")
        if time.monotonic() - started >= report["max_wall_seconds"]:
            raise JevError("VLM wall-time budget exhausted")

    def wire_response(event):
        usage = token_usage(response_usage(event))
        if usage:
            usages[calls] = usage

    def on_request(event):
        nonlocal calls
        if event["status"] == "started":
            check_stop()
            if calls >= max_calls:
                raise JevError("VLM request budget exhausted")
            calls += 1
            checkpoint()

    client = RelayClient(config, transport=transport, response_observer=wire_response,
                         timeout_mode="idle", reuse_connections=True)

    async def generate(state, images):
        nonlocal model_seconds
        before = time.monotonic()
        job = asyncio.create_task(client.generate(SYSTEM, json.dumps(state, ensure_ascii=False, allow_nan=False),
                                   images, on_request=on_request, output_schema=schema))
        try:
            while not job.done():
                check_stop()
                await asyncio.wait({job}, timeout=.1)
            check_stop()
            return job.result()
        finally:
            if not job.done():
                job.cancel()
            await asyncio.gather(job, return_exceptions=True)
            model_seconds += time.monotonic() - before

    previous = None
    try:
        while True:
            check_stop()
            if robot.episode_ended():
                report.update(status="completed", reason="benchmark_terminated")
                break
            if robot.steps() - initial_steps >= max_steps or calls >= max_calls:
                report.update(status="stopped", reason="physics_budget" if robot.steps() - initial_steps >= max_steps
                              else "request_budget")
                break
            number = report["decisions"] + 1
            prefix = f"{number:03d}"
            observation, images = robot.observe()
            state = {"instruction": options["instruction"], **observation, "image_order": list(images),
                     "control_steps_remaining": max_steps - (robot.steps() - initial_steps),
                     "previous_round": previous}
            encoded, filenames = [], {}
            for offset, (name, pixels) in enumerate(images.items()):
                filename = f"{prefix}-image.jpg" if not offset else f"{prefix}-image-{offset:02d}.jpg"
                stream = io.BytesIO()
                Image.fromarray(pixels).convert("RGB").save(stream, format="JPEG", quality=92)
                encoded.append(stream.getvalue())
                (directory / filename).write_bytes(encoded[-1])
                filenames[name] = filename
            request = {"round": number, "model": config.model, "state": state, "images": filenames}
            _write_json(directory / f"{prefix}-request.json", {**request, "system": SYSTEM, "schema": schema})
            emit("vlm_request", f"VLM #{number}", request)
            response = await generate(state, encoded)
            if calls not in usages and (usage := token_usage(response.get("usage"))):
                usages[calls] = usage
            _write_json(directory / f"{prefix}-response.json", response)
            try:
                answer = Decision.model_validate_json(response["text"])
            except ValidationError as exc:
                emit("vlm_answer", f"VLM #{number} invalid response", {"round": number})
                raise JevError("VLM returned an invalid action chunk") from exc
            report["decisions"] = number
            emit("vlm_answer", f"VLM #{number} · {answer.intent}", {"round": number, **answer.model_dump()})
            if not answer.actions:
                report.update(status="completed", reason="model_finished")
                break
            applied = []
            for action in answer.actions:
                allowed = min(action.repeat, max_steps - (robot.steps() - initial_steps))
                if allowed <= 0 or robot.episode_ended():
                    break
                before = robot.steps()
                try:
                    for _ in range(allowed):
                        check_stop()
                        robot.step(action)
                        if robot.episode_ended():
                            break
                finally:
                    ticks = robot.steps() - before
                    if ticks:
                        feedback = {"action": action.model_dump(), "ticks": ticks, "robot": robot.state()}
                        applied.append(feedback)
                        report["executed_actions"] += 1
                        emit("vlm_action", f"VLM #{number} · action {len(applied)}", {"round": number, **feedback})
            previous = {"intent": answer.intent, "executed": applied}
            checkpoint()
    except (AgentError, JevError) as exc:
        message = config.redact(str(exc))
        report.update(status="failed", error=message)
        emit("vlm_error", message, {})
    except _StopRequested:
        report.update(status="cancelled")
        raise
    finally:
        await client.aclose()
        checkpoint()
    return report
