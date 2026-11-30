"""Demo policy provider. These are task programs, never simulator control flow.

A future CodeAgent replaces this provider and returns a ProgramArtifact for the
chosen task. Keeping examples here does not require changing the executor.
"""
from __future__ import annotations

import inspect

from cap_policy.coding.programs import ProgramArtifact


def lift_cube(robot, skills):
    """Observe, approach, close, lift and hold using public capabilities."""
    observation = robot.observe()
    target = skills.detect_red_cube(observation)
    x, y, z = target["position"]
    robot.open_gripper()
    robot.move_to([x, y, z + 0.16])
    robot.move_to([x, y, z])
    robot.close_gripper()
    robot.move_to([x, y, z + 0.20])
    robot.hold(steps=30)
    robot.get_robot_state()


def reach_above_cube(robot, skills):
    """Observe and move above the target without touching or grasping it."""
    observation = robot.observe()
    target = skills.detect_red_cube(observation)
    x, y, z = target["position"]
    robot.open_gripper()
    robot.move_to([x, y, z + 0.14])
    robot.hold(steps=20)


_DEMOS = {"lift_cube": lift_cube, "reach_above_cube": reach_above_cube}


def demo_program(task: dict) -> ProgramArtifact:
    """Resolve a trusted demo by task metadata outside the simulator."""
    try:
        function = _DEMOS[task["demo_program"]]
    except KeyError as exc:
        raise ValueError("此任务没有注册演示程序，请提供独立 ProgramArtifact") from exc
    source = (
        "# 演示策略：实际执行的任务代码；未来由 CodeAgent 根据任务生成。\n"
        "# robot 只提供能力接口，坐标来自 RGB-D 与编码器/FK。\n\n"
        + inspect.getsource(function)
    )
    return ProgramArtifact(id=function.__name__, source=source,
                           entrypoint=function.__name__, origin="manual_demo")


def example_source() -> str:
    return demo_program({"demo_program": "lift_cube"}).source


EXAMPLE_SOURCE = example_source()
