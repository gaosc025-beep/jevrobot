from contextlib import contextmanager
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest

from jev_robot.waypoint_control import WaypointMotion
from jev_robot.waypoint_sensor_motion import SensorJointMotion


@pytest.mark.parametrize("candidates, expected", [
    ([np.full(7, .1), np.full(7, .2)], [.1, .2]),
    ([np.full(7, 2.), np.full(7, .2)], [1., .2]),
    ([np.full(7, np.nan), np.full(7, .2)], [1., .2]),
    ([np.full(7, .1), np.zeros(6)], [.1, .1]),
    ([np.full(7, .1), np.full(7, 1. + 1e-12)], [.1, 1.]),
])
def test_sensor_stream_uses_bounded_ik_without_claiming_arrival(candidates, expected):
    motion = object.__new__(SensorJointMotion)
    state = dict(joint_positions=[1.00001] * 7, gripper_positions=[.04, .04], eef_position=[0., 0., 0.],
                 eef_quaternion_xyzw=[0., 0., 0., 1.])
    robot = SimpleNamespace(stop_event=Event(), control_steps=0, _gripper=0., get_robot_state=lambda: state,
                            _primitive=lambda name, callback: callback())
    candidates = iter(candidates)
    seeds, sent = [], []

    def solve_ik(*args, seed):
        seeds.append(seed.copy())
        return next(candidates), .01

    ik = SimpleNamespace(ranges=np.tile([-1., 1.], (7, 1)), last_result={"accepted": False},
                         forward=lambda joints: (np.zeros(3), np.eye(3)),
                         solve_ik=solve_ik)

    @contextmanager
    def stream(samples, command, **kwargs):
        def tick(control):
            state["joint_positions"] = next(samples).tolist()
            sent.append(state["joint_positions"])
            robot.control_steps += 1
        robot._step = tick
        yield

    motion.robot, motion.driver = robot, SimpleNamespace(dt=.05, ik=ik, stream=stream)
    motion.get_robot_state = robot.get_robot_state
    motion.last_target, motion.check_contacts = np.zeros(7), None
    option = WaypointMotion("test", "translate", [.01, 0., 0.], np.eye(3), None, .1, trajectory_seconds=.1)
    result = motion.execute(option)
    assert robot.control_steps == 2
    np.testing.assert_allclose(seeds, [[1.] * 7, [expected[0]] * 7])
    np.testing.assert_allclose(sent, [[value] * 7 for value in expected])
    assert result["ik"]["accepted"] is False
    assert result["target_reached"] is False and result["stop_reason"] == "servo_timeout"
