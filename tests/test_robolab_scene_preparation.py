import json
from contextlib import nullcontext
from queue import Queue
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest

from cap_policy.runtime.runtime_support import CONTROL_HZ
from cap_policy.runtime.scene_preparation import settle_waypoint_scene
from skillfactory.robolab import environment


@pytest.fixture
def scene(tmp_path, monkeypatch):
    body_state = np.zeros((1, 13))
    native_steps = []
    world = environment.RoboLabWorld.__new__(environment.RoboLabWorld)
    world.cfg = SimpleNamespace(terminations=SimpleNamespace(time_out=None))
    world.base = np.eye(4)
    world.arm_ids = list(range(7))
    world.robot = SimpleNamespace(data=SimpleNamespace(joint_pos=np.zeros((1, 7))))
    world.kinematics = SimpleNamespace(forward=lambda _: (np.zeros(3), np.eye(3)))
    world.torch = SimpleNamespace(inference_mode=nullcontext, float32=np.float32,
        as_tensor=lambda *args, **kwargs: SimpleNamespace(unsqueeze=lambda _: None))
    bottle = SimpleNamespace(data=SimpleNamespace(root_state_w=body_state))
    world.env = SimpleNamespace(device='cpu', scene=SimpleNamespace(rigid_objects={'bottle': bottle}),
        step=native_steps.append, get_env_results=lambda: [{'success': None}],
        termination_manager=SimpleNamespace(get_term=lambda _: np.array([False]), time_outs=np.array([False])))
    world.entry = {'success_terms': ['success'], 'episode_length_s': 60, 'task_class': 'fixture'}
    world.control_ticks = world.initialization_ticks = world.finalization_ticks = 0
    world.initializing_scene = False
    world.terminal = None
    world._step_finalization = lambda _: None
    adapter = environment.RoboLabEnvironment.__new__(environment.RoboLabEnvironment)
    robot = SimpleNamespace(control_steps=0, stop_event=Event(), event_queue=Queue(), run_dir=tmp_path,
        read_camera=lambda: {'depth_m': np.ones((100, 100))})

    class Motion:
        def __init__(self, *_):
            pass

        def get_robot_state(self):
            return {'eef_position': [0., 0., 1.], 'eef_quaternion_xyzw': [0., 0., 0., 1.]}

        def execute(self, motion):
            with pytest.raises(RuntimeError, match='evaluation is disabled'):
                adapter.evaluate(world)
            for _ in range(round(motion.seconds * CONTROL_HZ)):
                world.step(np.zeros(7))
                robot.control_steps += 1

        def close_self_filter(self):
            pass

    monkeypatch.setattr(environment, 'cpu', lambda value: value.copy())
    monkeypatch.setattr('jev_robot.waypoint_sensor_motion.SensorJointMotion', Motion)
    monkeypatch.setattr('jev_robot.waypoint_sensor_views.validate_capture', lambda _: None)
    return adapter, world, robot, body_state, native_steps


def test_depth_and_rigid_body_must_both_settle_before_evaluation(scene):
    adapter, world, robot, body_state, native_steps = scene

    def advance(_):
        body_state[0, 10] = .5 if world.control_ticks < 15 else .0

    world._step_finalization = advance
    report = settle_waypoint_scene(robot, adapter, world)

    assert report['status'] == 'ready' and report['rigid_body_stability']['stable']
    assert report['control_steps'] == world.initialization_ticks == 20
    assert not native_steps
    world.step(np.zeros(7))
    assert len(native_steps) == 1
    assert adapter.evaluate(world)['elapsed_sim_seconds'] == 1 / CONTROL_HZ


def test_body_leaving_reset_area_fails_even_with_stable_depth(scene):
    adapter, world, robot, body_state, native_steps = scene

    def advance(_):
        body_state[0, 0] += 4.

    world._step_finalization = advance
    with pytest.raises(RuntimeError, match='left its reset area.*bottle'):
        settle_waypoint_scene(robot, adapter, world)

    report = json.loads((robot.run_dir / 'scene-initialization.json').read_text())
    assert report['status'] == 'failed'
    assert report['control_steps'] == 2
    assert not native_steps


def test_success_after_official_episode_duration(scene):
    adapter, world, _, _, native_steps = scene
    world.control_ticks = world.entry['episode_length_s'] * CONTROL_HZ
    world.step(np.zeros(7))
    result = adapter.evaluate(world)
    assert result['elapsed_sim_seconds'] > result['episode_length_s']
    assert not result['episode_time_limit_enabled']
    assert not result['terminated']

    world.env.get_env_results = lambda: [{'success': True}]
    world.env.termination_manager.get_term = lambda _: np.array([True])
    world.step(np.zeros(7))
    assert adapter.evaluate(world)['task_success']
    assert world.terminal is True
    assert len(native_steps) == 2
