"""Reuse the CaP worker lifecycle with private RoboLab dependencies."""
from __future__ import annotations

import os
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

from cap_policy.robotics.motion_calibration import MotionCalibrationError, calibrate_move_to
from skillfactory.robolab.primitives import RoboLabRobotPrimitives
from cap_policy.runtime import simulation
from cap_policy.runtime.runtime_support import _write_json
from skillfactory.compat import bind
from skillfactory.robolab.environment import CONTROLLER, RoboLabEnvironment


def controller_contract(config):
    if config != CONTROLLER:
        raise MotionCalibrationError('Unexpected RoboLab controller contract')
    return {**config, 'input_ref_frame': 'world', 'input_type': 'normalized_delta',
            'translation_scale_m': .05, 'rotation_scale_rad': .5}


def record_trajectory(config):
    """Waypoint inference already records the video, control trace and selected sensor frames."""
    if config.get('mode') != 'run':
        return False
    if 'record_trajectory' in config:
        return config['record_trajectory']
    program = config.get('program') or {}
    waypoint = (program.get('origin') == 'jev_robot'
                and program.get('id', '').startswith('jev_robot_waypoint_hierarchical_'))
    return not waypoint or os.environ.get('JEV_RECORD_TRAJECTORY') == '1'


def worker_main(config, run_dir, event_queue, stop_event):
    from skillfactory.robolab.checkpoint import RoboLabCheckpoint
    from skillfactory.tools.integration import policy_skills_factory

    def environment(specification):
        return RoboLabEnvironment(specification, output_dir=Path(run_dir) / 'robolab',
                                  record_scene=config.get('mode') != 'run' or record_trajectory(config))

    def write_artifact(path, value):
        if path.name == 'environment.json':
            observation_mode = value.get('policy_observation_mode')
            adapter = environment(value['environment'])
            value = {**value, 'versions': adapter.version_info(), **adapter.environment_metadata(None)}
            if observation_mode == 'privileged_simulator_state':
                value['policy_observation_mode'] = observation_mode
            reset_sequence = ('RoboLab reset(seed), then unscored physics until RGB-D and rigid bodies settle'
                              if 'scene_initialization' in value else 'RoboLab reset(seed), no warmup actions')
            value['rng'] = {**value['rng'], 'reset_sequence': reset_sequence,
                            'implementation': 'upstream IsaacLab seeded torch/numpy/Python RNGs'}
        _write_json(path, value)

    namespace = dict(vars(simulation))
    for name, function in vars(simulation).items():
        if callable(function) and getattr(function, '__module__', None) == simulation.__name__:
            namespace[name] = bind(function, namespace=namespace)
    namespace.update(get_environment=environment, RobotPrimitives=RoboLabRobotPrimitives,
        PolicySkills=policy_skills_factory(), _write_json=write_artifact,
        version=lambda name: None if name in {'mujoco', 'robosuite'} else version(name),
        calibrate_move_to=bind(calibrate_move_to, {'controller_contract': controller_contract}))
    adapted_episode = bind(namespace['_worker_episode'], namespace=namespace, imports={
        ('cap_policy.runtime.scene_checkpoint', 0): SimpleNamespace(SceneCheckpoint=RoboLabCheckpoint)})
    def recorded_episode(config, run_dir, event_queue, stop_event, retained):
        if not record_trajectory(config):
            return adapted_episode(config, run_dir, event_queue, stop_event, retained)
        from skillfactory.recording import RecordingEvents
        from skillfactory.robolab.recording import RecordedRoboLabRobot, RoboLabTrajectoryRecorder
        recorder = RoboLabTrajectoryRecorder(run_dir, config)

        def recorded_environment(specification):
            adapter = environment(specification)
            make = adapter.make_env

            def make_env(*args):
                world, options = make(*args)
                world.trajectory_recorder = recorder
                return world, options

            adapter.make_env = make_env
            return adapter

        namespace.update(get_environment=recorded_environment, RobotPrimitives=RecordedRoboLabRobot)
        if retained and retained.get('env') is not None:
            retained['env'].trajectory_recorder = recorder
        try:
            return adapted_episode(config, run_dir, RecordingEvents(event_queue, recorder),
                                   stop_event, retained)
        finally:
            namespace.update(get_environment=environment, RobotPrimitives=RoboLabRobotPrimitives)
            if recorder.file is not None:
                recorder.finish({'status': 'infra_failed', 'task_success': None,
                                 'reason': 'Worker terminated before its terminal event'})

    namespace['_worker_episode'] = recorded_episode
    # Keep resets and checkpoint restores in the same inference context as
    # stepping: Isaac Lab caches tensors created while advancing physics.
    import torch
    with torch.inference_mode():
        namespace['worker_main'](config, run_dir, event_queue, stop_event)
