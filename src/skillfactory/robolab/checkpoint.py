"""Value-only checkpoints, including upstream temporal success predicates."""
from __future__ import annotations

import copy
import json
import random
from pathlib import Path

import numpy as np
import torch

from cap_policy.runtime.runtime_support import _write_json
from skillfactory.robolab.catalog import REVISION


def encode(value):
    if isinstance(value, torch.Tensor):
        return {'__tensor__': value.detach().cpu().tolist(), 'dtype': str(value.dtype).split('.')[-1]}
    if isinstance(value, np.ndarray):
        return {'__array__': value.tolist(), 'dtype': str(value.dtype)}
    if isinstance(value, torch.device):
        return {'__device__': str(value)}
    if isinstance(value, tuple):
        return {'__tuple__': [encode(item) for item in value]}
    if isinstance(value, dict):
        if any(not isinstance(key, str) for key in value):
            return {'__mapping__': [[encode(key), encode(item)] for key, item in value.items()]}
        return {key: encode(item) for key, item in value.items()}
    if isinstance(value, list):
        return [encode(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    raise TypeError(f'Unsupported checkpoint value: {type(value).__name__}')


def decode(value, device):
    if isinstance(value, list):
        return [decode(item, device) for item in value]
    if isinstance(value, dict):
        if '__device__' in value:
            return torch.device(value['__device__'])
        if '__mapping__' in value:
            return {decode(key, device): decode(item, device) for key, item in value['__mapping__']}
        if '__tensor__' in value:
            return torch.tensor(value['__tensor__'], dtype=getattr(torch, value['dtype']), device=device)
        if '__array__' in value:
            return np.array(value['__array__'], dtype=value['dtype'])
        if '__tuple__' in value:
            return tuple(decode(item, device) for item in value['__tuple__'])
        return {key: decode(item, device) for key, item in value.items()}
    return value


def buffers(obj):
    return {key: value.clone() for key, value in vars(obj).items() if isinstance(value, torch.Tensor)}


def restore_buffers(obj, values, *, lazy_fields=()):
    for name, value in values.items():
        if not hasattr(obj, name) and name in lazy_fields:
            # ManagerBasedRLEnv creates these on the first physical step. A
            # step-boundary checkpoint must also restore into a fresh process.
            if value.shape != (obj.num_envs,):
                raise ValueError(f'RoboLab checkpoint lazy buffer mismatch: {name}')
            setattr(obj, name, value.clone())
            continue
        current = getattr(obj, name)
        if current.shape != value.shape or current.dtype != value.dtype:
            raise ValueError(f'RoboLab checkpoint buffer mismatch: {name}')
        current.copy_(value)


def recorder_state(env):
    states = {}
    for name, term in env.recorder_manager._terms.items():
        if not hasattr(term, 'subtask_state_machines'):
            continue
        state = {'fields': {key: copy.deepcopy(value) for key, value in vars(term).items()
                           if key in {'infos', '_final_infos', '_last_error_infos', '_last_error_scores',
                                      '_events', '_prev_sm_state'}}, 'machines': []}
        for machine in term.subtask_state_machines:
            conditional = machine.conditionals_state_machine
            state['machines'].append({'current_subtask_index': machine.current_subtask_index,
                'initialized': machine.initialized,
                'conditional': None if conditional is None else {
                    key: copy.deepcopy(getattr(conditional, key)) for key in
                    ('object_tracker', 'object_completed_table', '_prev_object_tracker_state')}})
        tracker = getattr(term, '_event_tracker', None)
        state['tracker'] = None if tracker is None else {
            key: copy.deepcopy(value) for key, value in vars(tracker).items()
            if key not in {'env', '_env'}
        }
        states[name] = state
    return states


def restore_recorders(env, states):
    for name, state in states.items():
        term = env.recorder_manager._terms[name]
        for key, value in state['fields'].items():
            setattr(term, key, copy.deepcopy(value))
        for machine, saved in zip(term.subtask_state_machines, state['machines'], strict=True):
            machine.current_subtask_index = saved['current_subtask_index']
            machine.initialized = saved['initialized']
            machine._initialize_state_machine()
            if saved['conditional'] is not None:
                for key, value in saved['conditional'].items():
                    setattr(machine.conditionals_state_machine, key, copy.deepcopy(value))
            else:
                machine.conditionals_state_machine = None
        if state['tracker'] is not None:
            for key, value in state['tracker'].items():
                setattr(term._event_tracker, key, copy.deepcopy(value))


class RoboLabCheckpoint:
    def __init__(self, world, robot):
        from robolab.core.world.world_state import get_world

        self.world, self.robot = world, robot
        self.gripper = robot._gripper
        self.orientation = robot._initial_orientation.copy()
        env = world.env
        camera_state = {}
        if (getattr(world, 'official_variation', None) or {}).get('kind') == 'camera':
            world.refresh_cameras()
            camera_state = {
                'poses': {name: (camera.data.pos_w.clone(), camera.data.quat_w_ros.clone())
                          for name, camera in world.cameras.items()},
                'reset_poses': world._camera_reset_poses,
                'wrist_mount': world._wrist_variation_mount,
            }
        self.value = encode({
            'camera_variation_state': camera_state,
            'version': 1, 'revision': REVISION, 'specification': world.specification,
            'seed': world.seed, 'scene': env.scene.get_state(is_relative=False),
            'actuator_targets': {name: {
                'position': asset.data.joint_pos_target.clone(),
                'velocity': asset.data.joint_vel_target.clone(),
                'effort': asset.data.joint_effort_target.clone()}
                for name, asset in env.scene.articulations.items()},
            'world_buffers': buffers(env), 'termination_buffers': buffers(env.termination_manager),
            'action_buffers': buffers(env.action_manager),
            'predicate_state': copy.deepcopy(get_world(env)._predicate_state),
            'recorders': recorder_state(env),
            'results': env._env_results, 'term_steps': env._env_term_step,
            'has_stepped': env._has_stepped, 'sim_step_counter': env._sim_step_counter,
            'common_step_counter': env.common_step_counter,
            'control_ticks': world.control_ticks, 'terminal': world.terminal,
            'initialization_ticks': world.initialization_ticks,
            'finalization_ticks': getattr(world, 'finalization_ticks', 0),
            'rng': world.rng.bit_generator.state, 'python_rng': random.getstate(),
            'numpy_rng': np.random.get_state(), 'torch_rng': torch.get_rng_state(),
            'cuda_rng': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            'gripper': self.gripper, 'orientation': self.orientation,
        })

    def restore(self):
        from robolab.core.world.world_state import get_world

        world, env = self.world, self.world.env
        saved = decode(self.value, env.device)
        env.scene.reset_to(saved['scene'], is_relative=False)
        for name, asset in env.scene.articulations.items():
            targets = saved.get('actuator_targets', {}).get(name)
            if targets is not None:
                asset.set_joint_position_target(targets['position'])
                asset.set_joint_velocity_target(targets['velocity'])
                asset.set_joint_effort_target(targets['effort'])
            else:
                # Older RoboLab checkpoints predate target recording. This
                # adapter uses implicit PD with zero velocity/effort targets.
                # InteractiveScene.reset_to incorrectly copies measured joint
                # velocity into the drive target, causing persistent drift.
                asset.set_joint_velocity_target(torch.zeros_like(asset.data.joint_vel))
                asset.set_joint_effort_target(torch.zeros_like(asset.data.joint_vel))
        env.scene.write_data_to_sim()
        env.sim.forward()
        env.scene.update(env.physics_dt)
        restore_buffers(env, saved['world_buffers'], lazy_fields=(
            'reset_buf', 'reset_terminated', 'reset_time_outs', 'reward_buf'))
        restore_buffers(env.termination_manager, saved['termination_buffers'])
        restore_buffers(env.action_manager, saved['action_buffers'])
        get_world(env)._predicate_state = copy.deepcopy(saved['predicate_state'])
        restore_recorders(env, saved['recorders'])
        env._env_results = {int(key): value for key, value in saved['results'].items()}
        env._env_term_step = {int(key): value for key, value in saved['term_steps'].items()}
        env._has_stepped = saved['has_stepped']
        env._sim_step_counter = saved['sim_step_counter']
        env.common_step_counter = saved['common_step_counter']
        world.control_ticks, world.terminal = saved['control_ticks'], saved['terminal']
        world.initialization_ticks = saved.get('initialization_ticks', 0)
        world.finalization_ticks = saved.get('finalization_ticks', 0)
        world.rng.bit_generator.state = saved['rng']
        random.setstate(saved['python_rng'])
        np.random.set_state(saved['numpy_rng'])
        torch.set_rng_state(saved['torch_rng'].cpu())
        if saved['cuda_rng']:
            torch.cuda.set_rng_state_all([state.cpu() for state in saved['cuda_rng']])
        camera_state = saved.get('camera_variation_state')
        if camera_state:
            for name, (positions, orientations) in camera_state['poses'].items():
                world.cameras[name].set_world_poses(positions, orientations, convention='ros')
            world._camera_reset_poses = camera_state['reset_poses']
            world._wrist_variation_mount = camera_state['wrist_mount']
        self.robot._gripper = self.gripper
        self.robot._initial_orientation = self.orientation.copy()
        self.robot._clear_sensor_cache()
        world.refresh_cameras(reset_scene=True)

    def save(self, path):
        _write_json(Path(path), self.value)

    @classmethod
    def load(cls, path, world, robot):
        value = json.loads(Path(path).read_text())
        if (value.get('version') != 1 or value.get('revision') != REVISION or
                value.get('specification') != world.specification or value.get('seed') != world.seed):
            raise ValueError('RoboLab checkpoint task, revision or seed mismatch')
        checkpoint = cls.__new__(cls)
        checkpoint.world, checkpoint.robot, checkpoint.value = world, robot, value
        checkpoint.gripper = value['gripper']
        checkpoint.orientation = decode(value['orientation'], world.env.device)
        if (checkpoint.gripper not in (-1., 1.) or checkpoint.orientation.shape != (3, 3) or
                not np.isfinite(checkpoint.orientation).all()):
            raise ValueError('Invalid RoboLab checkpoint robot control state')
        return checkpoint
