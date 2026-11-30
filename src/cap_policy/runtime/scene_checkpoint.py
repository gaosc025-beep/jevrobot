"""Private simulator checkpoints, never model-visible evidence."""
from __future__ import annotations

import copy
import json
import random
from importlib.metadata import version
from pathlib import Path

import numpy as np


def _plain(value):
    if isinstance(value, np.ndarray) and value.dtype.hasobject:
        return all(_plain(item) for item in value.flat)
    if value is None or isinstance(value, (str, bool, int, float, np.generic, np.ndarray)):
        return True
    if isinstance(value, (list, tuple)):
        return all(_plain(item) for item in value)
    if isinstance(value, dict):
        return all(isinstance(key, (str, int)) and _plain(item) for key, item in value.items())
    return False


class SceneCheckpoint:
    """Restore integration state plus controller goals, gripper buffers and clocks.

    Simulator/renderer handles retain their identity. Saved state can be loaded
    into an identically configured environment with matching runtime versions.
    """

    def __init__(self, env, robot):
        import mujoco

        self.env = env
        self.robot = robot
        self.spec = mujoco.mjtState.mjSTATE_INTEGRATION
        model, data = env.sim.model._model, env.sim.data._data
        self.physics = np.empty(mujoco.mj_stateSize(model, self.spec))
        mujoco.mj_getState(model, data, self.physics, self.spec)
        self.random = random.getstate(), np.random.get_state(), copy.deepcopy(env.rng.bit_generator.state)
        self.gripper = robot._gripper
        self.orientation = robot._initial_orientation.copy()
        objects = [env]
        for arm in env.robots:
            objects.extend([arm, arm.composite_controller])
            objects.extend(arm.part_controllers.values())
            objects.extend(arm.gripper.values())
            objects.extend(value for name, value in vars(arm).items() if name.startswith('recent_'))
            for controller in arm.part_controllers.values():
                objects.extend(getattr(controller, name, None)
                               for name in ('interpolator_pos', 'interpolator_ori'))
        objects.extend(getattr(env, '_observables', {}).values())
        seen = set()
        self.fields = []
        for obj in objects:
            if obj is None or not hasattr(obj, '__dict__') or id(obj) in seen:
                continue
            seen.add(id(obj))
            self.fields.append((obj, {key: copy.deepcopy(value) for key, value in vars(obj).items()
                                      if _plain(value)}))

    def restore(self):
        import mujoco
        if hasattr(self.robot, '_clear_sensor_cache'):
            self.robot._clear_sensor_cache()

        for obj, fields in self.fields:
            for key, value in fields.items():
                setattr(obj, key, copy.deepcopy(value))
        model, data = self.env.sim.model._model, self.env.sim.data._data
        mujoco.mj_setState(model, data, self.physics, self.spec)
        self.env.sim.forward()
        # Forward recomputes contacts/kinematics but can alter solver warmstart.
        mujoco.mj_setState(model, data, self.physics, self.spec)
        random.setstate(self.random[0])
        np.random.set_state(self.random[1])
        self.env.rng.bit_generator.state = copy.deepcopy(self.random[2])

    def save(self, path):
        """Persist values only; no executable objects or simulator handles."""
        from cap_policy.runtime.runtime_support import _write_json

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        _write_json(path, {
            'version': 1, 'runtime': self._runtime(), 'layout': self._layout(),
            'physics': _encode(self.physics), 'random': _encode(self.random),
            'gripper': _encode(self.gripper), 'orientation': _encode(self.orientation),
            'fields': [_encode(fields) for _, fields in self.fields],
        })

    @classmethod
    def load(cls, path, env, robot):
        value = json.loads(Path(path).read_text())
        checkpoint = cls(env, robot)
        if (value.get('version') != 1 or value.get('runtime') != cls._runtime()
                or value.get('layout') != checkpoint._layout()):
            raise ValueError('场景快照与当前仿真环境或版本不兼容，无法恢复。')
        physics = _decode(value['physics'])
        if physics.shape != checkpoint.physics.shape or not np.isfinite(physics).all():
            raise ValueError('场景快照的物理状态无效。')
        if len(value['fields']) != len(checkpoint.fields):
            raise ValueError('场景快照的控制器状态不完整。')
        checkpoint.physics = physics
        checkpoint.random = _decode(value['random'])
        checkpoint.gripper = _decode(value['gripper'])
        checkpoint.orientation = _decode(value['orientation'])
        checkpoint.fields = [(obj, _decode(fields))
                             for (obj, _), fields in zip(checkpoint.fields, value['fields'])]
        return checkpoint

    @staticmethod
    def _runtime():
        return {name: version(name) for name in ('mujoco', 'robosuite', 'numpy')}

    def _layout(self):
        model = self.env.sim.model._model
        return {
            'model': {key: int(getattr(model, key)) for key in
                      ('nq', 'nv', 'nu', 'na', 'nbody', 'njnt', 'ngeom', 'nsite', 'nmocap')},
            'objects': [type(obj).__module__ + '.' + type(obj).__qualname__
                        for obj, _ in self.fields],
        }


def _encode(value):
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject:
            return {'type': 'object_array', 'shape': list(value.shape),
                    'value': _encode(value.tolist())}
        return {'type': 'array', 'dtype': value.dtype.str, 'shape': list(value.shape),
                'value': value.tolist()}
    if isinstance(value, np.generic):
        return _encode(value.item())
    if isinstance(value, (tuple, list)):
        return {'type': 'tuple' if isinstance(value, tuple) else 'list',
                'value': [_encode(item) for item in value]}
    if isinstance(value, dict):
        return {'type': 'dict', 'value': [[key, _encode(item)] for key, item in value.items()]}
    return value


def _decode(value):
    if not isinstance(value, dict):
        return value
    kind, content = value['type'], value['value']
    if kind == 'object_array':
        return np.asarray(_decode(content), dtype=object).reshape(value['shape'])
    if kind == 'array':
        dtype = np.dtype(value['dtype'])
        if dtype.hasobject:
            raise ValueError('场景快照不允许包含 Python 对象。')
        return np.asarray(content, dtype=dtype).reshape(value['shape'])
    if kind == 'dict':
        return {key: _decode(item) for key, item in content}
    if kind in {'tuple', 'list'}:
        items = [_decode(item) for item in content]
        return tuple(items) if kind == 'tuple' else items
    raise ValueError('场景快照包含未知数据类型。')
