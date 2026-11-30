"""Value-only Isaac state snapshots used by CaP stage retries."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np

from cap_policy.runtime.runtime_support import _write_json


class IsaacCheckpoint:
    def __init__(self, env, robot):
        from importlib.metadata import version
        self.env, self.robot = env, robot
        self.gripper = robot._gripper
        self.orientation = robot._initial_orientation.copy()
        self.value = {
            'version': 1, 'runtime': {'isaacsim': version('isaacsim')},
            'scene': env.settings.to_dict(),
            'joints': env.robot.get_joint_positions().tolist(),
            'joint_velocities': env.robot.get_joint_velocities().tolist(),
            'cube_position': env.cube.get_world_pose()[0].tolist(),
            'cube_orientation': env.cube.get_world_pose()[1].tolist(),
            'cube_linear_velocity': env.cube.get_linear_velocity().tolist(),
            'cube_angular_velocity': env.cube.get_angular_velocity().tolist(),
            'rng': copy.deepcopy(env.rng.bit_generator.state),
            'monitor': copy.deepcopy(vars(env.monitor)), 'control_ticks': env.control_ticks,
            'gripper': self.gripper, 'orientation': self.orientation.tolist(),
        }
        self.value['monitor'].pop('scene')

    def restore(self):
        from isaacsim.core.utils.types import ArticulationAction
        env, value = self.env, self.value
        env.robot.set_joint_positions(np.array(value['joints']))
        env.robot.set_joint_velocities(np.array(value['joint_velocities']))
        env.robot.apply_action(ArticulationAction(joint_positions=np.array(value['joints'])))
        env.cube.set_world_pose(np.array(value['cube_position']), np.array(value['cube_orientation']))
        env.cube.set_linear_velocity(np.array(value['cube_linear_velocity']))
        env.cube.set_angular_velocity(np.array(value['cube_angular_velocity']))
        env.rmp.reset()
        env.rmp.set_robot_base_pose(*env.robot.get_world_pose())
        env.rng.bit_generator.state = copy.deepcopy(value['rng'])
        for key, state in value['monitor'].items():
            setattr(env.monitor, key, copy.deepcopy(state))
        env.control_ticks = value['control_ticks']
        self.robot._gripper = self.gripper
        self.robot._initial_orientation = self.orientation.copy()
        self.robot._clear_sensor_cache()
        # Render without advancing physics to refresh both cameras after teleport.
        for _ in range(3):
            env.world.render()

    def save(self, path):
        value = copy.deepcopy(self.value)
        value.update(gripper=self.gripper, orientation=self.orientation.tolist())
        _write_json(Path(path), value)

    @classmethod
    def load(cls, path, env, robot):
        checkpoint = cls(env, robot)
        value = json.loads(Path(path).read_text())
        if (value.get('version') != 1 or value.get('runtime') != checkpoint.value['runtime']
                or value.get('scene') != json.loads(json.dumps(checkpoint.value['scene']))):
            raise ValueError('Isaac checkpoint scene/runtime does not match the current environment')
        shapes = {'joints': (9,), 'joint_velocities': (9,), 'cube_position': (3,),
                  'cube_orientation': (4,), 'cube_linear_velocity': (3,),
                  'cube_angular_velocity': (3,), 'orientation': (3, 3)}
        for key, shape in shapes.items():
            array = np.asarray(value.get(key), dtype=float)
            if array.shape != shape or not np.isfinite(array).all():
                raise ValueError(f'Invalid Isaac checkpoint field: {key}')
        if (value.get('gripper') not in (-1., 1.) or
                not isinstance(value.get('monitor'), dict) or
                set(value['monitor']) != set(checkpoint.value['monitor'])):
            raise ValueError('Invalid Isaac checkpoint controller/monitor state')
        checkpoint.value = value
        checkpoint.gripper = value['gripper']
        checkpoint.orientation = np.asarray(value['orientation'])
        return checkpoint
