"""Pick-and-place task over the commissioned Franka world."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from skillfactory.config import GraspScene
from skillfactory.environment import FrankaWorld, IsaacFrankaEnvironment


@dataclass(frozen=True)
class PickPlaceScene(GraspScene):
    cube_xy: tuple[float, float] = (.40, -.12)
    bin_xy: tuple[float, float] = (.48, .18)
    bin_inner_size: float = .15
    bin_wall_height: float = .07
    bin_wall_thickness: float = .01

    def __post_init__(self):
        super().__post_init__()
        for name in ('bin_inner_size', 'bin_wall_height', 'bin_wall_thickness'):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError(f'{name} must be positive and finite')
        if not .12 <= self.bin_inner_size <= .20 or not .04 <= self.bin_wall_height <= .10:
            raise ValueError('Bin geometry is outside the commissioned range')
        if not .005 <= self.bin_wall_thickness <= .02:
            raise ValueError('Bin wall thickness is outside the commissioned range')
        if (len(self.bin_xy) != 2 or any(type(v) not in (int, float) or not math.isfinite(v)
                                       for v in self.bin_xy)
                or not .35 <= self.bin_xy[0] <= .60 or not .10 <= self.bin_xy[1] <= .25):
            raise ValueError('Bin must be inside the commissioned workspace')
        if np.linalg.norm(np.asarray(self.bin_xy) - self.cube_xy) < self.bin_inner_size:
            raise ValueError('The initial cube must be outside the bin')

    @classmethod
    def from_dict(cls, value=None):
        value = dict(value or {})
        if 'bin_xy' in value:
            value['bin_xy'] = tuple(value['bin_xy'])
        return super().from_dict(value)


class PlaceMonitor:
    def __init__(self, scene):
        self.scene = scene
        self.required_steps = math.ceil(scene.hold_seconds * 20)
        self.stable_steps = 0
        self.inside = self.released = self.retracted = False
        self.lifted = False
        self.speed = 0.

    def update(self, position, speed, fingers, eef_z):
        scene = self.scene
        position = np.asarray(position)
        margin = (scene.bin_inner_size - scene.cube_size) / 2 - .003
        floor = scene.table_height + scene.bin_wall_thickness
        self.inside = bool(np.all(np.abs(position[:2] - scene.bin_xy) < margin)
                           and abs(position[2] - floor - scene.cube_size / 2) < .012)
        self.speed = float(speed)
        self.released = bool(np.min(fingers) > .025)
        self.retracted = bool(eef_z > floor + scene.bin_wall_height + .08)
        self.lifted |= bool(position[2] > scene.table_height + scene.cube_size / 2 + .08)
        if self.inside and self.released and self.retracted and self.speed < scene.max_object_speed:
            self.stable_steps += 1
        else:
            self.stable_steps = 0

    def report(self):
        return {'task_success': bool(self.lifted and self.stable_steps >= self.required_steps),
                'inside_bin': self.inside, 'released': self.released, 'retracted': self.retracted,
                'lifted': self.lifted, 'stable_steps': self.stable_steps,
                'required_stable_steps': self.required_steps, 'object_speed_m_s': self.speed,
                'source': 'isaac_franka/physical_pick_place_release_and_retract',
                'policy_access': False, 'state_assisted': True}


class PickPlaceWorld(FrankaWorld):
    def __init__(self, scene, seed):
        super().__init__(scene, seed)
        from isaacsim.core.api.objects import FixedCuboid

        x, y = scene.bin_xy
        size, t, height = scene.bin_inner_size, scene.bin_wall_thickness, scene.bin_wall_height
        bottom = scene.table_height
        pieces = [('Floor', [x, y, bottom + t / 2], [size + 2 * t, size + 2 * t, t])]
        for sign in (-1, 1):
            suffix = 'Neg' if sign < 0 else 'Pos'
            pieces += [(f'WallX{suffix}', [x + sign * (size + t) / 2, y, bottom + t + height / 2],
                        [t, size + 2 * t, height]),
                       (f'WallY{suffix}', [x, y + sign * (size + t) / 2, bottom + t + height / 2],
                        [size, t, height])]
        for name, position, scale in pieces:
            self.world.scene.add(FixedCuboid('/World/Bin/' + name, name='bin_' + name,
                                            position=np.array(position), scale=np.array(scale),
                                            color=np.array([.035, .12, .85])))
        self.reset()

    def reset(self):
        super().reset()
        self.monitor = PlaceMonitor(self.settings)

    def step(self, action):
        # The base controller updates its lift monitor with scalar height.
        # Use a local bridge while retaining the original controller implementation.
        monitor = self.monitor
        self.monitor = _LiftUpdateSink()
        try:
            super().step(action)
        finally:
            self.monitor = monitor
        position, _ = self.kinematics.forward(self.robot.get_joint_positions()[:7])
        monitor.update(self.cube.get_world_pose()[0], np.linalg.norm(self.cube.get_linear_velocity()),
                       self.robot.get_joint_positions()[7:9], position[2])


class _LiftUpdateSink:
    def update(self, center_z, speed):
        pass


class PickPlaceEnvironment(IsaacFrankaEnvironment):
    id = 'isaac_franka_pick_place'

    def __init__(self, specification):
        self.settings = PickPlaceScene.from_dict(specification.get('scene'))
        self.env = None
        self.reset_metadata = {'layout_sampling': 'explicit seeded cube and bin poses'}

    def make_env(self, seed, max_steps, backend):
        self.env = PickPlaceWorld(self.settings, seed)
        return self.env, {'controller_configs': {'type': 'Franka RMPflow', 'control_hz': 20,
                                                 'physics_hz': 60}, 'scene': self.settings.to_dict()}


def make_environment(specification):
    name = specification.get('adapter')
    if name == 'isaac_franka_pick_place':
        return PickPlaceEnvironment(specification)
    if name == 'isaac_franka':
        return IsaacFrankaEnvironment(specification)
    raise ValueError('Unknown SkillFactory environment: ' + str(name))
