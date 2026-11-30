"""Versioned, simulator-independent configuration for the first grasp scene."""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields

ISAAC_SIM_VERSION = "6.0.0.1"
ISAAC_LAB_VERSION = "0.54.2"


@dataclass(frozen=True)
class GraspScene:
    table_height: float = 0.4
    cube_size: float = 0.04
    cube_mass: float = 0.05
    friction: float = 1.0
    cube_xy: tuple[float, float] = (0.45, 0.0)
    lift_height: float = 0.10
    hold_seconds: float = 1.0
    max_object_speed: float = 0.10
    franka_usd: str | None = None

    def __post_init__(self):
        positive = ('table_height', 'cube_size', 'cube_mass', 'lift_height',
                    'hold_seconds', 'max_object_speed')
        for name in (*positive, 'friction'):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f'{name} must be a finite number')
            if value < 0 or (name in positive and value == 0):
                raise ValueError(f'{name} is out of range')
        if not 0.02 <= self.cube_size <= 0.06:
            raise ValueError('Step 1 cube_size must be between 0.02 and 0.06 m')
        if (len(self.cube_xy) != 2 or any(isinstance(v, bool) or
                not isinstance(v, (float, int)) or not math.isfinite(v) for v in self.cube_xy)
                or not 0.3 <= self.cube_xy[0] <= 0.6 or abs(self.cube_xy[1]) > 0.2):
            raise ValueError('cube_xy must be inside the commissioned Franka workspace')
        if self.franka_usd is not None and (not isinstance(self.franka_usd, str) or not self.franka_usd):
            raise ValueError('franka_usd must be a nonempty path')

    @classmethod
    def from_dict(cls, value=None):
        value = dict(value or {})
        if set(value) - {f.name for f in fields(cls)}:
            raise ValueError('Unknown grasp scene parameter')
        if 'cube_xy' in value:
            value['cube_xy'] = tuple(value['cube_xy'])
        return cls(**value)

    def to_dict(self):
        return asdict(self)


class LiftMonitor:
    """Require a continuous, current lift-and-hold interval, never a past peak."""
    def __init__(self, scene: GraspScene, control_hz=20):
        self.scene = scene
        self.required_steps = math.ceil(scene.hold_seconds * control_hz)
        self.stable_steps = 0
        self.height = 0.0
        self.peak_height = 0.0
        self.speed = 0.0
        self.dropped = False

    def update(self, center_z, speed):
        self.height = float(center_z - self.scene.table_height - self.scene.cube_size / 2)
        self.speed = float(speed)
        self.peak_height = max(self.peak_height, self.height)
        if self.peak_height >= self.scene.lift_height and self.height < 0.02:
            self.dropped = True
        if (math.isfinite(self.height) and math.isfinite(self.speed)
                and self.height >= self.scene.lift_height
                and self.speed <= self.scene.max_object_speed):
            self.stable_steps += 1
        else:
            self.stable_steps = 0

    def report(self):
        return {'task_success': self.stable_steps >= self.required_steps,
                'lift_height_m': self.height, 'peak_lift_height_m': self.peak_height,
                'stable_steps': self.stable_steps, 'required_stable_steps': self.required_steps,
                'object_speed_m_s': self.speed, 'dropped': self.dropped,
                'source': 'isaac_franka/physical_lift_and_hold',
                'policy_access': False, 'state_assisted': True}
