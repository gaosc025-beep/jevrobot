"""RoboLab pose/hand primitives over native Franka IK, independent of LIBERO OSC."""
from __future__ import annotations

import numpy as np

from cap_policy.robotics.primitives import RobotPrimitives
from skillfactory.robolab.control import ROTATION_SCALE_RAD, TRANSLATION_SCALE_M


class RoboLabRobotPrimitives(RobotPrimitives):
    """Reuse sensor feedback, budgets and logging, not the LIBERO OSC command law."""

    def _action(self, target):
        position, orientation = self._pose()
        translation = np.asarray(target) - position
        translation *= min(1., .02 / max(np.linalg.norm(translation), 1e-12))
        rotation = self._rotation.from_matrix(self._initial_orientation @ orientation.T).as_rotvec()
        rotation *= min(1., .15 / max(np.linalg.norm(rotation), 1e-12))
        return np.r_[translation / TRANSLATION_SCALE_M, rotation / ROTATION_SCALE_RAD, self._gripper]

    def move_to(self, position, *, tolerance=.008, max_steps=None,
                quaternion_xyzw=None, orientation_tolerance=.08):
        # Absolute native IK must reach both pose components, including when
        # preserving the previously commanded orientation during translation.
        quaternion = (self._rotation.from_matrix(self._initial_orientation).as_quat()
                      if quaternion_xyzw is None else quaternion_xyzw)
        return super().move_to(position, tolerance=tolerance, max_steps=max_steps,
                               quaternion_xyzw=quaternion, orientation_tolerance=orientation_tolerance)
