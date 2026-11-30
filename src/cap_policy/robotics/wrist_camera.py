"""Eye-in-hand calibration from fixed mounting geometry and encoder FK.

No live simulator camera/site/body pose enters this sensor interface. The
near/far planes belong to the same calibrated environment as the fixed camera.
"""
from __future__ import annotations

import json

import numpy as np

from cap_policy import PACKAGE_ROOT
from cap_policy.robotics.observation import WRIST_SENSOR, WRIST_SIZE
from cap_policy.robotics.perception import CameraCalibration


class WristCameraModel:
    def __init__(self, *, near_m, far_m):
        document = json.loads((PACKAGE_ROOT / 'assets' / 'wrist_camera.json').read_text())
        if (document.get('schema_version') != 1 or document.get('sensor_name') != WRIST_SENSOR
                or document.get('width') != WRIST_SIZE or document.get('height') != WRIST_SIZE):
            raise ValueError('Invalid wrist mounting calibration')
        self._mount = CameraCalibration(
            name=WRIST_SENSOR, width=WRIST_SIZE, height=WRIST_SIZE,
            intrinsics=document['intrinsics'], camera_to_world=document['eef_to_camera'],
            near_m=near_m, far_m=far_m)

    def at_pose(self, position, rotation):
        """Freeze camera-to-world for the same encoder/control tick as the RGB-D."""
        world_eef = np.eye(4)
        world_eef[:3, :3] = rotation
        world_eef[:3, 3] = position
        return CameraCalibration(
            name=WRIST_SENSOR, width=WRIST_SIZE, height=WRIST_SIZE,
            intrinsics=self._mount.intrinsics,
            camera_to_world=world_eef @ self._mount.camera_to_world,
            near_m=self._mount.near_m, far_m=self._mount.far_m)
