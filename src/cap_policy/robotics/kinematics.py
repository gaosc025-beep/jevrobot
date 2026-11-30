"""Robot forward kinematics from encoders and a fixed installation calibration.

No simulator import, live site/body poses, scene state or object model is used.
The same computation can consume real joint encoder measurements.
"""

from __future__ import annotations

import json

import numpy as np

from cap_policy import PACKAGE_ROOT


class PandaKinematics:
    def __init__(self, calibration: dict | None = None):
        if calibration is None:
            path = PACKAGE_ROOT / "assets" / "panda_kinematics.json"
            calibration = json.loads(path.read_text())
        self._base = self._transform(
            calibration["base_position"], calibration["base_quaternion_wxyz"]
        )
        self.joint_limits = np.asarray(calibration.get('joint_limits_rad', []), dtype=float)
        self._joints = [
            self._transform(link["position"], link["quaternion_wxyz"])
            for link in calibration["joints"]
        ]
        if len(self._joints) != 7:
            raise ValueError("Panda kinematics calibration must define seven joints")
        self._tool = np.eye(4)
        for link in calibration["tool_chain"]:
            self._tool = self._tool @ self._transform(link["position"], link["quaternion_wxyz"])

    @staticmethod
    def _transform(position: list, quaternion: list) -> np.ndarray:
        quat = np.asarray(quaternion, dtype=float)
        quat /= np.linalg.norm(quat)
        w, x, y, z = quat
        rotation = np.array(
            [
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
            ]
        )
        transform = np.eye(4)
        transform[:3, :3] = rotation
        transform[:3, 3] = position
        return transform

    def forward(self, joint_positions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        angles = np.asarray(joint_positions, dtype=float)
        if angles.shape != (7,) or not np.isfinite(angles).all():
            raise ValueError("joint_positions must contain seven finite encoder angles")
        transform = self._base.copy()
        for fixed, angle in zip(self._joints, angles):
            sine, cosine = np.sin(angle), np.cos(angle)
            hinge = np.array(
                [
                    [cosine, -sine, 0, 0],
                    [sine, cosine, 0, 0],
                    [0, 0, 1, 0],
                    [0, 0, 0, 1],
                ]
            )
            transform = transform @ fixed @ hinge
        transform = transform @ self._tool
        return transform[:3, 3].copy(), transform[:3, :3].copy()
