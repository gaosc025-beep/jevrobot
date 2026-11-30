"""Anonymous binary finger-touch sensing at the simulator/device boundary."""
from __future__ import annotations

import math

from jev_robot.client import JevError


FINGER_CONTACT_METRICS = {
    "robot.left_contact": "left",
    "robot.right_contact": "right",
    "robot.bilateral_contact": "bilateral",
}
FINGER_CONTACT_SOURCE = "tactile/simulated_finger_contact"
FINGER_CONTACT_SEMANTICS = (
    "Current binary contact with non-robot geometry at each finger. Bilateral means both fingers "
    "are touching, not necessarily the same object, an intended target or a secure grasp. "
    "No contacted object identities, poses, forces or support relations are reported."
)


def finger_contact_values(contacts):
    if contacts is None:
        return {}
    if (not isinstance(contacts, dict) or set(contacts) != {"left", "right"}
            or any(value is not None and type(value) is not bool for value in contacts.values())):
        raise JevError("Finger contact feedback requires left/right Boolean or unknown readings")
    left, right = contacts["left"], contacts["right"]
    bilateral = False if left is False or right is False else (True if left is True and right is True else None)
    values = {**contacts, "bilateral": bilateral}
    return {metric: values[side] for metric, side in FINGER_CONTACT_METRICS.items()}


class MujocoFingerContactSensor:
    def __init__(self, env):
        arm = env.robots[0]
        gripper = arm.gripper["right"]
        model = env.sim.model
        self.fingers = {
            side: {model.geom_name2id(name) for name in gripper.important_geoms[side + "_finger"]}
            for side in ("left", "right")
        }
        if not all(self.fingers.values()):
            raise JevError("Finger touch sensing requires calibrated left and right finger geometry")
        self.robot_geoms = {model.geom_name2id(name)
            for name in [*arm.robot_model.contact_geoms, *gripper.contact_geoms]}
        self.robot_geoms.update(set().union(*self.fingers.values()))
        self.data = env.sim.data

    def read(self):
        touching = {"left": False, "right": False}
        for index in range(self.data.ncon):
            contact = self.data.contact[index]
            pair = {int(contact.geom1), int(contact.geom2)}
            if not pair & self.robot_geoms or not pair - self.robot_geoms:
                continue
            if not math.isfinite(contact.dist):
                raise JevError("Nonfinite finger touch measurement")
            if contact.dist > 0:
                continue
            for side, geoms in self.fingers.items():
                touching[side] |= bool(pair & geoms)
        return touching
