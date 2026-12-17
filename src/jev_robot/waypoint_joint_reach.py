"""Encoder-seeded Panda reach and wrist clearance before a mug waypoint is armed."""

import numpy as np
from scipy.spatial.transform import Rotation

from jev_robot.embodied_motion import IK_POSITION_TOLERANCE_M, MotionRejected
from jev_robot.waypoint_sensor_mug import mug_goal

# RoboLab grasp TCP to flange, plus the fixed flange offset to panda_link7.
# The radius is the Franka RMPflow body cylinder endpoint at panda_link7.
_WRIST_OFFSET_M = .1034 + .107
_WRIST_RADIUS_M = .05


def _support_planes(supports):
    """Accept a measured horizontal top, confined to its observed XY extent."""
    for name, surface in supports:
        bounds = np.asarray(surface.get("bounds_world_m"))
        point = np.asarray(surface.get("position"))
        if (bounds.shape == (2, 3) and point.shape == (3,)
                and abs(bounds[1, 2] - point[2]) <= IK_POSITION_TOLERANCE_M):
            yield name, bounds[:, :2], float(point[2])


def _wrist_conflict(start, poses, planes):
    # A point IK solution can put the wrist *under* a still elevated TCP.
    # Follow the same projected translation and SO(3) segment as preview_path.
    position, rotation = np.asarray(start["position"]), np.asarray(start["orientation"])
    initial = position - _WRIST_OFFSET_M * rotation[:, 2]
    for index, pose in enumerate(poses):
        basis = np.asarray(pose["position_basis"])[:, pose["position_mask"]]
        delta = basis @ (basis.T @ (np.asarray(pose["position"]) - position))
        desired = np.asarray(pose["orientation"]) if pose["orientation_constrained"] else rotation
        turn = Rotation.from_matrix(desired @ rotation.T).as_rotvec()
        length = np.linalg.norm(delta) + _WRIST_OFFSET_M * np.linalg.norm(turn)
        # Bound allocation even for a malformed, wildly out-of-reach proposal.
        samples = int(np.clip(np.ceil(length / IK_POSITION_TOLERANCE_M), 1, 1024))
        fractions = np.arange(1, samples + 1)[:, None] / samples
        axes = Rotation.from_rotvec(fractions * turn).apply(rotation[:, 2])
        wrist = position + fractions * delta - _WRIST_OFFSET_M * axes
        for name, (low, high), level in planes:
            minimum_z = level + _WRIST_RADIUS_M
            # If already in contact, permit a path moving away from the support.
            if np.all((low <= initial[:2]) & (initial[:2] <= high)):
                minimum_z = min(minimum_z, initial[2])
            inside = np.all((low <= wrist[:, :2]) & (wrist[:, :2] <= high), axis=1)
            blocked = np.flatnonzero(inside & (wrist[:, 2] < minimum_z - IK_POSITION_TOLERANCE_M))
            if len(blocked):
                sample = blocked[np.argmin(wrist[blocked, 2])]
                return {"reason": "wrist_support_clearance", "pose_index": index,
                        "segment_fraction": float(fractions[sample, 0]), "support": name,
                        "part": "panda_link7", "support_z_m": level,
                        "wrist_center_z_m": round(float(wrist[sample, 2]), 5),
                        "required_clearance_m": _WRIST_RADIUS_M}
        position, rotation = position + delta, desired


def mug_path_conflict(preview, poses, *, start=None, supports=()):
    """Return a local conflict, not a certificate of collision-free execution."""
    if not poses:
        return None
    common = {"kind": "mug_joint_reach", "physics_advanced": False, "no_motion_applied": True}
    if start and (planes := tuple(_support_planes(supports))):
        if hit := _wrist_conflict(start, poses, planes):
            return {**common, **hit}
    if not callable(preview):
        return None
    try:
        preview(poses)
    except MotionRejected as error:
        details = error.details or {}
        if details.get("kind") != "cartesian_path_preview":
            raise
        return {**details, **common, "reason": "bounded_ik"}


def check_mug_reach(robot, active, spec, observation=None):
    """Check every resolved pose in a mug task, including the post-turn descent."""
    if (not active.poses or not spec.source.startswith("robot_sensors/")
            or spec.tool.get("geometry", {}).get("source") != "robolab_panda_gripper_open_target"):
        return
    targets = []
    for name, entity in spec.entities.items():
        if entity.kind != "rigid_body" or not entity.interactive:
            continue
        goal = mug_goal(name, entity.mechanics, spec.goal_tree)
        if goal and (goal["id"] in active.plan.goal_links or
                     (spec.goal_tree.get("id") in active.plan.goal_links and name in active.plan.focus_entity_ids)):
            targets.append(name)
    if not targets:
        return
    geometry = (observation or {}).get("geometry", {})
    supports = [(name, geometry[name]) for name, entity in spec.entities.items()
                if entity.mechanics.get("measurement_role") == "support_surface" and name in geometry]
    conflict = mug_path_conflict(getattr(robot, "preview_waypoint_path", None), active.poses,
                                 start=active.start_pose, supports=supports)
    if conflict:
        conflict["goal_links"] = list(active.plan.goal_links)
        if len(targets) == 1:
            conflict["target"] = targets[0]
        elif active.pickup_target in targets:
            conflict["target"] = active.pickup_target
        cause = ("The measured support blocks the wrist" if conflict["reason"] == "wrist_support_clearance"
                 else "Bounded IK failed from the current joint posture")
        raise MotionRejected(f"{cause} on the path to pose {conflict['pose_index']}. "
                             "Plan a clear approach and a reachable set-down together. "
                             "For an inverted mug, set it on its side before a separate rim grasp.",
                             details=conflict)
