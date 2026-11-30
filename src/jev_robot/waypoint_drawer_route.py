"""Resolve a staged drawer deposit against the measured grasp at carry handoff."""
from dataclasses import replace

import numpy as np
from scipy.spatial.transform import Rotation

from jev_robot.waypoint_conditions import fact
from jev_robot.waypoint_schema import MAX_PATH_POSES


def fit_top_entry(active, carry, observation, guard, relation, *, scene_points=None):
    """Fit the declared cross/lower/open tail before its first lateral command."""
    plan = active.plan
    if (not plan.staged_path or active.frame_id != "world" or plan.goal_links != [relation.goal_id]
            or active.decisions[carry.id] or carry.mode != "translate" or set(carry.axes) != {"x", "y"}):
        return None
    stages = plan.subtasks[plan.subtasks.index(carry):]
    release_index = next((i for i, task in enumerate(stages) if task.gripper_target == "open"), None)
    if release_index is None or release_index < 2:
        return None
    lowering, exit_stages = stages[1:release_index], stages[release_index + 1:]
    if (any(task.mode != "translate" or "z" not in task.axes for task in lowering)
            or (exit_stages and not (len(exit_stages) == 1 and exit_stages[0].axes == ["z"]))
            or any(task.contact_profile_ref is not None for task in stages)):
        return None
    cross, bottom = carry.end_pose_index, lowering[-1].end_pose_index
    previous = active._previous_staged_motion(carry)
    first = previous.end_pose_index + 1 if previous is not None else 0
    # Intermediate transit points can encode a separate obstacle detour. Keep that route intact.
    if cross != first or active.cursor > first:
        return None
    heights = np.asarray([pose["position"][2] for pose in active.poses[cross:bottom + 1]])
    if not np.all(np.diff(heights) < 0.):
        return None
    quaternion = fact(observation, "robot.tcp_orientation")
    if quaternion is None:
        return None
    wrist = Rotation.from_quat(quaternion)
    tolerance = plan.motion.segment_orientation_tolerance_rad
    if any(not all(pose["position_mask"]) or not pose["orientation_constrained"] or
           (Rotation.from_matrix(pose["orientation"]) * wrist.inv()).magnitude() > tolerance
           for pose in active.poses[first:]):
        return None
    hint = guard.top_entry_hint(relation, observation, scene_points=scene_points)
    if hint is None:
        return None
    hover = np.array(hint["transfer_tcp_world_m"])
    release = np.array(hint["release_tcp_world_m"])
    # Keep each declared descent stop at its fraction of the measured vertical route.
    progress = (heights - heights[0]) / (heights[-1] - heights[0])
    positions = [hover + t * (release - hover) for t in progress]
    if exit_stages:
        positions.append(np.array(hint["withdraw_tcp_world_m"]))
        if len(positions) != len(active.poses) - first:
            return None
    approach = hint["approach_tcp_world_m"]
    if approach is not None:
        if len(active.poses) == MAX_PATH_POSES:
            return None
        positions.insert(0, np.array(approach))
    resolved = [{**active.poses[first], "position": point.tolist(), "orientation": wrist.as_matrix().tolist()}
                for point in positions]
    poses = [*active.poses[:first], *resolved]
    # Keep the emitted plan, path cursor, stage endpoints and encoder targets in the same frame.
    template = plan.motion.poses[first]
    targets = [template.model_copy(update={
        "position": template.position.model_copy(update={"mode": "target", "value_m": pose["position"]}),
        "orientation": template.orientation.model_copy(update={"mode": "target", "quaternion_xyzw": quaternion})})
        for pose in resolved]
    motion = plan.motion.model_copy(update={"poses": [*plan.motion.poses[:first], *targets]})
    subtasks = plan.subtasks.copy()
    if approach is not None:
        for task in stages:
            if task.end_pose_index is not None:
                update = {"end_pose_index": task.end_pose_index + 1}
                if task is carry:
                    update["axes"] = ["x", "y", "z"]
                subtasks[subtasks.index(task)] = task.model_copy(update=update)
    fitted = replace(active, plan=plan.model_copy(update={"motion": motion, "subtasks": subtasks}),
                     poses=poses, nominal_stage_positions=tuple(pose["position"] for pose in poses))
    return fitted, first, hint
