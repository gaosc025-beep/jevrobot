"""Three-valued conditions and physics-time evidence; no eval or arbitrary paths."""
from __future__ import annotations

import operator
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from jev_robot.waypoint_schema import condition_nodes


def all_true(values):
    values = list(values)
    if any(value is False for value in values):
        return False
    return True if all(value is True for value in values) else None


def any_true(values):
    values = list(values)
    if any(value is True for value in values):
        return True
    return False if all(value is False for value in values) else None


def fact(observation, reference):
    item = observation["facts"].get(reference)
    if not item or item["availability"] != "known":
        return None
    if item.get("episode_id") != observation["episode_id"] or item.get("physics_step") != observation["physics_step"]:
        return None
    return item["value"]


class EventLedger:
    def __init__(self):
        self.episode = None
        self.entries = []
        self.previous = {}
        self.sequence = 0

    def sample(self, observation, definitions):
        if observation["episode_id"] != self.episode:
            self.episode = observation["episode_id"]
            self.entries.clear()
            self.previous.clear()
            self.sequence = 0
        for name, reference in definitions.items():
            value = fact(observation, reference)
            if value is True and self.previous.get(name) is False:
                self.sequence += 1
                self.entries.append({"event_ref": name, "sequence": self.sequence,
                    "episode_id": self.episode, "physics_step": observation["physics_step"],
                    "sim_seconds": observation["sim_seconds"], "source": reference})
                self.entries[:] = self.entries[-2048:]
            self.previous[name] = value

    def observed(self, name, activation_sequence, episode):
        return any(event["event_ref"] == name and event["sequence"] > activation_sequence
                   and event["episode_id"] == episode for event in self.entries)


def pose_error(observation, pose):
    p = fact(observation, "robot.tcp_position")
    q = fact(observation, "robot.tcp_orientation")
    if p is None or q is None:
        return None
    rotation = Rotation.from_quat(q).as_matrix()
    return np.asarray(pose["position"]) - p, Rotation.from_matrix(
        np.asarray(pose["orientation"]) @ rotation.T).as_rotvec()


def evaluate(condition, observation, active=None, *, final_pose=False, pose_index=None):
    kind = condition.kind
    if kind in {"all", "any"}:
        values = (evaluate(child, observation, active, final_pose=final_pose, pose_index=pose_index)
                  for child in condition.conditions)
        return (all_true if kind == "all" else any_true)(values)
    if kind == "not":
        result = evaluate(condition.condition, observation, active, final_pose=final_pose, pose_index=pose_index)
        return None if result is None else not result
    if kind == "metric_compare":
        value = fact(observation, condition.metric_ref)
        if value is None:
            return None
        compare = {"lt": operator.lt, "le": operator.le, "gt": operator.gt, "ge": operator.ge,
                   "eq": operator.eq, "ne": operator.ne}[condition.op]
        return bool(compare(value, condition.value))
    if kind == "fact_equals":
        value = fact(observation, condition.fact_ref)
        return None if value is None else value == condition.value
    if kind == "event_observed":
        if active is None:
            return None
        return any(event["event_ref"] == condition.event_ref
                   and event["sequence"] > active.activation_sequence
                   and event["episode_id"] == active.episode_id for event in observation["events"])
    if kind == "elapsed_time":
        if active is None or observation["episode_id"] != active.episode_id:
            return None
        return observation["sim_seconds"] - active.activated_seconds + 1e-9 >= condition.seconds
    if kind == "local_completion":
        if (active is None or observation["episode_id"] != active.episode_id
                or active.completion_clock.last_step != observation["physics_step"]
                or active.completion_clock.last_time != observation["sim_seconds"]):
            return None
        return active.last_completion
    if kind == "pose_reached":
        if active is None or not active.poses:
            return None
        index = (len(active.poses) - 1 if final_pose else active.cursor) if pose_index is None else pose_index
        if active.plan.motion.kind == "path" and active.cursor != index:
            return False
        pose = active.poses[index]
        error = pose_error(observation, pose)
        if error is None:
            return None
        dp, dr = error
        local = dp @ np.asarray(pose["position_basis"])
        position = float(np.linalg.norm(local[pose["position_mask"]])) if any(pose["position_mask"]) else 0.
        angle = float(np.linalg.norm(dr)) if pose["orientation_constrained"] else 0.
        return bool(position <= condition.position_tolerance_m and angle <= condition.orientation_tolerance_rad)
    raise ValueError("Unregistered condition kind")


def validate_condition(condition, spec, *, has_motion, allow_local_completion=False, disallowed_kinds=()):
    nodes = list(condition_nodes(condition))
    if len(nodes) > 96:
        raise ValueError("Condition exceeds 96 nodes")
    for node in nodes:
        if node.kind in disallowed_kinds and node.kind != "local_completion":
            raise ValueError(f"{node.kind} is not allowed here. Use measured facts for guards, pose_reached for "
                             "motion completion, and elapsed_time only in effect tests, not to start motion.")
        if node.kind in {"metric_compare", "fact_equals"}:
            reference = node.metric_ref if node.kind == "metric_compare" else node.fact_ref
            definition = spec.metrics.get(reference)
            if definition is None:
                raise ValueError(f"Unregistered fact: {reference}")
            if node.kind == "metric_compare":
                if definition.kind != "number" or definition.unit != node.unit:
                    raise ValueError(f"Metric type/unit mismatch: {reference}")
            elif ((definition.kind == "bool" and type(node.value) is not bool)
                  or (definition.kind == "str" and type(node.value) is not str)
                  or definition.kind not in {"bool", "str"}):
                raise ValueError(f"Fact type mismatch: {reference}")
        elif node.kind == "event_observed" and node.event_ref not in spec.events:
            raise ValueError(f"Unregistered event: {node.event_ref}")
        elif node.kind == "pose_reached" and not has_motion:
            raise ValueError("Pose condition requires a motion reference")
        elif node.kind == "local_completion" and not allow_local_completion:
            raise ValueError("local_completion is allowed only in wait subtask done_when, never in completion or guards")


@dataclass
class CompletionClock:
    since: float | None = None
    last_step: int | None = None
    last_time: float | None = None

    def update(self, expression, observation, temporal, *, max_gap):
        now, step = observation["sim_seconds"], observation["physics_step"]
        if (self.last_step is not None and (step < self.last_step or now < self.last_time
                or now - self.last_time > max_gap + 1e-6)):
            self.since = None
        if expression is not True:
            self.since = None
        elif self.since is None:
            self.since = now
        self.last_step, self.last_time = step, now
        if expression is not True or temporal.mode != "continuous":
            return expression
        return now - self.since + 1e-9 >= temporal.hold_seconds
