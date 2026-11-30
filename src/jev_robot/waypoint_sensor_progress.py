"""Measured sensor-only diagnostics; never change acceptance or command a motion."""
from __future__ import annotations

from itertools import product

import numpy as np
from scipy.spatial.transform import Rotation

from jev_robot.waypoint_conditions import evaluate, fact
from jev_robot.waypoint_schema import condition_nodes
from jev_robot.waypoint_sensor_geometry import plane_sample_relation

VISUAL_STALL_WAITS = 6
VISUAL_STALL_SECONDS = .75


def redundant_visual_wait(active, observation, spec):
    """Do not finish an already-satisfied visual check against a false official result."""
    evaluation = observation["evaluation"]
    if (evaluation.get("official_evaluator_access") != "task_success_boolean_only"
            or evaluation["task_success"] is not False or active.poses
            or any(task.mode != "wait" or task.done_hold_seconds > 0 for task in active.plan.subtasks)
            or active.plan.completion.temporal.mode != "current"
            or evaluate(active.plan.completion.test, observation, active, final_pose=True) is not True):
        return False
    return any(node.kind == "fact_equals" and node.value is True
               and spec.metrics[node.fact_ref].source == "sensor_verifier/current_rgb_and_feedback"
               and evaluate(node, observation, active) is True
               for node in condition_nodes(active.plan.completion.test))


def surface_tcp_relations(observation):
    tcp = fact(observation, "robot.tcp_position")
    if tcp is None:
        return {}
    quaternion = fact(observation, "robot.tcp_orientation")
    rotation = None if quaternion is None else Rotation.from_quat(quaternion).as_matrix()
    tool = observation.get("robot", {}).get("tool", {}).get("geometry", {})
    axis, pad = tool.get("jaw_closing_axis_tcp"), tool.get("contact_pad_midpoint_tcp")
    result = {}
    for name, geometry in observation.get("geometry", {}).items():
        position = fact(observation, name + ".position")
        if position is None:
            continue
        offset = np.asarray(position) - tcp
        relation = {"visible_median_minus_tcp_world_m": offset.tolist(),
                    "motion_coupled": fact(observation, name + ".motion_coupled")}
        if rotation is not None:
            relation["visible_median_tcp_m"] = (offset @ rotation).tolist()
            if pad is not None:
                relation["visible_median_minus_pad_midpoint_tcp_m"] = (offset @ rotation - pad).tolist()
            samples = np.asarray(geometry.get("surface_samples_world_m", []), dtype=float)
            if samples.ndim == 2 and samples.shape[1] == 3 and len(samples):
                local = (samples - tcp) @ rotation
                relation["sample_bounds_tcp_m"] = [local.min(axis=0).tolist(), local.max(axis=0).tolist()]
                if axis is not None and np.linalg.norm(axis) > 0:
                    span = float(np.ptp(local @ (np.asarray(axis) / np.linalg.norm(axis))))
                    relation["sample_span_along_jaw_axis_m"] = span
                    aperture = fact(observation, "robot.gripper_aperture_m")
                    if aperture is not None:
                        relation["aperture_minus_sample_span_m"] = float(aperture - span)
        result[name] = relation
    return result


def surface_clearance_evidence(observation, *, sensor_views=None):
    """Compare the calibrated tool and current co-moving samples to finite patches."""
    tcp, quaternion = (fact(observation, reference) for reference in (
        "robot.tcp_position", "robot.tcp_orientation"))
    if tcp is None or quaternion is None:
        return {}
    tool = observation.get("robot", {}).get("tool", {}).get("geometry", {})
    box = tool.get("collision_aabb_tcp", {})
    low = np.asarray(box.get("minimum", []), dtype=float)
    high = np.asarray(box.get("maximum", []), dtype=float)
    corners = None
    if (tool.get("frame") == "encoder_reported_tcp" and tool.get("units") == "m"
            and low.shape == high.shape == (3,) and np.isfinite(low).all() and np.isfinite(high).all()
            and np.all(low <= high)):
        local = np.array(list(product(*zip(low, high))))
        corners = local @ Rotation.from_quat(quaternion).as_matrix().T + tcp
    geometry = {name: shape for name, shape in observation.get("geometry", {}).items()
                if shape.get("coordinate_frame") == "world"}
    visible, coupled = {}, {}
    for name, shape in geometry.items():
        samples = np.asarray(shape.get("surface_samples_world_m", []), dtype=float)
        if samples.ndim == 2 and samples.shape[1] == 3 and len(samples) and np.isfinite(samples).all():
            visible[name] = samples
            if fact(observation, name + ".motion_coupled") is True:
                coupled[name] = samples

    def relations(plane, *, exclude=None):
        tcp_relation = plane_sample_relation([tcp], plane)
        if tcp_relation is None:
            return None
        return {"tcp_signed_distance_m": tcp_relation["signed_distance_range_m"][0],
            "tool_envelope": None if corners is None else plane_sample_relation(corners, plane),
            "visible_samples": {name: {**plane_sample_relation(samples, plane),
                "motion_coupled": fact(observation, name + ".motion_coupled")}
                for name, samples in visible.items() if name != exclude},
            "co_moving_visible_samples": {name: plane_sample_relation(samples, plane)
                for name, samples in coupled.items() if name != exclude}}

    patches = []
    for name, shape in geometry.items():
        for index, plane in enumerate(shape.get("surface_planes", [])):
            relation = relations(plane, exclude=name)
            if relation is not None:
                patches.append({"entity_id": name, "plane_index": index, **relation})
    local, historical = [], []
    if sensor_views is not None:
        for camera, regions in sensor_views.get("current_local_scene_patches", {}).get("views", {}).items():
            for name, region in regions.items():
                for index, plane in enumerate(region.get("surface_planes", [])):
                    relation = relations(plane)
                    if relation is not None:
                        local.append({"camera": camera, "query_region_id": name, "plane_index": index,
                            "current_measurement": True, **relation})
        for index, record in enumerate(sensor_views.get("historical_local_scene_patches", {}).get("records", [])):
            relation = relations(record.get("surface_plane", {}))
            if relation is not None:
                historical.append({"record_index": index, "capture_ref": record.get("capture_ref"),
                    "query_region_id": record.get("query_region_id"),
                    "age_physics_seconds": record.get("age_physics_seconds"),
                    "current_measurement": False, "static_patch_assumption_verified": False, **relation})
    local = sorted(local, key=lambda item: abs(item["tcp_signed_distance_m"]))[:24]
    return {"observation_id": observation["observation_id"], "physics_step": observation["physics_step"],
        "tool_envelope": None if corners is None else {"source": tool.get("source"),
            "bounds_world_m": [corners.min(axis=0).tolist(), corners.max(axis=0).tolist()]},
        "patch_relations": patches,
        "local_patch_relations": local, "historical_patch_relations": historical,
        "semantics": "Current measurements only. Plane sign follows normal_world, not a safe side. "
            "projection_bounds_overlap is a broad-phase rectangle test, not contact or occupied area; "
            "patch holes and extrapolation remain unknown. Tool bounds conservatively cover the jaw range, "
            "not the arm or held object. Co-moving samples are partial visible surfaces, not a secure grasp, "
            "the physical bottom or a guaranteed future rigid transform. No collision, passage ceiling, "
            "full clearance or task infeasibility is established by these ranges. visible_samples remain "
            "current measurements when motion coupling is false/unknown, never certified carried geometry. "
            "Local query membership is not patch identity. Historical relations assume an unchanged old "
            "finite patch only for conditional planning; they are not current measurements or executable facts."}


def endpoint_effect_mismatch(active, task, observation, channel_errors):
    if not active.poses or active.cursor != len(active.poses) - 1:
        return None
    motor_tasks = [item for item in active.plan.subtasks if item.mode in {"translate", "rotate", "pose"}]
    if task.mode == "wait":
        if (not motor_tasks or active.plan.completion.temporal.mode != "current"
                or any(active.subtask_states[item.id] != "completed" for item in motor_tasks)):
            return None
        condition = active.plan.completion.test
        pose_conditions = [condition, *[item.done_when for item in motor_tasks]]
    elif task.mode in {"translate", "rotate", "pose"}:
        if not channel_errors or any(item["error_class"] != "within_tolerance" for item in channel_errors.values()):
            return None
        condition, pose_conditions = task.done_when, [task.done_when]
    else:
        return None
    if not any(node.kind == "pose_reached" and evaluate(node, observation, active, final_pose=True) is True
               for condition in pose_conditions for node in condition_nodes(condition)):
        return None

    def unmet(condition):
        if evaluate(condition, observation, active, final_pose=True) is True:
            return []
        if condition.kind == "all":
            results = [unmet(child) for child in condition.conditions]
            return None if any(result is None for result in results) else [item for result in results for item in result]
        if condition.kind == "metric_compare" and evaluate(condition, observation, active) is False:
            value = fact(observation, condition.metric_ref)
            return [{"condition": condition.model_dump(), "measured_value": value,
                     "required_minus_measured": condition.value - value}]
        return None

    failures = unmet(condition)
    if not failures:
        return None
    if task.mode == "wait":
        if fact(observation, "robot.gripper_command") != "closed":
            return None
        for failure in failures:
            item = observation["facts"][failure["condition"]["metric_ref"]]
            if (item["unit"] != "m" or not item["source"].startswith("rgbd/")
                    or fact(observation, item["entity_id"] + ".motion_coupled") is not True):
                return None
    return {"subtask": task.id, "cause": "endpoint_reached_effect_unsatisfied",
            "unmet_effects": failures, "channel_errors": channel_errors,
            "measured_tcp_position_world_m": fact(observation, "robot.tcp_position"),
            "declared_endpoint_world_m": active.poses[-1]["position"],
            "surface_tcp_relations": surface_tcp_relations(observation),
            "no_motion_executed": True, "original_conditions_unchanged": True,
            "diagnosis": "The declared endpoint is reached but its numeric effect is not. "
                "Repeating held channels cannot correct a spatial error. Reconcile the bounded target "
                "with measured visible surfaces, or explicitly plan a wait if the effect is still evolving."}


def _unknown_visual_conditions(condition, active, observation, spec):
    result = evaluate(condition, observation, active, final_pose=True)
    if result is True:
        return set()
    if condition.kind == "all":
        children = [_unknown_visual_conditions(child, active, observation, spec) for child in condition.conditions]
        return None if any(child is None for child in children) else set().union(*children)
    if condition.kind == "local_completion" and active.plan.completion.temporal.mode in {"current", "continuous"}:
        return _unknown_visual_conditions(active.plan.completion.test, active, observation, spec)
    if condition.kind == "fact_equals" and result is None:
        reference = condition.fact_ref
        if spec.metrics[reference].source.startswith("sensor_verifier/"):
            return {reference}
    return None


def _measured_state(observation, spec):
    references = ["robot.tcp_position", "robot.tcp_orientation", "robot.gripper_command",
                  "robot.gripper_aperture_m", *[name + ".position" for name in spec.entities if name != "robot"]]
    values = {name: fact(observation, name) for name in references}
    if any(value is None for value in values.values()):
        return None
    return {"values": values, "joints": observation["robot"]["joint_positions"],
            "visual_motion": {name: shape["visual_motion"] for name, shape in observation.get("geometry", {}).items()
                              if "visual_motion" in shape}}


def _stationary(origin, current):
    if origin is None or current is None:
        return False
    before, after = origin["values"], current["values"]
    if before.keys() != after.keys() or before["robot.gripper_command"] != after["robot.gripper_command"]:
        return False
    for name in before:
        if name.endswith(".position") or name in {"robot.tcp_position", "robot.gripper_aperture_m"}:
            if np.linalg.norm(np.asarray(before[name]) - after[name]) > .0005:
                return False
    rotation = Rotation.from_quat(before["robot.tcp_orientation"]).inv() * Rotation.from_quat(after["robot.tcp_orientation"])
    if rotation.magnitude() > .005:
        return False
    if (len(origin["joints"]) != len(current["joints"])
            or np.max(np.abs(np.asarray(origin["joints"]) - current["joints"])) > .002):
        return False
    if origin["visual_motion"].keys() != current["visual_motion"].keys():
        return False
    for name, previous in origin["visual_motion"].items():
        latest = current["visual_motion"][name]
        if (previous["epoch"] != latest["epoch"] or np.linalg.norm(np.asarray(previous["translation_world_m"])
                - latest["translation_world_m"]) > .0005):
            return False
    return True


class SensorWaitProgress:
    def __init__(self):
        self.key = self.origin = self.last_seconds = None
        self.count = 0

    def record(self, active, task, before, after, execution, spec, *, ignore_sensor_effects=False):
        unknown = _unknown_visual_conditions(task.done_when, active, before, spec)
        completion_unknown = _unknown_visual_conditions(active.plan.completion.test, active, before, spec)
        enabled = active.enabled(before, ignore_sensor_effects=ignore_sensor_effects)
        valid = (task.mode == "wait" and task.repeat_policy == "until_done" and unknown
                 and active.plan.completion.temporal.mode in {"current", "continuous"} and completion_unknown is not None
                 and len(enabled) == 1 and enabled[0].id == task.id
                 and execution.get("stop_reason") == "block_complete" and execution["actual_seconds"] > 0
                 and after["sim_seconds"] > before["sim_seconds"]
                 and before["episode_id"] == after["episode_id"] == active.episode_id)
        if not valid:
            self.key = self.origin = self.last_seconds = None
            self.count = 0
            return None
        unknown = unknown | completion_unknown
        key = (active.id, task.id, before["episode_id"], tuple(sorted(unknown)))
        measured_before, measured_after = _measured_state(before, spec), _measured_state(after, spec)
        if (key != self.key or self.last_seconds is None or before["sim_seconds"] < self.last_seconds
                or not _stationary(self.origin, measured_before)):
            self.key, self.origin, self.count = key, measured_before, 0
            self.started_seconds = before["sim_seconds"]
        self.last_seconds = after["sim_seconds"]
        if not _stationary(self.origin, measured_after):
            self.key = self.origin = None
            self.count = 0
            return None
        self.count += 1
        observed_seconds = after["sim_seconds"] - self.started_seconds
        if self.count < VISUAL_STALL_WAITS or observed_seconds + 1e-9 < VISUAL_STALL_SECONDS:
            return None
        return {"subtask": task.id, "unknown_visual_facts": sorted(unknown),
                "consecutive_physical_waits": self.count,
                "observed_wait_seconds": observed_seconds,
                "required_temporal": active.plan.completion.temporal.model_dump(),
                "continuous_since_sim_seconds": active.completion_clock.since,
                "measured_motion_scope": "TCP, joint encoders, gripper aperture and registered visible surfaces; "
                    "not a claim of pixel-identical images or a known task outcome",
                "original_conditions_unchanged": True, "completed": False,
                "diagnosis": "Repeated physical waits left the visual outcome unresolved without measurable "
                    "robot or surface motion. This is missing evidence, not confirmed failure or success. "
                    "Unknown visual evidence cannot start or extend a required continuous hold. "
                    "Use the current views to decide a bounded safe viewpoint change or another evidence-gathering "
                    "action; another unchanged snapshot/wait alone is unlikely to resolve the ambiguity."}
