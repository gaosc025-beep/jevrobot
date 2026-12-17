"""Sensor adapter boundary for the existing waypoint hierarchy, never a truth fallback."""
from __future__ import annotations

import copy
import importlib
import json
import os
import time
from functools import partial
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import Field

from cap_policy.runtime.runtime_support import _write_json
from jev_robot.client import JevError
from jev_robot.waypoint_conditions import EventLedger, fact
from jev_robot.waypoint_schema import StrictModel
from jev_robot.waypoint_task import TaskSpec

ADAPTER_ENV = "JEV_WAYPOINT_SENSOR_ADAPTER"
SENSOR_PROGRAM_PREFIX = "jev_robot_waypoint_hierarchical_sensors_"
TRUTH_PROFILE = "waypoint-hierarchy-truth-baseline-20261111"
SENSOR_PROFILE = "waypoint-hierarchy-robot-sensors-v1"
SENSOR_SOURCES = ("rgbd/", "encoder/", "tactile/", "force_torque/", "device_io/",
                  "sensor_fusion/", "sensor_verifier/", "robot_calibration/")

# This is intentionally compact: it travels with every sensor observation so
# planners can use truth-mode field names without confusing visible geometry
# with an unavailable hidden collision model.
SENSOR_GEOMETRY_CONTRACT = {
    "coordinate_frame": "world",
    "position": "median_of_current_valid_visible_surface_points",
    "bounds": "visible_surface_axis_aligned_p02_p98",
    "extent": "bounds_high_minus_low",
    "depth": "measurement_camera_optical_z_m",
    "principal_axes": "visible_surface_pca_not_object_orientation",
    "surface_planes": "measured_planar_patches_any_orientation_not_complete_support",
    "plane_xy_rows": "6x6_in_plane_bounds_world_xy_y_ascending_1_measured_0_unknown_no_free_space_claim",
    "plane_patch_coordinates": "tangent_axes_world_rows_u_v; bounds_plane_m_relative_to_point_world_m; "
                               "6x6_observed_rows_v_low_to_high_columns_u_low_to_high; 0_unknown",
    "passage_clearance": "outer_tops_and_visible_global_bounds_are_not_inner_passage_floor_or_ceiling; "
                         "finite_patch_overlap_and_tool_carried_swept_geometry_require_separate_evidence",
    "tool_envelope": "calibrated_TCP_box_is_conservative; overlap_is_not_contact_or_impossibility_proof",
    "depth_filter": "remove_small_disconnected_3d_islands_only_with_80pct_coherent_support",
    "unknown": "hidden_center_extent_orientation_collision_contact_support",
}


def observation_sources():
    from cap_policy.robotics.capabilities import external_tool_enabled

    return {"default_use_simulator_truth": False,
            "simulator_truth": {"profile": TRUTH_PROFILE, "available": True},
            "robot_sensors": {"profile": SENSOR_PROFILE,
                "builtin_adapter": "rgbd_sam31_encoders", "available": True,
                "segmentation_configured": external_tool_enabled("sam3"),
                "adapter_configured": bool(os.getenv(ADAPTER_ENV, "").strip())}}


def require_sensor_adapter():
    reference = os.getenv(ADAPTER_ENV, "").strip()
    if not reference:
        return None  # Built-in RGB-D adapter; the environment is never passed into perception.
    module, separator, name = reference.partition(":")
    if not separator or not module or not name or ":" in name:
        raise JevError(f"Invalid optional sensor adapter: {ADAPTER_ENV}=module:factory")
    return module, name


class SensorFact(StrictModel):
    value: Any = None
    source: str = Field(min_length=1)
    availability: Literal["known", "unknown", "stale"] = "known"
    captured_at: float
    expires_at: float


class VisibleBounds(StrictModel):
    bounds_world_m: list[list[float]] = Field(min_length=2, max_length=2)
    source: str = Field(min_length=1)
    captured_at: float
    expires_at: float
    measurements: dict[str, Any] = Field(default_factory=dict)


class RobotFeedback(StrictModel):
    joint_positions: list[float] = Field(min_length=1)
    joint_velocities: list[float] | None = None
    gripper_positions: list[float] | None = None
    gripper_velocities: list[float] | None = None
    execution_budget_remaining_seconds: float | None = Field(default=None, ge=0)
    # Accepted for existing device adapters; no longer used as motion restrictions.
    workspace_low_m: list[float] | None = Field(default=None, min_length=3, max_length=3)
    workspace_high_m: list[float] | None = Field(default=None, min_length=3, max_length=3)


class SensorSample(StrictModel):
    episode_id: str = Field(min_length=1)
    sequence: int = Field(ge=0)
    elapsed_seconds: float = Field(ge=0)
    captured_at: float
    expires_at: float
    monitor_interval_seconds: float = Field(gt=0)
    facts: dict[str, SensorFact]
    robot: RobotFeedback
    geometry: dict[str, VisibleBounds] = Field(default_factory=dict)


def _source_allowed(source):
    return source.startswith(SENSOR_SOURCES)


def _metric_value(value, definition):
    if definition.kind == "bool":
        return type(value) is bool
    if definition.kind == "str":
        return type(value) is str
    if definition.kind == "number":
        return type(value) in {int, float} and bool(np.isfinite(value))
    if not isinstance(value, list) or not value:
        return False
    if any(type(item) not in {int, float} for item in value) or not np.isfinite(value).all():
        return False
    return (len(value) == 4 and bool(np.isclose(np.linalg.norm(value), 1., atol=1e-6))
            if definition.kind == "quaternion" else True)


class SensorWaypointRobot:
    """Adapt measured facts to the SAME TaskSpec/controller/condition protocol.

    A trusted factory supplies perception and a safety-monitored robot driver.
    It receives no simulator, task adapter, environment, or truth facade.
    """

    waypoint_observation_source = "robot_sensors"

    def __init__(self, adapter=None, *, clock=time.monotonic, read_task_success=None, official_instruction=None,
                 official_task_completion_only=False, relax_closed_jaw_invariants=False):
        if read_task_success is not None and not callable(read_task_success):
            raise TypeError("Official task success must be an optional Boolean reader")
        if official_task_completion_only and read_task_success is None:
            raise ValueError("Official-only task completion requires a Boolean reader")
        if adapter is None:
            reference = require_sensor_adapter()
            if reference is None:
                raise JevError("Install the built-in RGB-D camera/motion adapter before creating the sensor facade")
            module, name = reference
            adapter = getattr(importlib.import_module(module), name)()
        for method in ("bind_task", "read", "execute_motion", "hold", "set_contact_profile"):
            if not callable(getattr(adapter, method, None)):
                raise JevError(f"Waypoint sensor adapter is missing {method}")
        self.adapter, self.clock = adapter, clock
        self.waypoint_official_task_completion_only = official_task_completion_only
        self.relax_closed_jaw_invariants = relax_closed_jaw_invariants
        self.spec = None
        self.ledger = EventLedger()
        self.observation_id = 0
        self._read_task_success = read_task_success
        self._official_instruction = None if official_task_completion_only else official_instruction
        self.waypoint_task_success_source = "official_task_success_boolean" if read_task_success else None

    def configure_waypoint_sensors(self, **kwargs):
        configure = getattr(self.adapter, "configure", None)
        if configure is not None:
            configure(**kwargs)

    def waypoint_sensor_inputs(self):
        inputs = getattr(self.adapter, "model_inputs", None)
        return inputs() if inputs is not None else {"state": {}, "images": [], "rgb": None}

    def waypoint_visual_inputs(self):
        inputs = getattr(self.adapter, "visual_inputs", None)
        return inputs() if inputs else self.waypoint_sensor_inputs()

    def waypoint_sorting_search(self, container):
        search = getattr(self.adapter, "sorting_search", None)
        return search(container) if search else None

    def waypoint_pickup_planning(self, *, sorting_targets=None):
        planner = getattr(self.adapter, "pickup_planning", None)
        if not planner:
            return {}
        return planner(sorting_targets=sorting_targets) if sorting_targets is not None else planner()

    def waypoint_visual_capture(self, camera="fixed"):
        capture = getattr(self.adapter, "waypoint_visual_capture", None)
        return capture(camera) if callable(capture) else None

    def prepare_waypoint_sensors(self):
        prepare = getattr(self.adapter, "prepare_observation", None)
        return prepare() if prepare is not None else None

    def waypoint_sensor_questions(self):
        questions = getattr(self.adapter, "evidence_questions", None)
        if questions is None:
            return {}
        if self.waypoint_official_task_completion_only:
            return questions(placement_only=True)
        return questions()

    def apply_waypoint_sensor_evidence(self, answers):
        apply = getattr(self.adapter, "apply_evidence", None)
        if apply is not None:
            apply(answers)

    def waypoint_perception_summary(self):
        summary = getattr(self.adapter, "perception_summary", None)
        return summary() if summary is not None else {"calls": 0}

    def close_waypoint_sensors(self):
        close = getattr(self.adapter, "close", None)
        if close is not None:
            close()

    def bind_waypoint_task(self, *, instruction, target_name="", destination_name=""):
        if target_name or destination_name:
            raise ValueError("Sensor entities must be bound by the sensor adapter, not simulator overrides")
        if self._official_instruction is not None and instruction.strip() != self._official_instruction.strip():
            self._read_task_success = None
            self.waypoint_task_success_source = None
        spec = TaskSpec.model_validate(self.adapter.bind_task(instruction=instruction))
        if (spec.instruction.strip() != instruction.strip()
                or not spec.source.startswith("robot_sensors/")
                or spec.terminal_policy.get("verifier") != "robot_sensors"
                or spec.tool.get("safety_policy") != "sensor_driver"
                or any(not _source_allowed(metric.source) for metric in spec.metrics.values())):
            raise ValueError("Sensor TaskSpec must use sensor sources, a sensor verifier and sensor-driver safety")
        if "physics_paused_during_network" in spec.capabilities or "initial_scene_settling" in spec.capabilities:
            raise ValueError("Sensor TaskSpec cannot claim simulator pause or simulator scene preparation")
        required = {"robot.tcp_position": "vector", "robot.tcp_orientation": "quaternion",
                    "robot.gripper_command": "str", "safety.clear": "bool", "task.success": "bool"}
        if any(name not in spec.metrics or spec.metrics[name].kind != kind for name, kind in required.items()):
            raise ValueError("Sensor TaskSpec is missing typed TCP, gripper, safety or task-verifier metrics")
        if not spec.metrics["task.success"].source.startswith("sensor_verifier/"):
            raise ValueError("Task success requires a registered sensor verifier, not TCP arrival or model completion")
        self.spec = spec
        self.spec_hash = spec.fingerprint
        return spec.model_dump()

    def read_waypoint_monitor_observation(self):
        return self.read_waypoint_observation(monitor=True)

    def select_waypoint_motion_reader(self, active):
        # Encoders, safety and the official result are still sampled every control tick.
        if (self._read_task_success is None
                or not callable(getattr(self.adapter, "read_motion_feedback", None))
                or active.needs_visual_motion_samples(self.spec.events)):
            return self.read_waypoint_monitor_observation
        return partial(self.read_waypoint_observation, monitor=True, motion_feedback=True)

    def read_waypoint_observation(self, *, monitor=False, motion_feedback=False):
        if self.spec is None:
            raise ValueError("Bind the sensor TaskSpec before reading")
        success = None
        if self._read_task_success is not None:
            success = self._read_task_success()
            if type(success) is not bool:
                raise JevError("Official task-success reader must return exactly a Boolean")
        terminal_reader = getattr(self.adapter, "read_terminal", None)
        monitor_reader = getattr(self.adapter, "read_monitor", None) if monitor else None
        reader = monitor_reader if callable(monitor_reader) else self.adapter.read
        if success is True and callable(terminal_reader):
            raw = terminal_reader()
        elif motion_feedback:
            raw = self.adapter.read_motion_feedback()
        else:
            raw = reader()
        sample = raw if isinstance(raw, SensorSample) else SensorSample.model_validate(raw)
        if set(sample.facts) - self.spec.metrics.keys() or set(sample.geometry) - self.spec.entities.keys():
            raise ValueError("Sensor sample contains unregistered facts or entities")
        facts = {}
        for name, definition in self.spec.metrics.items():
            item = sample.facts.get(name)
            availability, value = "unknown", None
            if item is not None:
                if item.source != definition.source:
                    raise ValueError("Sensor fact provenance differs from its registered source: " + name)
                availability, value = item.availability, item.value
                if item.expires_at < sample.captured_at:
                    availability = "stale"
                if availability == "known" and not _metric_value(value, definition):
                    raise ValueError("Sensor fact has invalid type or nonfinite values: " + name)
            facts[name] = {"entity_id": definition.entity_id, "unit": definition.unit,
                "source": definition.source, "value": value, "availability": availability,
                "frame_id": "world", "episode_id": sample.episode_id, "physics_step": sample.sequence,
                "sim_seconds": sample.elapsed_seconds,
                "details": None if item is None else {"captured_at": item.captured_at, "expires_at": item.expires_at}}
        for name in ("robot.tcp_position", "robot.tcp_orientation", "robot.gripper_command", "safety.clear"):
            if facts[name]["availability"] != "known":
                raise JevError("Required robot sensor feedback is unavailable: " + name)
        if len(facts["robot.tcp_position"]["value"]) != 3:
            raise ValueError("Measured TCP position must have three coordinates")
        if facts["robot.gripper_command"]["value"] not in {"open", "closed", "hold_position"}:
            raise ValueError("Unknown measured gripper command")
        feedback = sample.robot
        if not np.isfinite(feedback.joint_positions).all():
            raise ValueError("Invalid measured joints")
        frames, geometry = {}, {}
        for name in self.spec.frames:
            p, q = facts.get(name + ".position"), facts.get(name + ".orientation")
            if p and q and p["availability"] == q["availability"] == "known":
                if len(p["value"]) != 3:
                    raise ValueError("Measured entity position must have three coordinates")
                frames[name] = {"position": p["value"], "quaternion_xyzw": q["value"]}
        for name, shape in sample.geometry.items():
            if not _source_allowed(shape.source):
                raise ValueError("Invalid sensor geometry provenance")
            if shape.expires_at < sample.captured_at:
                continue
            bounds = np.asarray(shape.bounds_world_m)
            if bounds.shape != (2, 3) or not np.isfinite(bounds).all() or np.any(bounds[0] > bounds[1]):
                raise ValueError("Invalid visible-surface bounds")
            geometry[name] = {**shape.measurements, "bounds_world_m": shape.bounds_world_m,
                "note": "Measured visible-surface bounds only; occluded geometry is unknown", "source": shape.source}
        self.observation_id += 1
        observation = {"episode_id": sample.episode_id, "observation_id": self.observation_id,
            "physics_step": sample.sequence, "sim_seconds": sample.elapsed_seconds,
            "monitor_interval_seconds": sample.monitor_interval_seconds,
            "task_spec_hash": self.spec_hash if monitor else self.spec.fingerprint,
            "source": self.spec.source, "facts": facts, "frames": frames, "geometry": geometry,
            "geometry_contract": SENSOR_GEOMETRY_CONTRACT.copy(),
            "robot": {"joint_positions": feedback.joint_positions, "joint_velocities": feedback.joint_velocities,
                "gripper_positions": feedback.gripper_positions, "gripper_velocities": feedback.gripper_velocities,
                "tool": self.spec.tool, "motion_limits": {}},
            "evaluation": {"task_success": None, "source": "robot_sensors", "official_evaluator_access": False},
            "safety_violations": [] if facts["safety.clear"]["value"] is True else [{"kind": "sensor_safety_not_clear"}],
            "events": []}
        if self._read_task_success is not None:
            observation["evaluation"] = {"task_success": success, "source": self.waypoint_task_success_source,
                "official_evaluator_access": "task_success_boolean_only"}
            if success is True and callable(terminal_reader):
                observation["terminal_only_observation"] = True
        if feedback.execution_budget_remaining_seconds is not None:
            observation["robot"]["execution_budget_remaining_seconds"] = feedback.execution_budget_remaining_seconds
        digest = getattr(self.adapter, "frame_digest", None)
        if digest is not None and not motion_feedback and not observation.get("terminal_only_observation"):
            observation["sensor_capture_sha256"] = digest
        self.ledger.sample(observation, self.spec.events)
        observation["events"] = copy.deepcopy(self.ledger.entries)
        return observation

    def validate_waypoint_response(self, before, after):
        if before["episode_id"] != after["episode_id"] or before["task_spec_hash"] != after["task_spec_hash"]:
            raise ValueError("Sensor task identity changed during the model request")

    def query_waypoint_observation(self, request):
        if hasattr(self.adapter, "query"):
            self.adapter.query(request)
        return self.read_waypoint_observation()

    def measure_waypoint_surface(self, request, capture):
        return self.adapter.measure_surface(request, capture)

    def measure_wrist_pickup(self, target, capture):
        return self.adapter.measure_wrist_pickup(target, capture)

    def set_waypoint_contact_profile(self, reference):
        if reference is not None and reference not in self.spec.contact_profiles:
            raise ValueError("Unregistered sensor contact profile")
        self.adapter.set_contact_profile(reference)

    def select_waypoint_arm(self, side):
        select = getattr(self.adapter, "select_arm", None)
        if not callable(select):
            raise ValueError("Sensor adapter cannot select an arm")
        return select(side)

    def execute_waypoint_motion(self, motion):
        current = self.read_waypoint_observation()
        if fact(current, "safety.clear") is not True:
            raise JevError("Sensor driver safety is not clear")
        return self.adapter.execute_motion(motion)

    def preview_waypoint_path(self, poses):
        preview = getattr(self.adapter, "preview_path", None)
        return None if preview is None else preview(poses)

    def pickup_descent_conflict(self, active, measurement=None):
        check = getattr(self.adapter, "pickup_descent_conflict", None)
        return check(active, measurement) if check else None

    def preview_waypoint_transit_path(self, poses):
        preview = getattr(self.adapter, "preview_transit_path", self.preview_waypoint_path)
        return preview(poses)

    def waypoint_scene_points(self, bounds_world_m, payload_id):
        sample = getattr(self.adapter, "scene_points", None)
        return None if sample is None else sample(bounds_world_m, payload_id)

    def preview_waypoint_sliding_path(self, poses):
        preview = getattr(self.adapter, "preview_sliding_path", self.preview_waypoint_path)
        return preview(poses)

    def hold_waypoint_motion(self, reason):
        self.adapter.hold(reason)

    def read_camera(self):
        if not callable(getattr(self.adapter, "read_camera", None)):
            raise ValueError("Sensor adapter has no observation camera")
        return self.adapter.read_camera()


def record_sensor_evaluation(run_path, evaluation):
    """Archive post-run scoring separately from the allowlisted online success bit."""
    path = Path(run_path) / "jev/report.json"
    if not path.is_file():
        return
    report = json.loads(path.read_text(encoding="utf-8"))
    report["independent_task_success"] = evaluation["task_success"]
    success_bit = report.get("allowed_simulator_signals") == ["task_success_boolean"]
    report["independent_evaluation"] = {**evaluation, "controller_access": success_bit,
        **({"controller_access_fields": ["task_success"]} if success_bit else {})}
    report["false_completion"] = (not evaluation["task_success"]) if report["status"] == "completed" else None
    _write_json(path, report, compact=True)
