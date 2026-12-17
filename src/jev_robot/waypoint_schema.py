"""Versioned, bounded data protocol for the independent waypoint controller."""
from __future__ import annotations

import copy
from typing import Annotated, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator, model_validator

PROTOCOL = "gpt-waypoint-hierarchy-v2"
CONTROL_MODE = "waypoint-hierarchical"
DEFAULT_MAX_JEV_CALLS = 300
DEFAULT_WALL_SECONDS = 1500
DEFAULT_PHYSICS_SECONDS = 360
WORKER_GRACE_SECONDS = 120
AXES = ("x", "y", "z", "rx", "ry", "rz")
ARM_SELECTION = "per_waypoint_arm_selection"
ARM_SIDES = ("left", "right")
RESERVED = {"finish", "reobserve", "replan"}
QUATERNION_NORM_TOLERANCE = .05
MAX_PATH_POSES = 8
MIN_ARRIVAL_POSITION_TOLERANCE_M = .005
MIN_ARRIVAL_ORIENTATION_TOLERANCE_RAD = .1
SENSOR_CONDITION_EXCLUSIONS = {
    "guard": {"local_completion", "elapsed_time", "pose_reached"},
    "effect": {"local_completion"},
    "non_pose_effect": {"local_completion", "pose_reached"},
    "wait": set(),
}


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


def _union_schema(schema):
    schema["anyOf"] = schema.pop("oneOf")
    schema.pop("discriminator", None)


class MetricCompare(StrictModel):
    kind: Literal["metric_compare"]
    metric_ref: str
    op: Literal["lt", "le", "gt", "ge", "eq", "ne"]
    value: float
    unit: Literal["m", "rad", "s", "m/s", "rad/s", "N", "1"]


class FactEquals(StrictModel):
    kind: Literal["fact_equals"]
    fact_ref: str
    value: bool | str = Field(description=(
        "For robot.gripper_command use feedback values open, closed or hold_position; "
        "close is an action name, not the canonical feedback value."))

    @model_validator(mode="after")
    def gripper_feedback_value(self):
        if self.fact_ref in {"robot.gripper_command", "robot.left.gripper_command", "robot.right.gripper_command"}:
            # Accept the exact action alias at the protocol boundary. Evaluation
            # still compares canonical feedback strictly; other facts are untouched.
            if self.value == "close":
                self.value = "closed"
            if self.value not in ("open", "closed", "hold_position"):
                raise ValueError(f"{self.fact_ref} requires open, closed or hold_position")
        return self


class EventObserved(StrictModel):
    kind: Literal["event_observed"]
    event_ref: str
    since: Literal["waypoint_activation"]


class PoseReached(StrictModel):
    kind: Literal["pose_reached"]
    motion_ref: Literal["motion"]
    position_tolerance_m: float = Field(ge=.0005, le=.03)
    orientation_tolerance_rad: float = Field(ge=.005, le=.25)


class ElapsedTime(StrictModel):
    kind: Literal["elapsed_time"]
    since: Literal["waypoint_activation"]
    seconds: float = Field(gt=0, le=30, description="Positive physics seconds; never use zero as a no-op condition.")


class LocalCompletion(StrictModel):
    kind: Literal["local_completion"]


class AllOf(StrictModel):
    kind: Literal["all"]
    conditions: list["Condition"] = Field(min_length=1, max_length=16)


class AnyOf(StrictModel):
    kind: Literal["any"]
    conditions: list["Condition"] = Field(min_length=1, max_length=16)


class Not(StrictModel):
    kind: Literal["not"]
    condition: "Condition"


Condition = Annotated[MetricCompare | FactEquals | EventObserved | PoseReached | ElapsedTime | LocalCompletion | AllOf | AnyOf | Not,
                      Field(discriminator="kind", json_schema_extra=_union_schema)]
for _model in (AllOf, AnyOf, Not):
    _model.model_rebuild()


class Position(StrictModel):
    mode: Literal["target", "hold_activation", "unconstrained"]
    value_m: list[float] | None = Field(min_length=3, max_length=3)
    axes: list[Literal["x", "y", "z"]] = Field(default_factory=lambda: ["x", "y", "z"],
                                              min_length=1, max_length=3)

    @model_validator(mode="after")
    def check_target(self):
        if (self.mode == "target") != (self.value_m is not None):
            raise ValueError("Only target position has value_m")
        if len(set(self.axes)) != len(self.axes):
            raise ValueError("Position axes must be unique")
        return self


class Orientation(StrictModel):
    mode: Literal["target", "hold_activation", "unconstrained"]
    quaternion_xyzw: list[float] | None = Field(min_length=4, max_length=4)

    @model_validator(mode="after")
    def check_target(self):
        q = self.quaternion_xyzw
        if (self.mode == "target") != (q is not None):
            raise ValueError("Only target orientation has quaternion_xyzw")
        if q is not None:
            norm = float(np.linalg.norm(q))
            if not np.isfinite(norm) or norm <= np.finfo(float).eps or abs(norm - 1.) > QUATERNION_NORM_TOLERANCE:
                raise ValueError("Quaternion must be unit length, in xyzw order")
            # Model JSON commonly rounds each component independently. Preserve
            # the requested orientation while canonicalizing small norm drift.
            if not np.isclose(norm, 1., atol=1e-12, rtol=0.):
                self.quaternion_xyzw = (np.asarray(q, dtype=float) / norm).tolist()
        return self


class ControlPose(StrictModel):
    position: Position
    orientation: Orientation


class NoMotion(StrictModel):
    kind: Literal["none"]


class PoseMotion(ControlPose):
    kind: Literal["pose"]
    frame_id: str
    anchor_policy: Literal["freeze_at_activation", "follow_frame"]


class PathMotion(StrictModel):
    kind: Literal["path"]
    frame_id: str
    anchor_policy: Literal["freeze_at_activation", "follow_frame"]
    poses: list[ControlPose] = Field(min_length=2, max_length=MAX_PATH_POSES)
    interpolation: Literal["linear_slerp"]
    segment_position_tolerance_m: float = Field(ge=.001, le=.01)
    segment_orientation_tolerance_rad: float = Field(ge=.005, le=.1)
    max_deviation_m: float | None = Field(default=None, ge=.002, le=.03)
    stop_when: Condition | None


Motion = Annotated[NoMotion | PoseMotion | PathMotion,
                   Field(discriminator="kind", json_schema_extra=_union_schema)]


class Limits(StrictModel):
    max_decisions: int = Field(ge=1, le=100)


class Subtask(StrictModel):
    id: str = Field(pattern=r"^[A-Za-z][A-Za-z0-9_]{0,63}$")
    command: str = Field(min_length=1, max_length=1000)
    mode: Literal["translate", "rotate", "pose", "gripper", "wait"]
    motion_ref: Literal["motion"] | None
    axes: list[Literal["x", "y", "z", "rx", "ry", "rz"]] = Field(max_length=6)
    gripper_target: Literal["open", "close"] | None
    entry_when: Condition | None
    maintain: list[Condition] = Field(max_length=16)
    done_when: Condition
    done_hold_seconds: float = Field(default=0., ge=0, le=10)
    after: list[str] = Field(max_length=16)
    repeat_policy: Literal["once", "until_done"]
    limits: Limits
    contact_profile_ref: str | None = None
    end_pose_index: int | None = Field(default=None, ge=0, lt=MAX_PATH_POSES, description=(
        "Zero-based path pose at which this Cartesian subtask must stop. Use null for a single shared "
        "endpoint. On a staged path every Cartesian subtask sets this index and all subtasks form "
        "one ordered after chain; the final Cartesian index must be the last path pose."))

    @model_validator(mode="after")
    def channels(self):
        if self.id in RESERVED or len(set(self.axes)) != len(self.axes):
            raise ValueError("Reserved ID or duplicate axis")
        allowed = {"translate": set(AXES[:3]), "rotate": set(AXES[3:]),
                   "pose": set(AXES), "gripper": set(), "wait": set()}[self.mode]
        if not set(self.axes) <= allowed:
            raise ValueError("Axis is not supported by this mode")
        motor = self.mode in {"translate", "rotate", "pose"}
        if motor != bool(self.axes) or motor != (self.motion_ref == "motion"):
            raise ValueError("Motor subtasks need axes and a motion reference")
        if self.end_pose_index is not None and (not motor or self.done_when.kind != "pose_reached"):
            raise ValueError("end_pose_index requires a Cartesian subtask with pose_reached done_when")
        if (self.mode == "gripper") != (self.gripper_target is not None):
            raise ValueError("Only gripper subtasks can command the gripper")
        return self


class Temporal(StrictModel):
    mode: Literal["current", "continuous", "event_since_activation"]
    hold_seconds: float = Field(ge=0, le=10)

    @model_validator(mode="after")
    def duration(self):
        if (self.mode == "continuous") != (self.hold_seconds > 0):
            raise ValueError("Only continuous completion has a positive hold_seconds")
        return self


class Completion(StrictModel):
    test: Condition
    temporal: Temporal


class ExpectedEffect(StrictModel):
    metric_ref: str
    trend: Literal["increase", "decrease", "change", "maintain"]


class Waypoint(StrictModel):
    arm: Literal["left", "right"] | None = None
    wrist_pickup_target: str | None = Field(default=None, min_length=1, max_length=80,
        description="Only on a pre-pickup wrist viewing move: target entity ID, or short visual noun phrase "
                    "if unregistered. On arrival this requests wrist SAM + depth. Otherwise null.")
    command: str = Field(min_length=1, max_length=2000)
    goal_links: list[str] = Field(min_length=1, max_length=32)
    focus_entity_ids: list[str] = Field(min_length=1, max_length=32)
    motion: Motion = Field(description=(
        "Use none only for gripper/wait-only objectives. Any translate/rotate/pose subtask "
        "requires an explicit pose or path; targets cannot be inferred from command text."))
    subtasks: list[Subtask] = Field(min_length=1, max_length=16)
    completion: Completion
    invariants: list[Condition] = Field(max_length=16)
    expected_effects: list[ExpectedEffect] = Field(max_length=32)
    required_capabilities: list[str] = Field(max_length=64)

    @field_validator("subtasks")
    @classmethod
    def staged_endpoints(cls, subtasks, info: ValidationInfo):
        motion = info.data.get("motion")
        if isinstance(motion, PathMotion):
            ends = [task.end_pose_index for task in subtasks if task.motion_ref == "motion"]
            last = len(motion.poses) - 1
            if any(end is not None for end in ends) and (
                    None in ends or ends != sorted(set(ends)) or ends[-1] != last):
                raise ValueError(f"Staged path end_pose_index values {ends} must strictly increase and end at {last}")
        return subtasks

    @model_validator(mode="after")
    def dependencies(self):
        tasks = {task.id: task for task in self.subtasks}
        if self.wrist_pickup_target and (self.motion.kind == "none" or
                any(task.gripper_target == "close" for task in self.subtasks)):
            raise ValueError("A wrist pickup viewing waypoint moves without closing; plan the pinch after measurement")
        if len(tasks) != len(self.subtasks):
            raise ValueError("Duplicate subtask IDs")
        visiting, visited = set(), set()

        def visit(identifier):
            if identifier not in tasks or identifier in visiting:
                raise ValueError("Unknown or cyclic subtask dependency")
            if identifier in visited:
                return
            visiting.add(identifier)
            for parent in tasks[identifier].after:
                visit(parent)
            visiting.remove(identifier)
            visited.add(identifier)

        for identifier in tasks:
            visit(identifier)
        if self.motion.kind == "none" and any(t.motion_ref for t in self.subtasks):
            raise ValueError("No-motion waypoint cannot contain motor subtasks")
        if self.staged_path:
            if self.motion.kind != "path":
                raise ValueError("end_pose_index requires a path")
            for index, task in enumerate(self.subtasks):
                if task.after != ([self.subtasks[index - 1].id] if index else []):
                    raise ValueError("Staged path subtasks require a single ordered after chain")
                if task.end_pose_index is not None:
                    pose = self.motion.poses[task.end_pose_index]
                    if pose.position.mode == pose.orientation.mode == "unconstrained":
                        raise ValueError("Staged endpoint cannot be fully unconstrained")
        return self

    @property
    def staged_path(self):
        return any(task.end_pose_index is not None for task in self.subtasks)


class ObservationRequest(StrictModel):
    query_id: Literal["snapshot"]
    entity_ids: list[str] = Field(min_length=1, max_length=32)


class SurfaceRequest(StrictModel):
    query_id: Literal["segment_surface"]
    camera: Literal["fixed", "wrist"]
    description: str = Field(min_length=1, max_length=200)
    box_xyxy_pixels: list[Annotated[int, Field(ge=0)]] = Field(min_length=4, max_length=4,
        description="Tight box in original full RGB pixels of the selected camera, not a detail crop.")


class PlannerAnswer(StrictModel):
    status: Literal["waypoint", "need_observation", "task_complete", "blocked"]
    summary: str = Field(min_length=1, max_length=1500)
    evidence_refs: list[str] = Field(max_length=64)
    waypoint: Waypoint | None
    observation_request: ObservationRequest | SurfaceRequest | None
    blocking_reason: str | None

    @model_validator(mode="after")
    def envelope(self):
        for status, field in (("waypoint", self.waypoint),
                              ("need_observation", self.observation_request),
                              ("blocked", self.blocking_reason)):
            if (self.status == status) != (field is not None):
                raise ValueError("Status and envelope payload disagree")
        if self.status == "blocked" and not self.blocking_reason.strip():
            raise ValueError("Blocked needs a reason")
        return self


def output_schema(*, evidence_refs=None, capabilities=None, events=None, concise=False, native_model_safety=False,
                  surface_cameras=(), wrist_pickup=False):
    """All properties are required on the wire, including explicitly nullable ones."""
    schema = copy.deepcopy(PlannerAnswer.model_json_schema())
    definitions = schema["$defs"]
    if events:
        definitions["EventObserved"]["properties"]["event_ref"]["enum"] = sorted(events)
    elif events is not None:
        del definitions["EventObserved"]
        definitions["Temporal"]["properties"]["mode"]["enum"].remove("event_since_activation")
    if surface_cameras:
        schema["$defs"]["SurfaceRequest"]["properties"]["camera"]["enum"] = list(surface_cameras)
    else:
        del schema["$defs"]["SurfaceRequest"]
        schema["properties"]["observation_request"]["anyOf"].remove({"$ref": "#/$defs/SurfaceRequest"})

    def walk(value):
        if isinstance(value, dict):
            value.pop("default", None)
            if "anyOf" in value and "EventObserved" not in definitions:
                value["anyOf"] = [item for item in value["anyOf"] if item.get("$ref") != "#/$defs/EventObserved"]
            if "properties" in value:
                value["required"] = list(value["properties"])
            for item in value.values():
                walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)

    walk(schema)
    waypoint = schema["$defs"]["Waypoint"]
    if not wrist_pickup:
        waypoint["properties"].pop("wrist_pickup_target")
        waypoint["required"].remove("wrist_pickup_target")
    if capabilities is not None and ARM_SELECTION in capabilities:
        waypoint["properties"]["arm"] = {"type": "string", "enum": list(ARM_SIDES),
            "description": "Arm executing every subtask of this waypoint. The other arm keeps its pose and jaw command."}
    else:
        waypoint["properties"].pop("arm")
        waypoint["required"].remove("arm")
    for kind in ("PoseMotion", "PathMotion"):
        schema["$defs"][kind]["properties"]["anchor_policy"] = {"type": "string", "const": "freeze_at_activation"}
    if native_model_safety:
        schema["$defs"]["PathMotion"]["properties"]["max_deviation_m"] = {
            "type": "null", "description": "No project-defined path safety corridor; must be null."}
    else:
        schema["$defs"]["PathMotion"]["properties"]["max_deviation_m"] = {
            "type": "number", "minimum": .002, "maximum": .03}
    if evidence_refs is not None:
        schema["properties"]["evidence_refs"]["items"]["enum"] = sorted(evidence_refs)
    if capabilities is not None:
        schema["$defs"]["Waypoint"]["properties"]["required_capabilities"]["items"]["enum"] = sorted(capabilities)
    if concise:
        schema["properties"]["summary"]["maxLength"] = 180
        for name in ("Waypoint", "Subtask"):
            schema["$defs"][name]["properties"]["command"]["maxLength"] = 200
    _execution_schema(schema)
    return schema


def _execution_schema(schema):
    """Express channel and motion compatibility on the wire, not only after generation."""
    definitions = schema["$defs"]
    subtask = definitions["Subtask"]
    variants = []
    for mode in ("translate", "rotate", "pose", "gripper", "wait"):
        name = mode.title() + "Subtask"
        variant = copy.deepcopy(subtask)
        variant["title"] = name
        properties = variant["properties"]
        properties["mode"] = {"type": "string", "enum": [mode]}
        motor = mode in {"translate", "rotate", "pose"}
        variant["description"] = ("Executable numeric Cartesian movement using the shared motion reference."
                                  if motor else "Executable jaw command, not Cartesian movement."
                                  if mode == "gripper" else
                                  "Stationary measured-effect waiting only; cannot translate, rotate or operate jaws.")
        properties["motion_ref"] = ({"type": "string", "enum": ["motion"]}
                                     if motor else {"type": "null"})
        if not motor:
            properties["end_pose_index"] = {"type": "null"}
        properties["gripper_target"] = ({"type": "string", "enum": ["open", "close"]}
                                         if mode == "gripper" else {"type": "null"})
        axes = list(AXES[:3] if mode == "translate" else AXES[3:] if mode == "rotate" else AXES)
        properties["axes"] = {"type": "array", "items": {"type": "string", "enum": axes},
                               "minItems": 1 if motor else 0, "maxItems": len(axes) if motor else 0}
        definitions[name] = variant
        variants.append({"$ref": f"#/$defs/{name}"})
    definitions["Subtask"] = {"anyOf": variants}

    waypoint = definitions["Waypoint"]
    for name, stationary in (("StationaryWaypoint", True), ("MotionWaypoint", False)):
        variant = copy.deepcopy(waypoint)
        variant["title"] = name
        variant["description"] = (
            "No Cartesian movement. Only actual gripper commands and stationary measured-effect waits. "
            "An intention to move in command text cannot be represented here."
            if stationary else
            "Required for an intended Cartesian translation or rotation. Supply the numeric pose/path and "
            "motor subtasks; do not encode physical movement as a stationary wait.")
        properties = variant["properties"]
        properties["motion"] = ({"$ref": "#/$defs/NoMotion"} if stationary else
                                 {"anyOf": [{"$ref": "#/$defs/PoseMotion"},
                                            {"$ref": "#/$defs/PathMotion"}]})
        if stationary:
            properties["subtasks"]["items"] = {"anyOf": [
                {"$ref": "#/$defs/GripperSubtask"}, {"$ref": "#/$defs/WaitSubtask"}]}
        definitions[name] = variant
    definitions["Waypoint"] = {"anyOf": [{"$ref": "#/$defs/StationaryWaypoint"},
                                          {"$ref": "#/$defs/MotionWaypoint"}]}


def condition_nodes(condition, depth=0):
    if depth > 8:
        raise ValueError("Condition nesting exceeds eight levels")
    yield condition
    if condition.kind in {"all", "any"}:
        for child in condition.conditions:
            yield from condition_nodes(child, depth + 1)
    elif condition.kind == "not":
        yield from condition_nodes(condition.condition, depth + 1)
