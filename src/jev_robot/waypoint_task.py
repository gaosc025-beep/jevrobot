"""Trusted task identity and capability registry, without manipulation strategies."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import Field, model_validator

from jev_robot.waypoint_schema import Condition, StrictModel

NATIVE_MODEL_SAFETY = "native_mujoco_model"


class Entity(StrictModel):
    id: str
    kind: Literal["rigid_body", "region", "link", "joint", "button", "tool", "robot"]
    interactive: bool
    parent_id: str | None = None
    mechanics: dict[str, Any] = Field(default_factory=dict)


class Metric(StrictModel):
    entity_id: str
    unit: str
    kind: Literal["number", "bool", "str", "vector", "quaternion"]
    source: str


class TaskSpec(StrictModel):
    task_id: str
    instruction: str
    source: str
    entities: dict[str, Entity]
    role_bindings: dict[str, list[str]]
    goal_tree: dict[str, Any]
    constraints: list[Condition] = Field(default_factory=list, max_length=32)
    terminal_policy: dict[str, Any]
    capabilities: list[str]
    unsupported: list[str]
    metrics: dict[str, Metric]
    events: dict[str, str] = Field(default_factory=dict)
    frames: list[str]
    contact_profiles: dict[str, dict[str, Any]] = Field(default_factory=dict)
    tool: dict[str, Any]

    @model_validator(mode="after")
    def bindings(self):
        if not self.entities or not self.goal_tree:
            raise ValueError("A task needs entities and a trusted goal")
        for name, entity in self.entities.items():
            if name != entity.id or (entity.parent_id and entity.parent_id not in self.entities):
                raise ValueError("Invalid entity identity or parent")
            parents, current = set(), name
            while current is not None:
                if current in parents or current not in self.entities:
                    raise ValueError("Cyclic entity parent relationship")
                parents.add(current)
                current = self.entities[current].parent_id
        for names in self.role_bindings.values():
            if not names or not set(names) <= self.entities.keys():
                raise ValueError("Unresolved task role")
        for metric in self.metrics.values():
            if metric.entity_id not in self.entities:
                raise ValueError("Unregistered metric entity")
        if any(reference not in self.metrics or self.metrics[reference].kind != "bool"
               for reference in self.events.values()):
            raise ValueError("Events require registered boolean observations")
        return self

    @property
    def fingerprint(self):
        raw = json.dumps(self.model_dump(), sort_keys=True, ensure_ascii=True, allow_nan=False)
        return hashlib.sha256(raw.encode()).hexdigest()

    def goal_ids(self):
        result = set()

        def walk(node):
            if "id" in node:
                result.add(node["id"])
            for child in node.get("children", []):
                walk(child)

        walk(self.goal_tree)
        return result


@dataclass(frozen=True)
class ContainerPlacementRelation:
    goal_id: str
    completion_ref: str | None
    payload: str
    region: str
    container: str


def container_placement_relations(task_spec):
    """Resolve registered inside goals shared by planning and execution."""
    entities = task_spec.get("entities", {})

    def ancestry(name):
        chain = set()
        while name in entities and name not in chain:
            chain.add(name)
            name = entities[name].get("parent_id")
        return chain

    relations_by_goal = {}
    for goal in task_spec.get("goal_tree", {}).get("children", []):
        goal_id = goal.get("id")
        if not goal_id:
            continue
        names = [name for name in goal.get("entity_ids", []) if name in entities]
        inherited = set().union(*(relations_by_goal.get(parent, set()) for parent in goal.get("after", [])))
        direct = set()
        # Older task specs represented inside goals with the parented region alone.
        regions = names if goal.get("placement_relation", "inside") == "inside" else ()
        for region in regions:
            container = entities[region].get("parent_id")
            if (container not in entities
                    or entities[region].get("mechanics", {}).get("measurement_role") != "target_region"):
                continue
            for payload in names:
                body = entities[payload]
                if (body.get("interactive") and body.get("mechanics", {}).get("measurement_role") == "body"
                        and payload not in ancestry(region) and container not in ancestry(payload)):
                    direct.add((payload, region, container))
        relations_by_goal[goal_id] = direct | inherited
        # An ordered later goal may refer to an already-placed item while operating its container.
        for payload, region, container in sorted(direct - inherited):
            yield ContainerPlacementRelation(goal_id, goal.get("fact_ref"), payload, region, container)


def base_spec(task_id, instruction, source, entities, goal_tree, roles):
    entities = {**entities, "robot": Entity(id="robot", kind="robot", interactive=False)}
    metrics = {
        "robot.tcp_position": Metric(entity_id="robot", unit="m", kind="vector", source="encoder_fk"),
        "robot.tcp_orientation": Metric(entity_id="robot", unit="1", kind="quaternion", source="encoder_fk"),
        "robot.gripper_command": Metric(entity_id="robot", unit="1", kind="str", source="controller_command"),
        "task.success": Metric(entity_id="robot", unit="1", kind="bool", source="official_evaluator"),
        "safety.clear": Metric(entity_id="robot", unit="1", kind="bool", source="contact_monitor"),
    }
    for name in entities:
        if name == "robot":
            continue
        for suffix, unit, kind in (("position", "m", "vector"), ("orientation", "1", "quaternion")):
            metrics[f"{name}.{suffix}"] = Metric(entity_id=name, unit=unit, kind=kind, source=source)
        for axis in "xyz":
            metrics[f"{name}.{axis}_m"] = Metric(entity_id=name, unit="m", kind="number", source=source)
    return TaskSpec(task_id=task_id, instruction=instruction, source=source, entities=entities,
        role_bindings=roles, goal_tree=goal_tree,
        terminal_policy={"verifier": "official", "semantics": "current", "automatic_cleanup": False,
                         "legal_final_state": "exactly the dataset goal; no added gripper or retreat requirement"},
        capabilities=["cartesian_increment", "world_rotation_increment", "coupled_pose_increment",
                      "gripper_command", "bounded_wait", "frozen_reference", "short_path", "snapshot",
                      "physics_paused_during_network"],
        unsupported=["force_control", "compliance", "follow_frame", "free_axis_optimization",
                     "continuous_collision_guarantee"],
        metrics=metrics, frames=["world", *[name for name in entities if name != "robot"]],
        tool={"id": "panda_hand_tcp", "parent_link": "panda_hand", "offset_m": [0., 0., .1034],
              "quaternion_order": "xyzw", "motor_frame": "world", "units": {"position": "m", "angle": "rad"},
              "project_workspace_bounds_enforced": False,
              "unexpected_scene_change_limits": {"position_m": .01, "orientation_rad": .15},
              "gripper_command_contract": {
                  "action_targets": ["open", "close"],
                  "feedback_values": ["open", "closed", "hold_position"],
                  "close_feedback": "closed",
                  "semantics": "last command only; not proof of contact, physical closure or secure grasp"},
              "initial_gripper_policy": "hold measured finger positions until GPT/Jev explicitly commands open or close; not proof of a secure grasp",
              "unconstrained_execution": "hold activation pose; not a free-axis IK optimizer"})
