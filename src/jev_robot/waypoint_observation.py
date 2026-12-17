"""Native truth adapters for waypoint control, independent of old placement binders."""
from __future__ import annotations

import inspect
import json
import uuid

import numpy as np
from scipy.spatial.transform import Rotation

from jev_robot.waypoint_conditions import EventLedger
from jev_robot.waypoint_task import NATIVE_MODEL_SAFETY, Entity, Metric, base_spec


def array(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def scalar(value):
    return array(value).reshape(-1)[0].item()


def forbidden_contacts(data, robot_ids, tool_ids, allowed_ids, geom_name):
    violations = []
    for index in range(data.ncon):
        pair = {int(data.contact[index].geom1), int(data.contact[index].geom2)}
        if pair & robot_ids and not pair <= robot_ids:
            if not (pair & tool_ids and pair & allowed_ids):
                violations.append({"kind": "unpermitted_robot_contact",
                    "geoms": [geom_name(identifier) for identifier in sorted(pair)]})
    return violations


class WaypointObservation:
    def __init__(self, robot, adapter, env, motion):
        self.robot, self.adapter, self.env, self.motion = robot, adapter, env, motion
        self.episode_id = uuid.uuid4().hex
        self.observation_id = 0
        self.last_time = None
        self.ledger = EventLedger()
        self.spec = None
        self.allowed_contact = set()
        self.geometry_cache = {}
        self.contact_entities = []
        self.native_model_safety = adapter.id == "libero"
        self.native_limits = None
        if self.native_model_safety:
            model = env.sim.model
            arm = env.robots[0]
            joints = np.asarray(arm._ref_joint_indexes)
            actuators = np.asarray(arm._ref_arm_joint_actuator_indexes)
            self.native_limits = {"source": "original_mujoco_model",
                "joint_position_ranges_rad": model.jnt_range[joints].tolist(),
                "joint_limited": model.jnt_limited[joints].astype(bool).tolist(),
                **{key: getattr(model, key)[actuators].tolist() for key in (
                    "actuator_ctrlrange", "actuator_ctrllimited", "actuator_forcerange", "actuator_forcelimited")}}

    def bind(self, *, instruction, target_name="", destination_name=""):
        if target_name or destination_name:
            raise ValueError("Waypoint mode locks dataset identities; target/destination overrides are not allowed")
        native_instruction = (getattr(self.adapter, "task", {}) or {}).get("language")
        if self.adapter.id == "robolab":
            native_instruction = self.env.entry["instructions"].get(
                self.env.specification.get("instruction_type", "default"), self.env.entry["instructions"]["default"])
        if native_instruction and instruction.strip() != native_instruction.strip():
            raise ValueError("Custom instruction differs from the trusted dataset goal; register a task adapter first")
        if self.adapter.id == "libero":
            self.spec = self._libero_spec(instruction)
        elif self.adapter.id == "robolab":
            self.spec = self._robolab_spec(instruction)
        else:
            raise ValueError("Waypoint task adapter is registered only for LIBERO and RoboLab")
        self.spec_hash = self.spec.fingerprint
        return self.spec.model_dump()

    def _libero_spec(self, instruction):
        env = self.env
        entities = {}
        for name, state in env.object_states_dict.items():
            site = state.object_state_type == "site"
            entities[name] = Entity(id=name, kind="region" if site else "rigid_body",
                interactive=not site, parent_id=state.parent_name if site else None)
        goals, roles = [], {}
        arities = {"in": 2, "on": 2, "up": 1, "open": 1, "close": 1, "turnon": 1, "turnoff": 1}
        for index, goal in enumerate(env.parsed_problem["goal_state"]):
            predicate, *arguments = goal
            if predicate not in arities or len(arguments) != arities[predicate]:
                raise ValueError(f"Unregistered LIBERO goal predicate: {goal!r}")
            if not set(arguments) <= entities.keys():
                raise ValueError("LIBERO goal contains unresolved entities")
            goals.append({"id": f"goal_{index}", "kind": "predicate", "predicate": predicate,
                          "arguments": arguments, "fact_ref": f"goal_{index}.satisfied"})
            for argument, name in enumerate(arguments):
                roles.setdefault(f"{predicate}.argument_{argument}", []).append(name)
        if not goals:
            raise ValueError("Empty LIBERO goal")
        spec = base_spec(getattr(self.adapter, "task", {}).get("id", "libero"), instruction,
                         "libero/bddl_and_mujoco", entities,
                         {"id": "task_goal", "kind": "all", "children": goals}, roles)
        spec.capabilities += ["tool_contact_monitor", "physics_sample_events", "initial_scene_settling"]
        spec.tool.update(monitor_interval_seconds=float(env.sim.model.opt.timestep),
                         safety_policy=NATIVE_MODEL_SAFETY,
                         safety_scope="original MuJoCo model joint/actuator limits and contact physics; not manufacturer hardware safety",
                         native_model_limits=self.native_limits)
        spec.tool.pop("unexpected_scene_change_limits", None)
        spec.metrics["safety.clear"].source = "simulation_data_validity_not_hardware_safety"
        for goal in goals:
            reference = goal["fact_ref"]
            spec.metrics[reference] = Metric(entity_id=goal["arguments"][0], unit="1", kind="bool",
                                             source="libero/official_predicate")
            spec.events[reference + ".rising"] = reference
        model = env.sim.model
        arm = env.robots[0]
        tool = arm.gripper["right"]
        self.tool_ids = {model.geom_name2id(name) for name in tool.contact_geoms}
        self.robot_ids = self.tool_ids | {model.geom_name2id(name) for name in arm.robot_model.contact_geoms}
        self.finger_ids = [{model.geom_name2id(name) for name in tool.important_geoms[key]}
                           for key in ("left_fingerpad", "right_fingerpad")]
        self.geometry_ids = {}
        for name, entity in list(spec.entities.items()):
            if entity.kind != "rigid_body":
                continue
            obj = env.get_object(name)
            self.geometry_ids[name] = {model.geom_name2id(geom) for geom in obj.contact_geoms}
            articulation = getattr(obj, "object_properties", {}).get("articulation")
            if articulation:
                entity.mechanics["native_articulation_properties"] = articulation
            for joint in obj.joints:
                index = model.joint_name2id(joint)
                joint_type = int(model.jnt_type[index])
                if joint_type not in {2, 3}:  # MuJoCo slide/hinge; free joints are poses, not scalars.
                    continue
                spec.entities[name].mechanics["articulated"] = True
                unit = "m" if joint_type == 2 else "rad"
                identifier = f"joint:{joint}"
                spec.entities[identifier] = Entity(id=identifier, kind="joint", interactive=False, parent_id=name,
                    mechanics={"type": "slide" if joint_type == 2 else "hinge",
                               "axis_local": model.jnt_axis[index].tolist(),
                               "origin_local_m": model.jnt_pos[index].tolist(),
                               "limits": model.jnt_range[index].tolist(), "unit": unit})
                spec.metrics[identifier + ".position"] = Metric(entity_id=identifier, unit=unit,
                                                                kind="number", source="mujoco/qpos")
                spec.metrics[identifier + ".axis_world"] = Metric(entity_id=identifier, unit="1",
                    kind="vector", source="mujoco/xaxis")
                spec.metrics[identifier + ".anchor_world_m"] = Metric(entity_id=identifier, unit="m",
                    kind="vector", source="mujoco/xanchor")
            spec.contact_profiles["tool_contact:" + name] = {
                "entity_ids": [name], "robot_parts": "gripper collision geoms only",
                "monitor": "native physics samples", "force_control": False,
                "direction_guard": False, "application_contact_filter": False,
                "semantics": "task contact observations; no project contact permission boundary"}
            for suffix in ("left_contact", "right_contact", "bilateral_contact", "supported"):
                spec.metrics[name + "." + suffix] = Metric(entity_id=name, unit="1", kind="bool", source="mujoco/contact")
        for name, state in env.object_states_dict.items():
            if state.object_state_type == "site" and name in env.object_sites_dict:
                spec.entities[name].mechanics["joint_refs"] = ["joint:" + joint
                    for joint in (getattr(env.object_sites_dict[name], "joints", None) or [])
                    if "joint:" + joint in spec.entities]
        return spec

    def _libero_collision_parts(self, names):
        import mujoco
        model = self.env.sim.model
        parts, offset = [], 0
        for name in names:
            index = model.geom_name2id(name)
            mesh = model.geom_type[index] == mujoco.mjtGeom.mjGEOM_MESH
            count = int(model.mesh_vertnum[model.geom_dataid[index]]) if mesh else 8
            body = int(model.geom_bodyid[index])
            body_name, joints = model.body_id2name(body), []
            while body > 0:
                start = int(model.body_jntadr[body])
                for joint in range(start, start + int(model.body_jntnum[body])):
                    joint_name = model.joint_id2name(joint)
                    reference = "joint:" + joint_name if joint_name else None
                    if reference in self.spec.entities:
                        joints.append(reference)
                body = int(model.body_parentid[body])
            parts.append({"geom_name": name, "body_name": body_name, "mesh": bool(mesh),
                          "vertex_range_half_open": [offset, offset + count], "joint_refs": joints})
            offset += count
        return parts

    def _robolab_spec(self, instruction):
        from robolab.core.world.world_state import get_world
        self.world = get_world(self.env.env)
        entities = {name: Entity(id=name, kind="rigid_body", interactive=name != "robot")
                    for name in self.world.entities if name != "robot"}
        children, roles = [], {}
        # Only native, pinned conditionals are admitted. Keep original parameters and
        # predicate semantics; never call them again (some have stateful ordering).
        import robolab.core.task.conditionals as conditionals
        for index, name in enumerate(self.env.entry["success_terms"]):
            term = getattr(self.env.cfg.terminations, name)
            function = term.func
            if getattr(conditionals, function.__name__, None) is not function:
                raise ValueError("Unregistered RoboLab success predicate")
            parameters = term.params
            for key, value in parameters.items():
                names = [value] if isinstance(value, str) else value if isinstance(value, list) else []
                bound = [item for item in names if isinstance(item, str) and item in entities]
                if bound:
                    roles[f"{name}.{key}"] = bound
            child = {"id": f"goal_{index}", "kind": "native_predicate", "native_term": name,
                     "predicate": function.__name__, "parameters": parameters,
                     "semantics": inspect.getdoc(function) or "Native RoboLab predicate; no inferred task sequence",
                     "fact_ref": f"goal_{index}.satisfied"}
            if function is conditionals.objects_placed_in_container_in_order:
                child.update(kind="sequence", ordered_entities=list(parameters["objects"]),
                             ordering_semantics="native first-placement latch plus current placement; not a waypoint script")
            children.append(child)
        if not children or not roles:
            raise ValueError("RoboLab task metadata does not resolve interacting entities")
        spec = base_spec(self.env.entry["task_class"], instruction, "robolab/official_terms_and_usd",
                         entities, {"id": "task_goal", "kind": "any", "children": children}, roles)
        spec.tool.update(monitor_interval_seconds=.05,
                         safety_scope="IK pose residuals only; whole-arm contact monitoring unavailable")
        spec.unsupported += ["whole_arm_contact_monitor", "physics_sample_events", "guarded_contact"]
        spec.terminal_policy["semantics"] = "native_current_or_native_stateful; preserve native termination manager"
        for child in children:
            spec.metrics[child["fact_ref"]] = Metric(entity_id="robot", unit="1", kind="bool",
                                                     source="robolab/native_termination_manager")
        declared = getattr(self.env.cfg, "contact_gripper", {})
        if "gripper" in declared and "m3_right_finger" in declared:
            self.contact_entities = [name for name in self.env.cfg.contact_object_list if name in spec.entities]
            spec.capabilities += ["tool_contact_monitor"]
            spec.tool["safety_scope"] += "; declared bilateral finger sensors are monitored at control checkpoints"
            for name in self.contact_entities:
                for suffix in ("left_contact", "right_contact", "bilateral_contact"):
                    spec.metrics[name + "." + suffix] = Metric(entity_id=name, unit="1", kind="bool",
                                                                source="robolab/declared_finger_contact_sensors")
                spec.contact_profiles["tool_contact:" + name] = {"entity_ids": [name],
                    "robot_parts": ["gripper", "m3_right_finger"], "force_control": False,
                    "direction_guard": False, "max_reaction_seconds": .05,
                    "monitor": "declared finger contact pairs only; not whole-arm coverage"}
        else:
            spec.unsupported.append("tool_contact_monitor")
        self._robolab_articulations(spec)
        return spec

    def _robolab_articulations(self, spec):
        from pxr import Usd, UsdPhysics
        for name in self.world.articulations:
            if name == "robot":
                continue
            root = self.world._get_prim(name, env_id=0)
            prims = {prim.GetName(): prim for prim in Usd.PrimRange(root)}
            for link in self.world.get_articulation_link_names(name):
                identifier = f"link:{name}:{link}"
                spec.entities[identifier] = Entity(id=identifier, kind="link", interactive=True, parent_id=name,
                    mechanics={"articulation": name, "link_name": link,
                               "prim_path": str(prims[link].GetPath()) if link in prims else None})
                spec.frames.append(identifier)
                for suffix, unit, kind in (("position", "m", "vector"), ("orientation", "1", "quaternion"),
                                          ("x_m", "m", "number"), ("y_m", "m", "number"), ("z_m", "m", "number")):
                    spec.metrics[f"{identifier}.{suffix}"] = Metric(entity_id=identifier, unit=unit, kind=kind,
                                                                     source="robolab/articulation_link_state")
            for index, joint in enumerate(self.world.get_joint_names(name)):
                prim = prims.get(joint)
                if prim is None:
                    continue
                slide = prim.IsA(UsdPhysics.PrismaticJoint)
                if not slide and not prim.IsA(UsdPhysics.RevoluteJoint):
                    continue
                joint_schema = UsdPhysics.PrismaticJoint(prim) if slide else UsdPhysics.RevoluteJoint(prim)
                limits = [joint_schema.GetLowerLimitAttr().Get(), joint_schema.GetUpperLimitAttr().Get()]
                if not all(value is not None and np.isfinite(value) for value in limits):
                    continue
                if not slide:
                    limits = np.deg2rad(limits).tolist()
                identifier = f"joint:{name}:{joint}"
                unit = "m" if slide else "rad"
                spec.entities[identifier] = Entity(id=identifier, kind="joint", interactive=False, parent_id=name,
                    mechanics={"articulation": name, "joint_index": index, "type": "slide" if slide else "hinge",
                        "axis_local": joint_schema.GetAxisAttr().Get(),
                        "origin_local_m": list(joint_schema.GetLocalPos0Attr().Get()), "limits": limits, "unit": unit})
                spec.metrics[identifier + ".position"] = Metric(entity_id=identifier, unit=unit, kind="number",
                                                                 source="robolab/articulation_joint_state")

    def set_contact_profile(self, reference):
        self.allowed_contact = set() if reference is None else set(self.spec.contact_profiles[reference]["entity_ids"])

    def preflight_joint_path(self, samples):
        if self.native_model_safety:
            return {"status": "not_applied", "reason": NATIVE_MODEL_SAFETY}
        import mujoco

        from jev_robot.embodied_motion import MotionRejected
        env, ik = self.env, self.motion.driver.ik
        model = env.sim.model
        gripper = env.robots[0].gripper["right"]
        tool_ids = {model.geom_name2id(name) for name in gripper.contact_geoms}
        robot_ids = {model.geom_name2id(name) for name in env.robots[0].robot_model.contact_geoms} | tool_ids
        allowed_ids = {model.geom_name2id(name) for entity in self.allowed_contact
                       for name in env.get_object(entity).contact_geoms}
        probe = mujoco.MjData(ik.model)
        mujoco.mj_copyData(probe, ik.model, ik.data)
        count = 0
        for count, joints in enumerate(samples, 1):
            probe.qpos[ik.arm_q] = joints
            mujoco.mj_fwdPosition(ik.model, probe)
            violations = forbidden_contacts(probe, robot_ids, tool_ids, allowed_ids, model.geom_id2name)
            if violations:
                raise MotionRejected("Collision preflight rejected without advancing physics: " + json.dumps({
                    "sample": count, "violations": violations,
                    "scope": "sampled nominal joint path, current fingers and frozen scene"}))
        return {"status": "no_unpermitted_contact_at_samples", "samples": count,
                "scope": "nominal joint path, current fingers and frozen scene; not continuous or dynamic safety"}

    def read_monitor(self):
        """Read every physical fact and event. Collision surfaces are only used at decisions."""
        return self.read(detailed=False)

    def read(self, *, detailed=True):
        if self.spec is None:
            raise ValueError("Bind TaskSpec before reading waypoint observations")
        if self.adapter.id == "libero":
            seconds = float(self.env.sim.data.time)
            interval = float(self.env.sim.model.opt.timestep)
        else:
            interval = float(self.env.env.step_dt)
            seconds = self.env.control_ticks * interval
        if self.last_time is not None and seconds < self.last_time - 1e-9:
            self.episode_id = uuid.uuid4().hex
        self.last_time = seconds
        step = round(seconds / interval)
        self.observation_id += 1
        observation = {"episode_id": self.episode_id, "observation_id": self.observation_id,
            "physics_step": step, "sim_seconds": seconds, "monitor_interval_seconds": interval,
            "task_spec_hash": self.spec.fingerprint if detailed else self.spec_hash,
            "facts": {}, "frames": {}, "geometry": {},
            "events": [], "source": self.spec.source, "safety_violations": []}

        def put(reference, value, *, availability="known", details=None):
            definition = self.spec.metrics[reference]
            if value is None:
                availability = "unknown" if availability == "known" else availability
            elif definition.kind in {"number", "vector", "quaternion"} and not np.isfinite(array(value)).all():
                value, availability = None, "unknown"
            observation["facts"][reference] = {"entity_id": definition.entity_id,
                "value": value, "unit": definition.unit, "frame_id": "world",
                "source": definition.source, "episode_id": self.episode_id, "physics_step": step,
                "sim_seconds": seconds, "availability": availability, "details": details}

        raw = self.motion.get_robot_state()
        put("robot.tcp_position", raw["eef_position"])
        put("robot.tcp_orientation", raw["eef_quaternion_xyzw"])
        put("robot.gripper_command", raw["gripper_command"])
        observation["robot"] = {"joint_positions": raw["joint_positions"],
            "gripper_positions": raw.get("gripper_positions"), "gripper_velocities": raw.get("gripper_velocities"),
            "joint_velocities": raw.get("joint_velocities"), "tool": self.spec.tool,
            "motion_limits": self.native_limits if self.native_model_safety else raw["motion_limits"]}
        tcp = np.asarray(raw["eef_position"])
        if not np.isfinite(tcp).all():
            observation["safety_violations"].append({"kind": "nonfinite_tcp_feedback"})
        quaternion = np.asarray(raw["eef_quaternion_xyzw"])
        if not np.isfinite(quaternion).all() or np.linalg.norm(quaternion) == 0:
            observation["safety_violations"].append({"kind": "invalid_orientation_feedback"})
        if not np.isfinite(np.asarray(raw["joint_positions"])).all():
            observation["safety_violations"].append({"kind": "nonfinite_joint_feedback"})
        if self.adapter.id == "libero":
            self._read_libero(observation, put, detailed)
        else:
            self._read_robolab(observation, put, detailed)
        evaluation = self.adapter.evaluate(self.env)
        if self.adapter.id == "libero":
            evaluation = {**evaluation, "terminated": bool(getattr(self.env, "done", False)),
                "timed_out": bool(getattr(self.env, "done", False) and
                                  self.env.timestep >= self.env.horizon),
                "native_horizon_steps": self.env.horizon}
        observation["evaluation"] = evaluation
        put("task.success", bool(evaluation["task_success"]))
        put("safety.clear", not observation["safety_violations"])
        for reference in self.spec.metrics:
            if reference not in observation["facts"]:
                put(reference, None, details="No current measurement available")
        self.ledger.sample(observation, self.spec.events)
        observation["events"] = list(self.ledger.entries)
        return observation

    def _read_libero(self, observation, put, detailed):
        from libero.libero.envs.predicates import get_predicate_fn

        from jev_robot.hierarchy_geometry import bounds, collision_points
        env, model, data = self.env, self.env.sim.model, self.env.sim.data
        tool = env.robots[0].gripper["right"]
        for name, state in env.object_states_dict.items():
            value = state.get_geom_state()
            position = np.asarray(value["pos"], float)
            quaternion = np.asarray(value["quat"], float)
            site = state.object_state_type == "site"
            quaternion = quaternion if site else quaternion[[1, 2, 3, 0]]
            put(name + ".position", position.tolist())
            put(name + ".orientation", quaternion.tolist())
            for axis, number in zip("xyz", position):
                put(name + "." + axis + "_m", float(number))
            if not detailed:
                continue
            observation["frames"][name] = {"position": position.tolist(), "quaternion_xyzw": quaternion.tolist()}
            if site:
                index = model.site_name2id(name)
                observation["geometry"][name] = {"site_half_size_m": model.site_size[index].tolist(),
                    "parent_id": state.parent_name, "note": "site extent, not a verified interaction point"}
            else:
                obj = env.get_object(name)
                try:
                    points = collision_points(model, data, obj.contact_geoms)
                    low, high = bounds(points)
                    # Surface vertices are local measured geometry, not a selected grasp.
                    if name not in self.geometry_cache or self.spec.entities[name].mechanics.get("articulated"):
                        local = (points - position) @ Rotation.from_quat(quaternion).as_matrix()
                        self.geometry_cache[name] = {"local_collision_vertices_m": local.tolist(),
                            "collision_parts": self._libero_collision_parts(obj.contact_geoms)}
                    observation["geometry"][name] = {"bounds_world_m": [low.tolist(), high.tolist()],
                        **self.geometry_cache[name], "note": "collision surface; not a grasp or container opening"}
                except ValueError as exc:
                    observation["geometry"][name] = {"availability": "unsupported", "reason": str(exc)}
        contact_pairs = [{int(data.contact[i].geom1), int(data.contact[i].geom2)} for i in range(data.ncon)]
        for name, ids in self.geometry_ids.items():
            left, right = [any(pair & ids and pair & finger for pair in contact_pairs) for finger in self.finger_ids]
            put(name + ".left_contact", left)
            put(name + ".right_contact", right)
            put(name + ".bilateral_contact", left and right)
            put(name + ".supported", any(pair & ids and not pair & self.robot_ids for pair in contact_pairs))
        if not self.native_model_safety:
            allowed_ids = set().union(*(self.geometry_ids[name] for name in self.allowed_contact))
            observation["safety_violations"].extend(forbidden_contacts(
                data, self.robot_ids, self.tool_ids, allowed_ids, model.geom_id2name))
        for entity in self.spec.entities.values():
            if entity.kind == "joint":
                joint = entity.id.removeprefix("joint:")
                put(entity.id + ".position", float(data.qpos[model.get_joint_qpos_addr(joint)]))
                index = model.joint_name2id(joint)
                put(entity.id + ".axis_world", data.xaxis[index].tolist())
                put(entity.id + ".anchor_world_m", data.xanchor[index].tolist())
        for goal in self.spec.goal_tree["children"]:
            put(goal["fact_ref"], bool(get_predicate_fn(goal["predicate"])(
                *[env.object_states_dict[name] for name in goal["arguments"]])))
        if not detailed:
            return
        tcp_value = observation["facts"]["robot.tcp_position"]["value"]
        orientation_value = observation["facts"]["robot.tcp_orientation"]["value"]
        if tcp_value is None or orientation_value is None or np.linalg.norm(orientation_value) == 0:
            return
        tcp = np.asarray(tcp_value)
        rotation = Rotation.from_quat(orientation_value).as_matrix()
        observation["geometry"]["robot.tool"] = {
            "collision_vertices_tcp_local_m": ((collision_points(model, data, tool.contact_geoms) - tcp) @ rotation).tolist(),
            "note": "measured current gripper geometry; changes with opening"}

    def _read_robolab(self, observation, put, detailed):
        from jev_robot.robolab_hierarchy import collision_vertices
        for name, entity in self.spec.entities.items():
            if name == "robot":
                continue
            try:
                if entity.kind == "joint":
                    joints = array(self.world.get_joint_positions(entity.mechanics["articulation"], env_id=0))
                    put(name + ".position", float(joints[entity.mechanics["joint_index"]]))
                    continue
                if entity.kind == "link":
                    value = array(self.world.get_articulation_link_pose(entity.mechanics["articulation"],
                        entity.mechanics["link_name"], env_id=0)).reshape(7)
                    p, q = value[:3], value[3:][[1, 2, 3, 0]]
                else:
                    p, q = self.world.get_pose(name, is_relative=False, env_id=0)
                    p, q = array(p).reshape(3), array(q).reshape(4)[[1, 2, 3, 0]]
                put(name + ".position", p.tolist())
                put(name + ".orientation", q.tolist())
                for axis, value in zip("xyz", p):
                    put(f"{name}.{axis}_m", float(value))
                if not detailed:
                    continue
                observation["frames"][name] = {"position": p.tolist(), "quaternion_xyzw": q.tolist()}
                if name in self.world.articulations:
                    observation["geometry"][name] = {"kind": "articulated_group",
                        "link_ids": [item.id for item in self.spec.entities.values()
                                     if item.kind == "link" and item.parent_id == name],
                        "note": "Use measured links, not a rigid cached collision envelope"}
                    continue
                if name not in self.geometry_cache:
                    if entity.kind == "link":
                        if entity.mechanics["prim_path"] is None:
                            raise ValueError("Articulation link has no registered collision prim")
                        prim = self.env.env.sim.stage.GetPrimAtPath(entity.mechanics["prim_path"])
                    else:
                        prim = self.world._get_prim(name, env_id=0)
                    points = collision_vertices(prim, p, Rotation.from_quat(q).as_matrix())
                    self.geometry_cache[name] = {"local_collision_vertices_m": points.tolist()}
                observation["geometry"][name] = self.geometry_cache[name]
            except (ValueError, KeyError, RuntimeError) as exc:
                observation["geometry"][name] = {"availability": "unknown", "reason": str(exc)}
        for name in self.contact_entities:
            try:
                left = bool(self.world.in_contact("gripper", name, env_id=0))
                right = bool(self.world.in_contact("m3_right_finger", name, env_id=0))
                put(name + ".left_contact", left)
                put(name + ".right_contact", right)
                put(name + ".bilateral_contact", left and right)
                if (left or right) and name not in self.allowed_contact:
                    observation["safety_violations"].append({"kind": "unpermitted_finger_contact", "entity_id": name})
            except (ValueError, KeyError, RuntimeError):
                observation["safety_violations"].append({"kind": "required_contact_monitor_unavailable", "entity_id": name})
        terms = self.env.env.termination_manager
        for child in self.spec.goal_tree["children"]:
            put(child["fact_ref"], bool(scalar(terms.get_term(child["native_term"]))))
        if not detailed:
            return
        try:
            tcp = np.asarray(observation["facts"]["robot.tcp_position"]["value"])
            rotation = Rotation.from_quat(observation["facts"]["robot.tcp_orientation"]["value"]).as_matrix()
            root = str(self.world._get_prim("robot", env_id=0).GetPath())
            points = []
            for link in ("panda_hand", "panda_leftfinger", "panda_rightfinger"):
                value = array(self.world.get_articulation_link_pose("robot", link, env_id=0)).reshape(7)
                p = value[:3]
                r = Rotation.from_quat(value[3:][[1, 2, 3, 0]]).as_matrix()
                local = collision_vertices(self.env.env.sim.stage.GetPrimAtPath(root + "/" + link), p, r)
                points.append((local @ r.T + p - tcp) @ rotation)
            observation["geometry"]["robot.tool"] = {"collision_vertices_tcp_local_m": np.concatenate(points).tolist(),
                                                      "note": "measured current tool geometry, not a grasp plan"}
        except (ValueError, KeyError, RuntimeError) as exc:
            observation["geometry"]["robot.tool"] = {"availability": "unknown", "reason": str(exc)}

    def query(self, request):
        if request.query_id != "snapshot" or not set(request.entity_ids) <= self.spec.entities.keys():
            raise ValueError("Unregistered read-only query or entity")
        return self.read()
