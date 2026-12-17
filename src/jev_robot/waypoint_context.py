"""Compact GPT context with lossless execution evidence retained in the archive."""
from __future__ import annotations

import numpy as np

from jev_robot.waypoint_sensor_geometry import spatial_surface_samples


def requested_pickup_name(state):
    """Accept an explicit leading ID plus description only on a unique spatial match."""
    feedback = state.get("feedback") or {}
    name = (feedback.get("request") or {}).get("description")
    bounds = (feedback.get("surface_measurement") or {}).get("geometry", {}).get("bounds")
    entities = state.get("task_spec", {}).get("entities", {})
    return match_pickup_description(name, bounds, entities, state.get("observation", {}).get("geometry", {}))


def match_pickup_description(name, bounds, entities, geometry):
    """Use the same unique overlap rule at measurement time and at admission."""
    if not name or name in entities or bounds is None:
        return name
    identifier = name.replace("，", ",").partition(",")[0].strip()
    if identifier not in entities:
        return name
    low, high = np.asarray(bounds)
    matches = []
    for key, item in entities.items():
        surface = geometry.get(key, {})
        registered = surface.get("bounds_world_m", surface.get("bounds"))
        kind = item.get("kind") if isinstance(item, dict) else item.kind
        if registered is None or kind != "rigid_body":
            continue
        a, b = np.asarray(registered)
        overlap = np.minimum(high, b) - np.maximum(low, a)
        if np.all(overlap[:2] >= .7 * np.maximum(high - low, b - a)[:2]) and overlap[2] >= -.01:
            matches.append(key)
    return identifier if matches == [identifier] else name


def pickup_surface_measurement(plan, state, *, payload=None):
    if not any(task.gripper_target == "close" for task in plan.subtasks):
        return None
    pickup = state["planning_guidance"].get("wrist_pickup_surface", {})
    feedback = state.get("feedback") or {}
    requested = feedback.get("surface_measurement") or (feedback.get("details") or {}).get("surface_measurement", {})
    for surface in (pickup, requested):
        target = surface.get("target") or requested_pickup_name(state)
        if payload and target and payload != target:
            continue
        if target in state["task_spec"]["entities"] and target not in plan.focus_entity_ids:
            continue
        if (surface.get("status") == "measured"
                and surface["capture_sha256"] == state["observation"].get("sensor_capture_sha256")):
            return surface


def _geometry(value):
    if type(value) is float:
        return round(value, 6)
    if isinstance(value, list):
        return [_geometry(item) for item in value]
    if isinstance(value, dict):
        return {key: _geometry(item) for key, item in value.items()}
    return value


def observation_context(observation, spec=None):
    result = dict(observation) if spec is None else outcome_context(observation, spec)
    return {**result, "geometry": _geometry(observation.get("geometry", {}))}


def outcome_context(record, spec):
    result = dict(record)
    for field in ("facts", "actual_facts"):
        facts = record.get(field)
        if not facts:
            continue
        first = next(iter(facts.values()))
        common = {key: first[key] for key in ("episode_id", "physics_step", "sim_seconds", "frame_id")
                  if key in first and all(key in item and item[key] == first[key] for item in facts.values())}
        values = {}
        for reference, item in facts.items():
            definition = spec.metrics.get(reference)
            inherited = {} if definition is None else {"entity_id": definition.entity_id,
                "unit": definition.unit, "source": definition.source}
            values[reference] = {key: value for key, value in item.items()
                if not (key in common and value == common[key])
                and not (key in inherited and value == inherited[key])}
        result[field] = {"definitions": "task_spec.metrics", "common_metadata": common, "values": values}
    return result


def without_model_budgets(value):
    """Keep execution limits internal without changing the archived controller state."""
    if isinstance(value, dict):
        return {key: item if key == "limits" else without_model_budgets(item) for key, item in value.items()
                if key not in {"budget", "execution_budget_remaining_seconds", "decisions_remaining",
                               "max_decisions", "last_request_control_only"}}
    if isinstance(value, list):
        return [without_model_budgets(item) for item in value]
    return value


def _observation_only_plan(plan):
    """Identify a completed view/reposition objective without task-effect claims."""
    if not isinstance(plan, dict):
        return False
    # A camera move normally declares the TCP delta, and may explicitly
    # preserve object poses. Neither is evidence of a manipulation.
    if any(not isinstance(effect, dict) or (
            effect.get("trend") != "maintain" and effect.get("metric_ref") not in {
                "robot.tcp_position", "robot.tcp_orientation"})
           for effect in plan.get("expected_effects") or ()):
        return False
    subtasks = plan.get("subtasks")
    if not isinstance(subtasks, list) or not subtasks:
        return False
    return all(isinstance(task, dict) and task.get("mode") in {"pose", "translate", "rotate"}
               for task in subtasks)


def planning_guidance(state):
    """Expose bounded urgency without exposing mutable executor internals as policy."""
    budget = state.get("budget") if isinstance(state, dict) else None
    budget = budget if isinstance(budget, dict) else {}
    waypoints = []
    if isinstance(state, dict):
        waypoints = state.get("recent_waypoints", state.get("completed_waypoints", []))
    if not budget and not waypoints:
        return None
    consecutive_observation = 0
    for item in reversed(waypoints if isinstance(waypoints, list) else []):
        if isinstance(item, dict) and item.get("status") not in {"completed", "invalidated"}:
            continue
        plan = item.get("plan") if isinstance(item, dict) else None
        if not _observation_only_plan(plan):
            break
        consecutive_observation += 1
    physics_remaining = budget.get("physics_seconds_remaining")
    wall_remaining = budget.get("wall_seconds_remaining")
    planning_remaining = budget.get("gpt_remaining")
    action_priority = "normal"
    if consecutive_observation >= 2 or (isinstance(physics_remaining, (int, float))
                                        and physics_remaining <= 20.) or (
            isinstance(wall_remaining, (int, float)) and wall_remaining <= 300.) or (
            isinstance(planning_remaining, (int, float)) and planning_remaining <= 5):
        action_priority = "high"
    return {
        "action_priority": action_priority,
        "physics_seconds_remaining": physics_remaining,
        "wall_seconds_remaining": wall_remaining,
        "decision_requests_remaining": budget.get("decisions_remaining"),
        "planning_requests_remaining": planning_remaining,
        "consecutive_observation_waypoints": consecutive_observation,
        "replans_used": budget.get("replans_used"),
        "semantics": "Executor metadata for choosing a compact supported continuation; it never relaxes "
                      "guards, invents geometry, or proves a task effect.",
    }


def _pick(data, keys):
    return {key: data[key] for key in keys if key in data and data[key] is not None}


def _values(snapshot, *, current=None):
    """Decode metadata once. An unavailable or stale reading cannot become a known value."""
    common = snapshot.get("common_metadata", {})
    result = {}
    for ref, item in snapshot.get("values", snapshot).items():
        known = item.get("availability", common.get("availability")) == "known"
        if current:
            known = known and all(item.get(k, common.get(k)) == current.get(k)
                                  for k in ("episode_id", "physics_step") if k in current)
        result[ref] = item.get("value") if known else None
    return result


def sensor_facts(values):
    """Send XYZ once when the registered scalar coordinates agree with the vector."""
    result = dict(values)
    for ref, position in values.items():
        if not (ref.endswith(".position") and isinstance(position, list) and len(position) == 3):
            continue
        for axis, component in zip("xyz", position):
            key = f"{ref.removesuffix('.position')}.{axis}_m"
            if component is not None and values.get(key) == component:
                del result[key]
    return result


def model_entity(entity):
    item = _pick(entity, ("kind", "parent_id", "interactive"))
    mechanics = {k: v for k, v in entity.get("mechanics", {}).items()
                 if k not in {"identity_source", "description_scope", "geometry_scope"} and v is not None}
    if mechanics.get("interaction_feature") == mechanics.get("semantic_segmentation_label"):
        mechanics.pop("interaction_feature", None)
    if mechanics:
        item["mechanics"] = mechanics
    return item


def _task_spec(spec):
    # Group identically typed metrics. All IDs remain available for executable conditions.
    groups = {}
    for name, metric in spec.get("metrics", {}).items():
        key = metric["kind"], metric["unit"], metric["source"]
        groups.setdefault(key, []).append(name)
    result = dict(spec)
    result["entities"] = {name: model_entity(entity) for name, entity in spec["entities"].items()}
    result["metrics"] = [{"kind": kind, "unit": unit, "source": source, "refs": refs}
                         for (kind, unit, source), refs in groups.items()]
    profiles = spec.get("contact_profiles", {})
    if profiles:
        common = {k: v for k, v in next(iter(profiles.values())).items() if k != "entity_ids"
                  and all(p.get(k) == v for p in profiles.values())}
        if common:
            result["contact_profile_defaults"] = common
            result["contact_profiles"] = {name: {k: v for k, v in p.items() if k not in common}
                                          for name, p in profiles.items()}
    return result


def _truth_geometry(shape):
    """Express primitive collision boxes as center and half-edges in the entity frame."""
    vertices = shape.get("local_collision_vertices_m")
    if not vertices:
        return shape
    points = np.asarray(vertices)
    parts = shape.get("collision_parts")
    if not parts:
        if len(points) <= 32:
            return shape
        return {**{k: v for k, v in shape.items() if k != "local_collision_vertices_m"},
                "local_collision_samples_m": spatial_surface_samples(points, 32).tolist(),
                "local_bounds_m": [points.min(axis=0).tolist(), points.max(axis=0).tolist()]}
    boxes = []
    for part in parts:
        start, stop = part["vertex_range_half_open"]
        corners = points[start:stop]
        if part.get("mesh") or len(corners) != 8:
            return shape
        # MuJoCo primitive vertices follow the binary corner order. Never reinterpret a mesh.
        edges = corners[[1, 2, 4]] - corners[0]
        if not np.allclose(corners[::-1] + corners, corners[0] + corners[-1], atol=3e-6, rtol=0) or not np.allclose(
                edges.sum(axis=0), corners[-1] - corners[0], atol=3e-6, rtol=0):
            return shape
        boxes.append([corners.mean(axis=0).round(6).tolist(), *(edges / 2).round(6).tolist()])
    geometry = {key: value for key, value in shape.items() if key not in {"collision_parts", "local_collision_vertices_m"}}
    geometry["local_boxes_center_and_half_edges_m"] = boxes
    joints = {str(i): part["joint_refs"] for i, part in enumerate(parts) if part.get("joint_refs")}
    if joints:
        geometry["joint_refs_by_box_index"] = joints
    return geometry


def _samples(points):
    # Include all extrema even when a small sensor cloud is still in image order.
    return spatial_surface_samples(points, maximum=12).round(5).tolist()


def _visible_geometry(shape, name=None, facts=None):
    result = _pick(shape, ("position", "bounds_world_m", "bounds", "query_bounds_world_m", "mask_box_xyxy_pixels",
        "measurement_camera", "depth_valid_ratio", "visible_principal_axes_world",
        "visible_axis_variances_m2", "availability", "reason"))
    if facts:
        for key in ("position", "depth_valid_ratio"):
            if key in result and result[key] == _geometry(facts.get(f"{name}.{key}")):
                del result[key]
    if planes := shape.get("surface_planes"):
        # Horizontal patches already have a directly usable world-XY coverage map.
        result["surface_planes"] = [
            {k: v for k, v in plane.items() if k not in (
                "tangent_axes_world", "bounds_plane_m", "observed_rows_v_low_to_high")}
            if "xy_observed_rows_y_low_to_high" in plane else plane for plane in planes]
    if points := shape.get("surface_samples_world_m"):
        result["surface_samples_world_m"] = _samples(points)
    if quality := shape.get("tracking_quality"):
        result["tracking_quality"] = _pick(quality, ("sam31_presence_score", "motion_reference_continuous",
                                                   "tracking_unavailable_reason"))
    if motion := shape.get("motion_coupling"):
        result["motion_coupling"] = _pick(motion, ("translation_residual_m", "object_delta_world_m",
            "unavailable_reason")) if motion.get("observed_window_seconds") else {}
        if not result["motion_coupling"]:
            del result["motion_coupling"]
    return _geometry(result)


def _pickup(option, registered=None):
    result = _pick(option, ("contact_measurement_camera", "ranked_local_approaches", "environment_views",
                            "blocked_approach", "inspect_handle"))
    if "ranked_local_approaches" in result:
        # The raw archive retains every per-object neighborhood. Much of it is
        # the same table and clutter sampled once for each nearby target.
        # Leave one spare until failed approaches have been filtered.
        result["ranked_local_approaches"] = result["ranked_local_approaches"][:3]
        result["environment_views"] = {camera: _pick(view, ("nearby_points", "target_mask_available"))
                                       for camera, view in option.get("environment_views", {}).items()}
    if points := option.get("contact_surface_samples_world_m"):
        if not registered or registered.get("measurement_camera", "fixed") != option.get("contact_measurement_camera"):
            result["contact_surface_samples_world_m"] = _samples(points)
    return result


def _measurement(measurement):
    result = dict(measurement)
    if "geometry" in result:
        result["geometry"] = _visible_geometry(result["geometry"])
    if "pickup_planning" in result:
        result["pickup_planning"] = _pickup(result["pickup_planning"], measurement)
    if surroundings := result.get("surroundings"):
        result["surroundings"] = _visible_geometry(surroundings)
    return result


def _attempt(item):
    plan = item.get("plan", {})
    result = {**_pick(item, ("id", "status", "cursor", "subtask_states")),
              **_pick(plan, ("command", "goal_links", "focus_entity_ids", "arm", "wrist_pickup_target"))}
    if item.get("status") == "invalidated":
        result["motion"] = plan.get("motion")
        result["completion"] = plan.get("completion")
    elif item.get("status") == "completed" and (tasks := plan.get("subtasks")):
        # Keep the verified test-lift limits for the next turn or transfer.
        # A wall can settle below the usual whole-object aperture threshold.
        last = tasks[-1]
        if last.get("id") == "lift" and any(t.get("gripper_target") == "close" for t in tasks):
            limits = {test["op"]: test["value"] for test in last.get("maintain", ())
                      if test.get("metric_ref") == "robot.gripper_aperture_m"}
            if "ge" in limits and "le" in limits:
                result["held_gap_m"] = [limits["ge"], limits["le"]]
    return result


def _outcome(record, current, focus):
    execution = record.get("execution", {})
    result = _pick(record, ("waypoint_id", "selected_subtask", "kind", "result"))
    result.update(_pick(execution, ("arm", "actual_seconds", "stop_reason", "actual_tcp", "target_tcp",
        "actual_delta_m", "actual_rotation_delta_rad", "target_error_m", "supported_push_stop", "pickup_lift_guard")))
    snapshot = record.get("actual_facts") or record.get("facts") or {}
    different = {key: value for key, value in _values(snapshot).items() if value != current.get(key)
                 and (key in focus or key.startswith(("robot.", "goal_")))}
    if different:
        result["earlier_values"] = sensor_facts(different)
    return _geometry(result)


def _feedback(feedback, wrist):
    result = {key: value for key, value in feedback.items() if key != "previous_waypoint"}
    if isinstance(result.get("details"), dict):
        details = dict(result["details"])
        for key in ("target_joints", "actual_joints", "local_posture_search"):
            details.pop(key, None)
        if "ik" in details:
            details["ik"] = {k: v for k, v in details["ik"].items() if k != "local_posture_search"}
        # A targeted protocol repair needs the original proposed fields unchanged.
        if result.get("kind") == "plan_rejected" and details.get("stage") == "admission":
            proposal = details.get("proposed") or {}
            details["proposed"] = _pick(proposal.get("waypoint") or {}, ("command", "motion", "focus_entity_ids"))
        result["details"] = details
    if measurement := result.get("surface_measurement"):
        if (wrist and wrist.get("status") == "measured" and wrist.get("geometry") == measurement.get("geometry")
                and wrist.get("capture_sha256") == measurement.get("capture_sha256")):
            del result["surface_measurement"]
        else:
            result["surface_measurement"] = _measurement(measurement)
    return result


def compact_checked_pickup(context, targets):
    """Trim redundant model input only after the full scene has been checked."""
    guidance = context.get("planning_guidance", {})
    protected = guidance.get("leave_in_place", {})
    # Geometric evidence can protect a deposit before its individual
    # verdict turns true. Don't suggest placing that item again.
    if protected and (centers := guidance.get("placement_centers_world")):
        remaining = [row for row in centers if row["payload_id"] not in protected]
        if remaining:
            guidance["placement_centers_world"] = remaining
        else:
            del guidance["placement_centers_world"]
    for name in protected:
        # Keep the current bounds, image box, visibility and tracking quality
        # of deposits. The planner cannot select them for a new pickup.
        shape = context.get("scene_geometry", {}).get(name, {})
        for key in ("visible_principal_axes_world", "visible_axis_variances_m2",
                    "surface_planes", "surface_samples_world_m"):
            shape.pop(key, None)
    facts = context["observation"]["facts"]
    for outcome in context.get("recent_outcomes", ()):
        earlier = outcome.get("earlier_values", {})
        for key, old in list(earlier.items()):
            entity, _, field = key.partition(".")
            if entity in targets or entity == "robot" or old is None or facts.get(key) is None:
                continue
            if field in {"position", "visible_extent_m", "visible_min_z_m", "visible_max_z_m", "depth_valid_ratio"}:
                # Omit sub-resolution jitter in historical obstacle readings.
                # Never drop a change in visibility, coupling or goal status.
                tolerance = .01 if field == "depth_valid_ratio" else .004
                if np.allclose(old, facts[key], atol=tolerance, rtol=0):
                    del earlier[key]
    details = (context.get("feedback") or {}).get("details")
    if (isinstance(details, dict) and details.get("kind") == "pickup_descent_conflict"
            and details.get("target") in targets and guidance.get("pickup_recovery")
            and (proposed := details.get("proposed"))):
        # pickup_recovery already carries the rejected entry, pinch and wrist.
        details["proposed"] = _pick(proposed, ("command", "focus_entity_ids"))


def planner_context(state):
    """Build a decision view from a full archive snapshot. Execution always uses original data."""
    if not isinstance(state.get("task_spec"), dict) or "observation" not in state or state.get("planner_context_format"):
        return without_model_budgets({key: value for key, value in state.items() if key != "evolution"})
    spec, obs = state["task_spec"], state["observation"]
    sensor = spec.get("source", "").startswith("robot_sensors/")
    facts = _values(obs.get("facts", {}), current=obs)
    geometry = obs.get("geometry", {})
    contract = _pick(state.get("controller_contract", {}), (
        "controls", "motor_frame", "motion_max_seconds", "block_seconds", "max_local_path_length_m",
        "translation_reference_peak_speed_m_s", "rotation_reference_peak_speed_rad_s",
        "trajectory_reference_ramp_fraction", "trajectory_reference_peak_factor",
        "segment_position_tolerance_m", "segment_orientation_tolerance_rad", "arrival_tolerance_policy",
        "reference_hold_position_limit_m", "reference_hold_orientation_limit_rad",
        "safety_policy", "safety_scope", "plan_preflight", "task_completion", "snapshot_available",
        "surface_cameras_available"))
    observation = {**_pick(obs, ("observation_id", "sim_seconds", "events", "safety_violations")),
        "facts": sensor_facts(facts) if sensor else facts,
        "robot": _pick(obs.get("robot", {}), ("joint_positions", "gripper_positions", "motion_limits")),
        "evaluation": _pick(obs.get("evaluation", {}), ("task_success", "source", "official_evaluator_access"))}
    # Most frame poses are already exact fact values. Preserve any independent transform.
    frames = {name: pose for name, pose in obs.get("frames", {}).items()
              if pose != {"position": facts.get(name + ".position"),
                          "quaternion_xyzw": facts.get(name + ".orientation")}}
    if frames:
        observation["frames"] = frames
    result = {"planner_context_format": "waypoint-v3", "task_spec": _task_spec(spec),
        "controller_contract": contract, "observation": observation,
        "scene_geometry": {name: _visible_geometry(shape, name, facts) if sensor else _truth_geometry(shape)
                           for name, shape in geometry.items()}}
    guidance = dict(state.get("planning_guidance") or planning_guidance(state) or {})
    guidance.pop("semantics", None)
    if wrist := guidance.get("wrist_pickup_surface"):
        guidance["wrist_pickup_surface"] = _measurement(wrist)
    if options := guidance.get("pickup_options"):
        guidance["pickup_options"] = {name: _pickup(option, geometry.get(name)) for name, option in options.items()
                                      if not wrist or wrist.get("target") != name}
    if guidance:
        result["planning_guidance"] = guidance
    if views := state.get("sensor_views"):
        result["sensor_views"] = {**{key: views[key] for key in (
            "image_order", "wrist_status", "temporarily_occluded_entities", "post_release_verification",
            "observed_goal_events", "post_release_placement_observations") if views.get(key)},
            "views": [_pick(view, ("camera", "calibration", "depth_preview", "image_size_wh")) for view in views.get("views", [])]}
        if offsets := views.get("surface_tcp_relations"):
            result["sensor_views"]["surface_tcp_relations"] = _geometry({name: _pick(row, (
                "visible_median_minus_tcp_world_m", "visible_median_minus_pad_midpoint_tcp_m",
                "sample_bounds_tcp_m", "sample_span_along_jaw_axis_m"))
                for name, row in offsets.items() if row.get("motion_coupled") or name in guidance.get("pickup_options", {})})
    attempts = [_attempt(item) for item in state.get("waypoint_attempts", [])[-3:]]
    if attempts:
        result["waypoint_attempts"] = attempts
    if outcomes := state.get("recent_outcomes"):
        names = {name for attempt in attempts for name in attempt.get("focus_entity_ids", [])}
        refs = {ref for ref, metric in spec["metrics"].items() if metric["entity_id"] in names}
        result["recent_outcomes"] = [_outcome(item, facts, refs) for item in outcomes[-4:]]
    if feedback := state.get("feedback"):
        result["feedback"] = _feedback(feedback, wrist)
    if failures := state.get("ik_failures"):
        if not feedback or feedback.get("kind") != "motion_rejected":
            result["last_ik_failure"] = _feedback({"details": failures[-1]}, None)["details"]
    if rotation := state.get("rotation_progress"):
        if records := rotation.get("records"):
            result["rotation_progress"] = {**rotation, "records": records[-4:]}
    if active := state.get("active_waypoint"):
        result.update(active_waypoint=active, execution_evidence=state.get("execution_evidence"))
    return without_model_budgets(result)
