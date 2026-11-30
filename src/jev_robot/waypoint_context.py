"""Compact GPT context with lossless execution evidence retained in the archive."""
from __future__ import annotations

import json
from collections import Counter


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


def _exact_json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _planner_facts(snapshot, *, share_partial_metadata=False):
    """Factor shared entry metadata; never round or drop a measured value."""
    if not isinstance(snapshot, dict) or not isinstance(snapshot.get("values"), dict):
        return snapshot
    values = {reference: dict(entry) for reference, entry in snapshot["values"].items()}
    common = dict(snapshot.get("common_metadata", {}))
    for key in ("availability", "details"):
        if not values or not all(key in entry for entry in values.values()):
            continue
        entries = list(values.values())
        if share_partial_metadata:
            # Stamp only this snapshot's default. Stale/unknown facts keep their overrides.
            encoded = [_exact_json(entry[key]) for entry in entries]
            default, count = Counter(encoded).most_common(1)[0]
            if count * 2 <= len(entries):
                continue
            matching = [entry for entry, value in zip(entries, encoded) if value == default]
            if key == "availability" and count < len(entries) and matching[0][key] != "known":
                continue  # Keep uncertainty explicit whenever statuses differ.
            entries = matching
        elif not all(entry[key] == entries[0][key] for entry in entries):
            continue
        common[key] = entries[0][key]
        for entry in entries:
            del entry[key]
    return {**snapshot, "common_metadata": common, "values": values}


def _fact_delta(snapshot, current, *, exact=False):
    if (not isinstance(snapshot, dict) or not isinstance(current, dict)
            or not isinstance(snapshot.get("values"), dict) or not isinstance(current.get("values"), dict)):
        return snapshot
    # Whole entries replace the current entry. Each snapshot retains its OWN
    # time/episode/default metadata, including unknown or stale overrides.
    values, base = snapshot["values"], current["values"]
    return {**snapshot, "base_values": "observation.facts.values",
            "values": {reference: entry for reference, entry in values.items()
                       if reference not in base or entry != base[reference]
                       or (exact and _exact_json(entry) != _exact_json(base[reference]))},
            "removed_refs": sorted(base.keys() - values.keys())}


def without_model_budgets(value):
    """Keep execution limits internal without changing the archived controller state."""
    if isinstance(value, dict):
        return {key: without_model_budgets(item) for key, item in value.items()
                if key not in {"budget", "execution_budget_remaining_seconds", "decisions_remaining",
                               "max_decisions", "last_request_control_only"}}
    if isinstance(value, list):
        return [without_model_budgets(item) for item in value]
    return value


_COMPACT_FORMAT = "compact-delta-v2"
_CONTRACT_DROP_KEYS = {
    "protocol", "requests_per_motor_round", "scene_preparation",
}
_OBSERVATION_DROP_KEYS = {"monitor_interval_seconds", "task_spec_hash", "sensor_capture_sha256"}
_EXECUTION_KEEP_KEYS = {
    "method", "coordinate_frame", "units", "requested_seconds", "actual_seconds", "timing_complete",
    "physics_samples", "before_tcp", "target_tcp", "actual_tcp", "commanded_delta_m", "actual_delta_m",
    "commanded_rotation_delta_rad", "actual_rotation_delta_rad", "target_error_m", "physics_dt",
    "control_steps", "ik_error_m", "orientation_error_rad", "trajectory_seconds", "target_reached",
    "stop_reason", "supported_push_stop",
}
_IK_KEEP_KEYS = {
    "backend", "attempts", "selected_seed", "accepted", "position_error_m", "orientation_error_rad",
    "requested_pose", "fk_candidate_pose", "target_minus_fk_m", "joints_at_limits", "position_tolerance_m",
    "orientation_tolerance_rad", "physics_advanced", "candidate_is_not_task_evidence",
    "kind", "segment_fraction", "last_reachable_pose", "trajectory_control_tick", "trajectory_fraction", "maximum_joint_step_rad",
    "joint_step_limit_rad", "previous_joint_positions_rad", "candidate_joint_positions_rad",
}
_SENSOR_VIEW_KEEP_KEYS = {"camera", "image_size_wh", "calibration", "depth_preview", "pixel_convention"}
_TARGET_DETAIL_KEEP_KEYS = {
    "camera", "image_size_wh", "entity_id", "entity_ids", "goal_id", "source_camera",
    "source_box_xyxy_pixels", "resampled", "full_entity_support_in_crop", "entity_support_coverage", "semantics",
}
_WRIST_GAZE_KEEP_KEYS = {
    "status", "measured_target_world_m", "candidate_tcp_position_world_m", "candidate_tcp_orientation_xyzw",
    "candidate_gaze_error_rad", "current_median_pixel_xy", "current_median_optical_m",
    "current_angle_off_optical_axis_rad", "sampled_surface_points", "in_frame_sample_pixels",
    "same_tick_depth_consistent_sample_pixels", "depth_occluded_sample_pixels",
    "robot_occluded_sample_pixels", "unknown_depth_sample_pixels", "current_view_status",
    "candidate_optical_pixel_xy", "conditional_candidate_projection", "conditional_centered_projection",
}
_HISTORY_KEEP_KEYS = {
    "kind", "step", "waypoint_id", "selected_subtask", "selection_source", "selection_step", "execution",
    "observation_id", "facts", "actual_facts", "events", "visual_facts_before_motion", "execution_evidence",
}
_PLAN_KEEP_KEYS = {
    "command", "goal_links", "focus_entity_ids", "motion", "subtasks", "completion", "invariants",
    "expected_effects", "required_capabilities",
}
_PREVIOUS_WAYPOINT_KEEP_KEYS = {
    "id", "revision", "status", "planner_request_id", "activation_observation_id", "activation_sequence",
    "activated_seconds", "frame_snapshot", "cursor", "start_pose", "native_model_safety", "allowed_change_entities",
    "plan", "subtask_states", "completion_result",
}


def _compact_task_spec(spec):
    """Drop registration provenance repeated in every request, never task semantics."""
    result = dict(spec)
    entities = {}
    for name, entity in spec.get("entities", {}).items():
        entity_copy = dict(entity)
        mechanics = entity_copy.get("mechanics")
        if isinstance(mechanics, dict):
            entity_copy["mechanics"] = {key: value for key, value in mechanics.items()
                                         if key not in {"identity_source", "description_scope"}}
        entities[name] = entity_copy
    if "entities" in spec:
        result["entities"] = entities
    return result


def _compact_controller_contract(contract):
    if not isinstance(contract, dict):
        return contract
    return {key: value for key, value in contract.items() if key not in _CONTRACT_DROP_KEYS}


def _compact_observation(observation, task_spec):
    if not isinstance(observation, dict):
        return observation
    result = {key: value for key, value in observation.items() if key not in _OBSERVATION_DROP_KEYS}
    if result.get("frames") == {}:
        result.pop("frames")
    evaluation = result.get("evaluation")
    if isinstance(evaluation, dict):
        allowed = {"task_success", "source", "official_evaluator_access"}
        result["evaluation"] = {key: value for key, value in evaluation.items()
                                 if key in allowed or key.startswith("official_")}
    robot = result.get("robot")
    if isinstance(robot, dict) and isinstance(task_spec, dict) and task_spec.get("tool") is not None:
        robot = dict(robot)
        robot.pop("tool", None)
        result["robot"] = robot
    return result


def _compact_sensor_geometry(geometry):
    keep = {
        "position", "bounds_world_m", "coordinate_frame", "mask_pixels", "depth_points", "depth_valid_ratio",
        "mask_box_xyxy_pixels", "visible_extent_world_m", "visible_surface_mad_world_m",
        "optical_depth_quantiles_m", "surface_samples_world_m", "visible_principal_axes_world",
        "visible_axis_variances_m2", "measurement_camera", "visual_motion", "tracking_quality",
        "motion_coupling", "depth_filter", "surface_planes", "note", "source", "captured_at", "expires_at",
        "geometry_detail",
    }
    result = {}
    for name, shape in geometry.items():
        if not isinstance(shape, dict):
            result[name] = shape
            continue
        result[name] = {key: value for key, value in shape.items()
                        if key in keep and (key != "tracking_quality" or value)}
    return result


def _compact_execution(execution):
    if not isinstance(execution, dict):
        return execution
    known = {key: value for key, value in execution.items() if key in _EXECUTION_KEEP_KEYS}
    if isinstance(execution.get("ik"), dict):
        known["ik"] = {key: value for key, value in execution["ik"].items() if key in _IK_KEEP_KEYS}
    # Keep compact fixture/custom diagnostics when there is no known execution schema.
    return known or dict(execution)


def _compact_plan(plan):
    if not isinstance(plan, dict):
        return plan
    result = {key: plan[key] for key in _PLAN_KEEP_KEYS if key in plan}
    if "subtasks" in plan:
        result["subtasks"] = []
        for task in plan["subtasks"]:
            if not isinstance(task, dict):
                result["subtasks"].append(task)
                continue
            # Keep the subtask contract intact.  Budgets have already been
            # removed by without_model_budgets, so an empty limits object is
            # cheap while motion_ref and temporal guards remain useful.
            result["subtasks"].append(dict(task))
    return result


def _compact_active_waypoint(active):
    if not isinstance(active, dict):
        return active
    result = dict(active)
    if isinstance(active.get("plan"), dict):
        result["plan"] = _compact_plan(active["plan"])
    return result


def _compact_previous_waypoint(active):
    if not isinstance(active, dict):
        return active
    result = {key: active[key] for key in _PREVIOUS_WAYPOINT_KEEP_KEYS if key in active}
    if isinstance(active.get("plan"), dict):
        result["plan"] = _compact_plan(active["plan"])
    return result


def _compact_feedback(feedback):
    if not isinstance(feedback, dict):
        return feedback
    result = dict(feedback)
    if isinstance(feedback.get("previous_waypoint"), dict):
        result["previous_waypoint"] = _compact_previous_waypoint(feedback["previous_waypoint"])
    if isinstance(feedback.get("proposed"), dict):
        proposed = dict(feedback["proposed"])
        if isinstance(proposed.get("waypoint"), dict):
            proposed["waypoint"] = _compact_plan(proposed["waypoint"])
        result["proposed"] = proposed
    if isinstance(feedback.get("details"), dict):
        details = dict(feedback["details"])
        # Failure details are diagnostics, not execution records. Preserve
        # their named causes and only remove bulky low-level joint arrays.
        details.pop("target_joints", None)
        details.pop("actual_joints", None)
        if isinstance(details.get("ik"), dict):
            details["ik"] = {key: value for key, value in details["ik"].items()
                              if key in _IK_KEEP_KEYS}
        result["details"] = details
    return result


def _compact_history_record(record, current, *, share_partial_metadata=False):
    if not isinstance(record, dict):
        return record
    result = {key: record[key] for key in _HISTORY_KEEP_KEYS if key in record}
    for field in ("facts", "actual_facts", "visual_facts_before_motion"):
        if field in result:
            snapshot = _planner_facts(result[field], share_partial_metadata=share_partial_metadata)
            result[field] = _fact_delta(snapshot, current, exact=share_partial_metadata)
    if "execution" in result:
        result["execution"] = _compact_execution(result["execution"])
    if "plan" in record:
        result["plan_summary"] = _compact_plan(record["plan"])
    return result


def _reference_repeated_plans(outcomes, attempts):
    referenced = False
    for record in outcomes:
        if not isinstance(record, dict) or not isinstance(record.get("plan_summary"), dict):
            continue
        waypoint_id = record.get("waypoint_id")
        if not isinstance(waypoint_id, str):
            continue
        plan = _exact_json(record["plan_summary"])
        for index, attempt in enumerate(attempts):
            if (isinstance(attempt, dict) and attempt.get("id") == waypoint_id
                    and _exact_json(attempt.get("plan")) == plan):
                del record["plan_summary"]
                record["plan_summary_ref"] = index
                referenced = True
                break
    return referenced


def _reference_previous_waypoint(feedback, attempts):
    previous = feedback.get("previous_waypoint") if isinstance(feedback, dict) else None
    if not isinstance(previous, dict):
        return False
    encoded = _exact_json(previous)
    for index, attempt in enumerate(attempts):
        if _exact_json(attempt) == encoded:
            del feedback["previous_waypoint"]
            feedback["previous_waypoint_ref"] = index
            return True
    return False


def _compact_sensor_views(sensor_views):
    if not isinstance(sensor_views, dict):
        return sensor_views
    result = {key: value for key, value in sensor_views.items()
              if key not in {"jev_board", "jev_image_scope", "jev_image_order", "planning_only_wrist_gaze"}}
    result["views"] = []
    for view in sensor_views.get("views", []):
        if isinstance(view, dict):
            compact_view = {key: value for key, value in view.items() if key in _SENSOR_VIEW_KEEP_KEYS}
            # Independent calibrated views can reveal different surfaces.
            if "metric_samples" in view:
                compact_view["metric_samples"] = view["metric_samples"]
            result["views"].append(compact_view)
        else:
            result["views"].append(view)
    if "target_details" in sensor_views:
        result["target_details"] = [
            {key: value for key, value in detail.items() if key in _TARGET_DETAIL_KEEP_KEYS}
            if isinstance(detail, dict) else detail
            for detail in sensor_views["target_details"]]
    gaze = sensor_views.get("planning_only_wrist_gaze")
    if isinstance(gaze, dict):
        result["planning_only_wrist_gaze"] = {
            "targets": {name: {key: value for key, value in target.items()
                                if key in _WRIST_GAZE_KEEP_KEYS}
                        for name, target in gaze.get("targets", {}).items()},
            **{key: gaze[key] for key in ("camera_mount_in_tcp", "conditional_occlusion_model", "scope") if key in gaze},
        }
        if not gaze.get("scope"):
            result["planning_only_wrist_gaze"]["semantics"] = (
                "Current diagnostics are measured; candidates and conditional projections are planning hypotheses, "
                "not executed motion, visibility, IK or collision proof.")
    result["measurement_policy"] = (
        "Each independent camera's metric_samples grid is retained for exact pixel/world correspondence; "
        "duplicate crop grids are omitted. Use attached images plus scene_geometry.surface_samples_world_m, "
        "visible bounds, depth_valid_ratio and observation.geometry for measured world geometry; visible bounds "
        "are not hidden object extents."
    )
    return result


def _evenly_sample(items, limit):
    """Keep a small deterministic outline of a dense measured grid."""
    if not isinstance(items, list) or len(items) <= limit:
        return items
    if limit < 2:
        return items[:limit]
    indices = [round(index * (len(items) - 1) / (limit - 1)) for index in range(limit)]
    return [items[index] for index in indices]


def _matches_co_moving_samples(row):
    samples = row.get("visible_samples") if isinstance(row, dict) else None
    if (not isinstance(samples, dict) or not isinstance(row.get("co_moving_visible_samples"), dict)
            or any(not isinstance(sample, dict) or "motion_coupled" not in sample for sample in samples.values())):
        return False
    coupled = {entity: {key: value for key, value in sample.items() if key != "motion_coupled"}
               for entity, sample in samples.items() if sample["motion_coupled"] is True}
    return _exact_json(coupled) == _exact_json(row["co_moving_visible_samples"])


def _compact_clearance_evidence(evidence):
    if (not isinstance(evidence, dict) or "visible_sample_columns" in evidence
            or "co_moving_from_visible_samples" in evidence):
        return evidence
    columns = ("signed_distance_range_m", "projection_bounds_overlap", "motion_coupled")
    fields = set(columns)
    original = {name: evidence[name] for name in ("patch_relations", "local_patch_relations", "historical_patch_relations")
                if isinstance(evidence.get(name), list)}
    groups = {}
    packed_count = 0
    for name, rows in original.items():
        groups[name] = []
        for row in rows:
            samples = row.get("visible_samples") if isinstance(row, dict) else None
            if isinstance(samples, dict):
                packed = {}
                for entity, sample in samples.items():
                    if isinstance(sample, list):
                        return evidence  # An unlabelled array cannot be distinguished from a packed row.
                    if isinstance(sample, dict) and sample.keys() == fields:
                        sample = [sample[key] for key in columns]
                        packed_count += 1
                    packed[entity] = sample
                row = {**row, "visible_samples": packed}
            groups[name].append(row)
    result = {"visible_sample_columns": list(columns), **evidence, **groups} if packed_count >= 3 else evidence
    if sum(map(len, original.values())) >= 8 and all(
            _matches_co_moving_samples(row) for rows in original.values() for row in rows):
        result = {"co_moving_from_visible_samples": True, **result}
        for name in original:
            result[name] = [{key: value for key, value in row.items() if key != "co_moving_visible_samples"}
                            for row in result[name]]
    return result


_LOCAL_PLANE_COLUMNS = ("point_world_m", "normal_world", "bounds_world_m", "observed_points",
                        "tangent_axes_world", "bounds_plane_m", "observed_rows_v_low_to_high",
                        "residual_p95_m", "xy_observed_rows_y_low_to_high")


def _compact_local_scene_patches(patches):
    if not isinstance(patches, dict) or "surface_plane_columns" in patches or not isinstance(patches.get("views"), dict):
        return patches
    required, all_fields = set(_LOCAL_PLANE_COLUMNS[:-1]), set(_LOCAL_PLANE_COLUMNS)
    views, packed_count = {}, 0
    for camera, regions in patches["views"].items():
        if not isinstance(regions, dict):
            views[camera] = regions
            continue
        views[camera] = {}
        for query, region in regions.items():
            rows = region.get("surface_planes") if isinstance(region, dict) else None
            if not isinstance(rows, list):
                views[camera][query] = region
                continue
            packed = []
            for plane in rows:
                if isinstance(plane, list):
                    return patches
                if isinstance(plane, dict) and required <= plane.keys() <= all_fields:
                    plane = [plane[key] for key in _LOCAL_PLANE_COLUMNS if key in plane]
                    packed_count += 1
                packed.append(plane)
            views[camera][query] = {**region, "surface_planes": packed}
    # Leave small and custom payloads readable. Preserve the camera/query/plane index for every row.
    if packed_count < 4:
        return patches
    return {"surface_plane_columns": list(_LOCAL_PLANE_COLUMNS), **patches, "views": views}


def _compact_planner_sensor_views(sensor_views):
    """Reduce repeated visual payloads while retaining current, auditable evidence."""
    result = _compact_sensor_views(sensor_views)
    if not isinstance(result, dict):
        return result
    result = dict(result)
    result.pop("historical_local_scene_patches", None)
    for view in result.get("views", []):
        if isinstance(view, dict) and "metric_samples" in view:
            view["metric_samples"] = _evenly_sample(view["metric_samples"], 25)
    if "current_local_scene_patches" in result:
        result["current_local_scene_patches"] = _compact_local_scene_patches(result["current_local_scene_patches"])
    if "clearance_evidence" in result:
        result["clearance_evidence"] = _compact_clearance_evidence(result["clearance_evidence"])
    result["measurement_policy"] = (
        "Current metric samples are a deterministic outline for planning speed; attached images, current geometry, "
        "bounds and facts remain authoritative. Full calibrated grids and diagnostics are archived in the source "
        "request and are not silently treated as absent evidence."
    )
    evidence = result.get("clearance_evidence")
    if isinstance(evidence, dict):
        if "visible_sample_columns" in evidence:
            result["measurement_policy"] += (
                " In clearance_evidence, visible_samples arrays follow visible_sample_columns; named entries are unchanged.")
        if evidence.get("co_moving_from_visible_samples") is True:
            result["measurement_policy"] += (
                " Co-moving samples are the same row's visible_samples with motion_coupled=true only; "
                "use their distances and overlaps directly.")
    patches = result.get("current_local_scene_patches")
    if isinstance(patches, dict) and "surface_plane_columns" in patches:
        result["measurement_policy"] += (
            " Local surface_planes arrays follow surface_plane_columns in order; only the trailing XY coverage "
            "may be omitted. Named planes and camera/query/index references are unchanged.")
    return result


def _observation_only_plan(plan):
    """Identify a completed view/reposition objective without task-effect claims."""
    if not isinstance(plan, dict) or plan.get("expected_effects"):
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


def _compact_ik_failure(failure):
    if not isinstance(failure, dict) or not isinstance(failure.get("ik"), dict):
        return failure
    diagnostic = failure["ik"]
    trials = diagnostic.get("local_posture_search")
    if not isinstance(trials, list):
        return failure
    common = {key: value for key, value in diagnostic.items() if key != "local_posture_search"}
    compact_trials = []
    for trial in trials:
        if not isinstance(trial, dict) or not isinstance(trial.get("details"), dict):
            compact_trials.append(trial)
            continue
        details = trial["details"]
        compact_trials.append({**trial, "details": {
            "base_values": "parent_ik_except_local_posture_search",
            "values": {key: value for key, value in details.items()
                       if key not in common or value != common[key]},
            "removed_keys": sorted(common.keys() - details.keys()),
        }})
    return {**failure, "ik": {**common, "local_posture_search": compact_trials}}


def planner_context(state):
    """GPT-only view: compact evidence, current execution pressure and history deltas."""
    guidance = state.get("planning_guidance") if isinstance(state, dict) else None
    if guidance is None:
        guidance = planning_guidance(state)
    state = without_model_budgets(state)
    if state.get("planner_context_format") in {"lossless-delta-v1", _COMPACT_FORMAT}:
        result = dict(state)
        if guidance is not None:
            result["planning_guidance"] = guidance
        return result
    observation = state.get("observation")
    if not isinstance(state.get("task_spec"), dict) or not isinstance(observation, dict):
        result = dict(state)
        if guidance is not None:
            result["planning_guidance"] = guidance
        return result
    sensor_mode = state["task_spec"].get("source", "").startswith("robot_sensors/")
    current = _planner_facts(observation.get("facts"), share_partial_metadata=sensor_mode)
    geometry, dynamic_geometry = {}, {}
    for name, shape in observation.get("geometry", {}).items():
        geometry[name] = {key: value for key, value in shape.items() if key != "bounds_world_m"}
        if "bounds_world_m" in shape:
            dynamic_geometry[name] = {"bounds_world_m": shape["bounds_world_m"]}
    history_limit = state.get("planner_history_limit", 6)
    history_limit = history_limit if isinstance(history_limit, int) and history_limit > 0 else 6
    outcomes = [_compact_history_record(record, current, share_partial_metadata=sensor_mode)
                for record in state.get("recent_outcomes", [])[-history_limit:]]

    # Keep the full source state archived separately; the wire view contains planning evidence only.
    result = {key: state[key] for key in ("protocol", "prompt_version", "task_spec_hash") if key in state}
    result["planner_context_format"] = _COMPACT_FORMAT
    if guidance is not None and not sensor_mode:
        result["planning_guidance"] = guidance
    result["task_spec"] = _compact_task_spec(state["task_spec"])
    if "controller_contract" in state:
        result["controller_contract"] = _compact_controller_contract(state["controller_contract"])
    # Keep the episode-constant specification before changing sensor data and hints.
    if guidance is not None and sensor_mode:
        result["planning_guidance"] = guidance
    result["scene_geometry"] = _compact_sensor_geometry(geometry) if sensor_mode else geometry
    result["observation"] = {**_compact_observation(observation, state["task_spec"]),
                              "facts": current, "geometry": dynamic_geometry}
    for key in ("active_waypoint", "execution_evidence"):
        if key in state:
            result[key] = (_compact_active_waypoint(state[key]) if key == "active_waypoint" else state[key])
    if "ik_failures" in state:
        result["ik_failures"] = [_compact_ik_failure(item) for item in state["ik_failures"]]
        if result["ik_failures"]:
            result["ik_failure_context_policy"] = (
                "Posture-search details with base_values inherit the parent ik fields except local_posture_search; "
                "remove removed_keys, then apply values to reconstruct every original detail.")
    if "recent_outcomes" in state:
        result["recent_outcomes"] = outcomes
    if "waypoint_attempts" in state:
        attempts_limit = state.get("planner_attempts_limit", history_limit)
        attempts_limit = attempts_limit if isinstance(attempts_limit, int) and attempts_limit > 0 else history_limit
        result["waypoint_attempts"] = [_compact_previous_waypoint(item)
                                       for item in state["waypoint_attempts"][-attempts_limit:]]
        result["waypoint_attempts_policy"] = (
            "Bounded historical objective/status and numeric-reference ledger. Planned targets, old poses and "
            "completed subtasks are not current measurements or proof of an effect. Compare it with current "
            "facts and failure causes before repeating an observation, reference or rejected representation.")
        if sensor_mode and _reference_repeated_plans(outcomes, result["waypoint_attempts"]):
            result["waypoint_attempts_policy"] += (
                " A recent_outcomes plan_summary_ref is a zero-based index into waypoint_attempts; use that entry's plan.")
    if state.get("feedback") is not None:
        result["feedback"] = _compact_feedback(state["feedback"])
    if "rotation_progress" in state:
        result["rotation_progress"] = state["rotation_progress"]
    if state.get("recovery_context") is not None:
        recovery = _compact_feedback(state["recovery_context"])
        if recovery.get("last_execution") is not None:
            recovery["last_execution"] = _compact_execution(recovery["last_execution"])
        result["recovery_context"] = recovery
    if sensor_mode and (attempts := result.get("waypoint_attempts")):
        referenced = [_reference_previous_waypoint(result.get(key), attempts) for key in ("feedback", "recovery_context")]
        if any(referenced):
            result["waypoint_attempts_policy"] += " A previous_waypoint_ref is a zero-based index into waypoint_attempts."
    if "sensor_views" in state:
        result["sensor_views"] = _compact_planner_sensor_views(state["sensor_views"]) if sensor_mode else state["sensor_views"]
    result["planner_context_policy"] = (
        "Current facts, goals, capabilities, measured geometry, active constraints and failure causes are retained. "
        "Static provenance, duplicate crop sample grids and low-level joint traces are omitted. "
        "planning_guidance is executor metadata for compact action selection, not task evidence or a permission "
        "to weaken guards; full source state is archived."
    )
    if sensor_mode and isinstance(current, dict) and "values" in current:
        result["planner_context_policy"] += (
            " Resolve history base_values with removed_refs and whole-entry overrides first. Then apply each "
            "snapshot's own common_metadata, overridden by explicit entry fields; never inherit current timestamps.")
    return result
