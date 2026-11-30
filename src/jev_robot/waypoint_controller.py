"""One GPT objective, bounded two-layer Jev execution, verified local finish."""
from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from cap_policy.runtime.display_timing import collect_display_spans, display_work
from cap_policy.runtime.runtime_support import CONTROL_HZ, _jsonable, _StopRequested, _write_json
from jev_robot.client import JevClient, JevError
from jev_robot.embodied_motion import MOTION_VERSION, MotionRejected, motion_contract
from jev_robot.waypoint_conditions import all_true, evaluate, fact, validate_condition
from jev_robot.waypoint_context import observation_context, outcome_context, planning_guidance, without_model_budgets
from jev_robot.waypoint_control import (
    LOCAL_ORIENTATION_PROGRESS_RAD,
    LOCAL_POSITION_PROGRESS_M,
    MAX_MOTOR_ANSWER_REJECTIONS,
    ActiveWaypoint,
    GripperApertureProgress,
    LocalMotionProgress,
    MotorAnswerRejected,
    PlanConditionError,
    WaypointMotion,
    action_space,
    assemble_motion,
    bound_motion_time,
    channels,
    local_pose_stop_ready,
    observation_request,
    path_deviation,
    physical_fingerprint,
    scene_stability,
    staged_cartesian_steps,
    unactuated_reference_error,
    validate_answer,
)
from jev_robot.waypoint_planner import PlannerProtocolError, WaypointPlanner
from jev_robot.waypoint_progress import WaypointProgress, request_context
from jev_robot.waypoint_prompts import PROMPT_VERSION, subtask_question
from jev_robot.waypoint_reply import parse_proposal
from jev_robot.waypoint_schema import (
    CONTROL_MODE,
    DEFAULT_PHYSICS_SECONDS,
    DEFAULT_WALL_SECONDS,
    PROTOCOL,
    PlannerAnswer,
    condition_nodes,
)
from jev_robot.waypoint_sensor_arm import ARM_SURFACE_CONFLICT
from jev_robot.waypoint_sensor_tool import PALM_DESCENT_CONFLICT
from jev_robot.waypoint_task import TaskSpec
from jev_robot.waypoint_task_timing import WaypointTaskTiming
from jev_robot.waypoint_sensors import SENSOR_PROFILE, TRUTH_PROFILE
from jev_robot.waypoint_visuals import capture_legacy_observation

CONTACT_NO_PROGRESS_TIMEOUTS = 2


def execute(robot, skills, options, *, client_factory=JevClient, planner_factory=WaypointPlanner):
    with collect_display_spans() as display_spans:
        return _execute(robot, skills, options, client_factory, planner_factory, display_spans)


def _execute(robot, skills, options, client_factory, planner_factory, display_spans):
    directory = Path(os.environ["JEV_ROBOT_RUN_DIR"]) / "jev"
    directory.mkdir(parents=True, exist_ok=True)
    artifacts = directory / "waypoint"
    artifacts.mkdir(exist_ok=True)
    started = time.monotonic()
    started_at = datetime.now(timezone.utc).isoformat()
    progress = WaypointProgress()
    task_timing = WaypointTaskTiming()
    max_decisions = options.get("max_decisions", 100)
    max_reobservations = options.get("max_reobservations", 10)
    use_simulator_truth = options.get("use_simulator_truth", True)
    preflight_advisory = not use_simulator_truth and getattr(robot, "waypoint_preflight_advisory", False)
    placement_guard_enabled = getattr(robot, "waypoint_container_placement_guard_enabled", True)
    jev_model = os.getenv("TYPESAFE_MODEL", "jev-latest")
    report = {"controller": PROTOCOL, "decision_policy": PROTOCOL, "control_mode": CONTROL_MODE,
        "question_version": PROMPT_VERSION, "protocol": PROTOCOL, "mode": "text",
        "state_mode": "full_task_contract", "instruction": options["instruction"],
        "observation_source": "registered_dataset_metadata_and_privileged_simulator_truth",
        "image_uploads": False, "jev_image_uploads": False, "gpt_image_uploads": False,
        "jev_long_context": True, "jev_requested_model": jev_model, "jev_model": None,
        "action_probability_gate": False, "automatic_cleanup": False,
        "motion_executor": MOTION_VERSION, "motion_contract": motion_contract(),
        "max_calls": options["max_calls"], "max_gpt_calls": options["max_gpt_calls"],
        "max_decisions": max_decisions, "status": "running", "decisions": 0,
        "max_wall_seconds": options.get("timeout", DEFAULT_WALL_SECONDS),
        "executed_actions": 0, "replans": 0, "reobservations": 0, "finish_rejections": 0,
        "plan_rejections": 0,
        "motor_rejections": 0,
        "contact_recoveries": 0,
        "wait_continuations": 0,
        "history": [], "waypoints": [], "ik_failures": [], "completion": None}
    report.update(use_simulator_truth=use_simulator_truth,
                  observation_profile=TRUTH_PROFILE if use_simulator_truth else SENSOR_PROFILE)
    if not use_simulator_truth:
        from jev_robot.waypoint_drawer_route import fit_top_entry
        from jev_robot.waypoint_plate_carry import PlateCarry
        from jev_robot.waypoint_sensor_motion import sensor_control_contract
        from jev_robot.waypoint_sensor_placement import (
            ContainerPlacementGuard,
            DrawerTransferGuard,
            FittedPayload,
            PlacementCenters,
            check_pickup_lift,
            pickup_lift_loss,
            validate_placement_handoff,
        )
        from jev_robot.waypoint_sensor_progress import (
            SensorWaitProgress, endpoint_effect_mismatch, redundant_visual_wait,
            surface_clearance_evidence, surface_tcp_relations,
        )
        from jev_robot.waypoint_sensor_push import (
            PUSH_HEIGHT_UNRESOLVED, PUSH_LOOKAHEAD_UNRESOLVED, PushProgress, SupportedPush,
            continuation_hint, unload_hint,
        )
        from jev_robot.waypoint_sensor_slide import sliding_contact_hint
        from jev_robot.waypoint_skills import closure_goals, sliding_closure_goals
        from jev_robot.waypoint_task import container_placement_relations

        from jev_robot.waypoint_sensor_rotation import (
            ROTATION_HISTORY_SEMANTICS, begin_rotation_comparison,
            finish_rotation_comparison, rotation_effect_records, rotation_execution_feedback,
        )

        sensor_wait_progress = SensorWaitProgress()
        report["rotation_effects"] = []
        report.update(observation_source="RGB-D/SAM3, robot encoder FK and optional anonymous finger touch; no simulator fallback",
                      mode="multimodal", state_mode="sensor_task_contract",
                      completion_evidence="geometric_waypoint_acceptance; visual task outcome independently scored")
        report["motion_contract"] = {**{key: value for key, value in report["motion_contract"].items()
            if not key.startswith("mujoco_")}, **sensor_control_contract(preflight_advisory=preflight_advisory)}
        report["motion_contract"]["container_placement_guard_enforced"] = placement_guard_enabled
    client = planner = active = spec = current = placement_guard = landing_resume = None
    plate_carry = None
    drawer_transfers = ()
    fitted_drawer_waypoint = None
    drawer_scene_points = getattr(robot, "waypoint_scene_points", None)
    pending_deposit = None
    supported_push = push_progress = push_context = None
    push_hint_key = push_hint = None
    feedback = None
    step = revision = 0
    failed_plans = set()
    consecutive_finish_rejections = 0
    consecutive_motor_rejections = 0
    consecutive_plan_rejections = 0
    motor_rejection_context = None
    contact_recovery_attempts = {}
    closing_goal_ids = set()
    sliding_goal_ids = set()
    drawer_closing_goals = placement_relations = {}
    motion_progress = LocalMotionProgress()
    gripper_progress = GripperApertureProgress()
    wait_continuation = None
    captured_visualizations = set()
    sensor_snapshot_captures = set()

    def check_stop():
        if (directory / "cancel").exists():
            raise _StopRequested("User requested cancellation")
        if time.monotonic() - started >= options.get("timeout", DEFAULT_WALL_SECONDS):
            raise JevError("Waypoint wall-clock budget exhausted")

    @display_work()
    def emit(kind, message, data):
        if not use_simulator_truth and kind in {
                "waypoint_scene_preparing", "waypoint_scene_preparation_feedback", "waypoint_scene_ready"}:
            report["scene_preparation"] = _jsonable(data)
        if kind == "jev_answer" and data.get("model") not in {None, "jev-latest", "jev-preview"}:
            report["jev_model"] = data["model"]
        event = {"type": kind, "message": message, "data": {"step": step, **_jsonable(data)},
                 "timestamp": datetime.now(timezone.utc).isoformat()}
        progress.apply(event)
        task_timing.apply(event)
        with (directory / "trace.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(event, ensure_ascii=False, allow_nan=False) + "\n")

    def waypoint_guards(waypoint, observation, task=None):
        return waypoint.guards(observation, task,
                               ignore_sensor_effects=not use_simulator_truth)

    def waypoint_enabled(waypoint, observation):
        return waypoint.enabled(observation, ignore_sensor_effects=not use_simulator_truth)

    def waypoint_acceptance_evidence(waypoint, observation):
        return waypoint.execution_evidence(observation,
            waypoint_only=not use_simulator_truth,
            ignore_sensor_effects=not use_simulator_truth)

    def record_preflight_advisory(waypoint, observation, kind, message, **details):
        emit("waypoint_preflight_advisory", message, {
            "waypoint_id": waypoint.id, "observation_id": observation["observation_id"],
            "kind": kind, "blocking": False, **details})

    def preview_sensor_path(answer, waypoint, observation, *, fit_push=False):
        motion = waypoint.plan.motion
        goal_links = set(waypoint.plan.goal_links)
        sliding = goal_links <= sliding_goal_ids
        direct_closure = (goal_links <= closing_goal_ids
                          and not any(task.mode == "gripper" for task in waypoint.plan.subtasks))
        fixed_path = (motion.kind == "path" and motion.frame_id == "world"
                      and motion.anchor_policy == "freeze_at_activation"
                      and all(all(pose["position_mask"]) and pose["orientation_constrained"]
                              for pose in waypoint.poses))
        if not waypoint.poses or not (direct_closure or fixed_path or sliding):
            return answer, waypoint, None
        preview = getattr(robot, "preview_waypoint_path", None)
        if sliding:
            preview = getattr(robot, "preview_waypoint_sliding_path", preview)
        if not callable(preview):
            return answer, waypoint, None
        try:
            fitted = (SupportedPush.fit(answer, waypoint, spec, observation, preview, anchor=push_context)
                      if fit_push else None)
            push = None
            if fitted is None:
                route_preview = (preview if sliding or direct_closure else
                                 getattr(robot, "preview_waypoint_transit_path", preview))
                result = route_preview(waypoint.poses)
            else:
                original = waypoint.poses
                answer, push, result = fitted
                waypoint = ActiveWaypoint.activate(answer, spec, observation, waypoint.revision,
                    relax_closed_jaw_invariants=preflight_advisory)
                emit("waypoint_supported_push_fit", "Refine a declared push using the measured support and sampled reach", {
                    "waypoint_id": waypoint.id, "payload_id": push.geometry.payload,
                    "support_region_id": push.geometry.region, "nominal_support_clearance_m": push.clearance_m,
                    "continuation_previewed": push.continuation_previewed,
                    "input_push_endpoint": original[-1]["position"], "resolved_push_endpoint": waypoint.poses[-1]["position"]})
        except MotionRejected as exc:
            details = exc.details or {}
            path = ["waypoint", "motion"]
            if motion.kind == "path" and "pose_index" in details:
                path += ["poses", details["pose_index"]]
            violation = {"path": path, "type": "cartesian_path_unreachable", "message": str(exc)}
            if details.get("kind") in {ARM_SURFACE_CONFLICT, PALM_DESCENT_CONFLICT,
                                        PUSH_HEIGHT_UNRESOLVED, PUSH_LOOKAHEAD_UNRESOLVED}:
                violation.update(type=details["kind"], evidence=details)
            else:
                if details.get("kind") == "cartesian_path_preview":
                    violation["evidence"] = {key: details[key] for key in (
                        "segment_fraction", "requested_pose", "last_reachable_pose", "position_error_m",
                        "orientation_error_rad", "joint_limits_nearby") if key in details}
            if preflight_advisory:
                record_preflight_advisory(waypoint, observation, violation["type"], str(exc), violation=violation)
                return answer, waypoint, None
            if violation["type"] == "cartesian_path_unreachable":
                report["ik_failures"].append({"waypoint_id": waypoint.id,
                    "observation_id": observation["observation_id"], "episode_id": observation["episode_id"],
                    "task_spec_hash": spec.fingerprint, "error": str(exc), "ik": details, "no_motion_applied": True})
            raise PlannerProtocolError(str(exc), proposed=answer.model_dump(), violations=[violation]) from exc
        if result:
            result = dict(result)
            waypoint.palm_descent_advisory = result.pop("palm_descent_advisory", None)
        if result:
            emit("waypoint_path_preview", "Numeric route sampled before execution; not a clearance guarantee",
                 {"waypoint_id": waypoint.id, **result})
        return answer, waypoint, push

    def contact_only_guard_failure(failure):
        """Classify a soft interaction interruption without weakening safety."""
        if use_simulator_truth or not isinstance(failure, dict):
            return False
        if failure.get("safety_violations") or any(item.get("result") is not True
                for item in [*failure.get("trusted_constraints", []),
                             *failure.get("waypoint_invariants", [])]):
            return False
        failed = [item for item in failure.get("subtask_maintenance", [])
                  if item.get("result") is not True]
        if not failed:
            return False
        contact_refs = {"robot.left_contact", "robot.right_contact", "robot.bilateral_contact"}
        return all(item["condition"].get("kind") == "fact_equals"
                   and item["condition"].get("fact_ref") in contact_refs for item in failed)

    def declared_contact_recovery(waypoint, task):
        contact_refs = {"robot.left_contact", "robot.right_contact", "robot.bilateral_contact"}
        for candidate in waypoint.plan.subtasks:
            if candidate.id == task.id or waypoint.subtask_states[candidate.id] in {"completed", "invalidated"}:
                continue
            if candidate.entry_when is None:
                continue
            nodes = list(condition_nodes(candidate.entry_when))
            if any(node.kind == "fact_equals" and node.fact_ref in contact_refs and node.value is False
                   for node in nodes):
                return True
        return False

    def refresh_waypoint(waypoint, observation):
        return waypoint.refresh(observation, ignore_sensor_effects=not use_simulator_truth)

    def save():
        if display_spans or not task_timing.display_instrumented:
            spans = display_spans[:]
            display_spans.clear()
            emit("waypoint_display_timing", "Synchronous display and progress recording intervals", {"spans": spans})
        save_checkpoint()

    @display_work()
    def save_checkpoint():
        if client is not None:
            report.update(calls=client.calls, input_tokens=client.input_tokens,
                          output_tokens=getattr(client, "output_tokens", 0),
                          backend=getattr(client, "backend", "test_double"))
        if planner is not None:
            report["gpt"] = planner.summary()
        if not use_simulator_truth and hasattr(robot, "waypoint_perception_summary"):
            perception = robot.waypoint_perception_summary()
            report["perception_gpt"] = perception
            planning = report.get("gpt", {}) if planner is not None else {}
            report["gpt"] = {**planning, "model": planning.get("model", perception.get("model")),
                "max_calls": options["max_gpt_calls"], "planning_calls": planner.calls if planner is not None else 0,
                **{key: (planner.summary().get(key, 0) if planner is not None else 0) + perception.get(key, 0)
                   for key in ("calls", "input_tokens", "output_tokens")}}
            report["gpt"]["requests"] = planning.get("requests", 0) + perception.get("requests", 0)
        if active is not None:
            report["active_waypoint"] = active.snapshot()
            checks = evidence = None
            if (current is not None and current["episode_id"] == active.episode_id
                    and current["task_spec_hash"] == active.task_spec_hash):
                checks = [{"condition": node.model_dump(),
                           "result": evaluate(node, current, active, final_pose=True)}
                          for node in condition_nodes(active.plan.completion.test)]
                evidence = waypoint_acceptance_evidence(active, current)
            progress.snapshot(report["active_waypoint"], checks=checks, evidence=evidence)
            _write_json(artifacts / f"{active.id}.json", active.snapshot())
        else:
            report["active_waypoint"] = None
        report["elapsed_seconds"] = time.monotonic() - started
        now = datetime.now(timezone.utc).isoformat()
        report["waypoint_records"] = progress.public(now=now)
        report["timing"] = {"started_at": started_at, "updated_at": now,
            "finished_at": now if report["status"] != "running" else None,
            "controller_seconds": report["elapsed_seconds"],
            "gpt_seconds": sum(record["gpt_seconds"] or 0. for record in report["waypoint_records"]),
            "jev_seconds": sum(record["jev_seconds"] or 0. for record in report["waypoint_records"]),
            "physics_seconds": max(0., current["sim_seconds"] - report["initial_sim_seconds"])
            if current is not None and "initial_sim_seconds" in report else
                report.get("scene_preparation", {}).get("actual_seconds"),
            "request_time_scope": "logical requests including retries and backoff"}
        if not use_simulator_truth:
            report["timing"]["gpt_seconds"] += report.get("perception_gpt", {}).get("total_seconds", 0.)
            report["timing"]["gpt_includes_sensor_registration"] = True
            report["timing"]["local_perception_seconds"] = report.get("perception_gpt", {}).get("local_perception_seconds")
        report["timing"].update(task_timing.snapshot({}, report, report["waypoint_records"], now=now))
        _write_json(directory / "report.json", report)

    def timed_request(provider, request_phase, callback, *args, **kwargs):
        source = planner if provider == "gpt" else client
        first_call = source.calls + 1
        request = source.requests + 1 if provider == "gpt" else first_call
        request_data = {"waypoint_id": active.id if active is not None else f"wp_{revision:04d}",
            "revision": revision, "provider": provider, "phase": request_phase,
            "request_id": f"{provider}:{request}", "request": request,
            "first_call": first_call, "started_at": datetime.now(timezone.utc).isoformat(),
            "status": "running"}
        if provider == "jev":
            request_data.update(questions=args[1], context=request_context(args[0]),
                                images=kwargs.get("rgb") is not None, step=step)
        request_started = time.monotonic()
        emit("waypoint_request_started", "Waypoint model request started", request_data)
        save()
        status, error = "succeeded", None
        result = None
        try:
            if not use_simulator_truth:
                robot.hold_waypoint_motion("await_model; hold motion and revalidate sensors before actuation")
            result = callback(without_model_budgets(args[0]), *args[1:], **kwargs)
            return result
        except BaseException as exc:
            status = "cancelled" if isinstance(exc, _StopRequested) else "failed"
            error = str(exc)
            raise
        finally:
            emit("waypoint_request_finished", "Waypoint model request finished", {
                **request_data, "status": status, "error": error, "last_call": source.calls,
                **({"loaded_skills": getattr(planner, "last_loaded_skills", [])}
                   if provider == "gpt" else {}),
                **({"answers": result} if provider == "jev" and result is not None else {}),
                "finished_at": datetime.now(timezone.utc).isoformat(),
                "elapsed_seconds": time.monotonic() - request_started})
            save()

    def observe(*, archive=True):
        check_stop()
        observation = robot.read_waypoint_observation()
        for guard in drawer_transfers:
            guard.observe(observation)
        if archive:
            emit("waypoint_observation", "Registered simulator facts" if use_simulator_truth else "Registered robot sensor facts",
                 {"observation": observation})
        return observation

    def snapshot_key(observation):
        return observation.get("sensor_capture_sha256") or observation["sim_seconds"]

    def snapshot_available(observation):
        return (report["reobservations"] < max_reobservations
                and snapshot_key(observation) not in sensor_snapshot_captures)

    def read_sensor_snapshot(observation, request):
        names = sorted(set(request.entity_ids) - {"robot"})
        result = {"kind": "observation_result", "request": request.model_dump(),
                  "no_physics_advanced": True, "updated_entity_ids": []}
        if not names or not snapshot_available(observation):
            result["reason"] = "encoders_already_current" if not names else "snapshot_unavailable"
            emit("waypoint_reobservation_skipped", "No new read-only measurement available", result)
            return observation, result
        sensor_snapshot_captures.add(snapshot_key(observation))
        report["reobservations"] += 1
        after = robot.query_waypoint_observation(request.model_copy(update={"entity_ids": names}))
        sensor_snapshot_captures.add(snapshot_key(after))
        for name in names:
            old = observation.get("geometry", {}).get(name, {})
            new = after.get("geometry", {}).get(name, {})
            a, b = old.get("bounds_world_m"), new.get("bounds_world_m")
            if b is not None and (a is None or np.max(np.abs(np.subtract(b, a))) >= .002
                                  or old.get("measurement_camera") != new.get("measurement_camera")):
                result["updated_entity_ids"].append(name)
        result["unresolved_entity_ids"] = [name for name in names
            if fact(after, name + ".visible") is not True]
        if not result["updated_entity_ids"]:
            result["reason"] = "no_material_geometry_change"
        emit("waypoint_reobserved", "Registered read-only snapshot", result)
        return after, result

    def task_succeeded(observation):
        evaluation = observation["evaluation"]
        if (not use_simulator_truth
                and evaluation.get("official_evaluator_access") == "task_success_boolean_only"):
            return evaluation["task_success"] is True
        return fact(observation, "task.success") is True

    def terminal(observation):
        check_stop()
        if spec is not None and (observation["task_spec_hash"] != spec.fingerprint
                                 or observation["episode_id"] != report["episode_id"]):
            raise JevError("Episode reset or task identity changed; old model output cannot execute")
        evaluation = observation["evaluation"]
        if observation.get("safety_violations"):
            raise JevError("Trusted safety monitor stopped the task: " + json.dumps(observation["safety_violations"]))
        if all_true(evaluate(condition, observation) for condition in spec.constraints) is not True:
            raise JevError("Trusted task constraint is not currently true")
        if task_succeeded(observation):
            if plate_carry is not None and report["executed_actions"] and not report.get("plate_lift_evidence"):
                raise JevError("Placement goal reached without observing the required plate lift")
            if active is not None:
                active.status = "superseded_by_task_completion"
            official = use_simulator_truth or evaluation.get("official_evaluator_access") == "task_success_boolean_only"
            report.update(status="completed", completion={"verified": True, "source": "official_task_verifier" if official else "robot_sensor_verifier",
                "evaluation": evaluation, "episode_id": observation["episode_id"],
                "observation_id": observation["observation_id"], "automatic_cleanup": False})
            emit("waypoint_task_completed", "Official task goal satisfied; no next GPT request" if official
                 else "Registered sensor task verifier satisfied; official scoring remains independent", report["completion"])
            return True
        if evaluation.get("timed_out") or evaluation.get("terminated"):
            raise JevError("Native episode terminated without task success")
        if observation["sim_seconds"] - report["initial_sim_seconds"] >= options.get("max_physics_seconds", DEFAULT_PHYSICS_SECONDS):
            raise JevError("Waypoint total physics-time budget exhausted")
        if (not use_simulator_truth
                and observation.get("robot", {}).get("execution_budget_remaining_seconds") == 0):
            raise JevError("Native execution control-step budget exhausted")
        return False

    @display_work()
    def capture_visualization(capture_phase):
        if active is None or current is None or (active.id, capture_phase) in captured_visualizations:
            return
        visualization = capture_legacy_observation(robot, active, current, artifacts,
                                                   capture_phase=capture_phase)
        captured_visualizations.add((active.id, capture_phase))
        emit("waypoint_visualization", "Local observation before or after waypoint execution", visualization)

    def invalidate(reason, details=None):
        nonlocal active, feedback, motor_rejection_context, placement_guard, landing_resume
        report["replans"] += 1
        feedback = {"kind": reason, "details": details, "completed": False}
        report["last_failure"] = {**feedback, "step": step,
                                  "waypoint_id": None if active is None else active.id}
        if active is not None:
            active.status = "invalidated"
            capture_visualization("after")
            failed_plans.add(physical_fingerprint(active.plan, active.poses))
            feedback["previous_waypoint"] = active.snapshot()
            last_execution = next((record for record in reversed(report["history"])
                if record.get("waypoint_id") == active.id and "execution" in record), None)
            # Completing a local motion must not erase the interrupted attempt's evidence.
            report["recovery_context"] = {**feedback,
                "episode_id": current["episode_id"], "observation_id": current["observation_id"],
                "physics_step": current["physics_step"], "sim_seconds": current["sim_seconds"],
                "measured_tcp_position_world_m": fact(current, "robot.tcp_position"),
                "measured_tcp_orientation_xyzw": fact(current, "robot.tcp_orientation"),
                "resolved_motion_poses": active.snapshot()["poses"],
                "last_execution": None if last_execution is None else last_execution["execution"],
                "execution_observation_id": None if last_execution is None else last_execution["observation_id"],
                "scope": "Latest invalidated local attempt, retained across completed recovery waypoints. "
                    "Historical evidence, not a current obstacle, proven collision cause, persistent blockage "
                    "or permission to replay the failed trajectory. Reassess against the current capture."}
            report["waypoints"].append(active.snapshot())
            _write_json(artifacts / f"{active.id}.json", active.snapshot())
            emit("waypoint_invalidated", "Local objective invalidated, not completed", feedback)
        elif reason == "plan_rejected":
            stage = details["stage"]
            emit("waypoint_plan_rejected", {
                "protocol": "GPT response failed protocol validation; no motion applied",
                "preflight": "Robot trajectory failed preflight; no motion applied",
                "admission": "Local objective cannot advance from current evidence; no motion applied",
            }[stage], feedback)
        else:
            emit("waypoint_plan_rejected", "Current observation became stale; no motion applied", feedback)
        active = placement_guard = landing_resume = None
        motion_progress.reset()
        gripper_progress.reset()
        motor_rejection_context = None
        save()

    def perception_calls():
        return 0 if use_simulator_truth else robot.waypoint_perception_summary().get("calls", 0)

    def remaining_physics(observation):
        remaining = options.get("max_physics_seconds", DEFAULT_PHYSICS_SECONDS) - (observation["sim_seconds"] - report["initial_sim_seconds"])
        device_budget = observation.get("robot", {}).get("execution_budget_remaining_seconds")
        if not use_simulator_truth and device_budget is not None:
            remaining = min(remaining, device_budget)
        return max(0., remaining)

    def remaining_native_steps(observation):
        if use_simulator_truth or observation.get("robot", {}).get("execution_budget_remaining_seconds") is None:
            return None
        return int(np.floor(remaining_physics(observation) * CONTROL_HZ + 1e-9))

    def check_route_budget(waypoint, observation):
        remaining = remaining_native_steps(observation)
        if remaining is None:
            return
        costs = {task_id: steps for task_id, steps in staged_cartesian_steps(waypoint).items()
                 if waypoint.subtask_states[task_id] != "completed"}
        required = sum(costs.values())
        if required <= remaining:
            return
        message = f"Staged Cartesian reference estimates {required} control steps with {remaining} remaining: {costs}."
        if not preflight_advisory:
            raise MotionRejected(message)
        record_preflight_advisory(waypoint, observation, "execution_budget_forecast", message,
                                  estimated_steps=required, remaining_steps=remaining, steps_by_subtask=costs)

    def model_state(observation, *, planning=False):
        nonlocal push_hint_key, push_hint
        recent_waypoints = []
        for item in report["waypoints"][-8:]:
            if item.get("status") not in {"completed", "invalidated"}:
                continue
            plan = item.get("plan") or {}
            recent_waypoints.append({
                "status": item["status"],
                "plan": {
                    "expected_effects": plan.get("expected_effects", []),
                    "subtasks": [{"mode": task.get("mode")} for task in plan.get("subtasks", [])
                                  if isinstance(task, dict)],
                },
            })
        state = {"protocol": PROTOCOL, "prompt_version": PROMPT_VERSION,
            "task_spec": spec.model_dump(), "task_spec_hash": spec.fingerprint,
            "controller_contract": action_space(),
            "observation": observation_context(observation, spec), "active_waypoint": None if active is None else active.snapshot(),
            "execution_evidence": None if active is None else waypoint_acceptance_evidence(active, observation),
            "ik_failures": report["ik_failures"],
            "recent_outcomes": [outcome_context(record, spec) for record in report["history"][-6:]], "feedback": feedback,
            "history_policy": "Current observation and last six actual outcomes retain all fact values/availability under facts.values or actual_facts.values. "
                "Each entry inherits common_metadata and TaskSpec.metrics entity/unit/source unless overridden. Full raw trace is archived.",
            "geometry_precision": "Model-view geometry uses six decimal places (metres/radians); current facts and controller checks use raw precision.",
            "budget": {"jev_remaining": options["max_calls"] - (client.calls if client else 0),
                       "gpt_remaining": options["max_gpt_calls"] - (planner.calls if planner else 0) - perception_calls(),
                       "decisions_remaining": max_decisions - step,
                       "physics_seconds_remaining": remaining_physics(observation),
                       "wall_seconds_remaining": max(0., options.get("timeout", DEFAULT_WALL_SECONDS)
                                                     - (time.monotonic() - started)),
                       "replans_used": report["replans"]},
            # This is a planning hint only. The archived state and all executor
            # budgets remain authoritative and are never relaxed by the model.
            "recent_waypoints": recent_waypoints}
        if planning:
            state["planning_guidance"] = planning_guidance(state)
            if plate_carry is not None:
                state["planning_guidance"]["plate_carry"] = plate_carry.guidance(observation, spec)
            if not use_simulator_truth and (centers := placement_centers.hints(observation)):
                state["planning_guidance"]["placement_centers_world"] = centers
            native_steps = remaining_native_steps(observation)
            if native_steps is not None:
                state["planning_guidance"]["control_steps_remaining"] = native_steps
            # The archive keeps the full ledger. The model only needs the
            # latest few attempts to choose a materially different continuation.
            state["recent_outcomes"] = state["recent_outcomes"][-4:]
            state["waypoint_attempts"] = report["waypoints"][-4:]
        if planning and "recovery_context" in report:
            state["recovery_context"] = report["recovery_context"]
        if planning and not use_simulator_truth:
            state["rotation_progress"] = {"records": report["rotation_effects"],
                                           "semantics": ROTATION_HISTORY_SEMANTICS}
        if not use_simulator_truth:
            state["controller_contract"] = sensor_control_contract(preflight_advisory=preflight_advisory)
            if planning and not snapshot_available(observation):
                state["controller_contract"]["snapshot_available"] = False
            if observation["evaluation"].get("official_evaluator_access") == "task_success_boolean_only":
                state["controller_contract"]["task_completion"] = {
                    "authoritative_signal": "observation.evaluation.task_success",
                    "visual_assessments": "task.success and goal_N.satisfied are fallible visual judgments, not the official bit",
                    "disagreement": "Visual true with official false is not a verifier fault. Continue the requested effect "
                        "only when supported by current measurements and unchanged safety guards.",
                    "model_task_complete_available": False}
            state["sensor_views"] = dict(robot.waypoint_sensor_inputs()["state"])
            state["sensor_views"]["surface_tcp_relations"] = surface_tcp_relations(observation)
            if planning:
                state["sensor_views"]["clearance_evidence"] = surface_clearance_evidence(
                    observation, sensor_views=state["sensor_views"])
                for guard in drawer_transfers:
                    relation = placement_relations.get((guard.goal_id, guard.payload))
                    if relation is not None and (hint := guard.top_entry_hint(
                            relation, observation, scene_points=drawer_scene_points)) is not None:
                        state["planning_guidance"]["measured_top_entry_deposit"] = hint
                        break
                for goal in drawer_closing_goals.values():
                    if (hint := sliding_contact_hint(spec, goal, observation)) is not None:
                        state["planning_guidance"]["measured_sliding_contact"] = hint
                        break
                if push_context is not None:
                    preview = getattr(robot, "preview_waypoint_path", None)
                    key = (observation.get("sensor_capture_sha256"), observation["sim_seconds"],
                           push_context.goal_id, push_context.payload)
                    if callable(preview) and key != push_hint_key:
                        remaining = remaining_physics(observation)
                        route = continuation_hint(spec, push_context, observation, preview, remaining)
                        push_hint = {"measured_push_continuation": route} if route is not None else {}
                        recovery = report.get("recovery_context", {})
                        if (route is None and recovery.get("kind") == "supported_push_alignment_reached"
                                and recovery.get("sim_seconds") == observation["sim_seconds"]):
                            unload = unload_hint(spec, push_context, observation, recovery["details"], preview, remaining)
                            if unload is not None:
                                push_hint["measured_push_unload"] = unload
                        push_hint_key = key
                    if push_hint is not None and push_hint_key == key:
                        state["planning_guidance"].update(push_hint)
        return state

    def unchanged_during_request(before, after):
        if not use_simulator_truth:
            return robot.validate_waypoint_response(before, after)
        if (before["episode_id"] != after["episode_id"] or before["task_spec_hash"] != after["task_spec_hash"]
                or before["physics_step"] != after["physics_step"] or before["facts"] != after["facts"]):
            raise ValueError("Snapshot changed during network wait; response is stale")

    def assess_rotation(before, record):
        nonlocal current
        from PIL import Image

        state, questions, image, reason = finish_rotation_comparison(
            before, current, robot.waypoint_sensor_inputs())
        path = artifacts / "rotation" / f"{step:04d}"
        path.parent.mkdir(exist_ok=True)
        image_ref = None
        if image is not None:
            image_ref = f"waypoint/rotation/{step:04d}-comparison.jpg"
            with display_work():
                Image.fromarray(image).save(path.with_name(path.name + "-comparison.jpg"), quality=92)
        answers = None
        if (current.get("safety_violations") or fact(current, "safety.clear") is not True
                or all_true(evaluate(condition, current) for condition in spec.constraints) is not True):
            reason = "trusted_safety_stop"
        elif task_succeeded(current):
            reason = "task_already_completed"
        elif current["evaluation"].get("terminated") or current["evaluation"].get("timed_out"):
            reason = "episode_terminated"
        elif options["max_calls"] - client.calls <= 2:
            reason = "judgment_budget_reserved_for_control"
        if reason is None:
            snapshot = current
            try:
                if len(json.dumps(state, ensure_ascii=False).encode()) > options.get("max_context_bytes", 700_000):
                    raise JevError("Rotation comparison context exceeds capacity")
                answers = timed_request("jev", "waypoint_rotation_effect", client.ask,
                    state, questions, phase="waypoint_rotation_effect", rgb=image)
                current = observe()
                unchanged_during_request(snapshot, current)
                records = rotation_effect_records(state, answers, step=step, waypoint_id=active.id,
                    subtask_id=record["selected_subtask"], image_ref=image_ref)
            except (JevError, ValueError) as exc:
                reason = "judgment_unavailable_or_stale"
                state["assessment_error"] = str(exc)
        if reason is not None:
            records = rotation_effect_records(state, None, step=step, waypoint_id=active.id,
                subtask_id=record["selected_subtask"], image_ref=image_ref, reason=reason)
        for item in records:
            item["execution_feedback"] = rotation_execution_feedback(before, record["execution"], current)
        report["rotation_effects"].extend(records)
        record["rotation_effects"] = records
        _write_json(path.with_suffix(".json"), {"state": state, "questions": questions,
                    "answers": answers, "records": records})
        emit("waypoint_rotation_effect", "Historical visual rotation evidence; not task success", {
            "waypoint_id": active.id, "step": step, "records": records})

    try:
        if type(use_simulator_truth) is not bool:
            raise JevError("use_simulator_truth must be a strict boolean")
        sensor_facade = getattr(robot, "waypoint_observation_source", None) == "robot_sensors"
        if sensor_facade != (not use_simulator_truth):
            raise JevError("Waypoint observation-source mismatch; simulator truth fallback is disabled")
        if options.get("mode", "text") != "text":
            raise JevError("Waypoint v2 currently uses text truth observations only")
        if not hasattr(robot, "bind_waypoint_task"):
            raise JevError("Worker did not install the independent waypoint adapter")
        if not use_simulator_truth:
            robot.configure_waypoint_sensors(skills=skills, options=options, archive=directory,
                                             emit=emit, check_stop=check_stop)
            report.update(image_uploads=True, jev_image_uploads=True, gpt_image_uploads=True)
            preparation = robot.prepare_waypoint_sensors()
            if preparation is not None:
                report["scene_preparation"] = preparation
        spec = TaskSpec.model_validate(robot.bind_waypoint_task(instruction=options["instruction"],
            target_name=options.get("target_name", ""), destination_name=options.get("destination_name", "")))
        if not use_simulator_truth:
            spec_data = spec.model_dump()
            plate_carry = PlateCarry.bind(spec)
            closing_goal_ids = set(closure_goals(spec_data))
            sliding_goal_ids = set(sliding_closure_goals(spec_data))
            drawer_closing_goals = sliding_closure_goals(spec_data, drawers_only=True)
            placement_relations = {(relation.goal_id, relation.payload): relation
                                   for relation in container_placement_relations(spec_data)}
            drawer_transfers = DrawerTransferGuard.bind(spec)
        if not use_simulator_truth and getattr(robot, "waypoint_task_success_source", None) == "official_task_success_boolean":
            report.update(allowed_simulator_signals=["task_success_boolean"],
                completion_evidence="official_task_success_boolean; geometry and local effects remain sensor measured")
        for condition in spec.constraints:
            validate_condition(condition, spec, has_motion=False)
        _write_json(artifacts / "task-spec.json", {"task_spec_hash": spec.fingerprint, **spec.model_dump()})
        current = observe()
        if not use_simulator_truth:
            placement_centers = PlacementCenters(placement_relations.values(), current)
        report.update(episode_id=current["episode_id"], task_spec_hash=spec.fingerprint,
                      initial_sim_seconds=current["sim_seconds"] - (
                          report.get("scene_preparation", {}).get("actual_seconds", 0.) if not use_simulator_truth else 0.),
                      safety_policy=spec.tool.get("safety_policy", "project_guards"),
                      safety_scope=spec.tool.get("safety_scope"))
        emit("waypoint_task_bound", "Trusted task identities, goals and capabilities bound", {
            "task_spec_hash": spec.fingerprint, "role_bindings": spec.role_bindings,
            "goal_tree": spec.goal_tree, "capabilities": spec.capabilities, "unsupported": spec.unsupported,
            "safety_policy": report["safety_policy"], "safety_scope": report["safety_scope"]})
        if terminal(current):
            return report
        if "initial_scene_settling" in spec.capabilities:
            report["scene_preparation"] = {"kind": "measured_pose_and_finger_hold", "status": "running",
                "actual_seconds": 0., "stable_blocks": 0, "task_actions": False}
            emit("waypoint_scene_preparing", "Hold measured robot state while reset objects settle", report["scene_preparation"])
            target = fact(current, "robot.tcp_position")
            orientation = Rotation.from_quat(fact(current, "robot.tcp_orientation")).as_matrix()

            def preparation_monitor():
                nonlocal current
                current = robot.read_waypoint_observation()
                return "task_goal_observed" if terminal(current) else None

            for _ in range(15):
                before = current
                motion = WaypointMotion("scene_readiness", "Hold the measured reset pose; no task interaction",
                    target, orientation, None, .1, monitor=preparation_monitor)
                execution = robot.execute_waypoint_motion(motion)
                current = observe()
                preparation = report["scene_preparation"]
                preparation["actual_seconds"] += execution["actual_seconds"]
                stability = scene_stability(spec, before, current)
                preparation["stable_blocks"] = preparation["stable_blocks"] + 1 if stability["stable"] else 0
                preparation["stability"] = stability
                emit("waypoint_scene_preparation_feedback", "Measured scene readiness, not task progress", {
                    "execution": execution, **preparation})
                if report["status"] == "completed":
                    preparation["status"] = "superseded_by_task_completion"
                    return report
                if preparation["stable_blocks"] >= 3:
                    preparation["status"] = "ready"
                    break
            else:
                raise JevError("Scene did not become stable during the bounded measured-pose hold")
            emit("waypoint_scene_ready", "Scene stable; planning may start", report["scene_preparation"])
            save()
        client = client_factory(max_calls=options["max_calls"], archive=directory, emit=emit,
            check_stop=check_stop, require_highest=False, model=jev_model,
            long_context=True, max_connect_wait_seconds=180.)
        # Model-selected task motion starts only after the measured-state hold.
        planner_options = {}
        if not use_simulator_truth:
            read_families = getattr(robot, "waypoint_operation_families", None)
            if callable(read_families) and (families := read_families()) is not None:
                planner_options["operation_families"] = families
        planner = planner_factory(archive=directory, emit=emit, check_stop=check_stop,
            max_calls=options["max_gpt_calls"] - perception_calls(), model=options.get("gpt_model"),
            reasoning_effort=options.get("gpt_reasoning_effort"), **planner_options)
        while step < max_decisions:
            check_stop()
            if not use_simulator_truth and terminal(current):
                break
            if not use_simulator_truth and revision > 0:
                visual_questions = robot.waypoint_sensor_questions()
                if visual_questions:
                    from jev_robot.waypoint_sensor_context import visual_state

                    identifiers = {identifier for question in visual_questions.values()
                                   for identifier in question["instructions"]["entity_ids"]}
                    evidence = visual_state(model_state(current), identifiers, questions=visual_questions)
                    if len(json.dumps(evidence, ensure_ascii=False).encode()) > options.get("max_context_bytes", 700_000):
                        raise JevError("Sensor visual context exceeds capacity; no evidence was truncated")
                    before = current
                    answers = timed_request("jev", "waypoint_sensor_verifier", client.ask,
                        evidence, visual_questions, phase="waypoint_sensor_verifier",
                        rgb=robot.waypoint_sensor_inputs()["rgb"])
                    current = observe()
                    try:
                        unchanged_during_request(before, current)
                    except ValueError as exc:
                        invalidate("stale_sensor_verifier_answer", str(exc))
                        continue
                    robot.apply_waypoint_sensor_evidence(answers)
                    current = observe()
            if terminal(current):
                break
            if active is None:
                deposit = None
                if pending_deposit is not None:
                    transfer, guard = pending_deposit
                    pending_deposit = None
                    deposit = guard.deposit_after_transfer(transfer, spec, current)
                if options["max_calls"] - client.calls < 2:
                    raise JevError("A new waypoint requires two available Jev requests; no unused GPT request was sent")
                if deposit is None and planner.calls + perception_calls() >= options["max_gpt_calls"]:
                    raise JevError("Waypoint GPT request budget exhausted")
                revision += 1
                planned_snapshot = current
                answer = None
                supported_push = push_progress = None
                rejection_stage = "protocol"
                try:
                    if deposit is None:
                        is_replan = feedback is not None and feedback["kind"] not in {
                            "previous_waypoint_completed", "observation_result", "reobserved"}
                        plan_kwargs = {} if use_simulator_truth else {"images": robot.waypoint_sensor_inputs()["images"]}
                        state = model_state(current, planning=True)

                        def request_plan(phase, state, replan):
                            proposal = timed_request("gpt", phase, planner.plan, state, revision=revision,
                                                     replan=replan, **plan_kwargs)
                            return proposal if isinstance(proposal, PlannerAnswer) else parse_proposal(proposal, spec, set())

                        answer = request_plan("waypoint_planning", state, is_replan)
                        try:
                            validate_answer(answer, spec)
                        except PlanConditionError as error:
                            if (error.violations[0]["type"] != "stage_requires_final_pose" or use_simulator_truth
                                    or not current.get("sensor_capture_sha256")
                                    or not getattr(planner, "previous_proposal", None)
                                    or planner.calls + perception_calls() >= options["max_gpt_calls"]):
                                raise
                            # Same capture and waypoint: clarify the one stage before activating any motion.
                            details = {"stage": "protocol", "error": str(error), "violations": error.violations,
                                       "proposed": answer.model_dump(), "consecutive_rejections": 1,
                                       "output_not_activated": True}
                            answer = request_plan("waypoint_stage_repair", {**state,
                                "feedback": {"kind": "plan_rejected", "details": details}}, True)
                            validate_answer(answer, spec)
                    else:
                        answer, opening, deposit_evidence = deposit
                        validate_answer(answer, spec)
                    rejection_stage = "admission"
                    current = observe()
                    if terminal(current):
                        break
                    unchanged_during_request(planned_snapshot, current)
                    if answer.status == "blocked":
                        if not use_simulator_truth and plate_carry is None:
                            raise ValueError("Choose an executable attempt or a useful observation instead of blocking: "
                                             + answer.blocking_reason)
                        raise JevError("GPT planner blocked: " + answer.blocking_reason)
                    if answer.status == "task_complete":
                        raise ValueError("GPT claimed task_complete but trusted verifier is not satisfied")
                    if answer.status == "need_observation":
                        progress.record(f"wp_{revision:04d}").update(status="observation_only",
                            command=answer.summary, finished_at=datetime.now(timezone.utc).isoformat())
                        if use_simulator_truth:
                            report["reobservations"] += 1
                            if report["reobservations"] > max_reobservations:
                                raise JevError("Read-only observation budget exhausted; no new physical evidence")
                            current = robot.query_waypoint_observation(answer.observation_request)
                            feedback = {"kind": "observation_result", "request": answer.observation_request.model_dump(),
                                        "no_physics_advanced": True}
                            emit("waypoint_reobserved", "Registered read-only snapshot", feedback)
                        else:
                            current, feedback = read_sensor_snapshot(current, answer.observation_request)
                        save()
                        continue
                    candidate = ActiveWaypoint.activate(answer, spec, current, revision,
                        relax_closed_jaw_invariants=preflight_advisory)
                    if use_simulator_truth and physical_fingerprint(candidate.plan, candidate.poses) in failed_plans:
                        raise ValueError("Physically equivalent failed waypoint cannot be replayed with new wording")
                    if not use_simulator_truth:
                        if redundant_visual_wait(candidate, current, spec):
                            raise ValueError("A stationary check already satisfied by advisory visual evidence cannot "
                                             "confirm the false official result. Choose a measured task correction or "
                                             "an observation that resolves a specific uncertainty.")
                        rejection_stage = "preflight"
                        if plate_carry is not None:
                            try:
                                plate_carry.check_plan(candidate, current, spec)
                            except ValueError as exc:
                                if not preflight_advisory:
                                    raise
                                record_preflight_advisory(candidate, current, "plate_carry_plan", str(exc))
                        if deposit is None:
                            answer, candidate, supported_push = preview_sensor_path(answer, candidate, current, fit_push=True)
                            check_route_budget(candidate, current)
                        try:
                            validate_placement_handoff(candidate.plan, spec, current,
                                robot.waypoint_sensor_inputs()["state"].get("post_release_placement_observations", {}))
                        except ValueError as exc:
                            if not preflight_advisory:
                                raise
                            record_preflight_advisory(candidate, current, "placement_handoff", str(exc))
                    active = candidate
                    if supported_push is not None:
                        push_context = supported_push.geometry
                    if deposit is None:
                        placement_guard = (None if use_simulator_truth else
                                           ContainerPlacementGuard.bind(spec, candidate.plan, planned_snapshot))
                        active.planner_request_id = planner.requests
                    else:
                        placement_guard = guard
                        placement_guard.deposit_opening = opening
                        landing_resume = {"release_subtask": "release", "retreat_subtask": "withdraw",
                                          "advance_subtask": "advance_to_deposit", "source": "measured_deposit"}
                        emit("waypoint_measured_deposit", "Finish the measured transfer before planning again", {
                            "waypoint_id": active.id, **deposit_evidence})
                except ValueError as exc:
                    consecutive_plan_rejections += 1
                    report["plan_rejections"] += 1
                    invalidate("plan_rejected", {"error": str(exc), "stage": rejection_stage, "proposed":
                        exc.proposed if isinstance(exc, PlannerProtocolError) else
                        answer.model_dump() if isinstance(answer, PlannerAnswer) else answer,
                        "violations": getattr(exc, "violations", []),
                        "consecutive_rejections": consecutive_plan_rejections,
                        "output_not_activated": True})
                    continue
                feedback = None
                consecutive_plan_rejections = 0
                consecutive_finish_rejections = 0
                consecutive_motor_rejections = 0
                motor_rejection_context = None
                motion_progress.reset()
                gripper_progress.reset()
                emit("waypoint_activated", "One validated local objective activated", active.snapshot())
                capture_visualization("before")
                save()
            refresh_waypoint(active, current)
            scene_change = active.unexpected_scene_change(current)
            if scene_change is not None:
                invalidate("unexpected_scene_change", scene_change)
                continue
            if active.plan.motion.kind == "path":
                selected_task = next((task for task in active.plan.subtasks if task.id == active.running), None)
                if selected_task:
                    active.advance_path(current, selected_task,
                                       ignore_sensor_effects=not use_simulator_truth)
            enabled = waypoint_enabled(active, current)
            if (placement_guard is not None and fitted_drawer_waypoint != active.id and len(enabled) == 1
                    and enabled[0].mode == "translate"):
                for guard in drawer_transfers:
                    relation = placement_relations.get((guard.goal_id, guard.payload))
                    if relation is None or guard.payload != placement_guard.payload:
                        continue
                    fit = fit_top_entry(active, enabled[0], current, guard, relation, scene_points=drawer_scene_points)
                    if fit is None:
                        continue
                    fitted, first, hint = fit
                    preview = getattr(robot, "preview_waypoint_transit_path", getattr(robot, "preview_waypoint_path", None))
                    result = None
                    try:
                        check_route_budget(fitted, current)
                        result = preview(fitted.poses[first:]) if callable(preview) else None
                    except MotionRejected as exc:
                        if not preflight_advisory:
                            invalidate("drawer_route_unreachable", {"error": str(exc), "ik": exc.details,
                                       "subtask": enabled[0].id, "no_motion_applied": True})
                            break
                        record_preflight_advisory(fitted, current, "drawer_route_preview", str(exc),
                                                  subtask=enabled[0].id, evidence=exc.details)
                    if result and (advisory := result.get("palm_descent_advisory")):
                        fitted.palm_descent_advisory = {**advisory, "pose_index": first + advisory["pose_index"]}
                    emit("waypoint_drawer_route_fitted", "Resolve the declared drawer deposit from the measured grasp", {
                        "waypoint_id": active.id, "subtask": enabled[0].id, "observation_id": current["observation_id"],
                        "planned_positions": [p["position"] for p in active.poses[first:]],
                        "resolved_positions": [p["position"] for p in fitted.poses[first:]], "route": hint})
                    placement_guard.record_top_entry(current, hint)
                    fitted.fitted_drawer_payload = FittedPayload.capture(current, guard.payload, guard.offsets)
                    active, fitted_drawer_waypoint = fitted, fitted.id
                    enabled = waypoint_enabled(active, current)
                    break
                if active is None:
                    continue
            remaining = options["max_calls"] - client.calls
            acceptance = waypoint_acceptance_evidence(active, current)
            completion_result = acceptance["acceptance_result"]
            verified_sensor_finish = (not use_simulator_truth
                                      and acceptance["finish_eligible"] is True)
            if remaining <= 0 and not verified_sensor_finish:
                raise JevError("Waypoint Jev request budget exhausted")
            # Reserve both requests before allowing a motor choice. Last request is
            # available only to finish/wait/read/replan; never start a partial motor round.
            offered = enabled if remaining >= 2 else [task for task in enabled if task.mode == "wait"]
            continuing_wait = (wait_continuation is not None and len(enabled) == 1
                and wait_continuation[:2] == (active.id, enabled[0].id)
                and active.running == enabled[0].id
                and completion_result is not True)
            if not use_simulator_truth and robot.waypoint_sensor_questions():
                continuing_wait = False  # Fresh visual effect evidence is needed after a physical wait.
            previous_wait = wait_continuation
            wait_continuation = None
            continuing_landing = (landing_resume is not None and len(offered) == 1
                and offered[0].id in {landing_resume["release_subtask"], landing_resume["retreat_subtask"],
                                      landing_resume.get("advance_subtask")})
            landing_source = (landing_resume.get("source", "measured_landing_recovery")
                              if continuing_landing else None)
            step += 1
            report["decisions"] = step
            if verified_sensor_finish:
                choice = "finish"
                emit("waypoint_sensor_finish_verified", "Measured local completion and guards require no new model choice", {
                    "waypoint_id": active.id, "execution_evidence": acceptance,
                    "source": "measured_tcp_pose_and_robot_commands", "task_success_override": False})
            elif continuing_landing:
                choice = offered[0].id
                emit("waypoint_subtask_selected", "Continue the measured deposit path", {
                    "waypoint_id": active.id, "choice": choice, "source": landing_source})
            elif continuing_wait:
                choice = enabled[0].id
                wait_selection_step = previous_wait[2]
                report["wait_continuations"] += 1
                emit("waypoint_wait_continued", "Continue the previously selected guarded wait without a model request", {
                    "waypoint_id": active.id, "subtask": choice, "selection_step": wait_selection_step,
                    "execution_evidence": acceptance})
            else:
                question = subtask_question(active, current, offered, completion_result,
                                            ignore_sensor_effects=not use_simulator_truth)
                questions = {"action": question}
                image_kwargs = {}
                if not use_simulator_truth:
                    if offered or not snapshot_available(current):
                        question["criteria"].pop("reobserve", None)
                    question["instructions"] += ("\nSensor-only task: use measured RGB-D/encoders, not hidden contacts. "
                        "Visual outcomes were judged independently; use the currently declared action eligibility, not an intended outcome. "
                        "control_progress gives the resolved current path segment, final target and code-evaluated guards/effects. "
                        "For an intermediate waypoint, measured TCP endpoint position/orientation and required robot commands are the local acceptance basis; "
                        "grasp coupling, visual goal labels and placement stability are diagnostics, not finish gates. "
                        "A false final completion with an enabled guarded motion is not by itself a reason to replan; "
                        "intermediate path segments and long motions can require further bounded blocks.")
                    image_kwargs = {"rgb": robot.waypoint_sensor_inputs()["rgb"]}
                state = model_state(current)
                if not use_simulator_truth:
                    from jev_robot.waypoint_sensor_context import judgment_state

                    state = judgment_state(state)
                state["enabled_subtasks"] = [task.id for task in offered]
                if use_simulator_truth:
                    state["local_completion_result"] = completion_result
                else:
                    state["finish_eligible"] = acceptance["finish_eligible"]
                state["last_request_control_only"] = remaining == 1
                if len(json.dumps(state, ensure_ascii=False).encode()) > options.get("max_context_bytes", 700_000):
                    raise JevError("Jev context exceeds capacity; no evidence was truncated")
                emit("waypoint_jev_state", "Self-contained first-layer request", {
                    "state": without_model_budgets(state), "questions": questions})
                before = current
                answer = timed_request("jev", "waypoint_subtask", client.ask,
                    state, questions, phase="waypoint_subtask", **image_kwargs)
                check_stop()
                choice = answer["action"]["choice"]
                if choice not in question["criteria"]:
                    raise JevError("Jev selected a subtask that was not offered")
                current = observe()
                if use_simulator_truth and terminal(current):
                    break
                try:
                    unchanged_during_request(before, current)
                except ValueError as exc:
                    invalidate("stale_jev_answer", str(exc))
                    continue
                if not use_simulator_truth:
                    if terminal(current):
                        break
                    refresh_waypoint(active, current)
                emit("waypoint_subtask_selected", "Jev selected current-objective operation", {
                    "waypoint_id": active.id, "choice": choice, "answer": answer["action"]})
                wait_selection_step = step
            if choice == "finish":
                refresh_waypoint(active, current)
                acceptance = waypoint_acceptance_evidence(active, current)
                verified = (acceptance["finish_eligible"] is True if not use_simulator_truth else
                            active.completion_result(current) is True and active.guards(current) is True)
                if not verified:
                    report["finish_rejections"] += 1
                    consecutive_finish_rejections += 1
                    feedback = {"kind": "finish_rejected", "completion": active.last_completion,
                        "waypoint_arrival": active.waypoint_arrival(current),
                        "guards": waypoint_guards(active, current), "original_conditions_unchanged": True,
                        "condition_results": [{"condition": node.model_dump(),
                            "result": evaluate(node, current, active, final_pose=True)}
                            for node in condition_nodes(active.plan.completion.test)],
                        "continuous_since_sim_seconds": active.completion_clock.since,
                        "required_temporal": active.plan.completion.temporal.model_dump()}
                    emit("waypoint_finish_rejected", "Local finish is not supported by current facts", feedback)
                    if consecutive_finish_rejections >= 3:
                        invalidate("repeated_finish_rejection", feedback)
                    save()
                    continue
                active.status = "completed"
                capture_visualization("after")
                record = {"waypoint_id": active.id, "kind": "verified", "result": "waypoint_completed",
                          "completion_observation_id": current["observation_id"], "plan": active.plan.model_dump(),
                          "actual_facts": current["facts"], "events": current["events"]}
                report["history"].append(record)
                report["waypoints"].append(active.snapshot())
                emit("waypoint_completed", "Measured sensor local objective verified" if verified_sensor_finish
                     else "Jev finish independently verified", record)
                save()
                if placement_guard is not None and placement_guard.deposit_opening is None:
                    pending_deposit = active, placement_guard
                active = placement_guard = landing_resume = None
                failed_plans.clear()
                feedback = {"kind": "previous_waypoint_completed",
                    "verified_outcome_ref": {"waypoint_id": record["waypoint_id"]}}
                continue
            if choice == "replan":
                invalidate("jev_requested_replan", {
                    "observation_id": current["observation_id"],
                    "enabled_subtasks": [task.id for task in waypoint_enabled(active, current)],
                    "execution_evidence": waypoint_acceptance_evidence(active, current),
                    "answer": answer["action"],
                })
                continue
            if choice == "reobserve":
                if not use_simulator_truth:
                    current, feedback = read_sensor_snapshot(current, observation_request(active))
                    save()
                    continue
                report["reobservations"] += 1
                if report["reobservations"] > max_reobservations:
                    invalidate("reobservation_exhausted", "Read-only repeats cannot create new physics evidence")
                    continue
                current = robot.query_waypoint_observation(observation_request(active))
                feedback = {"kind": "reobserved", "observation_id": current["observation_id"], "no_physics_advanced": True}
                emit("waypoint_reobserved", "Jev requested registered read-only query", feedback)
                save()
                continue
            task = next(task for task in offered if task.id == choice)
            if not active.gripper_handoff_ready(task, current):
                invalidate("gripper_handoff_pose_changed", {"subtask": task.id, "cursor": active.cursor})
                continue
            robot.set_waypoint_contact_profile(task.contact_profile_ref)
            current = observe()
            if waypoint_guards(active, current, task) is not True:
                invalidate("execution_guard_rejected", {"subtask": task.id})
                continue
            if not active.staged_motion_handoff_ready(task, current):
                invalidate("staged_handoff_pose_changed", {"subtask": task.id, "cursor": active.cursor})
                continue
            active.advance_path(current, task, ignore_sensor_effects=not use_simulator_truth)
            selection_snapshot = (active.running, active.subtask_states.copy(), active.decisions.copy())
            # Expose the selected task in the motor state. If the typed channel
            # answer is rejected, restore this snapshot so the retry remains
            # local without consuming a subtask decision.
            active.select(task)
            questions, details = channels(active, task, spec, current)
            missing_channels = unactuated_reference_error(active, task, current, details)
            if missing_channels is not None:
                invalidate("motion_channels_cannot_reach_reference", missing_channels)
                continue
            motor_answers = {}
            if questions:
                motor_state = model_state(current)
                motor_state.update(selected_subtask=task.model_dump(), channel_errors=details,
                                   motor_frame="world", channel_questions_are_independent=True)
                image_kwargs = {}
                if not use_simulator_truth:
                    from jev_robot.waypoint_sensor_context import channel_state

                    motor_state = channel_state(motor_state)
                    if task.mode == "gripper":
                        image_kwargs["rgb"] = robot.waypoint_sensor_inputs()["rgb"]
                    else:
                        motor_state.pop("sensor_views", None)
                if len(json.dumps(motor_state, ensure_ascii=False).encode()) > options.get("max_context_bytes", 700_000):
                    raise JevError("Jev channel context exceeds capacity; no evidence was truncated")
                emit("waypoint_jev_state", "Self-contained second-layer request", {
                    "state": without_model_budgets(motor_state), "questions": questions})
                before = current
                motor_answers = timed_request("jev", "waypoint_channels", client.ask,
                    motor_state, questions, phase="waypoint_channels", **image_kwargs)
                check_stop()
                current = observe()
                if terminal(current):
                    break
                try:
                    unchanged_during_request(before, current)
                except ValueError as exc:
                    invalidate("stale_motor_answer", str(exc))
                    continue
            if not active.gripper_handoff_ready(task, current):
                invalidate("gripper_handoff_pose_changed", {"subtask": task.id, "cursor": active.cursor})
                continue
            try:
                motion = assemble_motion(active, task, current, motor_answers, details)
            except MotorAnswerRejected as exc:
                active.running, active.subtask_states, active.decisions = selection_snapshot
                report["motor_rejections"] += 1
                rejection_context = (active.id, task.id, active.cursor)
                if rejection_context != motor_rejection_context:
                    consecutive_motor_rejections = 0
                    motor_rejection_context = rejection_context
                consecutive_motor_rejections += 1
                feedback = {"kind": "motor_answer_rejected", "waypoint_id": active.id,
                    "subtask": task.id, "error": str(exc), "channel_errors": details,
                    "no_physics_advanced": True, "consecutive_rejections": consecutive_motor_rejections,
                    "max_consecutive_rejections": MAX_MOTOR_ANSWER_REJECTIONS}
                emit("waypoint_motor_rejected", "Invalid channel answer; retain the unexecuted objective", feedback)
                save()
                if consecutive_motor_rejections >= MAX_MOTOR_ANSWER_REJECTIONS:
                    invalidate("repeated_motor_answer_rejection", feedback)
                continue
            except ValueError as exc:
                invalidate("combined_motion_rejected", str(exc))
                continue
            if not use_simulator_truth:
                mismatch = endpoint_effect_mismatch(active, task, current, details)
                if mismatch is not None:
                    emit("waypoint_endpoint_effect_unresolved",
                         "Endpoint pose reached; unresolved visual effect retained as diagnostics", mismatch)
            remaining_total = remaining_physics(current)
            quantum = 1. / CONTROL_HZ
            bound_motion_time(motion, current, remaining_total)
            if motion.seconds < quantum:
                raise JevError("Waypoint total physics-time budget exhausted")
            motion_start_tcp = np.asarray(fact(current, "robot.tcp_position"))
            if plate_carry is not None and (issue := plate_carry.motion_issue(active, task, motion, current)):
                robot.hold_waypoint_motion(issue)
                invalidate("plate_carry_guard", {"payload_id": plate_carry.payload, "reason": issue})
                continue
            lift_payload, lift_issue = ((None, None) if use_simulator_truth else
                check_pickup_lift(spec, active.plan.goal_links, current, motion, motion_start_tcp,
                                  channel_errors=details))
            if lift_issue is not None:
                robot.hold_waypoint_motion("carried lift rejected before motion; replan from current measurements")
                invalidate("pickup_lift_guard", lift_issue)
                continue
            drawer_issue = next((issue for guard in drawer_transfers
                if (issue := guard.check(active, task, current, motion, motion_start_tcp)) is not None), None)
            if drawer_issue is not None:
                robot.hold_waypoint_motion("drawer transfer rejected before motion; replan from current measurements")
                invalidate("drawer_transfer_guard", drawer_issue)
                continue
            check_placement = placement_guard_enabled and placement_guard is not None
            placement_issue = (placement_guard.check(active, task, current, motion, start_tcp=motion_start_tcp)
                               if check_placement else None)
            if placement_issue is not None:
                robot.hold_waypoint_motion("container placement rejected before motion; replan from current measurements")
                invalidate("container_placement_guard", placement_issue)
                continue
            sample_after = current
            failed_guard = None
            path_stop_evidence = None
            watching_push = (supported_push is not None and task.end_pose_index is not None
                             and active.cursor > supported_push.low_index and task.mode == "translate"
                             and fact(current, "robot.gripper_command") == "closed"
                             and np.linalg.norm(np.asarray(motion.target)[:2] - motion_start_tcp[:2]) > .001)
            if watching_push and push_progress is None:
                push_progress = PushProgress(supported_push, current)

            reader = getattr(robot, "read_waypoint_monitor_observation", robot.read_waypoint_observation)
            select_reader = getattr(robot, "select_waypoint_motion_reader", None)
            if not use_simulator_truth and select_reader and not (watching_push or check_placement):
                reader = select_reader(active)

            def monitor():
                nonlocal sample_after, failed_guard, placement_issue, path_stop_evidence
                sample_after = reader()
                active.check_identity(sample_after)
                if not use_simulator_truth and task_succeeded(sample_after):
                    if (not sample_after.get("safety_violations") and fact(sample_after, "safety.clear") is True
                            and all_true(evaluate(condition, sample_after) for condition in spec.constraints) is True):
                        return "task_goal_observed"
                refresh_waypoint(active, sample_after)
                if waypoint_guards(active, sample_after, task) is not True:
                    trusted = [{"condition": condition.model_dump(),
                                "result": evaluate(condition, sample_after, active)} for condition in spec.constraints]
                    failed_guard = {"observation_id": sample_after["observation_id"],
                        "physics_step": sample_after["physics_step"],
                        "safety_violations": sample_after.get("safety_violations", []),
                        "trusted_constraints": trusted,
                        "waypoint_invariants": [{"condition": condition.model_dump(),
                            "result": evaluate(condition, sample_after, active)} for condition in active.plan.invariants],
                        "subtask_maintenance": [{"condition": condition.model_dump(),
                            "result": evaluate(condition, sample_after, active)} for condition in task.maintain]}
                    hard_stop = (bool(failed_guard["safety_violations"])
                                 or fact(sample_after, "safety.clear") is not True
                                 or any(item["result"] is not True for item in trusted))
                    return "safety_stop" if hard_stop else "local_guard_failed"
                if check_placement:
                    placement_issue = placement_guard.check(active, task, sample_after, motion,
                        start_tcp=motion_start_tcp, in_flight=True)
                    if placement_issue is not None:
                        return "container_placement_guard"
                if active.unexpected_scene_change(sample_after) is not None:
                    return "scene_changed"
                if path_deviation(active, sample_after) is not None:
                    return "path_deviation"
                if task_succeeded(sample_after):
                    return "task_goal_observed"
                if watching_push and (push_stop := push_progress.check(sample_after)) is not None:
                    return push_stop
                if ((active.completion_result(sample_after, waypoint_only=not use_simulator_truth) is True
                        or active.subtask_result(task, sample_after,
                            ignore_sensor_effects=not use_simulator_truth) is True)
                        and (use_simulator_truth or local_pose_stop_ready(motion, motion_before, sample_after,
                            ramp_fraction=active.trajectory_ramp_fraction))):
                    return "goal_observed"
                path_stop_evidence = active.observe_path_stop(sample_after)
                if path_stop_evidence is not None:
                    return "path_stop_observed"
                if sample_after["evaluation"].get("terminated") or sample_after["evaluation"].get("timed_out"):
                    return "physics_terminated"
                return None

            motion.monitor = monitor
            motion.sample_monitor = "physics_sample_events" in spec.capabilities
            emit("waypoint_motor_selected", "Execute Jev-selected channels with bounded magnitude", {
                "waypoint_id": active.id, "subtask": task.id, "answers": motor_answers,
                "target": motion.target, "orientation": motion.orientation.tolist(), "seconds": motion.seconds,
                "gripper": motion.gripper, "channel_errors": details,
                "trajectory_seconds": motion.trajectory_seconds})
            try:
                motion_before = current
                rotation_before = None
                if not use_simulator_truth:
                    rotation_before = begin_rotation_comparison(spec, active, task, current,
                        robot.waypoint_sensor_inputs(), motion.orientation)
                execution = robot.execute_waypoint_motion(motion)
            except MotionRejected as exc:
                if exc.details and exc.details.get("kind") == PALM_DESCENT_CONFLICT:
                    invalidate(PALM_DESCENT_CONFLICT, {**exc.details, "error": str(exc),
                        "pose_index": active.cursor, "no_motion_applied": True})
                elif exc.details is None:
                    invalidate("motion_rejected", str(exc))
                else:
                    failure = {"waypoint_id": active.id, "observation_id": current["observation_id"],
                        "episode_id": current["episode_id"], "task_spec_hash": current["task_spec_hash"],
                        "error": str(exc), "ik": exc.details, "no_motion_applied": True}
                    report["ik_failures"].append(failure)
                    invalidate("motion_rejected", failure)
                current = observe()
                continue
            current = observe()
            if plate_carry is not None:
                if plate_carry.record(motion, motion_before, current):
                    report["plate_lift_evidence"] = {
                        "payload_id": plate_carry.payload, "pickup_z_m": plate_carry.pickup_z,
                        "measured_z_m": fact(current, plate_carry.payload + ".z_m"),
                        "physics_step": current["physics_step"], "waypoint_id": active.id}
                    emit("waypoint_plate_lift_observed", "Plate rose during closed-jaw lift", report["plate_lift_evidence"])
            if placement_issue is not None and placement_guard.goal_complete(current):
                execution["placement_guard_suppressed"] = {
                    **placement_issue, "goal_completion_ref": placement_guard.completion_ref,
                    "goal_completed_in_post_motion_observation": current["observation_id"]}
                placement_issue = None
            if failed_guard is not None:
                execution["guard_failure"] = failed_guard
            if execution.get("stop_reason") == "path_stop_observed" and path_stop_evidence is not None:
                execution["path_stop_evidence"] = path_stop_evidence
            if watching_push and push_progress.evidence is not None:
                execution["supported_push_stop"] = push_progress.evidence
            if placement_issue is not None:
                execution["placement_guard"] = placement_issue
            lift_issue = (pickup_lift_loss(lift_payload, motion_before, current)
                          if lift_payload is not None else None)
            if lift_issue is not None:
                execution["pickup_lift_guard"] = lift_issue
            active.physics_seconds[task.id] += execution["actual_seconds"]
            consecutive_finish_rejections = 0
            consecutive_motor_rejections = 0
            motor_rejection_context = None
            report["executed_actions"] += 1
            record = {"kind": "observed", "step": step, "waypoint_id": active.id,
                "selected_subtask": task.id, "selected_channels": motor_answers,
                "selection_source": landing_source or ("wait_continuation" if continuing_wait else "jev"),
                "selection_step": wait_selection_step,
                "execution": execution, "observation_id": current["observation_id"],
                "facts": current["facts"], "events": current["events"]}
            if not use_simulator_truth:
                record["visual_facts_before_motion"] = {name: {"value": item["value"], "availability": item["availability"]}
                    for name, item in motion_before["facts"].items() if item["source"].startswith("sensor_verifier/")}
            report["history"].append(record)
            if rotation_before is not None and execution["actual_seconds"] > 0:
                assess_rotation(rotation_before, record)
            emit("waypoint_feedback", "Actual physics feedback, not planned effects", record)
            refresh_waypoint(active, current)
            save()
            if execution.get("stop_reason") == "safety_stop":
                terminal(current)
                raise JevError("Trusted execution safety guard stopped motion: " + json.dumps(failed_guard))
            if terminal(current):
                break
            if "supported_push_stop" in execution:
                reason = execution["supported_push_stop"]["kind"]
                robot.hold_waypoint_motion(reason)
                invalidate(reason, execution["supported_push_stop"])
                continue
            if placement_issue is not None:
                robot.hold_waypoint_motion("container placement interrupted; replan from current measurements")
                invalidate("container_placement_guard", placement_issue)
                continue
            if lift_issue is not None:
                robot.hold_waypoint_motion("payload no longer following after lift; replan from current measurements")
                invalidate("pickup_lift_guard", lift_issue)
                continue
            contact_recovery = (execution.get("stop_reason") == "local_guard_failed"
                                and contact_only_guard_failure(failed_guard)
                                and declared_contact_recovery(active, task))
            if contact_recovery:
                attempts = contact_recovery_attempts.get(active.id, 0) + 1
                contact_recovery_attempts[active.id] = attempts
                details = {"subtask": task.id, "guard_failure": failed_guard,
                           "trusted_safety_clear": True, "physical_segment_stopped": True,
                           "recovery_attempt": attempts, "recovery_limit": 3}
                if attempts > 3:
                    invalidate("contact_recovery_exhausted", details)
                    continue
                # Keep the objective alive. A planner may have declared an
                # alternate gripper/pose branch for this exact interaction;
                # it can now become enabled without creating another WP.
                active.subtask_states[task.id] = "suspended"
                active.running = None
                feedback = {"kind": "contact_lost", "details": details, "completed": False,
                            "waypoint_id": active.id}
                report["contact_recoveries"] += 1
                emit("waypoint_contact_recovery", "Contact lost; retain the local objective for a declared recovery branch",
                     feedback)
                motion_progress.reset()
                gripper_progress.reset()
                save()
                continue
            if execution.get("stop_reason") == "local_guard_failed":
                invalidate("local_guard_failed", {"subtask": task.id, "guard_failure": failed_guard,
                    "trusted_safety_clear": True, "physical_segment_stopped": True})
                continue
            if execution.get("stop_reason") == "physics_terminated":
                raise JevError("Native physics stopped before the local objective completed")
            if execution.get("stop_reason") == "scene_changed":
                invalidate("unexpected_scene_change", active.unexpected_scene_change(current))
                continue
            local_arrival = active.completion_result(current, waypoint_only=not use_simulator_truth)
            if execution.get("stop_reason") in {"path_deviation", "path_stop_observed"} and local_arrival is not True:
                invalidate("path_stopped_before_completion", execution)
                continue
            if not use_simulator_truth:
                evidence_stall = sensor_wait_progress.record(active, task, motion_before, current, execution, spec,
                                                              ignore_sensor_effects=True)
                if evidence_stall is not None:
                    emit("waypoint_visual_evidence_unresolved",
                         "Visual effect evidence remains unresolved; retain the current objective", evidence_stall)
            aperture_stall = gripper_progress.record(active, task, motion_before, current, execution,
                                                      waypoint_only=not use_simulator_truth)
            if aperture_stall is not None:
                if use_simulator_truth:
                    invalidate("gripper_aperture_stalled", aperture_stall)
                    continue
                emit("waypoint_gripper_progress", "Finger aperture plateau; retain the current objective", aperture_stall)
            landing_tail = (placement_guard.landing_tail(active, task, current)
                            if placement_guard is not None and execution.get("stop_reason") == "servo_timeout"
                            else None)
            stalled = motion_progress.record(active, task, motion_before, current, execution,
                waypoint_only=not use_simulator_truth,
                stalled_timeout_limit=(CONTACT_NO_PROGRESS_TIMEOUTS if landing_tail is not None
                                       or set(active.plan.goal_links) <= closing_goal_ids else None))
            if stalled is not None:
                if landing_tail is not None:
                    resumed = placement_guard.resume_landing(active, task, current, landing_tail)
                    if resumed is not None:
                        active, landing_resume = resumed
                        record["placement_landing_resume"] = landing_resume
                        emit("waypoint_placement_landing_resumed",
                             "Use the measured landing and finish the declared release and retreat",
                             landing_resume)
                        feedback = {"kind": "placement_landing_resumed", "details": landing_resume}
                        motion_progress.reset()
                        save()
                        continue
                commanded_delta = execution.get("commanded_delta_m", np.asarray(motion.target) - np.asarray(
                    fact(motion_before, "robot.tcp_position")))
                commanded_rotation = execution.get("commanded_rotation_delta_rad", Rotation.from_matrix(
                    motion.orientation @ Rotation.from_quat(fact(motion_before, "robot.tcp_orientation")).as_matrix().T).as_rotvec())
                commanded = (np.linalg.norm(commanded_delta) >= LOCAL_POSITION_PROGRESS_M
                             or np.linalg.norm(commanded_rotation) >= LOCAL_ORIENTATION_PROGRESS_RAD)
                stalled = {**stalled, "subtask": task.id,
                    "cause": stalled.get("cause", "servo_no_motion" if commanded else "all_channels_held")}
                advisory = active.palm_descent_advisory
                if advisory and advisory["pose_index"] == active.cursor:
                    stalled["palm_descent_advisory"] = advisory
                if use_simulator_truth:
                    stalled.update(channel_errors=details, selected_channels=motor_answers,
                        commanded_delta_m=np.asarray(commanded_delta).tolist(),
                        commanded_rotation_delta_rad=np.asarray(commanded_rotation).tolist())
                invalidate("no_local_motion_progress", stalled)
                continue
            feedback = {"kind": "actual_execution", "observed_outcome_ref": {"waypoint_id": active.id, "step": step}}
            if (task.mode == "wait" and task.repeat_policy == "until_done"
                    and execution.get("stop_reason") == "block_complete" and execution["actual_seconds"] > 0):
                wait_continuation = (active.id, task.id, wait_selection_step)
        else:
            raise JevError("Waypoint decision budget exhausted")
    except _StopRequested:
        report.update(status="cancelled", error="User requested cancellation")
        if active is not None:
            active.status = "failed"
        emit("waypoint_cancelled", "User cancelled the task; waypoint not verified", {"error": report["error"]})
        raise
    except (JevError, ValueError, RuntimeError) as exc:
        report.update(status="stopped", error=str(exc))
        if active is not None:
            active.status = "failed"
        emit("waypoint_stopped", "Waypoint task stopped without claiming success", {"error": str(exc)})
    except Exception as exc:
        report.update(status="error", error=str(exc), error_type=type(exc).__name__)
        if active is not None:
            active.status = "failed"
        emit("waypoint_error", "Unexpected execution error; not a completed or running task", {
            "error": str(exc), "error_type": type(exc).__name__})
        raise
    finally:
        if not use_simulator_truth and getattr(robot, "waypoint_observation_source", None) == "robot_sensors":
            try:
                robot.hold_waypoint_motion("waypoint_controller_stopped; no automatic cleanup")
            except Exception as exc:
                report.update(status="stopped", error=f"Sensor driver hold failed: {exc}")
        try:
            capture_visualization("after")
        except Exception as exc:
            emit("waypoint_visualization_error", "Final display capture unavailable; task outcome unchanged", {
                "waypoint_id": None if active is None else active.id, "capture_phase": "after", "error": str(exc)})
        save()
        if client is not None:
            client.close()
        if planner is not None:
            planner.close()
        if not use_simulator_truth and hasattr(robot, "close_waypoint_sensors"):
            robot.close_waypoint_sensors()
    return report
