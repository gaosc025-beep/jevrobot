"""Extract bounded, non-textual evidence from terminal RGB-D waypoint runs."""

from collections import Counter, defaultdict

from jev_robot.waypoint_schema import CONTROL_MODE, PROTOCOL
from jev_robot.waypoint_sensors import SENSOR_PROFILE

SIGNALS = frozenset({
    "pickup_clearance", "grip_loss", "motion_stall", "motion_axes", "placement", "protocol", "preflight",
})
STATIC_SKILLS = frozenset({
    "bimanual", "hinged_closure", "mug_reorientation", "obstructed_pickup", "placing",
    "plate_pushing", "relative_placing", "sliding_closure", "turning",
})

# A stopped controller can still receive an official false score after a network
# failure. Only count recognized task limits and control stops as policy failures.
_TASK_STOPS = (
    "Native execution control-step budget exhausted", "Native physics stopped before the local objective completed",
    "Native episode terminated without task success", "Official episode simulation time limit reached",
    "Waypoint decision budget exhausted", "Waypoint total physics-time budget exhausted",
    "Waypoint VLM request budget exhausted", "Waypoint Jev request budget exhausted",
    "Waypoint wall-clock budget exhausted", "Read-only observation budget exhausted; no new physical evidence",
    "A new waypoint requires two available Jev requests; no unused VLM request was sent",
)


def _mapping(value):
    return value if isinstance(value, dict) else {}


def _rows(value):
    return (item for item in value if isinstance(item, dict)) if isinstance(value, list) else ()


def _grip_shortfall(checks):
    closed = missed = False
    for check in _rows(checks):
        condition = _mapping(check.get("condition"))
        kind = condition.get("kind")
        # A failed alternative in a flattened completion tree is inconclusive.
        if kind in ("any", "not"):
            return False
        if (kind == "fact_equals" and condition.get("fact_ref") == "robot.gripper_command"
                and condition.get("value") == "closed" and check.get("result") is True):
            closed = True
        if (kind == "metric_compare" and condition.get("metric_ref") == "robot.gripper_aperture_m"
                and condition.get("op") in ("ge", "gt") and check.get("result") is False):
            missed = True
    return closed and missed


def failure_signal(feedback: dict | None) -> str | None:
    """Classify a controller feedback object or a saved waypoint's failure."""
    kind = _mapping(feedback).get("kind")
    details = _mapping(_mapping(feedback).get("details"))
    reason = details.get("reason")
    if kind == "plan_rejected":
        if details.get("kind") == "pickup_descent_conflict" or details.get("pickup_sweep_conflict"):
            return "pickup_clearance"
        if details.get("stage") == "protocol":
            return "protocol"
        if details.get("stage") in ("preflight", "admission"):
            return "preflight"
    if kind == "local_guard_failed":
        guard = _mapping(details.get("guard_failure"))
        if _grip_shortfall(guard.get("subtask_maintenance")):
            return "grip_loss"
    if kind == "jev_requested_replan":
        local = _mapping(_mapping(details.get("execution_evidence")).get("local_completion"))
        if _grip_shortfall(local.get("condition_results")):
            return "grip_loss"
    if kind in ("pickup_lift_guard", "container_placement_guard", "drawer_transfer_guard"):
        if reason in ("payload_lost_during_lift", "suspected_payload_slip"):
            return "grip_loss"
        if kind != "pickup_lift_guard":
            return "placement"
        if reason == "observed_boundary_in_transfer_envelope":
            return "pickup_clearance"
        if reason == "mixed_axis_carried_lift":
            return "motion_axes"
    if kind == "pickup_descent_conflict":
        return "pickup_clearance"
    if kind == "no_local_motion_progress":
        return "motion_stall"
    if kind == "motion_channels_cannot_reach_reference":
        return "motion_axes"
    if kind == "motion_rejected" and details.get("no_motion_applied") is True:
        return "preflight"
    return None


def _score(summary, report):
    result = _mapping(summary.get("result"))
    official = result.get("task_success")
    status = report["status"]
    if (report.get("independent_task_success", official) is not official
            or result.get("program_status", status) != status):
        return "unscored"
    if (summary["status"] == "succeeded" and official is True and status == "completed"
            and report.get("false_completion") is not True):
        return "success"
    if summary["status"] == "failed" and official is False:
        error = report.get("error")
        if isinstance(error, str):
            error = error.replace("GPT", "VLM")  # Legacy controller messages.
        if status == "completed" or (status == "stopped" and (
                error in _TASK_STOPS or isinstance(error, str) and error.startswith("VLM planner blocked: "))):
            return "failure"
    return "unscored"


def _strategy(plan):
    if plan.get("wrist_pickup_target"):
        return "inspect"
    tasks = list(_rows(plan.get("subtasks")))
    commands = [task.get("gripper_target") for task in tasks if task.get("mode") == "gripper"]
    if "close" in commands:
        return "regrasp"
    if "open" in commands:
        return "release"
    for task in tasks:
        axes = task.get("axes")
        if task.get("mode") == "rotate" or (task.get("mode") == "pose" and isinstance(axes, list)
                                            and any(axis in axes for axis in ("rx", "ry", "rz"))):
            return "turn"
    if any(task.get("mode") in ("translate", "pose") for task in tasks):
        return "reposition"


def extract_episode(summary: dict, report: dict) -> dict | None:
    """Keep observed transitions on cancelled runs separate from official episode scores."""
    if (not isinstance(summary, dict) or not isinstance(report, dict)
            or summary.get("mode") != "run" or summary.get("observation_mode", "rgbd") != "rgbd"
            or summary.get("status") not in ("succeeded", "failed", "cancelled", "infra_failed")
            or report.get("status") not in ("completed", "stopped", "cancelled", "error", "interrupted")
            or report.get("control_mode") != CONTROL_MODE or report.get("protocol") != PROTOCOL
            or report.get("observation_profile") != SENSOR_PROFILE or report.get("use_simulator_truth") is not False):
        return None
    outcome = _score(summary, report)
    failures, recoveries = Counter(), Counter()
    strategies = defaultdict(Counter)
    loaded, reviewed, changed = set(), set(), set()
    pending = None
    wp_count = completed = 0
    for record in _rows(report.get("waypoint_records")):
        if record.get("id") == "wp_0000":  # Initial sensor verification, before the first plan.
            continue
        for request in _rows(record.get("requests")):
            if request.get("provider") == "gpt" and request.get("status") == "succeeded":
                loaded.update(skill["id"] for skill in _rows(request.get("loaded_skills"))
                              if isinstance(skill.get("id"), str))
                metrics = _mapping(request.get("metrics"))
                for key, target in (("recovery_review_signal", reviewed), ("changed_experience_signal", changed)):
                    signal = metrics.get(key)
                    if isinstance(signal, str) and signal in SIGNALS:
                        target.add(signal)
        status = record.get("status")
        if status not in ("invalidated", "rejected", "completed", "superseded_by_task_completion",
                          "observation_only", "blocked", "failed"):
            continue
        wp_count += 1
        if status == "observation_only":
            continue
        # Charge only the immediately preceding failure. Recovery means local
        # progress on this task, with no claim about what caused that progress.
        if status == "completed" or (status == "superseded_by_task_completion" and outcome == "success"):
            completed += int(status == "completed")
            if pending:
                recoveries[pending] += 1
                plan = _mapping(_mapping(record.get("snapshot")).get("plan"))
                if strategy := _strategy(plan):
                    strategies[pending][strategy] += 1
            pending = None
        else:
            pending = failure_signal(record.get("failure"))
            if pending:
                failures[pending] += 1
    if pending and outcome == "success":
        recoveries[pending] += 1
    return {
        "outcome": outcome, "false_completion": outcome == "failure" and report["status"] == "completed",
        "wp_count": wp_count, "completed": completed,
        "failures": dict(failures), "recoveries": dict(recoveries),
        "strategies": {key: dict(counts) for key, counts in strategies.items()},
        "skills": sorted(STATIC_SKILLS & loaded),
        "exposures": sorted(key for key in SIGNALS if "experience_" + key in loaded),
        "review_exposures": sorted(reviewed),
        "changed_exposures": sorted(changed),
    }
