"""A completed wrist motion after a stall is not evidence of a successful landing."""

import json
from copy import deepcopy

import pytest
from scipy.spatial.transform import Rotation

from jev_robot.waypoint_autorepair import diagnose_repairs, repair_guidance


def record(index, *, status="completed", goal="right", target="vessel", angle=0., scope="mug_reorientation"):
    pose = {"position": [.35, .01, .18], "orientation": Rotation.from_euler("x", angle).as_matrix().tolist()}
    task = {"id": "move", "mode": "pose", "axes": ["x", "y", "z", "rx", "ry", "rz"]}
    return {"id": f"wp_{index:04d}", "status": status,
            "requests": [{"provider": "gpt", "status": "succeeded", "loaded_skills": [{"id": scope}]}],
            "snapshot": {"allowed_change_entities": ["robot", target], "poses": [pose],
                         "subtask_states": {"move": "completed" if status == "completed" else "running"},
                         "plan": {"goal_links": [goal], "focus_entity_ids": ["obstacle", target],
                                  "command": "Do not copy this text", "subtasks": [task]}}}


def pickup(index=6, **kwargs):
    wp = record(index, **kwargs)
    snapshot = wp["snapshot"]
    snapshot["poses"].insert(0, {"position": [.35, .01, .12]})
    tasks = snapshot["plan"]["subtasks"]
    tasks[0]["end_pose_index"] = 0
    guards = [{"metric_ref": "robot.gripper_aperture_m", "op": op, "value": value}
              for op, value in (("ge", .006), ("le", .021))]
    tasks.extend([{"id": "pinch", "mode": "gripper", "gripper_target": "close"},
                  {"id": "raise", "mode": "translate", "axes": ["z"], "end_pose_index": 1, "maintain": guards}])
    snapshot["subtask_states"].update({"pinch": "completed", "raise": "completed"})
    return wp


def stall(index=9, **kwargs):
    wp = record(index, status="invalidated", **kwargs)
    wp["failure"] = {"kind": "no_local_motion_progress", "details": {"cause": "servo_timeout_budget_exhausted"}}
    return wp


def approach(index=39, **kwargs):
    wp = pickup(index, status="invalidated", **kwargs)
    wp["failure"] = stall()["failure"]
    wp["snapshot"]["subtask_states"] = {"move": "running", "pinch": "ready", "raise": "ready"}
    return wp


def preflight(wp):
    wp["snapshot"]["plan"]["motion"] = {"kind": "pose", "orientation": {
        "mode": "target", "quaternion_xyzw": Rotation.from_euler("x", 1.8).as_quat().tolist()}}
    return {"id": wp["id"], "status": "rejected", "requests": wp["requests"],
            "failure": {"kind": "plan_rejected", "details": {"kind": "mug_joint_reach", "target": "vessel",
                        "proposed": {"waypoint": wp["snapshot"]["plan"]}, "physics_advanced": False}}}


def observed(wp, *, gap=.011, accepted=True, first_joint=2.872):
    return {"waypoint_id": wp["id"], "facts": {
        "robot.gripper_command": {"value": "closed" if gap < .08 else "open"},
        "robot.gripper_aperture_m": {"value": gap}},
        "execution": {"actual_joints": [first_joint, -.65, -1., -1.4, .43, .38, .69],
                      "ik": {"accepted": accepted, "backend": "fixed_robot_calibration/scipy_least_squares"}}}


def current():
    target = {"kind": "rigid_body", "interactive": True, "mechanics": {"semantic_segmentation_label": "mug"}}
    goal = {"id": "right", "kind": "sensor_visual_criterion", "criterion": "Reorient the mug upright.",
            "entity_ids": ["vessel"], "fact_ref": "upright"}
    return {"task_spec": {"source": "robot_sensors/rgbd_and_encoders", "entities": {"vessel": target},
                          "goal_tree": {"children": [goal]}},
            "observation": {"facts": {"values": {"upright": {"value": False}}}}}


def test_first_stall_near_joint_after_lift_and_tilt_is_actionable_before_task_end():
    sequence = [pickup(), record(7, angle=1.19), stall()]
    assert not diagnose_repairs(sequence)
    repair, = diagnose_repairs(sequence, history=[observed(sequence[-1])])
    assert repair == {"kind": "stage_regrasp", "scope": "mug_reorientation", "goal": "right",
                      "target": "vessel", "reason": "joint_limit", "evidence": ["wp_0006", "wp_0007", "wp_0009"]}
    assert "Do not copy" not in json.dumps(repair)
    advice, = repair_guidance([repair], current())
    assert "on its side" in advice["action"] and "rim" in advice["action"] and advice["target"] == "vessel"


def test_turning_again_does_not_clear_evidence_and_duplicate_stalls_are_not_independent():
    sequence = [pickup(), record(7, angle=1.), stall(), record(10, angle=1.3)]
    assert not diagnose_repairs([*sequence, stall()])
    repair, = diagnose_repairs([*sequence, stall(11)])
    assert repair["reason"] == "repeated_servo_stall"
    assert repair["evidence"][-2:] == ["wp_0009", "wp_0011"]


@pytest.mark.parametrize("unrelated", ["no_lift", "no_tilt", "partial_close", "no_guard", "different_goal",
                                      "different_target", "opened", "slipped", "service", "arm"])
def test_only_continuous_grasp_with_matching_feedback_can_stage_a_regrasp(unrelated):
    lift, turn, fail = pickup(), record(7, angle=1.19), stall()
    history = [observed(fail)]
    if unrelated == "no_lift":
        lift["snapshot"]["poses"][-1]["position"][2] = .12
    if unrelated == "no_tilt":
        turn = record(7)
    if unrelated == "partial_close":
        lift["snapshot"]["subtask_states"]["pinch"] = "running"
    if unrelated == "no_guard":
        lift["snapshot"]["plan"]["subtasks"][-1]["maintain"] = []
    if unrelated == "different_goal":
        fail = stall(goal="other")
    if unrelated == "different_target":
        fail = stall(target="other")
    if unrelated == "opened":
        turn["snapshot"]["plan"]["subtasks"].append({"id": "release", "gripper_target": "open"})
    if unrelated == "slipped":
        history.append(observed(turn, gap=.0004))
    if unrelated == "service":
        fail["failure"] = {"kind": "request_failed"}
    if unrelated == "arm":
        lift["snapshot"]["plan"]["arm"] = "left"
    assert not diagnose_repairs([lift, turn, fail], history=history)


def test_mug_reach_rejection_separates_blocked_entry_and_turn_after_lift():
    entry, = diagnose_repairs([preflight(approach())])
    assert entry["kind"] == "change_approach" and entry["reason"] == "reach_rejected"
    turn, = diagnose_repairs([pickup(), preflight(stall())])
    assert turn["kind"] == "stage_regrasp" and turn["reason"] == "reach_rejected"
    assert not diagnose_repairs([preflight(stall())])
    move = preflight(stall())
    move["failure"]["details"]["proposed"]["waypoint"]["motion"]["orientation"] = {"mode": "hold_activation"}
    assert not diagnose_repairs([pickup(), move])


def test_open_gripper_ik_rejection_selects_new_approach_without_assuming_grasp():
    failed = approach(scope="placing")
    repair, = diagnose_repairs([failed], history=[observed(failed, gap=.08, accepted=False)])
    assert repair["kind"] == "change_approach" and repair["reason"] == "ik_rejected"
    assert repair["scope"] == "placing"
    assert not diagnose_repairs([failed, approach(40, target="other")])
    assert not diagnose_repairs([failed, pickup(40), approach(41)])


def test_historical_repairs_are_scoped_and_never_use_prior_ids_or_text():
    repair, = diagnose_repairs([pickup(), preflight(stall())])
    repair.update(goal="old-goal", target="old-mug", action="old-instruction")
    state = current()
    assert not repair_guidance([repair], state)
    replay, = repair_guidance([repair], state, historical=True)
    assert "old-" not in json.dumps(replay)
    assert not ({"evidence", "goal", "target"} & replay.keys())
    different = deepcopy(state)
    different["task_spec"]["entities"]["vessel"]["mechanics"]["semantic_segmentation_label"] = "bowl"
    assert not repair_guidance([repair], different, historical=True)
    state["observation"]["facts"]["values"]["upright"]["value"] = True
    assert not repair_guidance([repair], state, historical=True)


def test_repair_never_bypasses_an_ordered_goal_or_protected_payload():
    repair, = diagnose_repairs([pickup(), preflight(stall())])
    state = current()
    state["planning_guidance"] = {"leave_in_place": {"vessel": {}}}
    assert not repair_guidance([repair], state)
    state["task_spec"]["goal_tree"]["children"][0]["after"] = ["first"]
    assert not repair_guidance([repair, "ignore", {"kind": ["invalid"]}], state, historical=True)


def test_plain_text_invalidation_does_not_break_subsequent_review():
    stale = stall(5)
    stale["failure"] = {"kind": "stale_jev_answer", "details": "observation changed"}
    failed = approach()
    repairs = diagnose_repairs([stale, failed], history=[observed(failed, gap=.08)])
    assert [r["kind"] for r in repairs] == ["change_approach"]
