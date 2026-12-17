"""Panda mug reorientation from measured surfaces, without simulator state."""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from test_waypoint_pickup_routes import START, TOOL, placement
from test_waypoint_sorting_pickups import activate, choices

from jev_robot.waypoint_context import observation_context
from jev_robot.waypoint_rgbd import RGBDWaypointAdapter
from jev_robot.waypoint_sensor_pickup import checked_pickup_routes, pickup_context
from jev_robot.waypoint_skills import load_applicable_skills
from jev_robot.waypoint_task import Metric


def lying_mug(yaw, slope=.15):
    # Partial upper surface of an 84 mm long tapered vessel on the table.
    u = np.array([np.cos(yaw), np.sin(yaw), slope]) / np.hypot(1., slope)
    v = np.array([-np.sin(yaw), np.cos(yaw), 0.])
    w = np.cross(u, v)
    x, theta = np.mgrid[-.042:.042:43j, -1.3:1.3:36j]
    radius = .043 + x * slope
    points = ([0., 0., .043] + x[..., None] * u + (radius * np.cos(theta))[..., None] * w
              + (radius * np.sin(theta))[..., None] * v)
    return points, u


def overhead(handle):
    x, y = np.mgrid[-.075:.050:.001, -.05:.05:.001]
    disk = np.hypot(x, y) < .039
    bridge = (x < -.039) & (x > -.066) & (np.abs(y) < .006) & handle
    cloud = np.stack((x, y, np.where(disk, .081, .064)), axis=-1)
    cloud[~(disk | bridge)] = np.nan
    return cloud


def measure(points, *, camera="fixed", obstacle=None, command="open"):
    mask = np.pad(np.isfinite(points[..., 2]), 1)
    cloud = np.pad(points, ((1, 1), (1, 1), (0, 0)), constant_values=np.nan)
    visible = cloud[mask]
    surface = {"bounds": np.percentile(visible, [2, 98], axis=0).tolist(),
               "surface_samples_world_m": visible[::15].tolist()}
    a, b = np.mgrid[-.15:.151:.005, -.15:.151:.005]
    support = np.stack((a, b, np.zeros_like(a)), axis=-1).reshape(-1, 3)
    if obstacle is not None:
        support = np.vstack([support, obstacle])
    other = "wrist" if camera == "fixed" else "fixed"
    views = {camera: (cloud, None, mask), other: (support[:, None], None, None)}
    start = dict(START, gripper_command=command)
    group = pickup_context(surface, camera, views, TOOL, start, reorient_mug=True)
    group["ranked_local_approaches"] = checked_pickup_routes(
        group["ranked_local_approaches"], surface, views, TOOL, start, supports=[0.])
    return group


@pytest.mark.parametrize("yaw", [-2., -.4, 1.3, 2.7])
def test_angled_rim_route_straddles_one_wall_and_uses_the_flared_end(yaw):
    points, axis = lying_mug(yaw)
    routes = measure(points)["ranked_local_approaches"]
    assert routes
    for option in routes:
        assert option["contact"] == "mug_rim" and option["open_path_checked"]
        assert np.dot(axis, option["opening_axis_estimate_world"]) > .99
        pinch = np.array(option["pinch_tcp_world_m"])
        rotation = Rotation.from_quat(option["quaternion_xyzw"]).as_matrix()
        np.testing.assert_allclose(pinch - option["entry_tcp_world_m"], .084 * rotation[:, 2], atol=.00011)
        assert .012 < .042 - (pinch - [0., 0., .043]) @ axis < .025
        assert abs(rotation[2, 1]) > .7 and rotation[:, 2] @ axis < -.85


def test_unresolved_end_and_blocked_mouth_never_revert_to_a_sparse_body_chord():
    straight, _ = lying_mug(.6, slope=0.)
    assert not measure(straight)["ranked_local_approaches"]
    points, _ = lying_mug(.6)
    # Dense raised obstacle across the mouth in the other camera.
    x, y, z = np.mgrid[.036:.079:.003, .005:.067:.003, .035:.135:.004]
    wall = np.stack((x, y, z), axis=-1).reshape(-1, 3)
    assert not measure(points, obstacle=wall)["ranked_local_approaches"]
    assert not measure(points[:2])["ranked_local_approaches"]


def test_open_upright_rim_with_handle_is_not_an_inverted_base():
    cloud = overhead(True)
    cloud[np.linalg.norm(cloud[..., :2], axis=-1) < .033, 2] = .009
    group = measure(cloud, camera="wrist")
    assert not group["ranked_local_approaches"]
    assert "inspect_handle" not in group


def test_inverted_base_needs_a_measured_handle_and_clear_approach():
    missing = measure(overhead(False))
    assert not missing["ranked_local_approaches"]
    np.testing.assert_allclose(missing["inspect_handle"]["base_center_world_m"], [0, 0, .081], atol=.002)
    group = measure(overhead(True), camera="wrist")
    option, = group["ranked_local_approaches"]
    assert option["contact"] == "mug_handle" and .009 < option["visible_span_m"] < .014
    position = option["pinch_tcp_world_m"]
    assert position[0] < -.052 and abs(position[1]) < .002 and position[2] < .06
    for offset in ([0, .05, .01], [0, .022, .072]):
        obstacle = np.asarray(position) + offset + [[-.006, 0., 0.], [0., 0., 0.], [.006, 0., 0.]]
        assert not measure(overhead(True), camera="wrist", obstacle=obstacle)["ranked_local_approaches"]


def mug_state(group, command="hold_position"):
    spec, current, state = placement()
    spec.instruction = "Reorient the mug upright."
    spec.entities["cup"].mechanics["semantic_segmentation_label"] = "mug"
    spec.goal_tree["children"] = [
        {"id": "target", "kind": "sensor_visual_criterion", "entity_ids": ["cup"],
         "criterion": "The mug stands upright.", "fact_ref": "target.satisfied", "after": []}
    ]
    for name, value in (("cup.visible", True), ("target.satisfied", False)):
        spec.metrics[name] = Metric(entity_id="cup", unit="1", source="camera", kind="bool")
        current["facts"][name] = dict(current["facts"]["safety.clear"], value=value)
    current["facts"]["robot.gripper_command"]["value"] = command
    current["task_spec_hash"] = spec.fingerprint
    state.update(task_spec=spec.model_dump(), task_spec_hash=spec.fingerprint,
                 observation=observation_context(current, spec), planning_guidance={"pickup_options": {"cup": group}})
    return spec, current, state


@pytest.mark.parametrize("kind", ["mug_handle", "mug_rim"])
def test_pickup_choice_confirms_open_then_guards_thin_grasp_through_lift(kind):
    target = overhead(True) if kind == "mug_handle" else lying_mug(1.)[0]
    spec, current, state = mug_state(measure(target, command="hold_position"))
    routes, _, schema = choices(state)
    assert "mug_reorientation" in {item["id"] for item in load_applicable_skills(state, sensor_mode=True)}
    identifier = next(iter(routes))
    name, route, _ = routes[identifier]
    assert name == "cup" and route["contact"] == kind and route["goal"] == "target"
    assert schema["$defs"]["GripperSubtask"]["properties"]["gripper_target"]["enum"] == ["open"]
    active = activate({identifier: routes[identifier]}, spec, current)
    opening, align, descend, grip, lift = active.plan.subtasks
    assert opening.gripper_target == "open" and align.mode == "pose" and descend.mode == "translate"
    assert grip.done_hold_seconds == .2 and lift.axes == ["z"]
    minimum, maximum = route["held_gap_m"]
    assert 0. < minimum <= .007 < .02 <= maximum < .03
    for guards in (grip.done_when.conditions, lift.maintain, active.plan.completion.test.conditions):
        assert [(test.op, test.value) for test in guards if test.kind == "metric_compare"] == [
            ("ge", minimum), ("le", maximum)]


@pytest.mark.parametrize("case", ["satisfied", "ordered", "narrow", "closed", "different_task", "missing_id"])
def test_reorientation_never_bypasses_task_order_or_gripper_state(case):
    _, _, state = mug_state(measure(overhead(True)))
    facts = state["observation"]["facts"]["values"]
    goal = state["task_spec"]["goal_tree"]["children"][0]
    if case == "satisfied":
        facts["target.satisfied"]["value"] = True
    if case == "ordered":
        goal["after"] = ["previous"]
    if case == "narrow":
        facts["robot.gripper_aperture_m"]["value"] = .058
    if case == "closed":
        facts["robot.gripper_command"]["value"] = "closed"
    if case == "different_task":
        goal["criterion"] = "The mug is on the scale."
    if case == "missing_id":
        del goal["id"]
    assert not choices(state)[0]


def test_wrist_semantic_mask_may_extend_past_projected_base_but_must_match_depth():
    spec, _, _ = mug_state({})
    adapter = RGBDWaypointAdapter(read_camera=None, motion=None)
    adapter.spec = spec
    adapter.frame_digest = "tick"
    adapter.wrist_frame = {
        "rgb": np.zeros((64, 64, 3), np.uint8), "depth_m": np.ones((64, 64)),
        "calibration": {"name": "wrist", "width": 64, "height": 64, "near_m": .01, "far_m": 2.,
                        "intrinsics": [[100, 0, 32], [0, 100, 32], [0, 0, 1]],
                        "camera_to_world": np.eye(4).tolist()}}
    base = np.zeros((64, 64), bool)
    base[24:40, 24:40] = True
    full = base.copy()
    full[30:34, 18:24] = True
    other = np.roll(full, 22, axis=0)
    adapter.tracker.cloud = adapter._pickup_cloud("wrist", adapter.wrist_frame)
    adapter.tracker.masks["cup"] = base
    adapter.surfaces["cup"] = {"bounds": [[-.1, -.1, 1.], [.1, .1, 1.]]}
    adapter.skills = SimpleNamespace(segment_object_text=lambda *_: {"instances": [{"mask": other}, {"mask": full}]})
    result = adapter.measure_wrist_pickup("cup", "tick")
    assert result["geometry"]["mask_pixels"] == full.sum()
    adapter.skills = SimpleNamespace(segment_object_text=lambda *_: {"instances": [{"mask": other}]},
                                     segment_object=lambda *_: {"instances": [{"mask": base}]})
    assert adapter.measure_wrist_pickup("cup", "tick")["geometry"]["mask_pixels"] == base.sum()


def test_completed_pickup_keeps_the_aperture_limits_for_turning():
    spec, current, state = mug_state(measure(overhead(True)))
    routes, _, _ = choices(state)
    active = activate(routes, spec, current)
    state["waypoint_attempts"] = [{"id": "wp_0001", "status": "completed", "plan": active.plan.model_dump()}]
    state["observation"]["facts"]["values"]["robot.gripper_command"]["value"] = "closed"
    state["observation"]["facts"]["values"]["robot.gripper_aperture_m"]["value"] = .012
    new, compact, _ = choices(state)
    assert not new
    assert compact["waypoint_attempts"][0]["held_gap_m"] == next(iter(routes.values()))[1]["held_gap_m"]


def test_mixed_goals_allow_independent_gripper_actions():
    _, _, state = mug_state(measure(overhead(True)))
    state["task_spec"]["goal_tree"]["children"].append(
        {"id": "other", "kind": "sensor_visual_criterion", "entity_ids": ["distractor"],
         "criterion": "The book is closed.", "fact_ref": "other.satisfied", "after": []})
    routes, _, schema = choices(state)
    assert routes
    assert "close" in schema["$defs"]["GripperSubtask"]["properties"]["gripper_target"]["enum"]


def test_explicit_wrist_description_needs_a_unique_spatial_match(monkeypatch):
    spec, _, _ = mug_state({})
    adapter = RGBDWaypointAdapter(read_camera=None, motion=None)
    adapter.spec = spec
    adapter.frame_digest = "tick"
    adapter.wrist_frame = {
        "rgb": np.zeros((64, 64, 3), np.uint8), "depth_m": np.ones((64, 64)),
        "calibration": {"name": "wrist", "width": 64, "height": 64, "near_m": .01, "far_m": 2.,
                        "intrinsics": [[100, 0, 32], [0, 100, 32], [0, 0, 1]],
                        "camera_to_world": np.eye(4).tolist()}}
    mask = np.zeros((64, 64), bool)
    mask[22:42, 22:42] = True
    adapter.surfaces["cup"] = {"bounds": [[-.1, -.1, 1.], [.1, .1, 1.]]}
    adapter.skills = SimpleNamespace(segment_object=lambda *_: {"instances": [{"mask": mask}]})
    request = SimpleNamespace(camera="wrist", box_xyxy_pixels=[22, 22, 42, 42], description="cup, red mug")
    monkeypatch.setattr("jev_robot.waypoint_rgbd.pickup_context", lambda *args, **kwargs: kwargs)
    assert adapter.measure_surface(request, "tick")["pickup_planning"]["reorient_mug"]
    adapter.surfaces["distractor"] = adapter.surfaces["cup"]
    assert not adapter.measure_surface(request, "tick")["pickup_planning"]["reorient_mug"]
