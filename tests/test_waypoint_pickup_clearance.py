"""Measured Panda pickups with unlabelled obstacles in either RGB-D view."""
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from jev_robot.embodied_motion import MotionRejected
from jev_robot.waypoint_controller import admit_sensor_pickup
from jev_robot.waypoint_rgbd import RGBDWaypointAdapter
from jev_robot.waypoint_sensor_pickup import (
    TEST_LIFT_M, _withdrawal, checked_pickup_routes, pickup_context, pickup_obstacles,
)
from jev_robot.waypoint_sensor_tool import (
    PickupSegment, _pickup_sweep, panda_pickup_boxes, panda_pickup_self_mask, pickup_segments,
    robolab_pickup_conflict, swept_box_hits,
)

TOOL = {"source": "robolab_panda_gripper_open_target", "full_open_inner_pad_gap_m": .08}
DOWN = np.diag([1., -1., -1.])


def wrist_options(target, obstacle, *, plane=None):
    mask = np.pad(np.ones(target.shape[:2], bool), 1)
    padded = np.pad(target, ((1, 1), (1, 1), (0, 0)), constant_values=np.nan)
    surface = {"surface_samples_world_m": target[::3, ::3].reshape(-1, 3),
               "bounds": [target.min(axis=(0, 1)), target.max(axis=(0, 1))],
               "surface_planes": [plane] if plane else []}
    views = {"fixed": (obstacle, None, None), "wrist": (padded, None, mask)}
    return pickup_context(surface, "wrist", views, TOOL, measured_outline=True)["ranked_local_approaches"]


def test_tilted_wide_face_keeps_jaw_axis_while_palm_clears_neighbor():
    # A 70 mm wide inclined face leaves just 5 mm on either side at full opening.
    x, y = np.mgrid[-.065:.066:.002, -.035:.036:.002]
    origin = np.array([0., 0., .06])
    basis = Rotation.from_euler("x", 20, degrees=True).as_matrix() @ DOWN
    normal = -basis[:, 2]
    target = np.stack([x, y, 0*x], axis=-1) @ basis.T + origin
    plane = {"point_world_m": origin, "normal_world": normal}
    tcp = origin - .005 * normal
    a, b = np.mgrid[-.012:.013:.003, -.012:.013:.003]
    obstacle = np.stack([a, .090 + b, 0*a - .095], axis=-1) @ basis.T + tcp
    points = obstacle.reshape(-1, 3)
    assert _pickup_sweep(points, tcp + normal*.08, tcp, basis, basis, .08)["part"] == "palm"
    options = wrist_options(target, obstacle, plane=plane)
    assert options
    for option in options:
        assert option["approach"] == "along_tool_axis"
        assert option["visible_span_m"] == pytest.approx(.07)
        rotation = Rotation.from_quat(option["quaternion_xyzw"]).as_matrix()
        assert abs(rotation[:, 1] @ basis[:, 1]) > .999
        start = np.array(option["entry_tcp_world_m"])
        end = np.array(option["pinch_tcp_world_m"])
        assert np.allclose(end - start, .08 * rotation[:, 2], atol=.0001)
        assert _pickup_sweep(points, start, end, rotation, rotation, .08) is None
        assert _pickup_sweep(points, end, end + [0, 0, .06], rotation, rotation, .08) is None
    assert not wrist_options(target, target + [0, 0, .04], plane=plane)


def test_low_pinch_on_rounded_end_and_withdrawal_before_vertical_lift():
    x, y = np.mgrid[-.03:.031:.002, -.05:.051:.002]
    dome = np.stack([x, y, .04 - .024*(x/.03)**2], axis=-1)
    x, z = np.mgrid[-.12:.121:.004, 0:.109:.004]
    wall = np.stack((x, .07 - x + .04*(z < .07), z), axis=-1)
    x, y = np.mgrid[-.12:.121:.004, -.12:.121:.004]
    floor = np.stack((x, y, .003 + 0*x), axis=-1)
    option, = wrist_options(dome, np.concatenate((wall, floor), axis=1))
    entry, tcp, exit_point = (np.array(option[key]) for key in (
        "entry_tcp_world_m", "pinch_tcp_world_m", "low_exit_tcp_world_m"))
    rotation = Rotation.from_quat(option["quaternion_xyzw"]).as_matrix()
    assert .016 < tcp[2] < .022 and tcp[1] < 0.
    assert np.all(exit_point[:2] < tcp[:2]) and exit_point[2] == tcp[2]
    assert np.allclose(entry[:2], tcp[:2])
    assert abs(rotation[2, 1]) < 1e-5
    for box in panda_pickup_boxes(.08).values():
        local = (wall.reshape(-1, 3) - tcp) @ rotation
        assert not swept_box_hits(local, box, (entry - tcp) @ rotation, .005).any()
        low_corner = np.where(rotation[2] < 0, box[1], box[0])
        assert (tcp + rotation @ low_corner)[2] >= .003 + .0019


def test_self_mask_preserves_obstacles_in_the_gap_and_outside_the_fingers():
    tcp = np.array([.3, -.1, .2])
    rotation = Rotation.from_euler("z", 37, degrees=True).as_matrix() @ DOWN
    local = np.array([[[0., .045, 0.], [0., -.042, -.01], [0., 0., -.08], [0., .03, -.15],
                       [0., .015, -.012], [0., .075, 0.], [0., 0., .018], [np.nan, 0., 0.]]])
    state = dict(eef_position=tcp, eef_quaternion_xyzw=Rotation.from_matrix(rotation).as_quat(),
                 gripper_positions=[.04, .04], joint_positions=[0.]*7)
    result = panda_pickup_self_mask(tcp + local @ rotation.T, state)
    assert result.tolist() == [[True, True, True, True, False, False, False, False]]


def test_target_mask_matching_uses_depth_and_preserves_other_points_within_bounds():
    surface = {"bounds": [[-.03, -.03, .01], [.03, .03, .04]]}
    target = np.array([[[0., 0., .035], [0., 0., .10]]])
    other = np.array([[[0., 0., .034], [0., 0., .022], [.025, .01, .03]]])
    views = {"wrist": (target, None, np.ones((1, 2), bool)), "fixed": (other, None, None)}
    cloud = dict(pickup_obstacles(views, surface, [-1.]*3, [1.]*3))
    assert np.array_equal(cloud["fixed"], other[0, 1:])
    assert np.array_equal(cloud["wrist"], target[0, 1:])


def approach(start, entry, pinch):
    def pose(value):
        return dict(position=value, position_basis=np.eye(3), position_mask=[True]*3,
                    orientation_constrained=True, orientation=DOWN)

    plan = SimpleNamespace(goal_links=["deposit"], focus_entity_ids=["item"], subtasks=[
        SimpleNamespace(gripper_target="open"),
        SimpleNamespace(gripper_target=None, end_pose_index=1),
        SimpleNamespace(gripper_target="close"),
        SimpleNamespace(gripper_target=None, end_pose_index=2)])
    return SimpleNamespace(plan=plan, start_pose=dict(position=start, orientation=DOWN),
                           poses=[pose(entry), pose(pinch), pose([.1, .1, .25])])


def pickup_robot(points):
    adapter = RGBDWaypointAdapter(read_camera=None, motion=None)
    adapter.spec = SimpleNamespace(tool={"geometry": TOOL}, entities={"item": None, "other": None})
    adapter.placement_relations = {"deposit": SimpleNamespace(goal_id="deposit", payload="item")}
    adapter.capture_robot_state = {"gripper_positions": [0., 0.]}
    adapter.frame_digest = "now"
    adapter.frame = {}
    adapter.tracker.cloud = points
    adapter.surfaces = {"item": {"bounds": [[-.06, -.02, .015], [.06, .02, .07]]},
                        "table": {"position": [0., 0., .003]}}
    adapter.scene = SimpleNamespace(entities=[SimpleNamespace(id="table", measurement_role="support_surface")])
    return adapter


@pytest.mark.parametrize("transit", [True, False])
def test_admission_checks_sideways_transit_and_below_target_top(transit):
    active = approach([.24, 0., .14], [0., 0., .14], [0., 0., .02])
    x, z = (.12, .15) if transit else (0., .012)
    points = np.array([[[x + dx, .05, z + dz] for dx in [-.006, 0., .006]] for dz in [0., .006]])
    adapter = pickup_robot(points)
    # A measurement for the previous objective must not hide the obstruction.
    previous = dict(target="other", status="measured", measurement_camera="wrist",
                    capture_sha256="now", geometry={"bounds": [[-.5, -.5, .3], [.5, .5, .4]]})
    state = {"planning_guidance": {"wrist_pickup_surface": previous}}
    segments = list(pickup_segments(active, 0., .08))
    assert [segment.gap for segment in segments] == [.08, .08]
    with pytest.raises(MotionRejected) as exc:
        admit_sensor_pickup(adapter, active, adapter.spec, state, "now")
    detail = exc.value.details
    assert detail["pose_index"] == (0 if transit else 1)
    assert detail["part"] == "finger_minus_y"
    assert detail["kind"] == "pickup_descent_conflict" and not detail["physics_advanced"]
    assert set(detail["view_hits"]) == {"fixed"}
    points[:, :, 2] = .003
    admit_sensor_pickup(adapter, active, adapter.spec, state, "now")


def test_standalone_box_masks_only_its_own_capture_and_checks_other_camera():
    active = approach([0., 0., .2], [0., 0., .12], [0., 0., .03])
    active.plan.goal_links = ["root"]
    active.plan.focus_entity_ids = []
    points = np.array([[[dx, .05, z] for dx in [-.006, 0., .006]] for z in [.033, .040]])
    adapter = pickup_robot(points)
    adapter.wrist_frame = {}
    adapter.wrist_cloud = points.copy()
    adapter.pickup_surface_masks["wrist", (0, 0, 3, 2)] = np.ones((2, 3), bool)
    measurement = dict(status="measured", measurement_camera="wrist", capture_sha256="now",
        geometry={"bounds": [[-.01, -.05, .02], [.01, .05, .045]], "mask_box_xyxy_pixels": [0, 0, 3, 2]})
    state = {"planning_guidance": {}, "feedback": {
        "surface_measurement": measurement, "request": {"description": "unregistered object"}}}
    admit_sensor_pickup(adapter, active, adapter.spec, state, "now")
    # Same pixels, different depth. The other view still observes a blocker.
    points[:, :, 2] += .025
    with pytest.raises(MotionRejected) as exc:
        admit_sensor_pickup(adapter, active, adapter.spec, state, "now")
    assert set(exc.value.details["view_hits"]) == {"fixed"}
    assert adapter.pickup_descent_conflict(active, {**measurement, "capture_sha256": "old"}) is None


def test_top_only_target_does_not_hide_lower_obstacle_without_registered_support():
    active = approach([0., 0., .18], [0., 0., .12], [0., 0., .02])
    adapter = pickup_robot(np.array([[[x, .05, .014] for x in (-.005, 0., .005)]]))
    adapter.scene = None
    adapter.surfaces["item"]["bounds"][0][2] = .05
    assert adapter.pickup_descent_conflict(active)["part"] == "finger_minus_y"


def test_vertical_escape_can_leave_an_initial_contact_but_not_sweep_sideways():
    # Start in contact and keep nominal XY to the precision used in planner replies.
    active = approach([.30001, 0., .02], [.30, 0., .2], [0., 0., .02])
    adapter = pickup_robot(np.array([[[x, .05, .032] for x in (.295, .30, .305)]]))
    assert adapter.pickup_descent_conflict(active) is None
    active.poses[0]["position"][0] = .15
    assert adapter.pickup_descent_conflict(active)["pose_index"] == 0


def test_motor_channel_hold_cannot_cut_through_a_neighbor_on_a_clear_diagonal():
    from jev_robot.waypoint_controller import pickup_motion_conflict

    # Nominally the hand gains height as it moves. A held Z channel leaves
    # the palm low enough to hit an object between the same X endpoints.
    active = approach([.30, 0., .025], [0., 0., .22], [0., 0., .03])
    active.cursor = 0
    points = np.array([[[x, .085, z] for x in [.143, .15, .157]] for z in [.09, .098]])
    adapter = pickup_robot(points)
    admit_sensor_pickup(adapter, active, adapter.spec, {"planning_guidance": {}}, "now")
    stamp = {"physics_step": 0, "episode_id": "sample"}
    observation = {**stamp, "facts": {name: dict(stamp, availability="known", value=value)
        for name, value in [("robot.tcp_position", active.start_pose["position"]),
                            ("robot.tcp_orientation", [1., 0., 0., 0.]), ("robot.gripper_aperture_m", .08)]}}
    motion = SimpleNamespace(gripper=None, trajectory_seconds=1., orientation=DOWN, target=[0., 0., .22])
    assert pickup_motion_conflict(active, motion, observation) is None
    motion.target[2] = .025
    hit = pickup_motion_conflict(active, motion, observation)
    assert hit["part"] == "palm" and hit["pose_index"] == 0
    # After close the pre-grasp scene no longer describes the moving payload.
    motion.gripper = "close"
    assert pickup_motion_conflict(active, motion, observation) is None
    assert active.pickup_obstacles is None


def test_detour_is_offered_only_when_it_clears_the_rest_of_the_pickup():
    active = approach([.30, 0., .25], [0., 0., .08], [0., 0., .02])
    outer = np.array([[[x, .05, z] for x in [.145, .15, .155]] for z in [.17, .18]])
    adapter = pickup_robot(outer)
    hit = adapter.pickup_descent_conflict(active)
    via = hit["suggested_transit_before_entry"]
    assert via["tcp_world_m"] == [0., 0., .25]
    assert np.allclose(Rotation.from_quat(via["quaternion_xyzw"]).as_matrix(), DOWN)
    assert len(active.poses) == 3
    inner = outer - [.15, 0., .14]
    adapter.tracker.cloud = np.concatenate([outer, inner], axis=0)
    assert "suggested_transit_before_entry" not in adapter.pickup_descent_conflict(active)


def test_blocked_low_withdrawal_does_not_offer_a_plain_lift():
    x, y = np.mgrid[-.03:.031:.002, -.05:.051:.002]
    dome = np.stack([x, y, .04 - .024*(x/.03)**2], axis=-1)
    x, z = np.mgrid[-.12:.121:.004, 0:.109:.004]
    rim = np.stack((x, .07 - x + .04*(z < .07), z), axis=-1)
    x, y = np.mgrid[-.12:.121:.004, -.12:.121:.004]
    floor = np.stack((x, y, .003 + 0*x), axis=-1)
    blocker = np.stack((x[:, :3]*.03 - .035, y[:, :3]*.02 - .063, .021 + 0*x[:, :3]), axis=-1)
    assert not wrist_options(dome, np.concatenate((rim, floor, blocker), axis=1))


def test_disconnected_neighbors_on_opposite_sides_are_not_one_trapping_rim():
    x, y = np.mgrid[-.08:.081:.002, -.017:.018:.002]
    face = np.stack((x, y, .022 + 0*x), axis=-1).reshape(-1, 3)
    x, y = np.mgrid[-.02:.021:.005, .07:.081:.005]
    cup = np.stack((x, y), axis=-1).reshape(-1, 2)
    tray = np.array([[.10, y] for y in (-.015, -.01, -.005, 0.)])
    nearby = np.vstack((cup, tray))
    cloud = np.column_stack((nearby, np.full(len(nearby), .06)))
    move = _withdrawal(face, nearby, np.array([0., 0., .02]), .003, cloud)
    assert np.allclose(move, 0.)


def long_face_scene(inclined=False, overhead=False):
    x, y = np.mgrid[-.080:.081:.002, -.017:.018:.002]
    z = .024 + 0*x
    if inclined:
        y *= 1.9
        z = .05 - .37*x - .30*y
    face = np.stack((x, y, z), axis=-1)
    mask = np.pad(np.ones(x.shape, bool), 1)
    wrist = np.pad(face, ((1, 1), (1, 1), (0, 0)), constant_values=np.nan)
    shape = {"bounds": [face.min(axis=(0, 1)).tolist(), face.max(axis=(0, 1)).tolist()]}
    if inclined:
        normal = np.array([.37, .3, 1.])
        shape["surface_planes"] = [{"normal_world": normal / np.linalg.norm(normal),
                                    "point_world_m": [0., 0., .05]}]
    x, y = np.mgrid[-.135:.136:.003, -.135:.136:.003]
    table = np.stack((x, y, .003 + 0*x), axis=-1)
    x, z = np.mgrid[-.025:.026:.002, .012:.072:.002]
    cup = np.stack((x, .075 + 0*x, z), axis=-1)
    # A large distant surface should not change the support estimate at the pickup.
    nearby = [table, cup, table + [.31, 0., .002], table + [.31, .01, .002]]
    if overhead:
        nearby.append(face + [0., 0., .03])
    points = np.concatenate([part.reshape(-1, 3) for part in nearby])
    start = {"gripper_command": "open", "gripper_positions": [.04, .04],
             "eef_position": [.25, 0., .22], "eef_quaternion_xyzw": [1., 0., 0., 0.]}
    views = {"fixed": (wrist, None, mask), "wrist": (points[:, None, :], None, None)}
    return start, shape, views


@pytest.mark.parametrize("inclined", [False, True])
def test_long_body_uses_full_mask_and_support_without_sparse_goal_samples(inclined):
    start, shape, views = long_face_scene(inclined)
    result = pickup_context(shape, "fixed", views, TOOL, start)
    routes = checked_pickup_routes(result["ranked_local_approaches"], shape, views, TOOL, start,
                                   supports=[.003])
    assert routes
    for route in routes:
        assert route["open_path_checked"] and route["test_lift_m"] == TEST_LIFT_M
        x, y, z = route["pinch_tcp_world_m"]
        assert abs(x) >= .01 and abs(y) < .01
        assert z >= .014 and z < (.05 - .37*x if inclined else .024)
        assert route["visible_span_m"] >= (.055 if inclined else .03)


def test_long_body_under_overhang_has_no_test_lift_route():
    start, shape, views = long_face_scene(overhead=True)
    options = pickup_context(shape, "fixed", views, TOOL, start)["ranked_local_approaches"]
    assert not any(option.get("test_lift_m") for option in options)


def test_known_support_separates_table_from_an_obstacle_under_the_pads():
    start, shape, views = long_face_scene()
    options = pickup_context(shape, "fixed", views, TOOL, start)["ranked_local_approaches"]
    option = options[0]
    assert not checked_pickup_routes([option], shape, views, TOOL, start)
    assert checked_pickup_routes([option], shape, views, TOOL, start, supports=[.003])
    tcp = np.array(option["pinch_tcp_world_m"])
    basis = Rotation.from_quat(option["quaternion_xyzw"]).as_matrix()
    low_object = np.array([[x, .05, .005] for x in (-.006, 0., .006)]) @ basis.T + tcp
    cloud = np.concatenate((views["wrist"][0], low_object[:, None, :]))
    views["wrist"] = cloud, None, None
    assert not checked_pickup_routes([option], shape, views, TOOL, start, supports=[.003])


def test_preflight_adds_high_crossing_if_a_small_omitted_rotation_would_clip_the_rim():
    initial = Rotation.from_rotvec([0., -.05, -1.2]).as_matrix() @ DOWN
    start = {"gripper_command": "open", "gripper_positions": [.04, .04], "eef_position": [.25, 0., .20],
             "eef_quaternion_xyzw": Rotation.from_matrix(initial).as_quat().tolist()}
    option = {"entry_tcp_world_m": [0., 0., .10], "pinch_tcp_world_m": [0., 0., .02],
              "quaternion_xyzw": [1., 0., 0., 0.], "test_lift_m": TEST_LIFT_M}
    rim = np.array([[x, -.065, .128] for x in np.arange(.09, .16, .001)])
    origin = np.asarray(start["eef_position"])
    entry = np.asarray(option["entry_tcp_world_m"])
    ideal = PickupSegment(0, origin, entry, initial, DOWN, .08)
    # The 0.05 rad Y channel is already inside the per-axis tolerance.
    commanded = ideal._replace(desired=Rotation.from_rotvec([0., 0., 1.2]).as_matrix() @ initial)
    assert robolab_pickup_conflict({"fixed": rim}, [ideal]) is None
    assert robolab_pickup_conflict({"fixed": rim}, [commanded])["part"] == "finger_plus_y"
    views = {"fixed": (rim[:, None, :], None, None)}
    surface = {"bounds": [[-.02, -.02, .01], [.02, .02, .04]]}
    route, = checked_pickup_routes([option], surface, views, TOOL, start)
    assert route["transit_tcp_world_m"] == [0., 0., .20]
    assert "transit_tcp_world_m" not in option
