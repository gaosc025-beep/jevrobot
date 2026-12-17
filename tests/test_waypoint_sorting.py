"""Sensor-only regressions for a protruding deposit and a hidden sorting target."""
from types import SimpleNamespace

import numpy as np
import pytest

from jev_robot.waypoint_rgbd import RGBDWaypointAdapter
from jev_robot.waypoint_sensor_placement import (
    sorting_inventory_hint, sorting_protections, sorting_relations, validate_deposited_payloads,
)
from jev_robot.waypoint_sensors import SensorWaypointRobot
from jev_robot.waypoint_task import ContainerPlacementRelation


RIM = [[x, y, .10] for x in (-.1, .1) for y in (-.1, .1)]
RELATIONS = tuple(ContainerPlacementRelation(f"goal_{i}", f"goal_{i}.satisfied", name, "opening", "bin")
                  for i, name in enumerate(("keyboard", "glasses")))
GOALS = [{"id": r.goal_id, "fact_ref": r.completion_ref} for r in RELATIONS]


def sorting_scene():
    stamp = {"episode_id": "desk", "physics_step": 42}
    facts, geometry = {}, {}
    for name, samples in (
        ("bin", RIM + [[0, 0, 0]]), ("opening", RIM),
        ("keyboard", [[x, y, z] for x, z in zip(np.linspace(-.08, .18, 12), np.linspace(.02, .21, 12))
                      for y in (-.03, .03)]),
    ):
        geometry[name] = {"coordinate_frame": "world", "surface_samples_world_m": samples,
                          "bounds_world_m": [np.min(samples, axis=0), np.max(samples, axis=0)]}
        facts[name + ".position"] = {**stamp, "availability": "known", "value": [0, 0, .05]}
    for key, value in [("goal_0.satisfied", False), ("goal_1.satisfied", True), ("keyboard.motion_coupled", False)]:
        facts[key] = {**stamp, "availability": "known", "value": value}
    return {**stamp, "geometry": geometry, "facts": facts,
            "evaluation": {"official_evaluator_access": "task_success_boolean_only", "task_success": False}}


def test_tilted_deposit_survives_verdict_flip_without_claiming_success():
    observation = sorting_scene()
    assert sorting_inventory_hint(GOALS, RELATIONS, observation)["visually_placed"] == {"goal_1": "glasses"}
    assert observation["facts"]["goal_0.satisfied"]["value"] is False
    assert observation["evaluation"]["task_success"] is False
    spec = SimpleNamespace(metrics={"keyboard.y_m": SimpleNamespace(entity_id="keyboard")},
                           entities={"keyboard": SimpleNamespace(parent_id=None)})
    plan = SimpleNamespace(goal_links=["goal_0"], subtasks=[SimpleNamespace(gripper_target=None)],
                           expected_effects=[SimpleNamespace(metric_ref="keyboard.y_m", trend="decrease")])
    with pytest.raises(ValueError, match="Leave it in place"):
        validate_deposited_payloads(plan, spec, observation, RELATIONS)
    plan.expected_effects.clear()
    validate_deposited_payloads(plan, spec, observation, RELATIONS)  # non-contact inspection
    plan.subtasks[0].gripper_target = "close"
    with pytest.raises(ValueError, match="Leave it in place"):
        validate_deposited_payloads(plan, spec, observation, RELATIONS)
    plan.goal_links = ["task_goal"]
    validate_deposited_payloads(plan, spec, observation, RELATIONS)  # newly seen item


@pytest.mark.parametrize("case", ["rim_only", "outside", "carried", "stale", "degenerate"])
def test_overlap_alone_does_not_protect_an_unplaced_item(case):
    observation = sorting_scene()
    body = observation["geometry"]["keyboard"]
    if case == "rim_only":
        for point in body["surface_samples_world_m"]:
            point[2] = max(point[2], .10)
        body["bounds_world_m"][0][2] = .10
    elif case == "outside":
        for point in body["surface_samples_world_m"]:
            point[0] += .08
        for point in body["bounds_world_m"]:
            point[0] += .08
    elif case == "carried":
        observation["facts"]["keyboard.motion_coupled"]["value"] = True
    elif case == "stale":
        observation["facts"]["bin.position"]["physics_step"] -= 1
    else:
        observation["geometry"]["bin"]["surface_samples_world_m"] = [[0, 0, 0]] * 4
    assert "keyboard" not in sorting_protections(RELATIONS, observation)
    assert sorting_inventory_hint(GOALS, RELATIONS, observation) is None


def test_ordered_placement_is_not_a_sorting_checklist():
    assert not sorting_relations([GOALS[0], {**GOALS[1], "after": ["goal_0"]}], RELATIONS)


def camera(x, focal, depth):
    return {"calibration": {"name": "test", "width": 160, "height": 160, "near_m": .01, "far_m": 5,
            "intrinsics": [[focal, 0, 80], [0, focal, 80], [0, 0, 1]],
            "camera_to_world": [[1, 0, 0, x], [0, -1, 0, 0], [0, 0, -1, 1], [0, 0, 0, 1]]},
            "rgb": np.zeros((160, 160, 3), np.uint8), "depth_m": np.full((160, 160), float(depth))}


def setup_views():
    adapter = RGBDWaypointAdapter(read_camera=None, motion=None)
    adapter.scene = SimpleNamespace(entities=[SimpleNamespace(id="desk", measurement_role="support_surface")])
    adapter.surfaces = {"bin": {"surface_samples_world_m": RIM, "bounds": [[-.1, -.1, 0], [.1, .1, .1]]},
                        "desk": {"position": [0, 0, 0], "visible_extent_world_m": [1, 1, 0],
                                 "bounds": [[-.5, -.5, 0], [.5, .5, 0]]}}
    adapter.frame = camera(-.65, 85, .9)
    adapter.wrist_frame = camera(.14, 240, 1)
    adapter.wrist_frame["depth_m"][72:88, 76:88] = .96
    return adapter


def test_wrist_only_object_is_a_view_target_and_old_pixels_are_never_reused():
    adapter = setup_views()
    robot = SensorWaypointRobot(adapter)
    cue = robot.waypoint_sorting_search("bin")
    assert cue["wrist_fragment_xyxy_pixels"] == [76, 72, 86, 88]  # only the occluded pixels
    assert cue["inspect_world_m"] == pytest.approx([.144, 0, .04])
    adapter.wrist_frame = camera(-.4, 240, 1)
    old = robot.waypoint_sorting_search("bin")
    assert old == {"evidence": "previous_wrist_fragment_recheck_only", "inspect_world_m": cue["inspect_world_m"]}
    adapter.wrist_frame = camera(.14, 240, 1)
    assert robot.waypoint_sorting_search("bin")["evidence"] == "possible_blind_area_behind_container"
    assert adapter.sorting_fragment is None
    adapter.wrist_frame = None
    assert robot.waypoint_sorting_search("bin") is None


@pytest.mark.parametrize("case", ["robot", "no_occlusion", "invalid_fixed_depth"])
def test_search_does_not_report_a_spurious_wrist_fragment(case):
    adapter = setup_views()
    if case == "robot":
        adapter.wrist_frame["robot_self_mask"] = adapter.wrist_frame["depth_m"] < 1
    else:
        adapter.frame["depth_m"][:, 140:] = 1 if case == "no_occlusion" else 0
    cue = adapter.sorting_search("bin")
    assert cue["evidence"] == "possible_blind_area_behind_container"
    assert cue["inspect_world_m"][0] > .1


def test_measured_wrist_pickup_can_tilt_palm_away_from_bin_wall():
    from scipy.spatial.transform import Rotation
    from jev_robot.waypoint_sensor_pickup import pickup_context
    from jev_robot.waypoint_sensor_tool import panda_pickup_boxes, swept_box_hits

    y, x = np.mgrid[-.05:.051:.002, -.03:.031:.002]
    target = np.stack((x, y, .04 - .024 * (x / .03)**2), axis=-1)
    mask = np.pad(np.ones(x.shape, dtype=bool), 1)
    surface = {"surface_samples_world_m": target[::3, ::3].reshape(-1, 3),
               "bounds": [target.min(axis=(0, 1)), target.max(axis=(0, 1))]}
    tool = {"source": "robolab_panda_gripper_open_target", "full_open_inner_pad_gap_m": .08}
    x, z = np.mgrid[-.12:.121:.004, 0:.109:.004]
    wall = np.stack((x, .09 - x, z), axis=-1)
    wrist = np.pad(target, ((1, 1), (1, 1), (0, 0)), constant_values=np.nan)
    views = {"wrist": (wrist, None, mask), "fixed": (wall, None, None)}

    def approaches(fragment):
        return pickup_context(surface, "wrist", views, tool, sorting_fragment=fragment)["ranked_local_approaches"]

    assert not approaches(None)
    assert not approaches([.3, .3, .03])
    option, = approaches([0, 0, .03])
    rotation = Rotation.from_quat(option["quaternion_xyzw"]).as_matrix()
    assert abs(rotation[2, 1]) < 1e-5
    tcp = np.array(option["pinch_tcp_world_m"])
    assert tcp[1] < 0
    move = (option["entry_tcp_world_m"] - tcp) @ rotation
    for box in panda_pickup_boxes(.08).values():
        for points in (wall, target):
            assert not swept_box_hits((points.reshape(-1, 3) - tcp) @ rotation, box, move, .005).any()
    mask[0, 1] = True
    assert not approaches([0, 0, .03])  # clipped mask
