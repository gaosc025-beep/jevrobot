"""Learn from measured close and test-lift shortfalls without weakening the gripper guards."""

from copy import deepcopy

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from test_waypoint_pickup_routes import placement, routes_for
from test_waypoint_sorting_pickups import activate, choices

from jev_robot.waypoint_pickup_routes import PickupRecovery, pickup_recovery_geometry


def attempted_pickup(gap=.029):
    spec, current, state = placement()
    active = activate(routes_for(state), spec, current)
    active.pickup_target = "cup"
    active.physics_seconds["grip"] = .25
    current["sensor_capture_sha256"] = "after"
    current["facts"]["robot.gripper_command"]["value"] = "closed"
    current["facts"]["robot.gripper_aperture_m"]["value"] = gap
    return active, current, state


def test_replan_after_close_requires_known_measured_shortfall_and_executed_grip():
    active, current, _ = attempted_pickup()
    recovery = PickupRecovery()

    def check():
        recovery.interrupted_pickup(active, "jev_requested_replan", {}, current, current["geometry"])
        return recovery.guidance("after")

    active.physics_seconds["grip"] = 0.
    assert not check()
    active.physics_seconds["grip"] = .45
    gap = current["facts"]["robot.gripper_aperture_m"]
    gap["availability"] = "stale"
    assert not check()
    gap.update(availability="known", value=.05)
    assert not check()
    gap["value"] = .029
    item, = check()["rejected_on_current_capture"]
    assert item["phase"] == "close" and item["minimum_m"] == .033 and item["aperture_m"] == .029


def test_a_different_insertion_tilt_is_still_available_after_a_failed_lift():
    active, current, state = attempted_pickup()
    recovery = PickupRecovery()
    recovery.interrupted_pickup(active, "local_guard_failed", {"subtask": "lift"}, current, current["geometry"])
    guidance = state["planning_guidance"]
    guidance["pickup_recovery"] = recovery.guidance("abcdef1", current["geometry"])
    options = guidance["pickup_options"]["cup"]["ranked_local_approaches"]
    alternative = deepcopy(options[0])
    alternative["quaternion_xyzw"] = Rotation.from_euler("y", 184, degrees=True).as_quat().tolist()
    options.append(alternative)
    routes = routes_for(state)
    (_, route, _), = routes.values()
    assert route["quaternion_xyzw"] == alternative["quaternion_xyzw"]


@pytest.mark.parametrize("source", ["fixed", "wrist", "requested"])
def test_remeasured_slip_filters_equivalent_pinch_even_before_reopening(source):
    active, current, state = attempted_pickup()
    recovery = PickupRecovery()
    guidance = state["planning_guidance"]
    guidance.pop("wrist_pickup_surface")
    group = guidance["pickup_options"]["cup"]
    original, = group["ranked_local_approaches"]
    higher = deepcopy(original)
    higher["entry_tcp_world_m"][2] += .05
    higher["quaternion_xyzw"] = [1., 0., 0., 0.]  # exchange the two jaws
    higher["pinch_tcp_world_m"][0] += .004
    deeper = deepcopy(original)
    deeper["pinch_tcp_world_m"][2] -= .016
    group["ranked_local_approaches"].extend([higher, deeper])
    measured = {"target": "cup", "status": "measured", "measurement_camera": "wrist",
                "capture_sha256": "abcdef1", "pickup_planning": group,
                "geometry": {"bounds": current["geometry"]["cup"]["bounds_world_m"]}}
    if source == "wrist":
        guidance["wrist_pickup_surface"] = measured
    elif source == "requested":
        state["feedback"] = {"request": {"description": "cup"}, "surface_measurement": measured}
    initial = pickup_recovery_geometry(state)
    recovery.interrupted_pickup(active, "local_guard_failed", {"subtask": "lift"}, current, initial)
    occluded = {"cup": {"bounds_world_m": [[0., -.03, 0.], [.07, .03, .06]]}}
    assert not recovery.guidance("occluded", occluded)
    state["observation"]["sensor_capture_sha256"] = measured["capture_sha256"] = "new"
    state["observation"]["facts"]["values"]["robot.gripper_command"]["value"] = "closed"
    if source != "fixed":
        state["observation"]["geometry"] = occluded
    guidance["pickup_recovery"] = recovery.guidance("new", pickup_recovery_geometry(state))
    item, = guidance["pickup_recovery"]["failed_on_earlier_views"]
    assert item["phase"] == "lift" and item["kind"] == "pickup_aperture_below_minimum"
    routes, compact, _ = choices(state)
    assert not routes
    if source == "wrist":
        shown = compact["planning_guidance"]["wrist_pickup_surface"]["pickup_planning"]
    elif source == "requested":
        shown = compact["feedback"]["surface_measurement"]["pickup_planning"]
    else:
        shown = compact["planning_guidance"]["pickup_options"]["cup"]
    assert shown["ranked_local_approaches"] == [deeper]
    assert len(group["ranked_local_approaches"]) == 3
    key = "bounds_world_m" if source == "fixed" else "wrist_bounds_world_m"
    moved = {"cup": {key: np.array(initial["cup"][key]) + .03}}
    assert not recovery.guidance("moved", moved)
    assert not recovery.guidance("returned", initial)


@pytest.mark.parametrize("focus", ["cup", "distractor"])
def test_replanned_lift_only_counts_for_matching_target_after_verified_grip(focus):
    active, current, _ = attempted_pickup(.05)
    active.subtask_states["grip"] = "completed"
    recovery = PickupRecovery()
    recovery.interrupted_pickup(active, "jev_requested_replan", {}, current, current["geometry"])
    assert not recovery.guidance("after")
    active.revision += 1
    active.pickup_target = None
    active.plan.subtasks = [active.plan.subtasks[-1]]
    active.plan.focus_entity_ids = [focus]
    current["facts"]["robot.gripper_aperture_m"]["value"] = .016
    recovery.interrupted_pickup(active, "local_guard_failed", {"subtask": "lift"}, current, current["geometry"])
    history = recovery.guidance("after")
    if focus == "cup":
        item, = history["rejected_on_current_capture"]
        assert item["phase"] == "lift" and item["pinch_m"] == [.04, -.01, .04]
    else:
        assert history is None
