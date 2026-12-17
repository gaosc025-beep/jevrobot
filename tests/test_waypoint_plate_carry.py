from types import SimpleNamespace

import pytest

from jev_robot.waypoint_plate_carry import PlateCarry


def observation(command, tcp, plate_z, step):
    metadata = {"episode_id": "episode", "physics_step": step}
    values = {
        "robot.gripper_command": command,
        "robot.gripper_aperture_m": .06 if command == "open" else .01,
        "robot.tcp_position": tcp,
        "plate.position": [0, 0, plate_z],
        "plate.z_m": plate_z,
    }
    return {**metadata, "facts": {key: {**metadata, "availability": "known", "value": value}
                                 for key, value in values.items()},
            "geometry": {"plate": {"bounds_world_m": [[-.1, -.1, .01], [.1, .1, .03]]}}}


def move(endpoint):
    return SimpleNamespace(mode="translate", motion_ref="motion", end_pose_index=endpoint)


def jaw(target):
    return SimpleNamespace(mode="gripper", gripper_target=target, end_pose_index=None)


def candidate(start, points, *subtasks):
    plan = SimpleNamespace(staged_path=True, subtasks=subtasks,
                           expected_effects=[SimpleNamespace(metric_ref="plate.z_m", trend="change")])
    return SimpleNamespace(plan=plan, frame_id="world", start_pose={"position": start},
                           poses=[{"position": point} for point in points])


def test_plate_pickup_finishes_before_carry():
    policy = PlateCarry("plate")
    spec = SimpleNamespace(metrics={"plate.z_m": SimpleNamespace(entity_id="plate")})
    hover, pinch, lift = [.09, 0, .10], [.09, 0, .02], [.09, 0, .06]
    transit, landing = [.25, 0, .06], [.25, 0, .04]
    initial = observation("open", hover, .02, 0)
    pickup = candidate(hover, [pinch, lift], move(0), jaw("close"), move(1))
    policy.check_plan(pickup, initial, spec)

    combined = candidate(hover, [pinch, lift, transit], move(0), jaw("close"), move(2))
    with pytest.raises(ValueError, match="End the pickup path with a vertical lift"):
        policy.check_plan(combined, initial, spec)

    carry = candidate(lift, [transit, landing], move(1), jaw("open"))
    at_rim = observation("open", pinch, .02, 1)
    closed = observation("closed", pinch, .02, 2)
    empty_lift = observation("closed", lift, .02, 3)
    assert not policy.record(SimpleNamespace(gripper="close"), at_rim, closed)
    assert not policy.record(SimpleNamespace(gripper=None), closed, empty_lift)
    with pytest.raises(ValueError, match="End plate pickup"):
        policy.check_plan(carry, empty_lift, spec)

    lifted = observation("closed", lift, .06, 4)
    assert policy.record(SimpleNamespace(gripper=None), closed, lifted)
    policy.check_plan(carry, lifted, spec)
