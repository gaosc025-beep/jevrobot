"""Regression probes from failed mug descents and regrasp, using only sensor data."""

import json
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from test_waypoint_mug_pickup import mug_state

from cap_policy import PACKAGE_ROOT
from cap_policy.robotics.kinematics import PandaKinematics
from jev_robot.embodied_motion import MotionRejected
from jev_robot.waypoint_joint_reach import check_mug_reach, mug_path_conflict
from jev_robot.waypoint_sensor_motion import EncoderPoseIK, SensorJointMotion
from jev_robot.waypoint_task import Entity


TABLE = {"position": [.5, 0., .05], "bounds_world_m": [[.23, -.42, .031], [.9, .51, .05]]}


def pose(point, quaternion):
    return {"position": point, "orientation": Rotation.from_quat(quaternion).as_matrix().tolist(),
            "position_basis": np.eye(3).tolist(), "position_mask": [True] * 3, "orientation_constrained": True}


def fixture(joints, poses):
    # Use the installed Panda chain with RoboLab's fixed base and grasp TCP.
    calibration = json.loads((PACKAGE_ROOT / "assets/panda_kinematics.json").read_bytes())
    calibration["base_position"] = [0., 0., 0.]
    calibration["tool_chain"] = [{"position": [0., 0., .107 + .1034],
                                  "quaternion_wxyz": [np.cos(np.pi / 8), 0., 0., -np.sin(np.pi / 8)]}]
    kinematics = PandaKinematics(calibration)
    encoders = SimpleNamespace(_kinematics=kinematics, stop_event=Event())
    motion = SensorJointMotion.__new__(SensorJointMotion)
    motion.driver = SimpleNamespace(ik=EncoderPoseIK(encoders, None, robosuite_tool=False))
    position, rotation = kinematics.forward(joints)
    motion.get_robot_state = lambda: {"joint_positions": joints, "eef_position": position.tolist(),
                                     "eef_quaternion_xyzw": Rotation.from_matrix(rotation).as_quat().tolist()}
    active = SimpleNamespace(start_pose={"position": position.tolist(), "orientation": rotation.tolist()},
                             poses=poses, plan=SimpleNamespace(goal_links=["target"], focus_entity_ids=["cup"]))
    spec, current, _ = mug_state({})
    spec.entities["table"] = Entity(id="table", kind="region", interactive=False,
                                    mechanics={"measurement_role": "support_surface"})
    current["geometry"]["table"] = TABLE
    return SimpleNamespace(preview_waypoint_path=motion.preview_path), active, spec, current


@pytest.mark.parametrize("joints,poses,wrist_z", [
    ([2.587172, -.535857, -2.648030, -2.638826, 1.894595, .351361, 1.612226],
     [pose([.455, .015, z], [.019965, .060117, .828905, .555791]) for z in (.3956, .285)], .07629),
    ([.661022, .663811, -.975823, -1.799704, .816587, .764264, .940104],
     [pose([.422, .065, z], [-.528287, .192025, .778911, .278093]) for z in (.282924, .159)], .08156),
])
def test_ik_solution_can_still_lower_wrist_into_measured_table(joints, poses, wrist_z):
    robot, active, spec, current = fixture(joints, poses)
    assert robot.preview_waypoint_path(poses)["checked_ik_samples"] > 0
    with pytest.raises(MotionRejected) as exc:
        check_mug_reach(robot, active, spec, current)
    detail = exc.value.details
    assert detail["kind"] == "mug_joint_reach" and detail["reason"] == "wrist_support_clearance"
    assert detail["target"] == "cup" and detail["support"] == "table" and detail["pose_index"] == 1
    assert detail["wrist_center_z_m"] == pytest.approx(wrist_z, abs=.0001)
    assert detail["no_motion_applied"] and not detail["physics_advanced"]
    # Without a current support measurement, no table height can be assumed.
    current["geometry"].pop("table")
    check_mug_reach(robot, active, spec, current)


def test_regrasp_alignment_exhausts_joint_four_from_actual_encoder_posture():
    robot, active, spec, current = fixture(
        [.452840, -.757553, -.372209, -2.780556, -.282636, 2.040723, 1.790895],
        [pose([.29, .044, .24], [.709884, .331032, .262734, .56343])])
    with pytest.raises(MotionRejected) as exc:
        check_mug_reach(robot, active, spec, current)
    detail = exc.value.details
    assert detail["reason"] == "bounded_ik" and 3 in detail["joint_limits_nearby"]
    assert detail["pose_index"] == 0 and detail["no_motion_applied"]
    assert detail["joint_positions_rad"][3] == pytest.approx(-3.0718, abs=.001)


def test_partial_handle_turn_is_reachable_and_clear_of_support():
    path = [pose([.346705, .034044, .245], [.999997, -.001163, -.000126, -.002227]),
            pose([.346567, .034065, .243101], [.825336, 0., -.564642, 0.])]
    args = fixture([2.342686, .415835, -2.106678, -2.848595, .652046, 2.523848, .427371], path)
    assert check_mug_reach(*args) is None


def test_only_the_constrained_pose_components_and_observed_support_apply():
    start = pose([.45, .05, .32], [0, 0, 0, 1])
    turn = pose([.45, .05, .12], [1, 0, 0, 0])
    turn["position_mask"][2] = False
    turn["orientation_constrained"] = False
    assert mug_path_conflict(None, [turn], start=start, supports=[("table", TABLE)]) is None
    turn["position_mask"][2] = True
    assert mug_path_conflict(None, [turn], start=start, supports=[("table", TABLE)]) is not None
    other = {"position": [.1, 0, .05], "bounds_world_m": [[0, 0, 0], [.2, .2, .05]]}
    assert mug_path_conflict(None, [turn], start=start, supports=[("other", other)]) is None


def test_turn_can_violate_wrist_clearance_between_two_clear_endpoints():
    point = [.5, .05, .27]
    start, end = [pose(point, Rotation.from_euler("x", degrees, degrees=True).as_quat())
                  for degrees in (-65., 65.)]
    for endpoint in (start, end):
        assert mug_path_conflict(None, [endpoint], start=endpoint, supports=[("table", TABLE)]) is None
    conflict = mug_path_conflict(None, [end], start=start, supports=[("table", TABLE)])
    assert conflict["segment_fraction"] == pytest.approx(.5, abs=.01)
    # A newly measured contact cannot forbid a withdrawal to safety.
    leave = pose([.5, .05, .34], [0, 0, 0, 1])
    contact = pose(point, [0, 0, 0, 1])
    assert mug_path_conflict(None, [leave], start=contact, supports=[("table", TABLE)]) is None


def test_unrelated_tasks_and_empty_motion_never_invoke_preview():
    robot, active, spec, current = fixture([0.] * 7, [pose([.5, .05, .25], [1, 0, 0, 0])])
    preview = robot.preview_waypoint_path = Mock(side_effect=AssertionError)
    active.plan.goal_links = ["other"]
    check_mug_reach(robot, active, spec, current)
    active.plan.goal_links = ["target"]
    spec.source = "privileged_simulator_state"
    check_mug_reach(robot, active, spec, current)
    spec.source = "robot_sensors/test"
    spec.tool = {"geometry": {"source": "other"}}
    check_mug_reach(robot, active, spec, current)
    assert mug_path_conflict(preview, []) is None
    preview.assert_not_called()


def test_preserve_unrelated_motion_rejection():
    reject = MotionRejected("bad sensor", details={"kind": "sensor_error"})
    with pytest.raises(MotionRejected) as failure:
        mug_path_conflict(Mock(side_effect=reject), [pose([.5, .05, .25], [1, 0, 0, 0])])
    assert failure.value is reject
