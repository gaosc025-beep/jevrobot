"""Connect Waypoint hierarchy to the selected simulator observation source."""
from __future__ import annotations

from cap_policy.robotics.capabilities import PolicyRobot
from jev_robot.embodied_motion import JointMotion
from jev_robot.waypoint_observation import WaypointObservation
from jev_robot.waypoint_sensors import SENSOR_PROGRAM_PREFIX, SensorWaypointRobot, require_sensor_adapter


def policy_robot(robot, adapter, env, program):
    from jev_robot.vlm_direct import DirectRobot, PROGRAM_PREFIX

    if program.id.startswith(PROGRAM_PREFIX):
        return DirectRobot(robot, adapter, env)
    if not program.id.startswith(SENSOR_PROGRAM_PREFIX):
        return WaypointRobot(robot, adapter, env)
    # Only the official terminal bit is available on the sensor path.
    is_robolab = adapter.id == "robolab"
    completion = {
        "read_task_success": lambda: adapter.evaluate(env)["task_success"],
        # RoboLab scores the loaded scene, including when its instruction is edited.
        "official_instruction": None if is_robolab else getattr(adapter, "task", {}).get("language", ""),
        "official_task_completion_only": is_robolab,
    }
    if require_sensor_adapter() is not None:
        return SensorWaypointRobot(**completion)
    from jev_robot.waypoint_rgbd import RGBDWaypointAdapter
    from jev_robot.waypoint_sensor_motion import SensorJointMotion

    is_libero = adapter.id == "libero"
    motion = SensorJointMotion(robot, adapter, env)
    sensors = RGBDWaypointAdapter(read_camera=robot.read_camera, motion=motion,
        read_wrist=getattr(robot, "read_wrist_rgbd", None), preview_transit_ik=not is_libero,
        cameras_tied_to_control_step=True)
    return SensorWaypointRobot(sensors, relax_closed_jaw_invariants=is_libero, **completion)


class WaypointRobot(PolicyRobot):
    """Waypoint facade for the simulator-truth baseline."""

    __slots__ = ("bind_waypoint_task", "execute_waypoint_motion", "query_waypoint_observation",
                 "read_display_camera", "read_waypoint_observation", "read_waypoint_monitor_observation",
                 "set_waypoint_contact_profile")

    def __init__(self, robot, adapter, env):
        for name in PolicyRobot.__slots__:
            if hasattr(robot, name):
                setattr(self, name, getattr(robot, name))
        motion = JointMotion(robot, adapter, env)
        motion.preserve_initial_gripper = True
        motion.enforce_workspace_bounds = False
        motion.native_model_safety = adapter.id == "libero"
        if motion.native_model_safety:
            motion.driver.preserve_model_limits = True
        observer = WaypointObservation(robot, adapter, env, motion)
        self.get_robot_state = motion.get_robot_state
        self.bind_waypoint_task = observer.bind
        self.read_waypoint_observation = observer.read
        self.read_waypoint_monitor_observation = observer.read_monitor
        self.query_waypoint_observation = observer.query
        self.execute_waypoint_motion = motion.execute
        self.set_waypoint_contact_profile = observer.set_contact_profile
        self.read_display_camera = robot.read_display_camera
