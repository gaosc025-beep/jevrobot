"""Sensor-only bootstrap teacher; no simulator handles or evaluator inputs."""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from cap_policy.robotics.perception import unproject_depth


def locate_blue_bin(frame):
    rgb, depth = frame['rgb'], frame['depth_m']
    rgb = rgb.astype(float)
    mask = (rgb[:, :, 2] > 65) & (rgb[:, :, 2] > 1.6 * rgb[:, :, 0]) & (
        rgb[:, :, 2] > 1.4 * rgb[:, :, 1]) & np.isfinite(depth) & (depth > 0)
    components, count = ndimage.label(mask)
    sizes = ndimage.sum(mask, components, range(1, count + 1))
    if not len(sizes) or max(sizes) < 100:
        raise ValueError('Blue bin is not visible in the current RGB-D frame')
    calibration = frame['calibration']
    from cap_policy.robotics.perception import CameraCalibration
    cloud = unproject_depth(depth, CameraCalibration(**calibration))
    candidates = []
    for label, size in enumerate(sizes, 1):
        points = cloud[components == label]
        if size >= 100 and np.nanmedian(points[:, 2]) > .2:
            candidates.append((size, points))
    if not candidates:
        raise ValueError('Blue bin is not above the table plane')
    world = max(candidates, key=lambda item: item[0])[1]
    # The visible rim determines release clearance; XY comes from the bin extent.
    low, high = np.percentile(world[:, :2], [2, 98], axis=0)
    return [*((low + high) / 2).tolist(), float(np.percentile(world[:, 2], 95))]


BOOTSTRAP_SOURCE = '''from skillfactory.experts import locate_blue_bin

def run(robot, skills):
    frame = robot.read_agentview_rgbd()
    cube = skills.detect_red_cube(frame)['position']
    bx, by, rim_z = locate_blue_bin(frame)
    x, y, z = cube
    down = robot.get_robot_state()['eef_quaternion_xyzw']
    robot.open_gripper(steps=10)
    robot.move_to([x, y, z + 0.16], quaternion_xyzw=down)
    robot.move_to([x, y, z], quaternion_xyzw=down, tolerance=0.004)
    robot.close_gripper(steps=25)
    clearance = max(z + 0.20, rim_z + 0.16)
    robot.move_to([x, y, clearance], quaternion_xyzw=down)
    robot.move_to([bx, by, clearance], quaternion_xyzw=down)
    robot.move_to([bx, by, rim_z + 0.035], quaternion_xyzw=down)
    robot.open_gripper(steps=15)
    robot.move_to([bx, by, clearance], quaternion_xyzw=down)
    robot.hold(steps=25)
'''
