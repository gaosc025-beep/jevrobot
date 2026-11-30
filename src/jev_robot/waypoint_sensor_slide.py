"""Measured exterior contact candidates for sliding closure."""
from __future__ import annotations

from itertools import product

import numpy as np
from scipy.spatial.transform import Rotation

from jev_robot.waypoint_conditions import fact
from jev_robot.waypoint_sensor_placement import _bounds, _geometry
from jev_robot.waypoint_sensor_tool import panda_tool_vertices


UP = np.array([0., 0., 1.])


def _extent_along(geometry, bounds, axis):
    samples = geometry.get("surface_samples_world_m")
    if samples:
        return np.quantile(np.asarray(samples) @ axis, [.02, .98])
    projection = np.array(list(product(*zip(*bounds)))) @ axis
    return projection.min(), projection.max()


def _inward_panel(spec, observation, names, feature, pull):
    parent = spec.entities[feature].parent_id
    moving = []
    while parent in names and spec.entities[parent].kind == "link":
        moving.append(parent)
        parent = spec.entities[parent].parent_id
    if parent not in names or spec.entities[parent].kind != "rigid_body":
        return None
    fixed = _geometry(observation, parent)
    housing = _bounds(fixed.get("bounds_world_m"))
    if housing is None:
        return None
    for name in moving:
        geometry = _geometry(observation, name)
        panel = _bounds(geometry.get("bounds_world_m"))
        if panel is None:
            continue
        for plane in geometry.get("surface_planes", ()):
            normal = np.asarray(plane["normal_world"])
            bounds = _bounds(plane.get("bounds_world_m"))
            if (abs(normal[2]) > .15 or bounds is None or plane["residual_p95_m"] > .003
                    or np.ptp(bounds, axis=0)[2] < .03):
                continue
            horizontal = np.r_[normal[:2] / np.linalg.norm(normal[:2]), 0.]
            tangent = np.cross(UP, horizontal)
            if np.ptp(bounds, axis=0) @ abs(tangent) < .035:
                continue
            # A segmented drawer can expose its front or its side wall. The pull
            # lies outside the front edge and the fixed housing lies behind it.
            for axis in (horizontal, tangent):
                inward = axis if (housing.mean(0) - pull.mean(0)) @ axis > 0 else -axis
                front, _ = _extent_along(geometry, panel, inward)
                if pull.mean(0) @ inward >= front:
                    continue
                fixed_front, _ = _extent_along(fixed, housing, inward)
                # Sparse extremity samples can overrepresent a protrusion ahead of the housing face.
                body_front = np.where(inward >= 0., housing[0], housing[1]) @ inward
                fixed_front = max(fixed_front, body_front)
                travel = float(fixed_front - front)
                if .015 <= travel <= .35:
                    return name, parent, inward, travel, panel[1, 2]
    return None


def sliding_contact_hint(spec, goal, observation):
    """Describe a non-grasp push for an axial drawer, not an in-plane sliding door."""
    goals = {item["id"]: item for item in spec.goal_tree.get("children", ())}
    if (fact(observation, goal.get("fact_ref")) is True
            or any(fact(observation, goals.get(prior, {}).get("fact_ref")) is not True
                   for prior in goal.get("after", ()))
            or fact(observation, "robot.gripper_command") != "open"):
        return None
    start = np.asarray(fact(observation, "robot.tcp_position"))
    quat = fact(observation, "robot.tcp_orientation")
    if start.shape != (3,) or quat is None:
        return None
    tool = observation["robot"].get("tool", {}).get("geometry", {})
    # The empty jaws close in free space before they approach the pull.
    parts = panda_tool_vertices(tool.get("profile"), [0., 0.])
    if parts is None:
        return None

    names = goal.get("entity_ids", ())
    for name in names:
        if name not in spec.entities or spec.entities[name].mechanics.get("measurement_role") != "interaction_feature":
            continue
        handle = _geometry(observation, name)
        pull = _bounds(handle.get("bounds_world_m"))
        if pull is None:
            continue
        binding = _inward_panel(spec, observation, names, name, pull)
        if binding is None:
            continue
        panel, housing, inward, travel, rim_z = binding
        tip_axis = (inward - UP) / np.sqrt(2.)
        jaw_axis = np.cross(inward, UP)
        # Both jaw directions give the same push. Use the nearer wrist rotation.
        if Rotation.from_quat(quat).as_matrix()[:, 1] @ jaw_axis < 0:
            jaw_axis = -jaw_axis
        wrist = Rotation.from_matrix(np.column_stack([np.cross(jaw_axis, tip_axis), jaw_axis, tip_axis]))
        fingers = wrist.apply(np.concatenate(parts[1:]))
        tip = fingers[(fingers @ inward).argmax()]
        pull_front, _ = _extent_along(handle, pull, inward)
        contact = pull.mean(0) - tip
        contact += inward * (pull_front - pull.mean(0) @ inward)
        approach = contact - .026 * inward
        above = approach.copy()
        above[2] = max(start[2], rim_z + .08)
        lift = [*start[:2], above[2]] if above[2] > start[2] + .002 else None
        # Allow a short seating margin; measured closure, not TCP travel, decides success.
        end = contact + (travel + min(.010, .06 * travel)) * inward
        return {"goal_id": goal["id"], "panel_id": panel, "contact_feature_id": name, "housing_id": housing,
                "inward_axis_world": inward.round(6).tolist(), "estimated_slide_travel_m": round(travel, 6),
                "lift_tcp_world_m": lift, "exterior_hover_tcp_world_m": above.round(6).tolist(),
                "close_empty_jaws_at_hover": True, "precontact_tcp_world_m": approach.round(6).tolist(),
                "push_end_tcp_world_m": end.round(6).tolist(), "wrist_quaternion_xyzw": wrist.as_quat().round(6).tolist()}
    return None
