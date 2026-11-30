"""Measured LIBERO collision geometry and bounded rotated-grasp planning."""
from __future__ import annotations

import itertools

import numpy as np
from scipy.spatial.transform import Rotation

from jev_robot.embodied_motion import DOWN

_CORNERS = np.array(list(itertools.product((-1., 1.), repeat=3)))


def collision_points(model, data, names):
    """World collision vertices; primitive envelopes are conservative boxes."""
    import mujoco

    points = []
    for name in names:
        index = model.geom_name2id(name)
        kind, size = model.geom_type[index], model.geom_size[index]
        if kind == mujoco.mjtGeom.mjGEOM_MESH:
            mesh = model.geom_dataid[index]
            start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
            local = model.mesh_vert[start:start + count]
        else:
            if kind == mujoco.mjtGeom.mjGEOM_BOX:
                half = size
            elif kind in {mujoco.mjtGeom.mjGEOM_SPHERE, mujoco.mjtGeom.mjGEOM_ELLIPSOID}:
                half = np.full(3, size[0]) if kind == mujoco.mjtGeom.mjGEOM_SPHERE else size
            elif kind in {mujoco.mjtGeom.mjGEOM_CAPSULE, mujoco.mjtGeom.mjGEOM_CYLINDER}:
                half = np.array([size[0], size[0], size[1] + (size[0] if kind == mujoco.mjtGeom.mjGEOM_CAPSULE else 0)])
            else:
                raise ValueError(f"Unsupported finite collision shape for {name}")
            local = _CORNERS * half
        points.append(np.asarray(local) @ data.geom_xmat[index].reshape(3, 3).T + data.geom_xpos[index])
    if not points:
        raise ValueError("Hierarchical geometry needs nonempty collision shapes")
    return np.concatenate(points)


def bounds(points):
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or not len(points) or not np.isfinite(points).all():
        raise ValueError("Collision geometry needs nonempty finite XYZ vertices")
    return np.min(points, axis=0), np.max(points, axis=0)


def rotated_grasp(points, center, pad_offset, pad_offsets, open_gap, current_rotation):
    """Find the nearest downward yaw whose finger gap fits the measured object."""
    points = np.asarray(points, dtype=float)
    center = np.asarray(center, dtype=float)
    pad_offset = np.asarray(pad_offset, dtype=float)
    pad_offsets = np.asarray(pad_offsets, dtype=float)
    if (points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all()
            or center.shape != (3,) or pad_offset.shape != (3,) or pad_offsets.ndim != 2
            or pad_offsets.shape[1] != 3 or not np.isfinite(center).all()
            or not np.isfinite(pad_offset).all() or not np.isfinite(pad_offsets).all()):
        raise ValueError("Rotated grasp planning needs finite XYZ geometry")
    current_rotation = np.asarray(current_rotation, dtype=float)
    if current_rotation.shape != (3, 3) or not np.isfinite(current_rotation).all():
        raise ValueError("Rotated grasp planning needs a finite current rotation")
    object_low, object_high = bounds(points)
    candidates = []
    for yaw in np.linspace(-np.pi, np.pi, 181, endpoint=False):
        rotation = Rotation.from_euler("z", float(yaw)).as_matrix() @ DOWN
        # The local Y axis is the finger-closing direction.
        gap_axis = rotation[:, 1]
        width = float(np.ptp((points - center) @ gap_axis))
        world_offset = pad_offset @ DOWN @ rotation.T
        grasp = center - world_offset
        pads = pad_offsets @ DOWN @ rotation.T + grasp
        pad_low, pad_high = bounds(pads)
        overlap = min(float(object_high[2]), float(pad_high[2])) - max(float(object_low[2]), float(pad_low[2]))
        change = Rotation.from_matrix(rotation @ current_rotation.T).magnitude()
        candidates.append((width, overlap, change, float(yaw), rotation, grasp, pad_low, pad_high))
    fitting = [item for item in candidates
               if item[0] <= float(open_gap) - .002 and item[1] >= .002]
    selected = min(fitting or candidates, key=lambda item: (item[2], item[0]))
    width, overlap, _, yaw, rotation, grasp, pad_low, pad_high = selected
    return {"rotation": rotation, "grasp": grasp, "width": width, "overlap": overlap, "yaw": yaw,
            "pad_low": pad_low, "pad_high": pad_high, "fits": bool(fitting)}


class LiberoGeometry:
    """No success predicates or policy decisions: geometry and physical contacts only."""

    def __init__(self, env, target, destination, raw):
        self.env, self.target, self.destination = env, target, destination
        model, data = env.sim.model, env.sim.data
        self.object = env.get_object(target)
        self.receiver = env.object_states_dict[destination]
        self.relation = env.parsed_problem["goal_state"][0][0].lower()
        self.gripper = env.robots[0].gripper["right"]
        low, _ = bounds(collision_points(model, data, self.object.contact_geoms))
        self.support_z = float(low[2])
        tcp = np.asarray(raw["eef_position"])
        rotation = Rotation.from_quat(raw["eef_quaternion_xyzw"]).as_matrix()
        tool = collision_points(model, data, self.gripper.contact_geoms)
        downward = (tool - tcp) @ rotation @ DOWN.T
        self.minimum_tcp_z = self.support_z - float(downward[:, 2].min()) + .001
        pads = [name for key in ("left_fingerpad", "right_fingerpad")
                for name in self.gripper.important_geoms[key]]
        centers = np.array([data.geom_xpos[model.geom_name2id(name)] for name in pads])
        self.pad_offset = np.median((centers - tcp) @ rotation @ DOWN.T, axis=0)
        self.pad_offsets = collision_points(model, data, pads) - tcp
        self.pad_offsets = self.pad_offsets @ rotation @ DOWN.T
        # These calibration values are captured with the initial, open gripper.
        pad_bounds = [bounds((collision_points(model, data, [name]) - tcp) @ rotation @ DOWN.T)
                      for name in pads]
        pad_bounds.sort(key=lambda pair: float((pair[0][1] + pair[1][1]) / 2))
        self.open_gap = float(pad_bounds[-1][0][1] - pad_bounds[0][1][1])
        finger_shapes = set(self.gripper.important_geoms["left_finger"] +
                            self.gripper.important_geoms["right_finger"])
        palm_shapes = [name for name in self.gripper.contact_geoms if name not in finger_shapes]
        palm = (collision_points(model, data, palm_shapes) - tcp) @ rotation @ DOWN.T
        self.palm_low_z = float(bounds(palm)[0][2])

    def read(self, raw):
        env, model, data = self.env, self.env.sim.model, self.env.sim.data
        object_points = collision_points(model, data, self.object.contact_geoms)
        low, high = bounds(object_points)
        center, extent = (low + high) / 2, high - low
        quaternion = raw.get("eef_quaternion_xyzw")
        current_rotation = (Rotation.from_quat(quaternion).as_matrix()
                            if quaternion is not None else DOWN)
        grasp_plan = rotated_grasp(object_points, center, self.pad_offset, self.pad_offsets,
                                   self.open_gap, current_rotation)
        grasp = grasp_plan["grasp"].copy()
        # Keep the hand above the top while the fingerpads overlap the object.
        grasp[2] = max(grasp[2], self.minimum_tcp_z + .001, float(high[2]) - self.palm_low_z + .004)
        pad_low, pad_high = bounds(self.pad_offsets @ DOWN @ grasp_plan["rotation"].T + grasp)
        overlap = min(float(high[2]), float(pad_high[2])) - max(float(low[2]), float(pad_low[2]))
        if not grasp_plan["fits"] or overlap < .002:
            raise ValueError("Object does not fit the measured downward gripper; rotation/grasp planning is needed")
        if self.receiver.object_state_type == "site":
            site = model.site_name2id(self.destination)
            region_center = np.asarray(data.site_xpos[site])
            region_rotation = data.site_xmat[site].reshape(3, 3)
            region_half = np.asarray(model.site_size[site])
            region_low, region_high = bounds(_CORNERS * region_half @ region_rotation.T + region_center)
            parent = env.get_object(self.receiver.parent_name)
        else:
            if self.relation == "in":
                raise ValueError("Inside placement needs a measured container region")
            parent = env.get_object(self.destination)
            region_low, region_high = bounds(collision_points(model, data, parent.contact_geoms))
            region_center = (region_low + region_high) / 2
            region_rotation, region_half = np.eye(3), (region_high - region_low) / 2
        _, receiver_high = bounds(collision_points(model, data, parent.contact_geoms))
        floor = float(region_high[2]) if self.relation == "on" else float(region_low[2])
        if self.relation == "in":
            # A bottom shape spans the region's XY center; walls do not.
            for name in parent.contact_geoms:
                a, b = bounds(collision_points(model, data, [name]))
                if np.all(region_center[:2] >= a[:2]) and np.all(region_center[:2] <= b[:2]) and b[2] < region_center[2]:
                    floor = max(floor, float(b[2]))
        placement = region_center.copy()
        placement[2] = floor + extent[2] / 2 + .004
        if self.relation == "in" and np.any(extent[:2] / 2 + .003 >= (region_high - region_low)[:2] / 2):
            raise ValueError("Target collision envelope does not fit the measured container opening")
        target_ids = {model.geom_name2id(name) for name in self.object.contact_geoms}
        receiver_ids = {model.geom_name2id(name) for name in parent.contact_geoms}
        contact = any(({int(data.contact[i].geom1), int(data.contact[i].geom2)} & target_ids
                       and {int(data.contact[i].geom1), int(data.contact[i].geom2)} & receiver_ids)
                      for i in range(data.ncon))
        local_center = region_rotation.T @ (center - region_center)
        at_destination = (bool(np.all(np.abs(local_center) <= region_half)) if self.relation == "in" else
                          bool(np.all(np.abs(local_center[:2]) <= region_half[:2])
                               and abs(low[2] - floor) <= .012))
        return {"source": "simulator collision envelopes, container region and fingerpad calibration; not a full grasp planner",
                "object_center": center.tolist(), "object_extent": extent.tolist(),
                "object_bounds": [low.tolist(), high.tolist()],
                "object_quaternion_wxyz": np.asarray(env.object_states_dict[self.target].get_geom_state()["quat"]).tolist(),
                "grasp_orientation_quaternion_xyzw": Rotation.from_matrix(grasp_plan["rotation"]).as_quat().tolist(),
                "grasp_rotation_yaw_rad": float(grasp_plan["yaw"]),
                "grasp_center": grasp.tolist(), "placement_center": placement.tolist(),
                "destination_bounds": [region_low.tolist(), region_high.tolist()],
                "destination_top_z": float(receiver_high[2]),
                "destination_contact": bool(contact), "object_at_destination": at_destination,
                "minimum_tcp_z": self.minimum_tcp_z, "initial_support_z": self.support_z,
                "fingerpad_offset": self.pad_offset.tolist(), "open_finger_gap": self.open_gap,
                "palm_low_z_offset": self.palm_low_z}
