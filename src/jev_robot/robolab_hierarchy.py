"""Measured RoboLab geometry and bounded rotated-grasp planning for hierarchy control."""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from jev_robot.embodied_motion import DOWN
from jev_robot.hierarchy_geometry import bounds, rotated_grasp
from jev_robot.simulation_state import array

ADAPTER_VERSION = "robolab-usd-contacts-v2-rotation"
RIGHT_FINGER = "m3_right_finger"


def placement_relation(env):
    terms = [getattr(env.cfg.terminations, name) for name in env.entry["success_terms"]]
    if len(terms) != 1:
        raise ValueError("RoboLab hierarchical XYZ requires a single-object placement task")
    relation = {"object_in_container": "in", "object_on_top": "on"}.get(terms[0].func.__name__)
    if relation is None:
        raise ValueError("RoboLab hierarchical XYZ supports object_in_container and object_on_top tasks only")
    return relation


def pose(value):
    value = array(value).reshape(-1)
    if value.shape != (7,) or not np.isfinite(value).all():
        raise ValueError("RoboLab geometry requires a finite XYZ/wxyz pose")
    return value[:3], Rotation.from_quat(value[3:][[1, 2, 3, 0]]).as_matrix()


def collision_vertices(prim, position, rotation, *, with_faces=False):
    """Cache scaled collider vertices in a rigid body's physical, pose-local frame."""
    from pxr import Usd, UsdGeom, UsdPhysics

    cache = UsdGeom.XformCache()
    boxes = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    points, faces = [], []
    vertex_count = 0
    for child in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()):
        if not child.HasAPI(UsdPhysics.CollisionAPI):
            continue
        collision = UsdPhysics.CollisionAPI(child)
        if collision.GetCollisionEnabledAttr().Get() is False:
            continue
        if child.IsA(UsdGeom.Mesh):
            mesh = UsdGeom.Mesh(child)
            local = np.asarray(mesh.GetPointsAttr().Get(), dtype=float)
            matrix = np.asarray(cache.GetLocalToWorldTransform(child))
            vertices = local @ matrix[:3, :3] + matrix[3, :3]
            if with_faces:
                counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get(), dtype=int)
                indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=int)
                offset = 0
                for count in counts:
                    face = indices[offset:offset + count] + vertex_count
                    faces.extend((face[0], face[index], face[index + 1]) for index in range(1, count - 1))
                    offset += count
        elif child.IsA(UsdGeom.Boundable):
            box = boxes.ComputeWorldBound(child).ComputeAlignedRange()
            low, high = np.asarray(box.GetMin()), np.asarray(box.GetMax())
            vertices = np.array([[x, y, z] for x in (low[0], high[0])
                                 for y in (low[1], high[1]) for z in (low[2], high[2])])
        else:
            continue
        if with_faces and not child.IsA(UsdGeom.Mesh):
            raise ValueError("RoboLab destination surface measurement requires collision meshes")
        points.append((vertices - position) @ rotation)
        vertex_count += len(vertices)
    if not points:
        raise ValueError(f"No finite collision geometry for {prim.GetPath()}")
    result = np.concatenate(points)
    bounds(result)
    return (result, np.asarray(faces, dtype=int)) if with_faces else result


class CollisionSurface:
    """Ray queries on the authored collision mesh, independent of renderer/USD pose lag."""

    def __init__(self, vertices, faces, path, body_pose):
        import trimesh

        self.mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
        self.path, self.body_pose = path, body_pose

    def raycast_all(self, origin, direction, distance, callback):
        p, r = self.body_pose()
        local_origin = (np.asarray(origin) - p) @ r
        local_direction = np.asarray(direction) @ r
        points, _, indices = self.mesh.ray.intersects_location([local_origin], [local_direction], multiple_hits=True)
        for point, index in zip(points, indices):
            if np.linalg.norm(point - local_origin) <= distance:
                callback({"rigidBody": self.path, "position": point @ r.T + p,
                          "normal": self.mesh.face_normals[index] @ r.T})


def surface_height(query, destination_path, xy, low, high):
    """Measure the receiver's upward-facing surface, ignoring the held object."""
    heights = []
    seen = []

    def hit(result):
        path = str(result.get("rigidBody", result.get("collision", "")))
        seen.append(path)
        if path == destination_path or path.startswith(destination_path + "/"):
            position = np.asarray(result["position"], dtype=float)
            normal = np.asarray(result["normal"], dtype=float)
            if np.isfinite(position).all() and normal[2] > .5:
                heights.append(float(position[2]))
        return True

    query.raycast_all((float(xy[0]), float(xy[1]), float(high[2]) + .05),
                      (0., 0., -1.), float(high[2] - low[2]) + .1, hit)
    if not heights:
        raise ValueError("No measured upward-facing RoboLab destination surface; "
                         f"receiver={destination_path}, xy={list(xy)}, z=[{low[2]}, {high[2]}], hits={seen[:6]}")
    return max(heights)


class RoboLabGeometry:
    """Collision envelopes, finger calibration and contacts, never success predicates."""

    def __init__(self, env, target, destination, raw):
        from robolab.core.world.world_state import get_world
        self.env, self.target, self.destination = env, target, destination
        self.last_support_poses = None
        self.world = get_world(env.env)
        self.relation = placement_relation(env)
        self.vertices = {}
        self.destination_path = str(self.world._get_prim(destination, env_id=0).GetPath())
        for name in (target, destination):
            p, r = self.body_pose(name)
            self.vertices[name] = collision_vertices(self.world._get_prim(name, env_id=0), p, r)
        p, r = self.body_pose(destination)
        vertices, faces = collision_vertices(self.world._get_prim(destination, env_id=0), p, r, with_faces=True)
        self.query = CollisionSurface(vertices, faces, self.destination_path, lambda: self.body_pose(destination))
        _, _, low, _ = self.body_geometry(target)
        self.support_z = float(low[2])
        tcp = np.asarray(raw["eef_position"])
        rotation = Rotation.from_quat(raw["eef_quaternion_xyzw"]).as_matrix()
        stage = env.env.sim.stage
        root = str(self.world._get_prim("robot", env_id=0).GetPath())
        tool, fingers, centers = {}, [], []
        for link in ("panda_hand", "panda_leftfinger", "panda_rightfinger"):
            p, r = pose(self.world.get_articulation_link_pose("robot", link, env_id=0))
            local = collision_vertices(stage.GetPrimAtPath(root + "/" + link), p, r)
            tool[link] = (local @ r.T + p - tcp) @ rotation @ DOWN.T
            if link != "panda_hand":
                fingers.append(bounds(tool[link]))
        for frame in ("leftfinger", "rightfinger"):
            p, _ = self.world.get_frame_pose(frame, env_id=0)
            centers.append((array(p) - tcp) @ rotation @ DOWN.T)
        self.pad_offset = np.mean(centers, axis=0)
        self.pad_offsets = np.concatenate([tool["panda_leftfinger"], tool["panda_rightfinger"]])
        self.minimum_tcp_z = self.support_z - float(bounds(np.concatenate(list(tool.values())))[0][2]) + .001
        self.palm_low_z = float(bounds(tool["panda_hand"])[0][2])
        self.finger_low_z = min(float(pair[0][2]) for pair in fingers)
        self.finger_high_z = min(float(pair[1][2]) for pair in fingers)
        fingers.sort(key=lambda pair: float(pair[0][1] + pair[1][1]))
        self.open_gap = float(fingers[-1][0][1] - fingers[0][1][1])
        if not np.isfinite(self.open_gap) or self.open_gap <= .002:
            raise ValueError("RoboLab hierarchical control must initialize with open, separated finger collision geometry")

    def body_pose(self, name):
        p, q = self.world.get_pose(name, is_relative=False, env_id=0)
        return pose(np.r_[array(p), array(q)])

    def body_geometry(self, name):
        p, r = self.body_pose(name)
        points = self.vertices[name] @ r.T + p
        low, high = bounds(points)
        return (low + high) / 2, high - low, low, high

    def read(self, raw):
        center, extent, low, high = self.body_geometry(self.target)
        object_position, object_rotation = self.body_pose(self.target)
        object_points = self.vertices[self.target] @ object_rotation.T + object_position
        destination, _, region_low, region_high = self.body_geometry(self.destination)
        _, destination_rotation = self.body_pose(self.destination)
        if destination_rotation[2, 2] < .95:
            raise ValueError("RoboLab hierarchical placement requires an upright destination")
        quaternion = raw.get("eef_quaternion_xyzw")
        current_rotation = (Rotation.from_quat(quaternion).as_matrix()
                            if quaternion is not None else DOWN)
        pad_offsets = getattr(self, "pad_offsets", np.array([
            [0., -self.open_gap / 2, self.finger_low_z],
            [0., self.open_gap / 2, self.finger_high_z],
        ]))
        grasp_plan = rotated_grasp(object_points, center, self.pad_offset, pad_offsets,
                                   self.open_gap, current_rotation)
        grasp = grasp_plan["grasp"].copy()
        grasp[2] = max(grasp[2], self.minimum_tcp_z + .001, float(high[2]) - self.palm_low_z + .004)
        pad_low, pad_high = bounds(pad_offsets @ DOWN @ grasp_plan["rotation"].T + grasp)
        overlap = min(float(high[2]), float(pad_high[2])) - max(float(low[2]), float(pad_low[2]))
        if not grasp_plan["fits"] or overlap < .002:
            raise ValueError("Object does not fit the measured downward RoboLab gripper; "
                             f"width={extent[1]:.4f} m, open_gap={self.open_gap:.4f} m, "
                             f"finger_overlap={overlap:.4f} m; rotation/grasp planning is needed")
        floor = surface_height(self.query, self.destination_path, destination[:2], region_low, region_high)
        # Probe the object's footprint as well: the outer AABB alone is not a container opening.
        for dx in (-extent[0] / 2 - .003, extent[0] / 2 + .003):
            for dy in (-extent[1] / 2 - .003, extent[1] / 2 + .003):
                xy = destination[:2] + [dx, dy]
                if np.any(xy <= region_low[:2]) or np.any(xy >= region_high[:2]):
                    raise ValueError("Target collision envelope does not fit the RoboLab destination")
                floor = max(floor, surface_height(self.query, self.destination_path, xy, region_low, region_high))
        if self.relation == "in" and floor >= region_high[2] - .002:
            raise ValueError("No measured open-top RoboLab container region fits this target")
        placement = destination.copy()
        placement[2] = floor + extent[2] / 2 + .004
        contact = bool(self.world.in_contact(self.target, self.destination, env_id=0))
        poses = [self.body_pose(name) for name in (self.target, self.destination)]
        if contact:
            self.last_support_poses = [(p.copy(), r.copy()) for p, r in poses]
        support_contact = contact
        if not contact and self.last_support_poses is not None:
            support_contact = all(np.linalg.norm(p - previous_p) <= .0005
                                  and np.linalg.norm(r - previous_r) <= .01
                                  for (p, r), (previous_p, previous_r) in zip(poses, self.last_support_poses))
            if not support_contact:
                self.last_support_poses = None
        at_destination = bool(np.all(low[:2] >= region_low[:2]) and np.all(high[:2] <= region_high[:2])
                              and abs(float(low[2]) - floor) <= .015)
        return {"adapter_version": ADAPTER_VERSION,
                "source": "RoboLab USD collision envelopes, collision-mesh surface rays and bilateral finger contacts; not a full grasp planner",
                "object_center": center.tolist(), "object_extent": extent.tolist(),
                "object_bounds": [low.tolist(), high.tolist()],
                "grasp_orientation_quaternion_xyzw": Rotation.from_matrix(grasp_plan["rotation"]).as_quat().tolist(),
                "grasp_rotation_yaw_rad": float(grasp_plan["yaw"]),
                "grasp_center": grasp.tolist(), "placement_center": placement.tolist(),
                "destination_bounds": [region_low.tolist(), region_high.tolist()],
                "destination_top_z": float(region_high[2]), "destination_contact": contact,
                "destination_support_contact": support_contact,
                "destination_contact_source": ("current force sensor" if contact else
                    "previous measured contact at unchanged rigid-body poses" if support_contact else "no measured contact"),
                "destination_contact_force_n": array(self.world.get_contact_force(self.target, self.destination, env_id=0)).tolist(),
                "object_at_destination": at_destination, "minimum_tcp_z": self.minimum_tcp_z,
                "initial_support_z": self.support_z, "fingerpad_offset": self.pad_offset.tolist(),
                "open_finger_gap": self.open_gap, "palm_low_z_offset": self.palm_low_z}
