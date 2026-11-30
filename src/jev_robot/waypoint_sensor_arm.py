"""Observed surface intrusion into robot-only arm CAD, not a scene oracle."""
from __future__ import annotations

import copy
import importlib.util
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial import ConvexHull, cKDTree
from scipy.spatial.transform import Rotation

ARM_SURFACE_CONFLICT = "measured_arm_surface_conflict"


def convex_inside(points, equations, *, margin=0.):
    """Supporting half spaces of an installed convex collision mesh."""
    points, equations = np.asarray(points, float), np.asarray(equations, float)
    return np.max(points @ equations[:, :3].T + equations[:, 3], axis=1) <= margin


class PandaArmSurfaceCheck:
    """Reject new measured points inside arm links under a static-surface hypothesis.

    The model has fixed robot assets only, with no gripper or task environment.
    Missing/occluded surfaces and already-overlapping samples establish nothing.
    """

    voxel_m = .003
    penetration_m = .001
    minimum_points = 8

    def __init__(self, base_transform):
        import mujoco

        base = np.asarray(base_transform, float)
        if (base.shape != (4, 4) or not np.isfinite(base).all()
                or not np.allclose(base[3], [0, 0, 0, 1])
                or not np.allclose(base[:3, :3] @ base[:3, :3].T, np.eye(3), atol=1e-6)
                or not np.isclose(np.linalg.det(base[:3, :3]), 1.)):
            raise ValueError("Arm surface check requires a proper fixed robot mounting")
        package = importlib.util.find_spec("robosuite")
        if package is None or package.origin is None:
            raise ValueError("Arm surface check requires installed robot CAD")
        source = Path(package.origin).parent / "models/assets/robots/panda/robot.xml"
        document = ET.parse(source).getroot()
        root = ET.Element("mujoco", model="encoder_arm_only_observed_surface_check")
        ET.SubElement(root, "compiler", angle="radian")
        assets = ET.SubElement(root, "asset")
        arm = copy.deepcopy(document.find("worldbody/body"))
        arm.set("pos", " ".join(map(str, base[:3, 3])))
        arm.set("quat", " ".join(map(str, np.roll(Rotation.from_matrix(base[:3, :3]).as_quat(), 1))))
        for parent in arm.iter():
            for child in list(parent):
                if (child.tag in {"site", "camera", "light"}
                        or (child.tag == "geom" and child.get("group", "0") != "0")):
                    parent.remove(child)
        mesh_names = {geom.get("mesh") for geom in arm.iter("geom")}
        for item in document.find("asset"):
            if item.tag == "mesh" and item.get("name") in mesh_names:
                mesh = copy.deepcopy(item)
                mesh.set("file", str((source.parent / mesh.get("file")).resolve()))
                assets.append(mesh)
        ET.SubElement(root, "worldbody").append(arm)
        self.model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
        self.data = mujoco.MjData(self.model)
        self.qpos = [self.model.jnt_qposadr[mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_JOINT, f"joint{index}")] for index in range(1, 8)]
        self.hulls = []
        for geom in range(self.model.ngeom):
            if self.model.geom_type[geom] != mujoco.mjtGeom.mjGEOM_MESH:
                raise ValueError("Arm surface check requires installed mesh collision geometry")
            mesh = self.model.geom_dataid[geom]
            begin, count = self.model.mesh_vertadr[mesh], self.model.mesh_vertnum[mesh]
            vertices = np.array(self.model.mesh_vert[begin:begin + count], dtype=float)
            self.hulls.append((geom, vertices, ConvexHull(vertices).equations))

    def _set_joints(self, joints):
        import mujoco

        joints = np.asarray(joints, float)
        if joints.shape != (7,) or not np.isfinite(joints).all():
            raise ValueError("Arm surface check requires seven finite encoder/reference angles")
        self.data.qpos[self.qpos] = joints
        mujoco.mj_forward(self.model, self.data)

    def _indices(self, points, tree, hull, *, margin):
        geom, vertices, equations = hull
        position = self.data.geom_xpos[geom]
        rotation = self.data.geom_xmat[geom].reshape(3, 3)
        indices = np.asarray(tree.query_ball_point(position,
            float(np.max(np.linalg.norm(vertices, axis=1))) + max(0., margin)), dtype=int)
        if not len(indices):
            return indices
        local = (points[indices] - position) @ rotation
        return indices[convex_inside(local, equations, margin=margin)]

    def path_conflict(self, points, references, current_joints, *, check_stop=lambda: None,
                      current_cad_overlap=None):
        import mujoco

        points = np.asarray(points, float)
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError("Arm surface check requires measured world XYZ points")
        points = points[np.isfinite(points).all(axis=1)]
        if not len(points):
            return None
        # Keep actual measured samples, never voxel centers or filled volume.
        _, indices = np.unique(np.floor(points / self.voxel_m).astype(np.int64), axis=0, return_index=True)
        points = points[indices]
        tree = cKDTree(points)
        self._set_joints(current_joints)
        baseline = np.zeros(len(points), bool)
        for hull in self.hulls:
            baseline[self._indices(points, tree, hull, margin=.002)] = True
        if current_cad_overlap is not None:
            overlap = np.asarray(current_cad_overlap(points))
            if overlap.dtype != bool or overlap.shape != baseline.shape:
                raise ValueError("Current robot-CAD baseline must match the measured sample set")
            baseline |= overlap
        for index, joints in enumerate(references):
            check_stop()
            self._set_joints(joints)
            for hull in self.hulls:
                identifiers = self._indices(points, tree, hull, margin=-self.penetration_m)
                identifiers = identifiers[~baseline[identifiers]]
                if len(identifiers) < self.minimum_points:
                    continue
                geom = hull[0]
                return {"kind": ARM_SURFACE_CONFLICT, "trajectory_control_tick": index + 1,
                    "arm_body": mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY,
                        int(self.model.geom_bodyid[geom])),
                    "robot_cad_geometry": mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, geom),
                    "measured_voxels_inside_cad": len(identifiers),
                    "minimum_penetration_m": self.penetration_m, "measurement_voxel_m": self.voxel_m,
                    "full_current_robot_CAD_baseline_used": current_cad_overlap is not None,
                    "initially_overlapping_samples_not_certified": int(baseline.sum()),
                    "sample_world_m": points[identifiers[:12]].tolist(),
                    "candidate_joint_positions_rad": np.asarray(joints).tolist(),
                    "source": "current_RGBD_and_isolated_fixed_robot_arm_collision_CAD",
                    "physics_advanced": False, "task_scene_model_access": False,
                    "scope": "New measured samples inside convex arm CAD under a stationary-surface hypothesis. "
                        "Not actual contact, filled scene geometry or a full collision/free-space certificate. "
                        "The gripper, permitted moving entities and initially overlapping samples are not certified."}
        return None
