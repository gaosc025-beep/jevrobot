"""Robot-only CAD depth projection from fixed mounting and current encoders.

The isolated model contains no task, table, object, contact or goal state. This
is a sensor self-filter, not the live simulator's segmentation/depth oracle.
"""
from __future__ import annotations

import copy
from concurrent.futures import ThreadPoolExecutor
import importlib.util
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from cap_policy.robotics.perception import CameraCalibration


class PandaSelfFilter:
    depth_tolerance_m = .002

    def __init__(self, base_transform):
        import mujoco

        base = np.asarray(base_transform, float)
        if (base.shape != (4, 4) or not np.isfinite(base).all()
                or not np.allclose(base[3], [0, 0, 0, 1])):
            raise ValueError("Self-filter requires the fixed calibrated robot mounting")
        package = importlib.util.find_spec("robosuite")
        if package is None or package.origin is None:
            raise ValueError("Panda self-filter requires installed robot CAD assets")
        assets = Path(package.origin).parent / "models/assets"
        root = ET.Element("mujoco", model="encoder_robot_only_self_filter")
        ET.SubElement(root, "compiler", angle="radian")
        visual = ET.SubElement(root, "visual")
        ET.SubElement(visual, "global", offwidth="2048", offheight="2048")
        ET.SubElement(visual, "map", znear="0.001", zfar="100")
        asset = ET.SubElement(root, "asset")
        world = ET.SubElement(root, "worldbody")
        sources = [assets / "robots/panda/robot.xml", assets / "grippers/panda_gripper.xml"]
        bodies = []
        for source in sources:
            document = ET.parse(source).getroot()
            for item in document.find("asset"):
                item = copy.deepcopy(item)
                if "file" in item.attrib:
                    item.set("file", str((source.parent / item.get("file")).resolve()))
                asset.append(item)
            bodies.append(copy.deepcopy(document.find("worldbody/body")))
        arm, gripper = bodies
        arm.set("pos", " ".join(map(str, base[:3, 3])))
        arm.set("quat", " ".join(map(str, np.roll(Rotation.from_matrix(base[:3, :3]).as_quat(), 1))))
        arm.find(".//body[@name='right_hand']").append(gripper)
        for parent in arm.iter():
            for child in list(parent):
                if child.tag in {"site", "camera", "light"} or (child.tag == "geom" and child.get("group") != "1"):
                    parent.remove(child)
        world.append(arm)
        ET.SubElement(world, "camera", name="calibrated_sensor", pos="0 0 0")
        self.model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
        self.data = mujoco.MjData(self.model)
        self.arm_qpos = [self.model.jnt_qposadr[mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_JOINT, f"joint{index}")] for index in range(1, 8)]
        self.finger_qpos = [self.model.jnt_qposadr[mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_JOINT, f"finger_joint{index}")] for index in (1, 2)]
        self.renderer = None
        self.size = None
        self._renderers = {}
        self.sources = [str(path) for path in sources]
        self._surface_hulls = None
        # GL current contexts are thread-local. Never replace the real camera
        # driver's context while projecting the isolated robot CAD model.
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="robot-cad-depth")

    def current_cad_overlap(self, points, joints, fingers):
        """Ambiguous current robot-CAD overlap, only for a static-path baseline.

        This does not assign pixel/object identity or modify live RGB-D masks.
        A scene sample already at the current robot is not a new static obstacle.
        """
        if self.executor is None:
            raise ValueError("Robot self-filter is closed")
        return self.executor.submit(self._current_cad_overlap, points, joints, fingers).result()

    def _current_cad_overlap(self, points, joints, fingers):
        import mujoco
        from scipy.spatial import ConvexHull, QhullError, cKDTree

        points, joints, fingers = np.asarray(points, float), np.asarray(joints, float), np.asarray(fingers, float)
        if (points.ndim != 2 or points.shape[1] != 3 or joints.shape != (7,) or fingers.shape != (2,)
                or not np.isfinite(joints).all() or not np.isfinite(fingers).all()):
            raise ValueError("Current CAD overlap needs XYZ samples and same-tick arm/finger encoders")
        result = np.zeros(len(points), bool)
        finite = np.flatnonzero(np.isfinite(points).all(axis=1))
        if not len(finite):
            return result
        values = points[finite]
        tree = cKDTree(values)
        self.data.qpos[self.arm_qpos] = joints
        self.data.qpos[self.finger_qpos] = fingers
        mujoco.mj_forward(self.model, self.data)
        if self._surface_hulls is None:
            self._surface_hulls = []
            for geom in range(self.model.ngeom):
                if self.model.geom_type[geom] != mujoco.mjtGeom.mjGEOM_MESH:
                    continue
                mesh = self.model.geom_dataid[geom]
                start, count = self.model.mesh_vertadr[mesh], self.model.mesh_vertnum[mesh]
                vertices = np.array(self.model.mesh_vert[start:start + count], dtype=float)
                try:
                    equations = ConvexHull(vertices).equations
                except QhullError:
                    continue
                self._surface_hulls.append((geom, float(np.max(np.linalg.norm(vertices, axis=1))), equations))
        for geom, radius, equations in self._surface_hulls:
            position = self.data.geom_xpos[geom]
            indices = np.asarray(tree.query_ball_point(position, radius + self.depth_tolerance_m), dtype=int)
            if not len(indices):
                continue
            local = (values[indices] - position) @ self.data.geom_xmat[geom].reshape(3, 3)
            overlap = np.max(local @ equations[:, :3].T + equations[:, 3], axis=1) <= self.depth_tolerance_m
            result[finite[indices[overlap]]] = True
        return result

    def predicted_depth(self, calibration, joint_positions, gripper_positions):
        if self.executor is None:
            raise ValueError("Robot self-filter is closed")
        return self.executor.submit(self._predicted_depth, calibration, joint_positions, gripper_positions).result()

    def _predicted_depth(self, calibration, joint_positions, gripper_positions):
        import mujoco

        if not isinstance(calibration, CameraCalibration):
            calibration = CameraCalibration(**calibration)
        angles, fingers = np.asarray(joint_positions, float), np.asarray(gripper_positions, float)
        if (angles.shape != (7,) or fingers.shape != (2,)
                or not np.isfinite(angles).all() or not np.isfinite(fingers).all()):
            raise ValueError("Robot self-filter needs same-tick arm and finger encoders")
        size = (calibration.width, calibration.height)
        if size not in self._renderers:
            renderer = mujoco.Renderer(self.model, height=size[1], width=size[0])
            renderer.enable_depth_rendering()
            self._renderers[size] = renderer
        self.renderer, self.size = self._renderers[size], size
        pose = calibration.camera_to_world
        self.model.cam_pos[0] = pose[:3, 3]
        self.model.cam_quat[0] = np.roll(Rotation.from_matrix(
            pose[:3, :3] @ np.diag([1., -1., -1.])).as_quat(), 1)
        self.model.cam_sensorsize[0] = [calibration.width, calibration.height]
        self.model.cam_resolution[0] = size
        k = calibration.intrinsics
        self.model.cam_intrinsic[0] = [k[0, 0], k[1, 1],
                                       k[0, 2] - size[0] / 2, size[1] / 2 - k[1, 2]]
        self.data.qpos[self.arm_qpos] = angles
        self.data.qpos[self.finger_qpos] = fingers
        mujoco.mj_forward(self.model, self.data)
        self.renderer.update_scene(self.data, camera="calibrated_sensor")
        depth = self.renderer.render().copy()
        depth[depth >= .99 * self.model.stat.extent * self.model.vis.map.zfar] = np.nan
        return depth

    def mask(self, frame, state):
        prediction = self.predicted_depth(frame["calibration"], state["joint_positions"], state["gripper_positions"])
        measured = np.asarray(frame["depth_m"])
        return (np.isfinite(measured) & np.isfinite(prediction) & (measured > 0)
                & (np.abs(measured - prediction) <= self.depth_tolerance_m))

    def occlusion_parts(self, frame, joints, fingers, mask):
        if self.executor is None:
            raise ValueError("Robot self-filter is closed")
        return self.executor.submit(self._occlusion_parts, frame, joints, fingers, mask).result()

    def _occlusion_parts(self, frame, joints, fingers, mask):
        import mujoco

        depth = self._predicted_depth(frame["calibration"], joints, fingers)
        occluded = mask & np.isfinite(depth) & (depth < frame["depth_m"] - self.depth_tolerance_m)
        self.renderer.enable_segmentation_rendering()
        try:
            self.renderer.update_scene(self.data, camera="calibrated_sensor")
            segmentation = self.renderer.render().copy()
        finally:
            self.renderer.disable_segmentation_rendering()
            self.renderer.enable_depth_rendering()
        geoms = segmentation[..., 0][occluded & (segmentation[..., 1] == mujoco.mjtObj.mjOBJ_GEOM)]
        identifiers, counts = np.unique(geoms, return_counts=True)
        parts = {}
        for identifier, count in zip(identifiers, counts):
            body = int(self.model.geom_bodyid[identifier])
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, body)
            parts[name] = parts.get(name, 0) + int(count)
        return {"occluded_pixels": int(occluded.sum()), "robot_body_pixels": parts,
            "source": "isolated_robot_CAD_projection_only_not_task_segmentation", "physics_advanced": False}

    def _close_renderer(self):
        for renderer in self._renderers.values():
            renderer.close()
        self._renderers.clear()
        self.renderer, self.size = None, None

    def close(self):
        if self.executor is not None:
            self.executor.submit(self._close_renderer).result()
            self.executor.shutdown(wait=True)
            self.executor = None
