"""Method constraint for a single sensor-grounded plate relocation."""
from dataclasses import dataclass
import re

import numpy as np

from jev_robot.waypoint_conditions import fact
from jev_robot.waypoint_schema import MIN_ARRIVAL_POSITION_TOLERANCE_M
from jev_robot.waypoint_skills import plate_carry_instruction


XY_TOL = MIN_ARRIVAL_POSITION_TOLERANCE_M
MIN_RISE = .02  # Distinguish a lifted surface from rim tilt and depth jitter.


@dataclass
class PlateCarry:
    payload: str | None
    pickup_z: float | None = None
    pickup_tcp_z: float | None = None
    lifted: bool = False

    @classmethod
    def bind(cls, spec):
        goals = spec.goal_tree.get("children", [])
        if not plate_carry_instruction(spec.instruction):
            return None
        # Several observations can describe the same relocation. Leave genuinely compound
        # instructions to their own goal policies instead of locking unrelated operations.
        if len(goals) > 1 and re.search(r"\b(?:and|then)\s+(?:open|close|turn|move|pick|push)\b|然后(?:打开|关闭|移动)",
                                        spec.instruction, re.I):
            return None
        linked = {name for goal in goals for name in goal.get("entity_ids", [])}
        names = [name for name, entity in spec.entities.items() if name in linked and entity.kind == "rigid_body"
                 and re.search(r"\b(?:plates?|dishes|dish)\b|盘子|餐盘|碟子",
                               entity.mechanics.get("semantic_segmentation_label") or "", re.I)]
        return cls(names[0] if len(names) == 1 else None)

    def _box(self, obs):
        if self.payload and fact(obs, self.payload + ".position") is not None:
            box = np.asarray(obs["geometry"].get(self.payload, {}).get("bounds_world_m"), dtype=float)
            if box.shape == (2, 3) and np.isfinite(box).all() and np.all(box[1] > box[0]):
                return box
        return None

    @staticmethod
    def at_rim(point, box):
        radius = np.linalg.norm((point[:2] - box.mean(axis=0)[:2]) / (np.ptp(box, axis=0)[:2] / 2))
        return .65 <= radius <= 1.35 and box[0, 2] - .015 <= point[2] <= box[1, 2] + .02

    def guidance(self, obs, spec):
        hint = {"payload_id": self.payload, "method": "rim pinch, vertical lift, carry, lower and open",
                "plate_lift_observed": self.lifted, "minimum_measured_rise_m": MIN_RISE}
        box = self._box(obs)
        if box is not None:
            # Rank edge midpoints by measured XY separation, never by object ID or a fixed side.
            center = box.mean(axis=0)
            offsets = np.vstack((np.eye(2), -np.eye(2))) * (.46 * np.ptp(box, axis=0)[:2])
            neighbors = [np.array(shape["bounds_world_m"])[:, :2] for name, shape in obs["geometry"].items()
                         if name != self.payload and name in spec.entities and spec.entities[name].kind == "rigid_body"
                         and fact(obs, name + ".position") is not None and "bounds_world_m" in shape]
            def clearance(xy):
                return min((np.linalg.norm(xy - np.clip(xy, low, high)) for low, high in neighbors), default=0.)
            points = sorted(center[:2] + offsets, key=clearance, reverse=True)
            hint["rim_candidates_world_m"] = [[*xy.round(4).tolist(), round(float(center[2]), 4)] for xy in points]
            hint["candidate_scope"] = "Approximate rim TCPs ranked by visible neighbor distance; inspect the hand approach and surface samples."
        return hint

    def check_plan(self, active, obs, spec):
        plan = active.plan
        if not self.payload:
            raise ValueError("Plate carry requires one goal-linked plate body. Request observation or report blocked.")
        affected = {spec.metrics[e.metric_ref].entity_id for e in plan.expected_effects if e.trend != "maintain"}
        if affected - {"robot"} != {self.payload}:
            raise ValueError(f"Only move {self.payload} (plate); other entities are references or obstacles.")
        if not plan.staged_path or active.frame_id != "world":
            raise ValueError("Plate carry requires an ordered world path with explicit rim-close, lift and release stages.")
        tasks = plan.subtasks
        jaws = [(i, t.gripper_target) for i, t in enumerate(tasks) if t.mode == "gripper"]
        sequence = [target for _, target in jaws]
        if self.lifted and fact(obs, "robot.gripper_command") == "closed":
            if sequence != ["open"] or jaws[-1][0] != len(tasks) - 1 or not tasks[0].motion_ref:
                raise ValueError("Plate already lifted: keep it closed through carry and lowering, then open at the landing.")
            return
        if (sequence not in (["open", "close", "open"], ["close", "open"])
                or jaws[-1][0] != len(tasks) - 1):
            raise ValueError("Use executable gripper stages: open for the rim, close at the plate, lift, carry, lower, open. No pushes or waits for closure.")
        aperture = fact(obs, "robot.gripper_aperture_m")
        if sequence[0] != "open" and (fact(obs, "robot.gripper_command") == "closed" or not aperture or aperture < .03):
            raise ValueError("Open the jaws before approaching the plate rim.")
        close = jaws[-2][0]
        if close == 0 or tasks[close-1].end_pose_index is None:
            raise ValueError("Descend to the measured plate rim immediately before closing the jaws.")
        idx = tasks[close-1].end_pose_index
        points = np.asarray([p["position"] for p in active.poses])
        box = self._box(obs)
        if box is None:
            raise ValueError("Plate rim geometry unavailable: reobserve or report blocked.")
        pinch = points[idx]
        # The visible bounds approximate the elliptical rim; pad depth can differ from TCP height.
        if not self.at_rim(pinch, box):
            raise ValueError("The close pose must straddle the measured plate rim, not a neighboring body or empty space.")
        if idx + 1 >= len(points) or points[idx+1, 2] - pinch[2] < MIN_RISE or np.linalg.norm(
                points[idx+1, :2] - pinch[:2]) > XY_TOL:
            raise ValueError("After closing on the plate, lift vertically at the same XY before any lateral travel.")
        if (len(points) < idx + 4 or points[-1, 2] >= np.max(points[idx+1:, 2]) - XY_TOL
                or not any(np.linalg.norm(p[:2] - pinch[:2]) > XY_TOL for p in points[idx+2:])):
            raise ValueError("Follow the lift with a carry to the destination, then lower and open.")
        # An empty hand may approach a rim locally; it may not sweep across the table to get there.
        prev = np.asarray(active.start_pose["position"])
        for p in points[:idx+1]:
            if min(prev[2], p[2]) <= box[1, 2] + XY_TOL and max(prev[2], p[2]) <= box[1, 2] + MIN_RISE:
                if np.linalg.norm(p[:2] - prev[:2]) > .025:
                    raise ValueError("Traverse above the table, then descend locally onto the exposed plate rim.")
            prev = p

    def record(self, motion, before, after):
        if motion.gripper == "open":
            self.pickup_z = self.pickup_tcp_z = None
            self.lifted = False
        elif motion.gripper == "close" and self.pickup_z is None:
            self.pickup_z = fact(before, self.payload + ".z_m")
            self.pickup_tcp_z = fact(before, "robot.tcp_position")[2]
        z = fact(after, self.payload + ".z_m")
        if (not self.lifted and self.pickup_z is not None and z is not None and z - self.pickup_z >= MIN_RISE
                and fact(after, "robot.gripper_command") == "closed"
                and fact(after, "robot.tcp_position")[2] - self.pickup_tcp_z >= MIN_RISE):
            self.lifted = True
            return True
        return False

    def motion_issue(self, active, task, motion, obs):
        start = np.asarray(fact(obs, "robot.tcp_position"))
        if motion.gripper == "close" and self.pickup_z is None:
            box = self._box(obs)
            if box is None or not self.at_rim(start, box):
                return "Plate rim not confirmed at the closing pose; reobserve before closing."
        if not task.motion_ref:
            return None
        horizontal = np.linalg.norm(np.asarray(motion.target)[:2] - start[:2]) > XY_TOL
        if self.lifted:
            z = fact(obs, self.payload + ".z_m")
            if horizontal and z is not None and z < self.pickup_z + MIN_RISE / 2:
                self.lifted = False
                return "Plate is back at support height. Reobserve and reacquire the rim before lateral travel."
            return None
        past_close = any(t.gripper_target == "close" and active.subtask_states[t.id] == "completed"
                         for t in active.plan.subtasks)
        if past_close and horizontal:
            return "Plate rise not observed after pinch; reobserve or retry a measured rim before carrying."
        return None
