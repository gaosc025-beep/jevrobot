"""World-frame CaP commands to upstream root-frame Franka absolute IK actions."""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

TRANSLATION_SCALE_M = .05
ROTATION_SCALE_RAD = .5


def ik_action(action, position, orientation, base, *, grasp_offset_m=0.):
    action = np.asarray(action, dtype=float)
    if action.shape != (7,) or not np.isfinite(action).all() or np.abs(action).max() > 1.000001:
        raise ValueError('RoboLab action must contain seven finite normalized values')
    rotation_world = Rotation.from_rotvec(ROTATION_SCALE_RAD * action[3:6]).as_matrix() @ orientation
    # Native IK controls panda_hand, not the offset grasp center exposed to CaP.
    hand_target = position + TRANSLATION_SCALE_M * action[:3] - rotation_world @ np.array([0., 0., grasp_offset_m])
    target = base[:3, :3].T @ (hand_target - base[:3, 3])
    rotation = base[:3, :3].T @ rotation_world
    quat_wxyz = Rotation.from_matrix(rotation).as_quat()[[3, 0, 1, 2]]
    # CaP: -1=open/+1=close; IsaacLab BinaryJointPositionAction: +1=open/-1=close.
    return np.r_[target, quat_wxyz, -action[6]]


class StationaryKinematicTargets:
    """Keep upstream stationary kinematic fixtures at their authored poses in Sim 6."""

    def __init__(self, env):
        import torch
        from isaacsim.core.utils.stage import get_current_stage
        from pxr import UsdPhysics

        stage = get_current_stage()
        paths = [path for asset in env.scene.extras.values() for path in asset.prim_paths
                 if UsdPhysics.RigidBodyAPI(stage.GetPrimAtPath(path)).GetKinematicEnabledAttr().Get()]
        self.view = env.sim.physics_sim_view.create_rigid_body_view(paths) if paths else None
        if self.view is not None:
            self.poses = self.view.get_transforms().clone()
            self.indices = torch.arange(self.view.count, dtype=torch.int32, device=env.device)

    def apply(self):
        if self.view is not None:
            # Updating only the target still lets the legacy CPU pipeline jump
            # fixtures to zero. Publish both at every physics boundary.
            self.view.set_transforms(self.poses, self.indices)
            self.view.set_kinematic_targets(self.poses, self.indices)


def franka_ik_action_type():
    """Retain native Lab IK, with the Sim 6 tensor compatibility kept local."""
    import torch
    from isaaclab.envs.mdp.actions.task_space_actions import DifferentialInverseKinematicsAction
    from isaaclab.utils.math import quat_apply, skew_symmetric_matrix
    from skillfactory.runtime_profile import runtime_versions

    sim6 = runtime_versions()['isaacsim'] == '6.0.0.1'

    class RoboLabIKAction(DifferentialInverseKinematicsAction):
        def __init__(self, cfg, env):
            super().__init__(cfg, env)
            self.stationary_targets = StationaryKinematicTargets(env) if sim6 else None

        @property
        def jacobian_w(self):
            jacobian = super().jacobian_w.clone()
            if sim6:
                # Sim 6 returns COM linear velocities; native IK needs the
                # panda_hand link origin. Keep angular velocities world-frame.
                offset = quat_apply(self._asset.data.body_quat_w[:, self._body_idx],
                                    self._asset.data.body_com_pos_b[:, self._body_idx])
                jacobian[:, :3] += torch.bmm(skew_symmetric_matrix(offset), jacobian[:, 3:])
            return jacobian

        def apply_actions(self):
            super().apply_actions()
            if self.stationary_targets is not None:
                self.stationary_targets.apply()

    return RoboLabIKAction
