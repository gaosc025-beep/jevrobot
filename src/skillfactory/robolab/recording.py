"""Control-aligned RoboLab recording; simulation truth is stored only as offline labels."""
from __future__ import annotations

import hashlib
import json

import numpy as np

from skillfactory.robolab.primitives import RoboLabRobotPrimitives
from skillfactory.recording import ACTION_CONTRACT, TrajectoryRecorder

ROBOLAB_ACTION_CONTRACT = {**ACTION_CONTRACT, 'controller': 'RoboLab Franka differential IK',
                          'physics_hz': 120}


def scene_description(world):
    """Actual reset poses, without seed/RNG/time; identical scenes share a split."""
    from skillfactory.robolab.environment import cpu
    scene = {}
    for name, obj in sorted(world.env.scene.rigid_objects.items()):
        scene[name] = np.round(cpu(obj.data.root_state_w[0, :7]), 5).tolist()
    scene['robot_joints'] = np.round(cpu(world.robot.data.joint_pos[0]), 5).tolist()
    return scene


def scene_fingerprint(scene):
    return hashlib.sha256(json.dumps(scene, sort_keys=True).encode()).hexdigest()


class RoboLabTrajectoryRecorder(TrajectoryRecorder):
    @property
    def world(self):
        return self.robot._sensors.world

    @property
    def action_contract(self):
        return ROBOLAB_ACTION_CONTRACT

    def save_checkpoint(self, path):
        from skillfactory.robolab.checkpoint import RoboLabCheckpoint
        RoboLabCheckpoint(self.world, self.robot).save(path)

    def calibration(self, name):
        return self.world.camera_calibration(name)

    def extra_metadata(self):
        scene = scene_description(self.world)
        trial = self.config.get('code_trial') or {}
        self.start_tick = self.world.control_ticks
        return {'backend': 'robolab', 'initial_scene': scene,
                'scene_group': self.config.get('episode_scene_group', scene_fingerprint(scene)),
                'execution_id': trial.get('task_execution_id', self.config.get('execution_id')),
                'step_id': trial.get('step_id'), 'run_id': self.directory.name,
                'code_id': trial.get('code_id', self.config['program'].get('id')),
                'recovery_number': trial.get('repair_number', 0),
                'restored_from': self.config.get('_restore_checkpoint') or trial.get('continued_from'),
                'initial_control_tick': self.start_tick,
                'collection_mode': self.config.get('collection_mode', 'online_cap'),
                'pipeline_context': self.config.get('pipeline_context'),
                'perception_source_hash': self.config['program'].get('source_hash'),
                'privileged_pose_layout': 'root world XYZ then WXYZ; offline scoring/replay only'}

    def observation(self):
        # Refresh RTX without stepping physics. The public policy and recordings
        # read the same RGB-D buffers and calibrated eye-in-hand mount.
        self.world.ensure_camera_frame()
        result = super().observation()
        result['time_s'] = np.asarray(self.world.control_ticks / 20., dtype=np.float64)
        return result

    def privileged(self):
        from skillfactory.robolab.environment import cpu
        return {name + '_pose_after': cpu(obj.data.root_state_w[0, :7]).astype(np.float32)
                for name, obj in sorted(self.world.env.scene.rigid_objects.items())}


class RecordedRoboLabRobot(RoboLabRobotPrimitives):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        recorder = getattr(self._sensors.world, 'trajectory_recorder', None)
        if recorder and self.run_dir == recorder.directory:
            recorder.robot = self

    def _step(self, action):
        world = self._sensors.world
        recorder = getattr(world, 'trajectory_recorder', None)
        before = world.control_ticks
        try:
            super()._step(action)
        finally:
            # Cancellation after env.step must retain that real transition.
            # Commands following official termination advance no physics, and
            # must never be exported as fictitious 20 Hz training actions.
            if recorder and recorder.active and world.control_ticks == before + 1:
                recorder.append(action)
