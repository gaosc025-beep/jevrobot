"""Control-aligned, streaming HDF5 recording over Milestone 1 robot primitives."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from skillfactory.checkpoint import IsaacCheckpoint
from skillfactory.environment import IsaacRobot
from skillfactory.training_schema import (
    CAMERAS,
    DEFAULT_IMAGE_SIZE,
    IMAGE_SIZES,
    ROBOT_OBSERVATIONS,
    SCHEMA_VERSION,
    training_schema,
)

ACTION_CONTRACT = {'shape': [7], 'range': [-1., 1.], 'control_hz': 20,
                   'frame': 'world', 'translation_scale_m': .05, 'rotation_scale_rad': .5,
                   'rotation_representation': 'rotation_vector', 'gripper': '+1 close, -1 open',
                   'alignment': 'obs[t] -> actions[t] -> next_obs[t]',
                   'controller': 'Franka RMPflow', 'physics_hz': 60}


class TrajectoryRecorder:
    def __init__(self, directory, config):
        self.directory = Path(directory)
        self.config = config
        self.size = config.get('trajectory_image_size', DEFAULT_IMAGE_SIZE)
        if self.size not in IMAGE_SIZES:
            raise ValueError('Trajectory image size must divide 512: 64, 128, 256 or 512')
        self.active = False
        self.robot = self.file = self.demo = self.previous = None
        self.phase = 'policy'
        self.count = 0

    @property
    def action_contract(self):
        return ACTION_CONTRACT

    def save_checkpoint(self, path):
        IsaacCheckpoint(self.robot._sensors.env, self.robot).save(path)

    def calibration(self, name):
        env = self.robot._sensors.env
        return env.calibrations[name] if name == 'agentview' else env.wrist_model.at_pose(*self.robot._pose())

    def extra_metadata(self):
        return {}

    def privileged(self):
        position, orientation = self.robot._sensors.env.cube.get_world_pose()
        return {'object_pose_after': np.r_[position, orientation].astype(np.float32)}

    def begin(self):
        import h5py

        if self.active:
            return
        if self.robot is None:
            raise RuntimeError('Recorder has no policy robot')
        self.directory.mkdir(parents=True, exist_ok=True)
        self.save_checkpoint(self.directory / 'checkpoints/trajectory-start.json')
        self.file = h5py.File(self.directory / 'trajectory.partial.hdf5', 'w')
        self.file.attrs.update(schema_version=SCHEMA_VERSION, action_contract=json.dumps(self.action_contract),
                               image_size=self.size, record_kind='trajectory',
                               training_schema=json.dumps(training_schema(self.size, self.action_contract)))
        self.demo = self.file.create_group('data/demo_0')
        calibration_path = self.directory / 'calibration' / 'report.json'
        motion_calibration = self.config.get('motion_calibration')
        if motion_calibration is None and calibration_path.is_file():
            motion_calibration = json.loads(calibration_path.read_text())
        self.demo.attrs['metadata'] = json.dumps({
            'task': self.config['task'], 'seed': self.config.get('seed'),
            'program': self.config['program'], 'code_trial': self.config.get('code_trial'),
            'initial_checkpoint': 'checkpoints/trajectory-start.json',
            'motion_calibration': motion_calibration,
            'sensor_source': 'RGB-D and joint encoders with FK',
            'runtime_versions': json.loads((self.directory / 'environment.json').read_text()).get('versions', {})
                                if (self.directory / 'environment.json').is_file() else {},
            'privileged_pose_layout': 'world XYZ meters then quaternion WXYZ; replay/scoring only',
            'perception_source_hash': hashlib.sha256(
                Path(__file__).with_name('experts.py').read_bytes()).hexdigest(),
            'depth_units': 'meters; invalid pixels are zero with a separate validity mask',
            **self.extra_metadata()})
        self.active = True
        self.previous = self.observation()

    def observation(self):
        robot = self.robot
        state = robot.get_robot_state()
        result = {key: np.asarray(state[key], dtype=np.float32) for key in ROBOT_OBSERVATIONS}
        result['time_s'] = np.asarray(state['control_steps'] / 20, dtype=np.float64)
        stride = 512 // self.size
        for name in CAMERAS:
            calibration = self.calibration(name)
            rgb, depth = robot._sensors.read_rgbd(calibration)
            rgb, depth = rgb[::stride, ::stride].copy(), depth[::stride, ::stride].copy()
            valid = np.isfinite(depth) & (depth > 0)
            result[name + '_rgb'] = rgb
            result[name + '_depth'] = np.where(valid, depth, 0.).astype(np.float32)
            result[name + '_depth_valid'] = valid.astype(np.uint8)
            intrinsics = calibration.intrinsics.copy()
            # Nearest sampling at old pixel 0, stride, ...; both rasters use
            # pixel-center coordinates (column + 0.5, row + 0.5).
            intrinsics[0, 2] += (stride - 1) / 2
            intrinsics[1, 2] += (stride - 1) / 2
            intrinsics[:2] /= stride
            result[name + '_intrinsics'] = intrinsics.astype(np.float32)
            result[name + '_camera_to_world'] = calibration.camera_to_world.astype(np.float32)
        return result

    def _append(self, name, value):
        value = np.asarray(value)
        if name not in self.demo:
            self.demo.create_dataset(name, shape=(0, *value.shape), maxshape=(None, *value.shape),
                                     chunks=(1, *value.shape), dtype=value.dtype,
                                     compression='lzf' if value.ndim else None)
        dataset = self.demo[name]
        dataset.resize(dataset.shape[0] + 1, axis=0)
        dataset[-1] = value

    def append(self, action):
        next_observation = self.observation()
        for prefix, observation in [('obs', self.previous), ('next_obs', next_observation)]:
            for key, value in observation.items():
                self._append(prefix + '/' + key, value)
        self._append('actions', np.asarray(action, dtype=np.float32))
        self._append('phase', np.asarray(self.phase.encode(), dtype='S48'))
        for key, value in self.privileged().items():
            self._append('privileged/' + key, value)
        self.count += 1
        self.previous = next_observation

    def finish(self, result):
        self.active = False
        if self.file is None:
            return
        try:
            self.demo.attrs.update(num_samples=self.count, seed=self.config.get('seed', 0),
                                   success=result.get('task_success') is True,
                                   result=json.dumps(result))
            n = self.count
            rewards = np.zeros(n, dtype=np.float32)
            dones = np.zeros(n, dtype=np.uint8)
            if n:
                rewards[-1] = float(result.get('task_success') is True)
                dones[-1] = 1
            self.demo.create_dataset('rewards', data=rewards)
            self.demo.create_dataset('dones', data=dones)
            self.file['data'].attrs['total'] = n
            self.file.flush()
        finally:
            self.file.close()
            self.file = None
        (self.directory / 'trajectory.partial.hdf5').replace(self.directory / 'trajectory.hdf5')


class RecordedIsaacRobot(IsaacRobot):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        recorder = getattr(self._sensors.env, 'trajectory_recorder', None)
        if recorder and self.run_dir == recorder.directory:
            recorder.robot = self

    def _step(self, action):
        recorder = getattr(self._sensors.env, 'trajectory_recorder', None)
        super()._step(action)
        if recorder and recorder.active:
            recorder.append(action)


class RecordingEvents:
    def __init__(self, events, recorder):
        self.events, self.recorder = events, recorder
        self.finalizing = False

    def put(self, event):
        data = event.get('data') or {}
        recorder = self.recorder
        if event['type'] == 'status' and event.get('phase') == 'running':
            recorder.begin()
        if event['type'] == 'task_finalization_start':
            self.finalizing = True
        if event['type'] == 'primitive_start':
            recorder.phase = ('finalization/' if self.finalizing else '') + data.get('name', 'policy')
        if event['type'] == 'finished':
            recorder.finish(data)
        self.events.put(event)
