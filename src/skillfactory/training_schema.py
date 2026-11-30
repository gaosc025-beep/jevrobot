"""Shared storage and model-input contract for recorded robot policies."""
from __future__ import annotations

import json

import numpy as np

SCHEMA_VERSION = 1
DEFAULT_IMAGE_SIZE = 128
IMAGE_SIZES = (64, 128, 256, 512)
CAMERAS = ('agentview', 'wrist')
ROBOT_OBSERVATIONS = {'joint_positions': (7,), 'joint_velocities': (7,),
                      'gripper_positions': (2,), 'gripper_velocities': (2,),
                      'eef_position': (3,), 'eef_quaternion_xyzw': (4,)}
STATE_FIELDS = ('joint_positions', 'gripper_positions', 'eef_position', 'eef_quaternion_xyzw')
STATE_DIM = sum(ROBOT_OBSERVATIONS[key][0] for key in STATE_FIELDS)


def observation_spec(image_size):
    if image_size not in IMAGE_SIZES:
        raise ValueError('Unsupported training image size')
    fields = {key: (shape, 'float32') for key, shape in ROBOT_OBSERVATIONS.items()}
    fields['time_s'] = ((), 'float64')
    for name in CAMERAS:
        fields.update({name + '_rgb': ((image_size, image_size, 3), 'uint8'),
                       name + '_depth': ((image_size, image_size), 'float32'),
                       name + '_depth_valid': ((image_size, image_size), 'uint8'),
                       name + '_intrinsics': ((3, 3), 'float32'),
                       name + '_camera_to_world': ((4, 4), 'float32')})
    return fields


def training_schema(image_size, action_contract):
    return {'id': 'skillfactory.robot_policy', 'version': SCHEMA_VERSION,
            'image_size': image_size, 'observations': {
                key: {'shape': list(shape), 'dtype': dtype}
                for key, (shape, dtype) in observation_spec(image_size).items()},
            'state_fields': list(STATE_FIELDS), 'state_dim': STATE_DIM,
            'model_rgb': 'CHW float32 in [0, 1]', 'model_state': 'float32',
            'model_actions': 'float32 [chunk_size, 7]', 'action_mask': 'bool [chunk_size]',
            'action_contract': action_contract,
            'privileged': 'offline labels only; excluded from model inputs'}


def check_training_schema(file, action_contract):
    """Older files infer the same layout; explicit incompatible profiles fail."""
    if file.attrs.get('schema_version') != SCHEMA_VERSION:
        raise ValueError('Unsupported training schema version')
    if 'record_kind' in file.attrs and 'training_schema' not in file.attrs:
        raise ValueError('New recordings and training datasets require an explicit training schema')
    size = int(file.attrs['image_size']) if 'image_size' in file.attrs else None
    # Original Isaac exports omitted image_size but retained the image raster.
    if size is None:
        demos = list(file['data'])
        if not demos:
            raise ValueError('Empty training dataset')
        size = file[f'data/{demos[0]}/obs/agentview_rgb'].shape[1]
    expected = training_schema(size, action_contract)
    if 'training_schema' in file.attrs and json.loads(file.attrs['training_schema']) != expected:
        raise ValueError('Training schema does not match the recorder/model contract')
    return expected


def check_demo_layout(demo, image_size):
    """Reject fields, shapes and dtypes that the common loader cannot consume."""
    n = int(demo.attrs['num_samples'])
    if n < 1:
        raise ValueError('Empty training demonstration')
    expected = observation_spec(image_size)
    for prefix in ('obs', 'next_obs'):
        if set(demo[prefix]) != set(expected):
            raise ValueError('Unexpected observation fields; check the sensor-only contract')
        for key, (shape, dtype) in expected.items():
            array = demo[prefix + '/' + key]
            if array.shape != (n, *shape) or array.dtype != np.dtype(dtype):
                raise ValueError('Training observation shape/dtype mismatch: ' + prefix + '/' + key)
    for key, shape, dtype in (('actions', (n, 7), 'float32'), ('rewards', (n,), 'float32'),
                              ('dones', (n,), 'uint8')):
        if demo[key].shape != shape or demo[key].dtype != np.dtype(dtype):
            raise ValueError('Training array shape/dtype mismatch: ' + key)
    return n
