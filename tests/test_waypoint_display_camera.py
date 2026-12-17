from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from jev_robot.waypoint_rgbd import RGBDWaypointAdapter
from jev_robot.waypoint_visuals import capture_legacy_observation, pickup_display_camera


@pytest.mark.parametrize('camera,source', [('wrist', 'feedback'), ('wrist', 'guidance'), ('fixed', 'geometry')])
def test_grasp_markers_use_measurement_camera(tmp_path, camera, source):
    plan = SimpleNamespace(command='pick up', subtasks=[SimpleNamespace(gripper_target='close')],
                           focus_entity_ids=['payload'], expected_effects=[])
    state = {'observation': {'sensor_capture_sha256': 'tick', 'geometry': {'payload': {'measurement_camera': 'fixed'}}},
             'planning_guidance': {}, 'task_spec': {'entities': {'payload': {}}}}
    measurement = {'status': 'measured', 'capture_sha256': 'tick', 'measurement_camera': camera}
    if source == 'feedback':
        state['feedback'] = {'surface_measurement': measurement}
        plan.focus_entity_ids = ['robot']
    if source == 'guidance':
        state['planning_guidance']['wrist_pickup_surface'] = {**measurement, 'target': 'payload'}
    selected = pickup_display_camera(plan, state)
    assert selected == camera
    adapter = RGBDWaypointAdapter(read_camera=None, motion=None)
    for name, intensity, offset in [('fixed', 32, 0.), ('wrist', 128, .25)]:
        pose = np.eye(4)
        pose[0, 3] = offset
        frame = {'rgb': np.full((32, 32, 3), intensity, np.uint8), 'calibration': {
            'name': name, 'width': 32, 'height': 32, 'near_m': .01, 'far_m': 2.,
            'intrinsics': [[20, 0, 16], [0, 20, 16], [0, 0, 1]], 'camera_to_world': pose.tolist()}}
        if name == 'fixed':
            adapter.frame = frame
        else:
            adapter.wrist_frame = frame
    active = SimpleNamespace(id='wp_0001', plan=plan, poses=[{'position': [0., 0., 1.]}])
    for phase in ['before', 'after']:
        record = capture_legacy_observation(adapter, active, {'observation_id': 1}, tmp_path,
                                            camera=selected, capture_phase=phase)
        assert record['camera'] == camera
        assert Image.open(tmp_path / record['image_filename']).getpixel((0, 0))[0] == (128 if camera == 'wrist' else 32)
        if phase == 'before':
            assert record['markers'][0]['pixel'] == [10.5 if camera == 'wrist' else 15.5, 15.5]
        else:
            assert record['markers'] == []
    plan.subtasks[0].gripper_target = 'open'
    assert pickup_display_camera(plan, state) is None
