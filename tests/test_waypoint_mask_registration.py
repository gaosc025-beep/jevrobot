from types import SimpleNamespace

import numpy as np
import pytest

from jev_robot.waypoint_rgbd import MaskTracker, RGBDWaypointAdapter, SceneEntityMaskUnresolved, SensorScene, measured_geometry
from jev_robot.waypoint_schema import PlannerAnswer, SurfaceRequest, output_schema
from jev_robot.waypoint_sensor_prompts import planner_envelope_schema
from jev_robot.waypoint_controller import check_wrist_pickup_surface, pending_wrist_pickup


@pytest.mark.parametrize('registered', [True, False])
def test_wrist_pickup_handoff_segments_current_frame(registered):
    adapter = RGBDWaypointAdapter(read_camera=None, motion=None)
    mask = np.zeros((40, 40), bool)
    mask[15:25, 15:25] = True
    frame = {'rgb': np.zeros((40, 40, 3), np.uint8), 'depth_m': np.ones((40, 40)),
             'calibration': {'name': 'wrist', 'width': 40, 'height': 40, 'near_m': .01, 'far_m': 2.,
                'intrinsics': [[100, 0, 20], [0, 100, 20], [0, 0, 1]], 'camera_to_world': np.eye(4).tolist()}}
    adapter.frame_digest, adapter.wrist_frame = 'current', frame
    adapter.spec = SimpleNamespace(tool={}, entities={})
    target = 'object_1' if registered else 'dark item'
    if registered:
        rows, cols = np.nonzero(mask)
        adapter.surfaces[target] = {'surface_samples_world_m': np.column_stack((
            (cols + .5 - 20) / 100, (rows + .5 - 20) / 100, np.ones_like(rows))).tolist()}

    def segment(selected, prompt):
        assert selected is frame
        assert prompt == ([15, 15, 25, 25] if registered else target)
        return {'instances': [{'mask': mask}]}

    adapter.skills = SimpleNamespace(**{('segment_object' if registered else 'segment_object_text'): segment})
    assert adapter.measure_wrist_pickup(target, 'old')['status'] == 'view_unavailable'
    result = adapter.measure_wrist_pickup(target, 'current')
    assert result['measurement_camera'] == 'wrist' and result['capture_sha256'] == 'current'
    assert result['geometry']['depth_points'] == 100 and result['surroundings']['surface_samples_world_m']
    if registered:
        mask[:] = False
        mask[15:19, 15:25] = True
        assert adapter.measure_wrist_pickup(target, 'current')['status'] == 'unresolved_mask'


def test_wrist_handoff_only_for_pending_pickup_and_current_measurement():
    record = {'status': 'completed', 'plan': {'wrist_pickup_target': 'payload'}}
    stamp = {'episode_id': 'episode', 'physics_step': 12}
    observation = {**stamp, 'facts': {}}
    relation = SimpleNamespace(payload='payload', completion_ref='goal.satisfied')
    assert pending_wrist_pickup([record], observation, [relation]) == 'payload'
    assert pending_wrist_pickup([{'status': 'completed', 'plan': {}}], observation, [relation]) is None
    for reference in ['goal.satisfied', 'payload.motion_coupled']:
        observation['facts'] = {reference: {**stamp, 'availability': 'known', 'value': True}}
        assert pending_wrist_pickup([record], observation, [relation]) is None
    spec = SimpleNamespace(entities={'payload': None})
    plan = SimpleNamespace(focus_entity_ids=['payload'], subtasks=[SimpleNamespace(gripper_target='close')])
    plan = SimpleNamespace(plan=plan)
    surface = {'target': 'payload', 'status': 'measured', 'capture_sha256': 'current', 'measurement_camera': 'wrist'}
    check_wrist_pickup_surface(plan, surface, spec, 'current')
    for result in [dict(surface, status='unresolved_mask'), dict(surface, capture_sha256='old')]:
        with pytest.raises(ValueError, match='current wrist mask'):
            check_wrist_pickup_surface(plan, result, spec, 'current')
    assert 'wrist_pickup_target' in output_schema(wrist_pickup=True)['$defs']['MotionWaypoint']['required']
    assert 'wrist_pickup_target' not in output_schema()['$defs']['MotionWaypoint']['properties']


@pytest.mark.parametrize('camera,offset', [('wrist', .25), ('fixed', 0.)])
def test_unregistered_surface_uses_selected_rgb_depth_and_extrinsics(camera, offset):
    adapter = RGBDWaypointAdapter(read_camera=None, motion=None)
    for name, translation in [('fixed', 0.), ('wrist', .25)]:
        pose = np.eye(4)
        pose[0, 3] = translation
        frame = {'rgb': np.zeros((40, 40, 3), np.uint8), 'depth_m': np.ones((40, 40)),
                 'calibration': {'name': name, 'width': 40, 'height': 40, 'near_m': .01, 'far_m': 2.,
                    'intrinsics': [[100, 0, 20], [0, 100, 20], [0, 0, 1]], 'camera_to_world': pose.tolist()}}
        if name == 'fixed':
            adapter.frame = frame
        else:
            adapter.wrist_frame = frame
    selected = adapter.wrist_frame if camera == 'wrist' else adapter.frame
    mask = np.zeros((40, 40), bool)
    mask[15:25, 15:25] = True
    selected['depth_m'][18:23, 25:27] = .99
    selected['depth_m'][14, 18:23] = .98
    selected['robot_self_mask'] = selected['depth_m'] == .98

    class Skills:
        def segment_object(self, frame, box):
            assert frame is selected and box == [15, 15, 25, 25]
            return {'instances': [{'mask': mask}]}

    adapter.skills = Skills()
    adapter.frame_digest = 'capture'
    request = SurfaceRequest(query_id='segment_surface', camera=camera, description='outside item',
                             box_xyxy_pixels=[15, 15, 25, 25])
    assert adapter.measure_surface(request, 'old')['status'] == 'view_unavailable'
    measured = adapter.measure_surface(request, 'capture')
    np.testing.assert_allclose(measured['geometry']['position'], [offset, 0, 1], atol=1e-8)
    assert measured['geometry']['depth_points'] == 100
    surrounding = np.asarray(measured['surroundings']['surface_samples_world_m'])
    assert np.isclose(surrounding[:, 2], .99).any()
    assert not np.isclose(surrounding[:, 2], .98).any()
    target_low, target_high = measured['geometry']['bounds']
    assert not np.all((surrounding >= target_low) & (surrounding <= target_high), axis=1).any()
    selected['depth_m'][mask] = np.nan
    assert adapter.measure_surface(request, 'capture')['status'] == 'unresolved_depth'
    mask[:] = False
    assert adapter.measure_surface(request, 'capture')['status'] == 'unresolved_mask'


def test_surface_request_uses_only_available_cameras_and_needs_no_registered_id():
    schema = planner_envelope_schema(output_schema(surface_cameras=['fixed']))['$defs']
    assert schema['SurfaceRequest']['properties']['camera']['enum'] == ['fixed']
    assert {'$ref': '#/$defs/SurfaceRequest'} in schema['SensorNeedObservationAnswer']['properties'][
        'observation_request']['anyOf']
    assert 'SurfaceRequest' not in output_schema()['$defs']
    answer = PlannerAnswer.model_validate({'status': 'need_observation', 'summary': 'measure unseen item',
        'evidence_refs': [], 'waypoint': None, 'blocking_reason': None, 'observation_request': {
            'query_id': 'segment_surface', 'camera': 'wrist', 'description': 'item on table',
            'box_xyxy_pixels': [3, 8, 24, 30]}})
    assert isinstance(answer.observation_request, SurfaceRequest)


def test_wrist_measurement_remains_available_after_fixed_view_and_snapshot_are_used():
    definitions = planner_envelope_schema(output_schema(surface_cameras=['wrist']),
                                          snapshot_available=False)['$defs']
    assert definitions['SensorNeedObservationAnswer']['properties']['observation_request'] == {
        '$ref': '#/$defs/SurfaceRequest'}
    assert definitions['SurfaceRequest']['properties']['camera']['enum'] == ['wrist']
    exhausted = planner_envelope_schema(output_schema(), snapshot_available=False)
    assert 'SensorNeedObservationAnswer' not in exhausted['$defs']


@pytest.mark.parametrize('crop_candidates', [0, 1, 2])
def test_target_region_retries_empty_sam_box_with_aligned_crop(crop_candidates):
    height, width = 64, 72
    rgb = np.arange(height * width * 3, dtype=np.uint8).reshape(height, width, 3)
    frame = {'rgb': rgb, 'depth_m': np.ones((height, width)), 'calibration': {
        'name': 'fixed', 'width': width, 'height': height,
        'intrinsics': [[60, 0, 36], [0, 60, 32], [0, 0, 1]],
        'camera_to_world': np.eye(4).tolist(), 'near_m': .01, 'far_m': 10.,
    }}
    scene = SensorScene.model_validate({'entities': [
        {'id': 'object_1', 'description': 'bin', 'box_xyxy': [0, 0, 1, 1]},
        {'id': 'object_2', 'description': 'bin interior', 'measurement_role': 'target_region',
         'parent_id': 'object_1', 'box_xyxy': [3 / width, 12 / height, 17 / width, 24 / height]},
    ], 'goals': [{'criterion': 'Object is inside the bin', 'entity_ids': ['object_1', 'object_2']}],
        'blocked_reason': None})

    class Skills:
        def segment_object(self, observation, box):
            if box == [0, 0, width, height]:
                return {'instances': [{'mask': np.ones((height, width), dtype=bool)}]}
            if observation is frame:
                assert box == [3, 12, 17, 24]
                return {'instances': []}
            assert observation['camera']['crop_xyxy_pixels'] == [0, 5, 24, 31]
            np.testing.assert_array_equal(observation['rgb'], rgb[5:31, :24])
            assert box == [3, 7, 17, 19]
            instances = []
            for left in (4, 11)[:crop_candidates]:
                mask = np.zeros((26, 24), dtype=bool)
                mask[8:18, left:left + 5] = True
                instances.append({'mask': mask})
            return {'instances': instances}

    tracker = MaskTracker()
    if crop_candidates != 1:
        with pytest.raises(SceneEntityMaskUnresolved, match='object_2') as failure:
            tracker.initialize(frame, scene, Skills())
        attempts = failure.value.details['segmentation_attempts']
        assert attempts[-1]['localized_candidate_count'] == crop_candidates
        assert not tracker.masks
    else:
        tracker.initialize(frame, scene, Skills())
        expected = np.zeros((height, width), dtype=bool)
        expected[13:23, 4:9] = True
        np.testing.assert_array_equal(tracker.masks['object_2'], expected)
        assert tracker.registration_recoveries[0]['source'] == 'rgb_localized_sam3_crop'
    assert tracker.segmentation_calls == 3


def test_tracking_with_too_few_depth_pixels_retries_then_marks_target_unobserved():
    height, width = 64, 72
    depth = np.ones((height, width))
    frame = {'rgb': np.zeros((height, width, 3), dtype=np.uint8), 'depth_m': depth, 'calibration': {
        'name': 'fixed', 'width': width, 'height': height,
        'intrinsics': [[60, 0, 36], [0, 60, 32], [0, 0, 1]],
        'camera_to_world': np.eye(4).tolist(), 'near_m': .01, 'far_m': 10.,
    }, 'control_steps': 0}
    scene = SensorScene.model_validate({'entities': [
        {'id': 'object_1', 'description': 'bottle', 'box_xyxy': [0, 0, 1, 1]},
    ], 'goals': [{'criterion': 'Bottle is visible', 'entity_ids': ['object_1']}],
        'blocked_reason': None})
    mask = np.zeros(depth.shape, dtype=bool)
    mask[12:22, 20:30] = True

    class Skills:
        def segment_object(self, observation, box):
            return {'instances': [{'mask': mask}]}

    tracker = MaskTracker()
    skills = Skills()
    tracker.initialize(frame, scene, skills)
    depth_with_holes = depth.copy()
    depth_with_holes[14:22, 20:30] = np.nan
    occluded = {**frame, 'depth_m': depth_with_holes, 'control_steps': 1}
    alternate_attempts = []

    def alternate(name, *_):
        alternate_attempts.append(name)
        return None

    masks = tracker.update(occluded, skills, alternate=alternate)
    assert alternate_attempts and set(alternate_attempts) == {'object_1'}
    assert not masks['object_1'].any()
    assert 'object_1' in tracker.temporary_occlusions
    assert tracker.tracking_quality['object_1']['motion_reference_continuous'] is False
    np.testing.assert_array_equal(tracker.support_masks['object_1'], mask)

    restored = {**frame, 'control_steps': 2}
    masks = tracker.update(restored, skills)
    assert 'object_1' not in tracker.temporary_occlusions
    assert measured_geometry(restored, masks['object_1'], cloud=tracker.cloud)['depth_points'] == 100


def test_reworded_wrist_measurement_requires_current_box_and_actual_pinch():
    from jev_robot.waypoint_controller import wrist_measurement_for_target

    target = "small dark object"
    request = SimpleNamespace(camera="wrist", description="dark oval with a white stripe")
    spec = SimpleNamespace(entities={"object_1": None, "object_2": None},
                           tool={"geometry": {"contact_pad_midpoint_tcp": [.01, 0., 0.]}})
    measured = {"status": "measured", "measurement_camera": "wrist", "capture_sha256": "current",
                "geometry": {"bounds": [[.098, .208, .298], [.102, .212, .302]]}}
    corrected = wrist_measurement_for_target(target, request, measured, spec, "current")
    assert corrected["measured_description"] == request.description
    assert wrist_measurement_for_target(target, request, measured, spec, "other") is None
    assert wrist_measurement_for_target("object_1", request, measured, spec, "current") is None
    request.description = "object_2"
    assert wrist_measurement_for_target("object_1", request, measured, spec, "current") is None
    assert wrist_measurement_for_target(target, request, measured, spec, "current") is None
    assert wrist_measurement_for_target("object_2", request, measured, spec, "current") == measured
    request.camera = "fixed"
    assert wrist_measurement_for_target("object_2", request, measured, spec, "current") is None

    rotated = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    def pose(position, axes, turn=False):
        return dict(position=np.array(position), position_basis=rotated, position_mask=axes,
                    orientation_constrained=turn, orientation=rotated)

    plan = SimpleNamespace(subtasks=[
        SimpleNamespace(gripper_target=None, motion_ref="motion", end_pose_index=1),
        SimpleNamespace(gripper_target="close"),
        SimpleNamespace(gripper_target=None, motion_ref="motion", end_pose_index=2)])
    active = SimpleNamespace(plan=plan, start_pose={"position": [0., 0., 0.], "orientation": np.eye(3)},
        poses=[pose([.1, .2, .4], [True, True, True], True), pose([9., .2, .3], [True, False, True]),
               pose([.1, .2, .8], [True, True, True])])
    check_wrist_pickup_surface(active, {"target": target, **corrected}, spec, "current")
    active.poses[0]["position"][0] = .16
    with pytest.raises(ValueError, match="pinch"):
        check_wrist_pickup_surface(active, {"target": target, **corrected}, spec, "current")
