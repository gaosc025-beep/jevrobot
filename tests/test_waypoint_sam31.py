import numpy as np
import pytest

from jev_robot.client import JevError
from jev_robot.waypoint_rgbd import MaskTracker, SensorScene, measured_geometry
from jev_robot.waypoint_sensor_geometry import coherent_depth_mask
from jev_robot.waypoint_sensor_tool import panda_hand_overlap
from skillfactory.tools.segmentation import ToolError


class VideoSkills:
    def __init__(self, mask, predictions):
        self.mask = mask
        self.predictions = iter(predictions)
        self.frame_index = 0
        self.closed = False

    def segment_object(self, frame, box):
        return {'instances': [{'mask': self.mask}]}

    def start_video_tracking(self, rgb, masks):
        np.testing.assert_array_equal(masks['object_1'], self.mask)
        return self

    def update(self, rgb):
        self.frame_index += 1
        mask = next(self.predictions)
        if isinstance(mask, Exception):
            raise mask
        return {} if mask is None else {'object_1': {'mask': mask, 'score': .99}}

    def close(self):
        self.closed = True


@pytest.fixture
def observations():
    height, width = 48, 64
    depth = np.ones((height, width))
    rgb = np.zeros((height, width, 3), dtype=np.uint8)
    mask = np.zeros(depth.shape, dtype=bool)
    mask[12:26, 16:30] = True
    rgb[mask] = np.random.default_rng(17).integers(80, 255, (mask.sum(), 3), dtype=np.uint8)
    frame = {'rgb': rgb, 'depth_m': depth, 'control_steps': 0, 'calibration': {
        'name': 'fixed', 'width': width, 'height': height, 'near_m': .01, 'far_m': 5,
        'intrinsics': [[100, 0, 32], [0, 100, 24], [0, 0, 1]],
        'camera_to_world': np.eye(4).tolist()}}
    scene = SensorScene.model_validate({'entities': [
        {'id': 'object_1', 'description': 'block', 'box_xyxy': [0, 0, 1, 1]},
    ], 'goals': [{'criterion': 'Block is visible', 'entity_ids': ['object_1']}], 'blocked_reason': None})
    return frame, scene, mask


def test_video_masks_move_and_recover_without_reusing_missing_measurements(observations):
    frame, scene, mask = observations
    moved_mask = np.roll(mask, 5, axis=1)
    skills = VideoSkills(mask, [moved_mask, None, moved_mask, moved_mask])
    tracker = MaskTracker()
    tracker.initialize(frame, scene, skills)
    moved = {**frame, 'rgb': np.roll(frame['rgb'], 5, axis=1), 'control_steps': 1}
    masks = tracker.update(moved, skills)
    np.testing.assert_array_equal(masks['object_1'], moved_mask)
    np.testing.assert_allclose(tracker.visual_motion['object_1']['translation_world_m'], [.05, 0, 0], atol=1e-6)
    motion = tracker.visual_motion['object_1'].copy()
    tracker.update(moved, skills)
    assert skills.frame_index == 1 and tracker.visual_motion['object_1'] == motion

    gone = {**moved, 'rgb': np.zeros_like(frame['rgb']), 'control_steps': 2}
    assert not tracker.update(gone, skills)['object_1'].any()
    assert tracker.tracking_quality['object_1']['tracking_unavailable_reason'] == 'no_current_sam31_mask'
    assert 'object_1' in tracker.temporary_occlusions
    epoch = tracker.visual_motion['object_1']['epoch']
    assert epoch > motion['epoch']

    restored = {**moved, 'control_steps': 3}
    masks = tracker.update(restored, skills)
    assert measured_geometry(restored, masks['object_1'], cloud=tracker.cloud)['depth_points'] == moved_mask.sum()
    assert 'object_1' not in tracker.temporary_occlusions
    assert tracker.visual_motion['object_1']['epoch'] == epoch
    assert tracker.visual_motion['object_1']['translation_world_m'] == [0, 0, 0]

    robot_masked = {**restored, 'robot_self_mask': moved_mask}
    assert not tracker.update(robot_masked, skills)['object_1'].any()
    assert tracker.tracking_quality['object_1']['tracking_unavailable_reason'] == 'insufficient_current_depth_support'
    assert skills.frame_index == 3
    tracker.close()
    assert skills.closed


def test_hand_dominated_track_breaks_motion_and_recovers_without_resegmenting(observations):
    frame, scene, mask = observations
    hands = {'eef_position': [0., 0., 1.08], 'eef_quaternion_xyzw': [0., 0., 0., 1.],
             'gripper_positions': [.03, .03]}
    # The same projected patch first lies on the palm, then between the pads.
    frame['calibration']['intrinsics'] = [[600, 0, 23], [0, 600, 19], [0, 0, 1]]
    skills = VideoSkills(mask, [mask, mask])
    tracker = MaskTracker()
    tracker.initialize(frame, scene, skills)
    before = tracker.visual_motion['object_1']['epoch']
    occluded = {**frame, 'rgb': 255 - frame['rgb'], 'control_steps': 1}
    assert not tracker.update(occluded, skills, on_hand=panda_hand_overlap(hands))['object_1'].any()
    assert tracker.tracking_quality['object_1']['tracking_unavailable_reason'] == 'tracked_robot_hand'
    assert tracker.visual_motion['object_1']['epoch'] > before
    hands['eef_position'][-1] = 1.
    restored = tracker.update({**frame, 'control_steps': 2}, skills, on_hand=panda_hand_overlap(hands))
    np.testing.assert_array_equal(restored['object_1'], mask)
    assert tracker.tracking_quality['object_1']['motion_reference_continuous'] is False
    assert not tracker.temporary_occlusions and tracker.segmentation_calls == 1
    tracker.close()


def test_hand_filter_preserves_partial_coverage_and_pad_gap():
    on_hand = panda_hand_overlap({'eef_position': [0., 0., 0.],
        'eef_quaternion_xyzw': [0., 0., 1., 0.], 'gripper_positions': [.02, .02]})
    fingers = [[0., .021, 0.], [0., -.021, 0.]]
    between = [[0., .0195, 0.], [0., -.0195, 0.]]
    assert on_hand(np.array(fingers))
    assert not on_hand(np.array(between + fingers))


def test_visible_handle_inside_finger_envelope_keeps_its_own_measurement(observations):
    frame, scene, mask = observations
    scene.entities[0].measurement_role = "interaction_feature"
    scene.entities[0].description = "cup handle"
    skills = VideoSkills(mask, [mask])
    tracker = MaskTracker()
    tracker.initialize(frame, scene, skills)
    moved = {**frame, "rgb": 255 - frame["rgb"], "control_steps": 1}
    masks = tracker.update(moved, skills, on_hand=lambda points: True)
    np.testing.assert_array_equal(masks["object_1"], mask)
    assert not tracker.temporary_occlusions
    tracker.close()


def test_service_failure_cannot_return_stale_fixed_geometry(observations):
    frame, scene, mask = observations
    skills = VideoSkills(mask, [ToolError('connection lost')])
    tracker = MaskTracker()
    tracker.initialize(frame, scene, skills)
    with pytest.raises(JevError, match='re-register'):
        tracker.update({**frame, 'rgb': np.roll(frame['rgb'], 5, axis=1)}, skills)
    assert skills.closed
    with pytest.raises(JevError, match='re-register'):
        tracker.update(frame, skills)


def test_registration_and_tracking_use_the_same_depth_support(observations):
    frame, scene, mask = observations
    rows, columns = np.nonzero(mask)
    frame['depth_m'][rows[:5], columns[:5]] = [.01, .005, 5., np.nan, np.inf]
    frame['depth_m'][rows[-1], columns[-1]] = 3.
    expected = measured_geometry(frame, mask, detailed=False)
    class ClippedVideoSkills(VideoSkills):
        def start_video_tracking(self, rgb, masks):
            assert masks['object_1'].sum() == expected['depth_points']
            return self

    skills = ClippedVideoSkills(mask, [mask])
    tracker = MaskTracker()
    tracker.initialize(frame, scene, skills)
    for tick in range(2):
        if tick:
            tracker.update({**frame, 'rgb': 255 - frame['rgb']}, skills)
        quality = tracker.tracking_quality['object_1']
        assert quality['visible_pixels'] == tracker.masks['object_1'].sum() == mask.sum() - 6
        assert quality['mask_pixels'] == expected['mask_pixels']
        assert quality['depth_valid_ratio'] == expected['depth_valid_ratio']
        assert quality['depth_filter'] == expected['depth_filter']


def test_depth_only_updates_project_windows_and_invalidate_full_cloud(observations, monkeypatch):
    frame, scene, mask = observations
    skills = VideoSkills(mask, [])
    tracker = MaskTracker()
    tracker.initialize(frame, scene, skills)
    original = tracker.cloud.copy()
    project = tracker._fixed_cloud
    shapes = []

    def record(depth, calibration, rays):
        shapes.append(depth.shape)
        return project(depth, calibration, rays)

    monkeypatch.setattr(tracker, '_fixed_cloud', record)
    for distance in (1.02, 1.04):
        depth = np.full_like(frame['depth_m'], distance)
        tracker.update({**frame, 'depth_m': depth}, skills)
        assert shapes and all(shape == (14, 14) for shape in shapes)
        full = tracker.cloud
        assert shapes[-1] == depth.shape and tracker.cloud is full
        np.testing.assert_allclose(full, original * distance)
        shapes.clear()
    assert skills.frame_index == 0


def test_depth_components_do_not_bridge_diagonals_or_depth_jumps():
    mask = np.ones((12, 12), dtype=bool)
    mask[6:, :6] = False
    mask[:6, 6:] = False
    cloud = np.zeros((*mask.shape, 3))
    cloud[:, 9:, 2] = 1
    anchors = np.zeros_like(mask)
    anchors[6:, 6:9] = True
    valid, quality = coherent_depth_mask(mask, cloud, minimum_points=8, anchors=anchors)
    np.testing.assert_array_equal(valid, anchors)
    assert quality['substantial_components'] == 3 and quality['anchored_components'] == 1
