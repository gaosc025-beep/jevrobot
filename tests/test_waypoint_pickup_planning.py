from types import SimpleNamespace

import numpy as np

from cap_policy.robotics.perception import unproject_depth
from jev_robot.waypoint_rgbd import RGBDWaypointAdapter, measured_geometry
from jev_robot.waypoint_sensor_geometry import points_in_bounds
from jev_robot.waypoint_sensor_pickup import pickup_context
from jev_robot.waypoint_sensor_views import validate_capture


def test_other_camera_moves_first_grasp_before_any_waypoint_exists():
    target = np.array([[[along, across, .035] for along in np.linspace(-.04, .04, 15)]
                       for across in np.linspace(-.016, .016, 7)])
    surface = {'surface_samples_world_m': target.reshape(-1, 3),
               'bounds': [target.min(axis=(0, 1)), target.max(axis=(0, 1))]}
    tool = {'source': 'robolab_panda_gripper_open_target', 'full_open_inner_pad_gap_m': .08}
    views = {'wrist': (target, None, np.ones(target.shape[:2], bool))}
    for obstacle_x in [.02, -.02]:
        obstacle = np.array([[[obstacle_x + offset, .05, height] for offset in np.linspace(-.008, .008, 8)]
                              for height in np.linspace(.035, .08, 10)])
        views['fixed'] = obstacle, None, None
        context = pickup_context(surface, 'wrist', views, tool)
        best = context['ranked_local_approaches'][0]
        assert best['pinch_tcp_world_m'][0] * obstacle_x < 0
        assert best['entry_tcp_world_m'][2] > best['pinch_tcp_world_m'][2]
        assert context['environment_views']['fixed']['nearby_points'] == 80
    views['fixed'] = obstacle, np.ones(obstacle.shape[:2], bool), None
    assert not pickup_context(surface, 'wrist', views, tool)['ranked_local_approaches']


def test_confirmed_handoff_retains_world_target_and_reverts_on_occlusion():
    adapter = RGBDWaypointAdapter(read_camera=None, motion=None)
    adapter.scene = SimpleNamespace(entities=[SimpleNamespace(id='part', measurement_role='body')])
    adapter.spec = SimpleNamespace(tool={})
    def frame(name, focal, depth=1.):
        return {'rgb': np.zeros((64, 64, 3), np.uint8), 'depth_m': np.full((64, 64), depth),
                'calibration': {'name': name, 'width': 64, 'height': 64, 'near_m': .01, 'far_m': 2.,
                'intrinsics': [[focal, 0, 32], [0, focal, 32], [0, 0, 1]], 'camera_to_world': np.eye(4).tolist()}}
    adapter.frame = frame('fixed', 100)
    mask = np.zeros((64, 64), bool)
    mask[25:39, 25:39] = True
    adapter.tracker.masks['part'] = mask
    adapter.tracker.cloud = unproject_depth(adapter.frame['depth_m'], validate_capture(adapter.frame))
    adapter.surfaces['part'] = measured_geometry(adapter.frame, mask, cloud=adapter.tracker.cloud)
    for focal, depth, expected in [(105, 1., 'fixed'), (200, 1., 'wrist'), (105, 1., 'wrist'), (105, .8, 'fixed')]:
        adapter.wrist_frame, adapter.wrist_cloud = frame('wrist', focal, depth), None
        result = adapter.pickup_planning()['part']
        assert result['contact_measurement_camera'] == expected
        assert set(result['environment_views']) == {'fixed', 'wrist'}
        if expected == 'wrist':
            assert np.allclose(np.asarray(result['contact_surface_samples_world_m'])[:, 2], 1.)
        else:
            assert 'contact_surface_samples_world_m' not in result
    adapter.wrist_frame = None
    result = adapter.pickup_planning()['part']
    assert result['contact_measurement_camera'] == 'fixed' and set(result['environment_views']) == {'fixed'}


def test_pickup_and_verification_follow_order_and_refresh_on_evidence_or_arm_switch(monkeypatch):
    motion = SimpleNamespace(select_arm=lambda side: side == 'right')
    adapter = RGBDWaypointAdapter(read_camera=None, motion=motion, arm_sides=('left', 'right'))
    adapter.check_stop = lambda: None
    adapter.emit = lambda *_: None
    names = ('first', 'second', 'tray', 'opening', 'unrelated')
    adapter.scene = SimpleNamespace(
        entities=[SimpleNamespace(id=name, measurement_role='body') for name in names],
        goals=[SimpleNamespace(criterion='deposit', placement_relation='inside', temporal='achieved_once',
                               entity_ids=[payload, 'tray', 'opening'], after=after)
               for payload, after in [('first', []), ('second', [0])]])
    adapter.spec = SimpleNamespace(tool={}, entities={})
    adapter.placement_relations = {f'goal_{i}': SimpleNamespace(payload=name, container='tray', region='opening')
                                   for i, name in enumerate(names[:2])}
    adapter.frame_digest = adapter.geometry_digest = 'frame-1'
    adapter.capture_control_steps = 1
    adapter.frame = {}
    adapter.tracker.cloud = np.zeros((2, 2, 3))
    adapter.tracker.masks = {name: np.ones((2, 2), bool) for name in names}
    adapter.surfaces = {name: {'target': name} for name in names}
    computed = []

    def pickup(surface, *_):
        computed.append(surface['target'])
        return {}

    monkeypatch.setattr('jev_robot.waypoint_rgbd.pickup_context', pickup)
    options = adapter.pickup_planning()
    assert set(options) == {'first'} and adapter.pickup_planning() is options
    assert set(adapter.evidence_questions()) == {'sensor_goal_0'}
    adapter.apply_evidence({'sensor_goal_0': {'choice': 'satisfied',
        'probabilities': {'satisfied': 1., 'not_satisfied': 0., 'unknown': 0.}}})
    assert adapter.pickup_planning() == {} and not adapter.evidence_questions()
    adapter.capture_control_steps = 2
    adapter.frame_digest = adapter.geometry_digest = 'frame-2'
    adapter.pickup_options = None
    assert set(adapter.evidence_questions()) == {'sensor_goal_1'}
    assert set(adapter.pickup_planning()) == {'second'}
    assert computed == ['first', 'second']
    assert not adapter.select_arm('left') and adapter.pickup_contact_views
    assert adapter.select_arm('right')
    assert not adapter.pickup_contact_views and adapter.pickup_options is None


def test_bounds_keep_boundary_points_and_reject_missing_depth():
    cloud = np.random.default_rng(7).normal(size=(17, 24, 3))
    low, high = np.array([-.5, -.2, 0.]), np.array([.3, .5, .6])
    cloud[0, :4] = low, high, [0, np.nan, .1], [np.inf, 0, .1]
    expected = ((cloud >= low) & (cloud <= high)).all(axis=-1)
    assert np.array_equal(points_in_bounds(cloud, low, high), expected)
