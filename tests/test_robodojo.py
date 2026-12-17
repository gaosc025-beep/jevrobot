import tempfile
import unittest
from threading import Event
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import numpy as np

from jev_robot.app import StartRequest, start_waypoint
from jev_robot.embodied_motion import MotionRejected
from jev_robot.robodojo import tasks
from jev_robot.robodojo_robot import RoboDojoRobot
from jev_robot.robodojo_worker import evaluate
from jev_robot.runtime import create_service
from jev_robot.waypoint_control import ActiveWaypoint, PlanFieldError, validate_answer
from jev_robot.waypoint_planner import planner_output_schema
from jev_robot.waypoint_rgbd import RGBDWaypointAdapter
from jev_robot.waypoint_schema import ARM_SELECTION, PlannerAnswer
from jev_robot.waypoint_sensor_wire import sensor_wire_schema
from jev_robot.waypoint_skills import load_applicable_skills
from jev_robot.waypoint_task import Entity, Metric, TaskSpec


class RoboDojoCatalogTest(unittest.TestCase):
    def test_catalog_has_every_variant_and_seed(self):
        catalog = {task['id']: task for task in tasks()}
        self.assertEqual(len(catalog), 54)
        self.assertEqual(sum(task['init_state_count'] for task in catalog.values()) * 3, 8070)
        self.assertEqual(sum(name.endswith('_random') for name in catalog), 12)
        self.assertTrue(all(task['seed_choices'] == [0, 1, 2] for task in catalog.values()))

    def test_restricts_invalid_seeds_and_truth_before_running(self):
        with tempfile.TemporaryDirectory() as path:
            runs = create_service(path)
            try:
                task = 'robodojo/stack_bowls'
                with self.assertRaisesRegex(ValueError, 'seed must be'):
                    start_waypoint(runs, StartRequest(task_id=task, preview=True, seed=7))
                with self.assertRaisesRegex(ValueError, 'requires the RGB-D'):
                    start_waypoint(runs, StartRequest(task_id=task, consent=True, use_simulator_truth=True))
            finally:
                runs.close()


class NativeEvaluationTest(unittest.TestCase):
    def test_final_uses_native_partial_score(self):
        reward = Mock()
        reward.get_reward.return_value = [0.5]
        reward.get_score.return_value = [25]
        world = SimpleNamespace(reward_manager=reward, success=[False], end_flag=[False],
                                take_action_cnt=[8], unstable_envs=set())
        result = evaluate(world, final=True)
        reward.get_reward.assert_called_once_with(final_check=True, env_idx_list=[0])
        self.assertEqual(result['score'], 0.25)
        self.assertFalse(result['task_success'])
        self.assertFalse(result['policy_access'])

    def test_completed_and_unstable_episodes(self):
        world = SimpleNamespace(reward_manager=Mock(), success=[True], end_flag=[True],
                                take_action_cnt=[9], unstable_envs=set())
        self.assertEqual(evaluate(world, final=True)['score'], 1.0)
        world.unstable_envs.add(0)
        with self.assertRaisesRegex(RuntimeError, 'unstable'):
            evaluate(world, final=True)


class RoboDojoArmSelectionTest(unittest.TestCase):
    def test_push_suggests_arm_that_reaches_block(self):
        robot = RoboDojoRobot.__new__(RoboDojoRobot)
        robot.arms = {'left': 'left', 'right': 'right'}
        robot.arm_side, robot.arm_selection = 'right', None
        robot.control_steps, robot.stop_event = 0, Event()
        robot._pose = lambda arm: (np.array([-.3 if arm == 'left' else .3, 0., 1.]), None)
        robot._solve_pose = Mock(side_effect=lambda arm, point, rotation:
                                 np.zeros(6) if arm == 'left' or point[0] >= -.15 else None)
        scene = SimpleNamespace(entities=[SimpleNamespace(id='block', measurement_role='body'),
                                          SimpleNamespace(id='pad', measurement_role='target_region')],
                                goals=[SimpleNamespace(entity_ids=['block', 'pad'])])
        tracker = SimpleNamespace(masks={'block': None, 'pad': None}, cloud=None)
        with patch('jev_robot.robodojo_robot.measured_geometry', side_effect=[
                {'position': [-.43, 0., .78]}, {'position': [-.1, 0., .77]}]):
            result = robot._select_push_arm(None, scene, tracker)
        self.assertEqual(robot.arm, 'left')
        self.assertEqual(result['candidates']['left']['reachable_probes'], [True, True, True])
        self.assertEqual(result['candidates']['right']['reachable_probes'], [False, False, True])
        robot._solve_pose.reset_mock()
        robot.control_steps = 1
        self.assertIs(robot._select_push_arm(None, scene, tracker), result)
        robot._solve_pose.assert_not_called()

    def test_ik_normalizes_revolute_angles_near_the_current_pose(self):
        robot = RoboDojoRobot.__new__(RoboDojoRobot)
        arm = SimpleNamespace(robot_name='x5', gripper_bias=0.1, entity_origin_pose=[], arm_joint_indices=[0, 1])
        solver = Mock()
        solver.solve_ik_to_joint.return_value = {'status': 'Success', 'joint_value': [2 * np.pi + .2, 3.13]}
        limits = MagicMock()
        limits.__getitem__.return_value.cpu().numpy.return_value = np.array([[-10., 10.], [-3.14, 3.14]])
        device = SimpleNamespace(data=SimpleNamespace(soft_joint_pos_limits=[limits]))
        robot.manager = SimpleNamespace(ik_solver={'x5': solver}, robot_list=[arm], robot_key=[device])
        joints = robot._solve_pose(arm, np.zeros(3), np.eye(3), reference=np.array([0., -3.13]))
        np.testing.assert_allclose(joints, [.2, 3.13])

    def test_joint_route_subdivides_a_detour_and_rejects_if_no_continuous_ik_exists(self):
        robot = RoboDojoRobot.__new__(RoboDojoRobot)
        robot.arms, robot.arm_side, robot.stop_event = {'left': object()}, 'left', Event()
        start, target, orientation = np.zeros(3), np.array([.2, 0., 0.]), np.eye(3)
        robot._solve_pose = lambda arm, point, rotation, reference: np.array([point[0], point[0] ** 2, 0.])

        def preview(arm, joints, tcp, rotation):
            points = joints.copy()
            points[:, 1] = 4 * (joints[:, 1] - joints[:, 0] ** 2)
            return points, np.repeat(orientation[None], len(points), axis=0)

        robot._preview_tcp_path = preview
        goal, samples = robot._joint_route(start, start, orientation, target, orientation, 12)
        np.testing.assert_allclose(samples[-1], goal)
        self.assertLess(np.max(np.abs(preview(None, samples, start, orientation)[0][:, 1])), .03)
        robot._solve_pose = Mock(return_value=None)
        with self.assertRaisesRegex(MotionRejected, 'could not follow') as rejected:
            robot._joint_route(start, start, orientation, target, orientation, 12)
        self.assertFalse(rejected.exception.details['physics_advanced'])

    def test_planning_skill_and_required_arm_follow_backend_capability(self):
        spec = TaskSpec(task_id='test', instruction='Move the block.', source='robot_sensors/rgbd_and_encoders',
                        entities={'robot': Entity(id='robot', kind='robot', interactive=False)}, role_bindings={},
                        goal_tree={'id': 'goal'}, terminal_policy={}, capabilities=[], unsupported=[], metrics={},
                        frames=['world'], tool={})
        for arms in (False, True):
            with self.subTest(arms=arms):
                spec.capabilities = [ARM_SELECTION] if arms else []
                state = {'task_spec': spec.model_dump()}
                skills = load_applicable_skills(state, sensor_mode=True)
                self.assertEqual([skill['id'] for skill in skills], ['bimanual'] if arms else [])
                schema = sensor_wire_schema(planner_output_schema(state))
                for name in ('MotionWaypoint', 'StationaryWaypoint'):
                    branch = schema['$defs'][name]
                    self.assertEqual('arm' in branch['required'], arms)
                    if arms:
                        self.assertEqual(branch['properties']['arm']['enum'], ['left', 'right'])

    def test_switch_keeps_donor_gripper_and_rebases_robot_feedback(self):
        robot = RoboDojoRobot.__new__(RoboDojoRobot)
        left = SimpleNamespace(arm_name='left_arm')
        right = SimpleNamespace(arm_name='right_arm')
        robot.arms = {'left': left, 'right': right}
        robot.arm_side, robot.stop_event = 'right', Event()
        robot.hold_action = {'right_arm': [2.] * 6, 'right_gripper': [0.], 'left_gripper': [1.]}
        robot.manager = SimpleNamespace(get_joint=Mock(return_value=[np.zeros(6)]), process_name=lambda name: name)
        adapter = RGBDWaypointAdapter(read_camera=None, motion=robot, arm_sides=robot.waypoint_arms)
        adapter.check_stop = lambda: None
        adapter.coupling['payload'] = object()
        adapter.release_tracker.previous_command = 'closed'
        adapter.packet = {'stale': True}
        self.assertTrue(adapter.select_arm('left'))
        self.assertFalse(adapter.select_arm('left'))
        self.assertEqual(robot.hold_action['right_arm'], [0.] * 6)
        self.assertEqual(robot.hold_action['right_gripper'], [0.])
        self.assertEqual(robot.hold_action['left_gripper'], [1.])
        self.assertEqual(adapter.coupling, {})
        self.assertIsNone(adapter.packet)
        self.assertIsNone(adapter.release_tracker.previous_command)

    def test_admission_rejects_missing_arm_and_activation_checks_the_measured_arm(self):
        spec = TaskSpec(task_id='test', instruction='Close the receiver jaws.', source='robot_sensors/rgbd_and_encoders',
                        entities={'robot': Entity(id='robot', kind='robot', interactive=False)}, role_bindings={},
                        goal_tree={'id': 'goal'}, terminal_policy={}, capabilities=[ARM_SELECTION, 'gripper_command'],
                        unsupported=[], metrics={'robot.gripper_command': Metric(entity_id='robot', unit='1',
                            kind='str', source='encoder/gripper_command')}, frames=['world'],
                        tool={'arm_sides': ['left', 'right']})
        closed = {'kind': 'fact_equals', 'fact_ref': 'robot.gripper_command', 'value': 'closed'}
        answer = PlannerAnswer.model_validate({'status': 'waypoint', 'summary': 'Close the receiver jaws.',
            'evidence_refs': [], 'observation_request': None, 'blocking_reason': None, 'waypoint': {
                'command': 'Close jaws', 'goal_links': ['goal'], 'focus_entity_ids': ['robot'],
                'motion': {'kind': 'none'}, 'subtasks': [{'id': 'grip', 'command': 'Close jaws', 'mode': 'gripper',
                    'motion_ref': None, 'axes': [], 'gripper_target': 'close', 'entry_when': None, 'maintain': [],
                    'done_when': closed, 'after': [], 'repeat_policy': 'until_done', 'limits': {'max_decisions': 2}}],
                'completion': {'test': closed, 'temporal': {'mode': 'current', 'hold_seconds': 0.}},
                'invariants': [], 'expected_effects': [], 'required_capabilities': []}})
        with self.assertRaisesRegex(PlanFieldError, 'Choose left or right'):
            validate_answer(answer, spec, require_arm=True)
        answer.waypoint.arm = 'right'
        validate_answer(answer, spec, require_arm=True)
        observation = {'episode_id': 'run', 'physics_step': 0, 'facts': {'robot.active_arm': {
            'availability': 'known', 'episode_id': 'run', 'physics_step': 0, 'value': 'left'}}}
        with self.assertRaisesRegex(PlanFieldError, 'fresh observation'):
            ActiveWaypoint.activate(answer, spec, observation, revision=1)
