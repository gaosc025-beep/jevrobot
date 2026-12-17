import unittest
from collections import Counter

from skillfactory.robolab.catalog import tasks


class RoboLabCatalogTest(unittest.TestCase):
    def test_suites_follow_official_difficulty(self):
        entries = tasks()
        counts = Counter(task['suite'] for task in entries)
        self.assertEqual(list(counts.items()), [
            ('robolab_simple', 64), ('robolab_moderate', 39), ('robolab_complex', 17),
        ])
        self.assertEqual(len({task['id'] for task in entries}), 120)
        for task in entries:
            benchmark = task['benchmark']
            score = benchmark['difficulty_score']
            expected_label = 'simple' if score <= 2 else 'moderate' if score <= 4 else 'complex'
            self.assertEqual(benchmark['difficulty_label'], expected_label)
            self.assertEqual(task['suite'], 'robolab_' + expected_label)
            self.assertEqual(task['suite'], benchmark['suite'])


def test_waypoint_trajectory_is_opt_in_and_other_runs_keep_their_default(monkeypatch):
    from skillfactory.robolab.runtime import record_trajectory

    monkeypatch.delenv("JEV_RECORD_TRAJECTORY", raising=False)
    for name in ("sensors_test", "truth_test"):
        run = dict(mode="run", program={"id": "jev_robot_waypoint_hierarchical_" + name, "origin": "jev_robot"})
        assert not record_trajectory(run)
        assert record_trajectory(dict(run, record_trajectory=True))
        assert not record_trajectory(dict(run, mode="preview", record_trajectory=True))
    assert record_trajectory(dict(mode="run", program={"id": "other", "origin": "jev_robot"}))
    monkeypatch.setenv("JEV_RECORD_TRAJECTORY", "1")
    assert record_trajectory(run)
    assert not record_trajectory(dict(run, record_trajectory=False))


def test_rgbd_reads_share_one_refresh_per_tick():
    from skillfactory.robolab.environment import RoboLabWorld

    world = RoboLabWorld.__new__(RoboLabWorld)
    world.camera_tick, world.control_ticks = 4, 5
    rendered = []
    def refresh(*, passes):
        rendered.append((world.control_ticks, passes))
        world.camera_tick = world.control_ticks
    world.refresh_cameras = refresh
    world._sim6 = True
    for tick in (5, 5, 5, 6, 6, 8):
        world.control_ticks = tick
        world.ensure_camera_frame()
    world._sim6 = False
    world.control_ticks = 9
    world.ensure_camera_frame()
    assert rendered == [(5, 2), (6, 2), (8, 2), (9, 6)]


def test_robolab_episode_duration_does_not_create_a_sensor_step_budget():
    from types import SimpleNamespace

    from cap_policy.runtime.runtime_support import CONTROL_HZ
    from jev_robot.embodied_motion import RoboLabDriver
    from jev_robot.waypoint_sensor_motion import SensorJointMotion

    motion = SensorJointMotion.__new__(SensorJointMotion)
    motion.robosuite_tool = False
    motion.robot = SimpleNamespace(max_steps=None, get_robot_state=lambda: {"control_steps": CONTROL_HZ})
    motion.driver = RoboLabDriver.__new__(RoboLabDriver)
    motion.driver.ik = None
    motion.driver.env = SimpleNamespace(entry={"episode_length_s": 1}, elapsed_episode_ticks=CONTROL_HZ)

    assert "execution_budget_remaining_seconds" not in motion.get_robot_state()
    motion.robot.max_steps = 3 * CONTROL_HZ
    assert motion.get_robot_state()["execution_budget_remaining_seconds"] == 2
