"""Current visual evidence is produced only for consumers that need it."""
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from jev_robot.waypoint_rgbd import PixelSensorScene, RGBDWaypointAdapter
from jev_robot.waypoint_sensor_geometry import measured_surface_planes
from jev_robot.waypoint_sensor_views import goal_details, projected_depth_support, validate_capture
from jev_robot.waypoint_skills import needs_rotation_comparison, supports_turning


def camera(name):
    return {"rgb": np.zeros((512, 512, 3), dtype=np.uint8), "depth_m": np.ones((512, 512), np.float32),
            "calibration": {"name": name, "width": 512, "height": 512, "near_m": .01, "far_m": 3.,
                            "intrinsics": [[512, 0, 256], [0, 512, 256], [0, 0, 1]],
                            "camera_to_world": np.eye(4).tolist()}}


@pytest.mark.parametrize("horizontal", [True, False])
def test_each_measured_patch_uses_one_non_degenerate_projection(horizontal):
    x, y = np.mgrid[:30, :40] * .003
    z = np.ones_like(x)
    cloud = np.stack((x, y, z) if horizontal else (z, x, y), axis=-1)
    mask = np.ones(x.shape, dtype=bool)
    mask[:2] = False
    patch, = measured_surface_planes(mask, cloud)
    assert ("xy_observed_rows_y_low_to_high" in patch) == horizontal
    assert ("observed_rows_v_low_to_high" in patch) != horizontal
    assert ("tangent_axes_world" in patch) != horizontal


def test_goal_detail_skips_full_frame_occlusion_and_missing_depth():
    fixed = camera("fixed")
    goal = [("goal_1", ["surface", "body"]), ("goal_2", ["surface", "body"])]
    masks = {"surface": np.ones((512, 512), bool), "body": np.zeros((512, 512), bool)}
    def crops():
        return list(goal_details(fixed, masks, None, goal, {}, {}))
    assert not crops()
    masks["body"][210:216, 110:116] = True
    label, (rgb, preview) = crops()[0]
    assert len(crops()) == 1 and "goal_1" in label and "goal_2" in label
    assert rgb.shape == preview.shape == (38, 38, 3)
    assert np.shares_memory(rgb, fixed["rgb"])
    fixed["depth_m"][180:240, 80:140] = np.nan
    assert not crops()
    masks["body"] = ~masks["body"]
    assert not crops()


def test_cartesian_planning_and_visual_board_share_views_but_not_redundant_crops(monkeypatch):
    adapter = RGBDWaypointAdapter(read_camera=None, motion=None)
    adapter.frame, adapter.wrist_frame = camera("fixed"), camera("wrist")
    adapter.wrist_status = "available"
    adapter.scene = SimpleNamespace(goals=[SimpleNamespace(entity_ids=[name, "rim"]) for name in ("a", "b")])
    adapter.placement_relations = {f"goal_{i}": SimpleNamespace(region="rim") for i in (0, 1)}
    adapter.request_goal_indices = [0, 1]
    samples = [[x, y, 1.] for x in (-.08, .08) for y in (-.03, .03)]
    adapter.surfaces = {"rim": {"surface_samples_world_m": samples}}
    details = Mock(wraps=goal_details)
    monkeypatch.setattr("jev_robot.waypoint_rgbd.goal_details", details)
    packet = adapter.model_inputs()
    assert packet is adapter.model_inputs() and len(packet["images"]) == 4
    assert [item["camera"] for item in packet["state"]["views"]] == ["fixed", "wrist"]
    assert "rgb" not in packet and not details.called
    board = adapter.visual_inputs()
    assert len(board["state"]["image_order"]) == 6 and len(packet["state"]["image_order"]) == 4
    assert "goal_0, goal_1" in board["state"]["image_order"][-1]
    assert max(board["rgb"].shape) <= 1568
    details.assert_called_once()
    _, consistent, _, usable, _ = projected_depth_support(
        adapter.wrist_frame, validate_capture(adapter.wrist_frame), np.asarray(samples))
    assert consistent.all() and usable.all()
    assert "operation_families" not in PixelSensorScene.model_json_schema()["properties"]


def test_monitor_uses_accumulated_measured_motion_and_keeps_release():
    state = dict(eef_position=[0., 0., 0.], eef_quaternion_xyzw=[0., 0., 0., 1.],
                 gripper_positions=[.03, .03], gripper_command="open")
    adapter = RGBDWaypointAdapter(read_camera=None, motion=SimpleNamespace(get_robot_state=lambda: state))
    adapter.check_stop = lambda: None
    adapter._encoder_sample = Mock(return_value="encoder")
    def capture(*, detailed, state):
        assert not detailed
        adapter.capture_robot_state = dict(state)
        adapter.release_tracker.previous_command = state["gripper_command"]
        return "frame"
    adapter.read = capture
    adapter.placement_relations = {"goal_0": object()}
    def sample(**changes):
        state.update(changes)
        return adapter.read_motion_feedback()
    assert sample() == "frame"
    assert sample(eef_position=[.04, 0., 0.]) == "encoder"
    assert sample(eef_position=[.1, 0., 0.]) == "frame"
    assert sample(gripper_command="closed") == "frame"
    assert sample(eef_position=[.106, 0., 0.]) == "encoder"
    assert sample(eef_position=[.112, 0., 0.]) == "frame"
    assert sample(eef_quaternion_xyzw=Rotation.from_rotvec([0, .12, 0]).as_quat().tolist()) == "frame"
    assert sample(gripper_positions=[.029, .03]) == "encoder"
    assert sample(gripper_positions=[.027, .03]) == "frame"
    assert sample(gripper_command="open") == "frame"
    assert sample() == "encoder"
    assert adapter.encoder_monitor_reads == 4


@pytest.mark.parametrize("instruction,needed", [
    ("Carry the cup to the tray", False), ("Rotate the wrist before grasping", False),
    ("Place the mug without turning the knob", False), ("Turn the valve clockwise", True),
    ("Flip the cup upside down", True), ("将旋钮转动到标记位置", True),
    ("Stand the jug upright", True), ("Move the cup without flipping it", False)])
def test_only_requested_target_rotations_need_a_visual_comparison(instruction, needed):
    assert supports_turning({"instruction": instruction}) is needed


@pytest.mark.parametrize("effect,label,needed", [
    ("The cabinet door is open", "hinged door", True),
    ("The sliding door is open", "sliding door", False),
    ("The stovetop is on.", "knob", True),
    ("The stovetop is on.", "push button", False)])
def test_rotation_uses_goal_linked_part(effect, label, needed):
    spec = {"entities": {"part": {"mechanics": {"semantic_segmentation_label": label}}},
            "goal_tree": {"children": [{"criterion": effect, "entity_ids": ["part"]}]}}
    assert needs_rotation_comparison(spec) is needed


@pytest.mark.parametrize("blocked_entry", [False, True])
def test_active_sensing_keeps_robot_safety_and_refreshes_at_decisions(tmp_path, monkeypatch, blocked_entry):
    """Replay both model boundaries against a fixed camera with holes in the target depth."""
    import json
    import httpx

    from jev_robot.client import JevClient
    from jev_robot.waypoint_controller import execute
    from jev_robot.waypoint_sensors import SensorWaypointRobot
    from test_waypoint_jev_context import plan
    from test_waypoint_planning_wire import relay, reply

    monkeypatch.setenv("JEV_ROBOT_RUN_DIR", str(tmp_path))
    monkeypatch.setenv("TYPESAFE_API_KEY", "test")
    monkeypatch.setenv("TYPESAFE_MODEL", "jev-latest")
    monkeypatch.setenv("JEV_COMPACT_PLANNER_OUTPUT", "1")
    cameras, checked, decisions, plans = [], [], [], []
    feedback = dict(control_steps=0, eef_position=[0., 0., 0.], eef_quaternion_xyzw=[0., 0., 0., 1.],
                    joint_positions=[0.] * 7, gripper_command="open", gripper_positions=[.03, .03])
    fixed = camera("fixed")
    mask = np.zeros((512, 512), dtype=bool)
    mask[220:240, 250:270] = True
    fixed["depth_m"][220:222, 250:270] = np.nan

    def capture():
        cameras.append(feedback["control_steps"])
        return {**fixed, "control_steps": feedback["control_steps"]}

    def success():
        checked.append(feedback["control_steps"])
        return feedback["control_steps"] == 6

    def advance(motion):
        start = np.array(feedback["eef_position"])
        for tick in range(1, 4):
            feedback["control_steps"] += 1
            feedback["eef_position"] = (start + (motion.target - start) * (tick / 3)).tolist()
            if motion.gripper == "close" and tick == 3:
                feedback["gripper_command"] = "closed"
            if stop := motion.monitor():
                break
        return dict(actual_seconds=tick * .05, stop_reason=stop, control_steps=tick)

    def ask_jev(request):
        body = json.loads(request.content)
        assert "image" not in body and "geometry" not in body["state"]
        assert "task.success" not in body["state"].get("facts", {})
        decisions.append(body)
        answers = {}
        for key, question in body["questions"].items():
            options = question["criteria"]
            choice = next(iter(options))
            answers[key] = {"choice": choice, "type": "choice",
                            "probabilities": {opt: float(opt == choice) for opt in options}}
        return httpx.Response(200, json={"model": "jev-test", "answers": answers,
                              "usage": {"input_tokens": 12, "output_tokens": 1}})

    motion = SimpleNamespace(get_robot_state=lambda: dict(feedback), execute=advance)
    adapter = RGBDWaypointAdapter(read_camera=capture, motion=motion, cameras_tied_to_control_step=True)
    robot = SensorWaypointRobot(adapter, read_task_success=success, official_task_completion_only=True)
    registration = PixelSensorScene.model_validate({
        "coordinate_space": "original_image_pixels_xyxy", "blocked_reason": None,
        "entities": [{"id": "object_1", "description": "cup", "box_xyxy_pixels": [250, 220, 270, 240]}],
        "goals": [{"criterion": "Grip the cup", "entity_ids": ["object_1"]}]})
    grounder = Mock(calls=1, requests=1)
    grounder._ask.return_value = registration
    grounder.summary.return_value = {"calls": 1}
    skills = SimpleNamespace(segment_object=lambda *args: {"instances": [{"mask": mask}]})

    def configure(**kwargs):
        adapter.skills, adapter.options = skills, kwargs["options"]
        adapter.emit, adapter.check_stop = kwargs["emit"], kwargs["check_stop"]
        adapter.grounder, adapter.grounding_archive = grounder, tmp_path / "sensor-perception"

    adapter.configure = configure
    proposal = plan().model_dump()
    proposal["waypoint"].update(command="Approach and grip the cup", goal_links=["goal_0"],
                                focus_entity_ids=["object_1"])
    proposals = [reply(True, True, canonical=proposal)]
    if blocked_entry:
        blocked = plan().model_dump()
        blocked["waypoint"].update(goal_links=["goal_0"], focus_entity_ids=["object_1"])
        blocked["waypoint"]["motion"]["position"]["value_m"][0] = .12
        proposals.insert(0, reply(True, True, canonical=blocked))

        def clearance(active, measurement):
            assert feedback["control_steps"] == 0 and not decisions
            if active.poses[0]["position"][0] > .1:
                return {"part": "palm", "pose_index": 0, "surface_world_m": [.08, .05, .06]}

        adapter.pickup_descent_conflict = clearance
    replies = iter(proposals)
    report = execute(robot, skills, dict(instruction="Grip the cup", use_simulator_truth=False,
        max_calls=8, max_gpt_calls=2 + int(blocked_entry)), client_factory=lambda **opts: JevClient(
            transport=httpx.MockTransport(ask_jev), **opts),
        planner_factory=lambda **opts: relay(tmp_path, replies, plans))
    assert report["status"] == "completed", report.get("error")
    assert report["executed_actions"] == 2 and len(decisions) == 4
    assert set(checked) == set(range(7))
    assert cameras == [0, 3]
    assert len(grounder._ask.call_args.kwargs["additional_images"]) == 1
    assert len(plans) == len(proposals) and len(plans[0]["input"][0]["content"]) == 3
    if blocked_entry:
        assert report["plan_rejections"] == 1
        retry = json.loads(plans[1]["input"][0]["content"][0]["text"])
        assert retry["feedback"]["kind"] == "plan_rejected"
        recovery = retry["planning_guidance"]["pickup_recovery"]
        assert recovery["rejected_on_current_capture"][0]["part"] == "palm"
        assert recovery["rejected_on_current_capture"][0]["pinch_m"][0] == .12
        assert retry["planning_guidance"]["measurements_remaining"] == 10
        detail = retry["feedback"]["details"]
        assert detail["stage"] == "admission" and detail["kind"] == "pickup_descent_conflict"
        assert detail["output_not_activated"] and not detail["physics_advanced"]
        assert detail["part"] == "palm" and detail["surface_world_m"] == [.08, .05, .06]
    view = json.loads(plans[0]["input"][0]["content"][0]["text"])
    facts = view["observation"]["facts"]
    assert facts["object_1.depth_valid_ratio"] == .9 and "object_1.x_m" not in facts
    assert "position" not in view["scene_geometry"]["object_1"]
    assert adapter.encoder_monitor_reads >= 4


def test_motion_reader_requires_vision_for_events_waits_and_missing_official_result():
    from jev_robot.waypoint_control import ActiveWaypoint
    from jev_robot.waypoint_schema import FactEquals
    from jev_robot.waypoint_sensors import SensorWaypointRobot
    from test_waypoint_jev_context import observe, plan, scene

    spec = scene()
    spec.source = "robot_sensors/test"
    spec.metrics["shelf.supported"].source = "rgbd/measurement"
    active = ActiveWaypoint.activate(plan(), spec, observe(spec), 1)
    robot = SensorWaypointRobot(Mock(), read_task_success=lambda: False)
    robot.spec = spec
    vision, feedback = Mock(), Mock()
    robot.read_waypoint_monitor_observation = vision
    robot.read_waypoint_observation = feedback

    def read():
        robot.select_waypoint_motion_reader(active)()

    read()  # A registered event may be transient.
    spec.events.clear()
    read()
    feedback.assert_called_once_with(monitor=True, motion_feedback=True)
    effect = FactEquals(kind="fact_equals", fact_ref="shelf.supported", value=True)
    previous = active.plan.completion.test
    active.plan.completion.test = effect
    read()
    active.plan.completion.test = previous
    task = active.plan.subtasks[-1]
    active.plan.subtasks[-1] = task.model_copy(update={"mode": "wait", "done_when": effect})
    read()
    active.subtask_states[task.id] = "completed"
    read()
    robot._read_task_success = None
    read()
    assert vision.call_count == 4 and feedback.call_count == 2


def test_expired_depth_and_stale_contacts_cannot_become_fresh():
    from jev_robot.client import JevError
    from jev_robot.waypoint_conditions import fact
    from jev_robot.waypoint_sensors import SensorWaypointRobot
    from test_waypoint_jev_context import observe, scene

    spec = scene()
    spec.source = "robot_sensors/test"
    current = observe(spec)
    stamp = dict(captured_at=12., expires_at=15.)
    sample = dict(**stamp, sequence=1, elapsed_seconds=.05, monitor_interval_seconds=.05,
                  episode_id="test", robot={"joint_positions": [0.] * 7},
                  facts={key: {**stamp, "source": spec.metrics[key].source, "value": item["value"]}
                         for key, item in current["facts"].items()},
                  geometry={"cup": {"captured_at": 5., "expires_at": 11., "source": "rgbd/depth",
                                    "bounds_world_m": [[0., 0., 0.], [.1, .1, .1]]}})
    sample["facts"]["cup.left_contact"].update(value=True, availability="stale")
    sample["facts"]["shelf.z_m"].update(captured_at=5., expires_at=11.)
    adapter = Mock()
    adapter.read.return_value = sample
    robot = SensorWaypointRobot(adapter)
    robot.spec = spec
    snapshot = robot.read_waypoint_observation()
    assert fact(snapshot, "cup.left_contact") is None
    assert fact(snapshot, "shelf.z_m") is None
    assert not snapshot["geometry"]
    sample["facts"]["safety.clear"]["availability"] = "stale"
    with pytest.raises(JevError, match="safety.clear"):
        robot.read_waypoint_observation()
