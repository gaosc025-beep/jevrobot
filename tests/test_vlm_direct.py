import json
from threading import Event
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from cap_policy.agents.agent_client import AgentConfig
from cap_policy.runtime.runtime_support import _StopRequested
from jev_robot.app import StartRequest, create_app
from jev_robot.vlm_direct import CONTROL_MODE, PROGRAM_PREFIX, DirectRobot, execute
from jev_robot.waypoint_report import trace_view


class SimRobot:
    _wrist_supported = True
    _gripper = -1.0
    max_steps = 10

    def __init__(self):
        self.stop_event = Event()
        self.control_steps = 0
        self.actions = []

    def get_robot_state(self):
        return {"eef_position": [self.control_steps * .01, 0, 1], "eef_quaternion_xyzw": [0, 0, 0, 1],
                "gripper_positions": [.02, .02], "gripper_command": "closed" if self._gripper > 0 else "open",
                "object_pose": "must not be sent"}

    def read_camera(self, name=None):
        return {"rgb": np.zeros((8, 8, 3), dtype=np.uint8), "depth_m": np.ones((8, 8)),
                "calibration": {"name": name or "fixed"}}

    def _step(self, action):
        self.control_steps += 1
        self.actions.append(action.tolist())


@pytest.fixture
def direct(monkeypatch, tmp_path):
    config = AgentConfig(base_url="https://relay.invalid", api_key="model-test-key", model="vision-test")
    monkeypatch.setattr("jev_robot.vlm_direct.planner_config", lambda **_: config)
    monkeypatch.setenv("JEV_ROBOT_RUN_DIR", str(tmp_path))
    robot = SimRobot()
    simulator = SimpleNamespace(id="libero", evaluate=lambda _: {"task_success": False})
    return robot, DirectRobot(robot, simulator, SimpleNamespace(done=False))


def model_reply(actions, intent="Test action"):
    return httpx.Response(200, json={"status": "completed", "output": [{"type": "message", "content": [
        {"type": "output_text", "text": json.dumps({"intent": intent, "actions": actions})}]}],
        "usage": {"input_tokens": 20, "output_tokens": 5, "cached_tokens": 10}})


def action(translation=None, gripper="keep", repeat=1):
    return {"translation": translation or [.2, 0, 0], "rotation": [0, .1, 0],
            "gripper": gripper, "repeat": repeat}


def options(**updates):
    return {"instruction": "Pick up the cup", "max_gpt_calls": 3, "max_physics_seconds": 5, **updates}


def test_actions_follow_model_and_next_request_uses_feedback(direct, tmp_path):
    robot, policy = direct
    replies = iter([model_reply([action(gripper="close", repeat=2), action([0, 0, .2])]),
                    model_reply([], "Done")])
    states = []

    def transport(request):
        payload = json.loads(request.content)
        content = payload["input"][0]["content"]
        states.append(json.loads(content[0]["text"]))
        assert payload["tools"] == []
        assert [part["type"] for part in content[1:]] == ["input_image"] * 3
        return next(replies)

    report = execute(policy, options(), transport=httpx.MockTransport(transport))
    assert robot.actions == [[.2, 0, 0, 0, .1, 0, 1]] * 2 + [[0, 0, .2, 0, .1, 0, 1]]
    assert states[0]["image_order"] == ["fixed_rgb", "fixed_depth", "wrist_rgb"]
    assert set(states[0]["robot"]) == {"eef_position", "eef_quaternion_xyzw", "gripper_positions", "gripper_command"}
    assert states[0]["previous_round"] is None
    assert states[1]["robot"]["eef_position"] == [.03, 0, 1]
    assert [item["ticks"] for item in states[1]["previous_round"]["executed"]] == [2, 1]
    assert (report["status"], report["reason"], report["executed_actions"]) == ("completed", "model_finished", 2)
    assert (report["calls"], report["gpt"]["calls"], report["gpt"]["input_tokens"]) == (0, 2, 40)
    viewer = trace_view(str(tmp_path / "jev/trace.jsonl"))
    trace, _ = viewer.read()
    assert [row["data"]["ticks"] for row in trace if row["type"] == "vlm_action"] == [2, 1]
    assert (tmp_path / "jev/001-image-01.jpg").is_file()


def test_invalid_chunk_never_partially_executes(direct):
    robot, policy = direct
    report = execute(policy, options(), transport=httpx.MockTransport(
        lambda _: model_reply([action(), action([1.5, 0, 0])])))
    assert robot.actions == []
    assert report["status"] == "failed"
    assert report["gpt"]["calls"] == 1


@pytest.mark.parametrize("budget, reason, ticks", [
    ({"max_physics_seconds": .1}, "physics_budget", 2),
    ({"max_gpt_calls": 1}, "request_budget", 4),
])
def test_physics_and_call_budgets(direct, budget, reason, ticks):
    robot, policy = direct
    report = execute(policy, options(**budget), transport=httpx.MockTransport(lambda _: model_reply([action(repeat=4)])))
    assert (report["reason"], len(robot.actions), report["gpt"]["calls"]) == (reason, ticks, 1)


def test_benchmark_end_interrupts_model_chunk(direct):
    robot, policy = direct
    policy.episode_ended = lambda: robot.control_steps == 1
    report = execute(policy, options(), transport=httpx.MockTransport(lambda _: model_reply([action(repeat=4), action()])))
    assert (report["status"], report["reason"], len(robot.actions)) == ("completed", "benchmark_terminated", 1)


def test_stop_while_waiting_does_not_move(direct, tmp_path):
    robot, policy = direct

    def transport(_):
        robot.stop_event.set()
        return model_reply([action()])

    with pytest.raises(_StopRequested):
        execute(policy, options(), transport=httpx.MockTransport(transport))
    assert robot.actions == []
    assert json.loads((tmp_path / "jev/report.json").read_text())["status"] == "cancelled"


def test_api_offers_direct_mode_and_starts_without_jev_or_segmentation(tmp_path, monkeypatch):
    app = create_app(tmp_path)
    runs = app.state.run_service
    monkeypatch.setattr("jev_robot.app.planner_config", lambda **_: SimpleNamespace(supports_images=True))
    monkeypatch.setattr("jev_robot.app.api_key", lambda: pytest.fail("unexpected Jev API key lookup"))
    monkeypatch.setattr("jev_robot.app.require_sensor_adapter", lambda: pytest.fail("unexpected sensor adapter lookup"))
    monkeypatch.setattr(runs, "_run_dir", lambda run_id: tmp_path / run_id)

    def start(task_id, seed, *, program, **kwargs):
        assert task_id == "libero_spatial/0"
        assert program.id.startswith(PROGRAM_PREFIX)
        assert "def run(robot):" in program.source
        assert kwargs["retain_jev_scene"]
        return {"id": "new-run"}

    monkeypatch.setattr(runs, "start", start)
    with TestClient(app) as client:
        catalog = client.get("/api/catalog").json()
        assert catalog["control_modes"] == ["waypoint-hierarchical", CONTROL_MODE, "codex-tools"]
        response = client.post("/api/runs", json={"task_id": "libero_spatial/0", "control_mode": CONTROL_MODE,
                                                  "max_gpt_calls": 1, "consent": True})
        assert response.status_code == 201, response.text
        assert response.json()["control_mode"] == CONTROL_MODE
    saved = json.loads((tmp_path / "new-run/jev/execution.json").read_text())
    assert saved["max_gpt_calls"] == 1 and "max_calls" not in saved
    assert StartRequest.model_validate(saved).control_mode == CONTROL_MODE
