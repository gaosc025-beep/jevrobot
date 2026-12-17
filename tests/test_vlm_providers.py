"""Provider selection from the workbench to the model wire, without live calls."""
import json
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient

from jev_robot.app import StartRequest, create_app
from jev_robot.vlm_direct import DirectRobot, execute
from jev_robot.waypoint_planner import WaypointPlanner
from jev_robot.waypoint_rgbd import RGBDWaypointAdapter
from test_vlm_direct import SimRobot, model_reply, options


@pytest.fixture
def deepseek(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-deepseek-key")
    monkeypatch.setenv("CAP_AGENT_API_KEY", "test-relay-key")
    monkeypatch.setenv("CAP_AGENT_BASE_URL", "https://relay.invalid/v1")
    monkeypatch.setenv("CAP_GPT_SOURCE", "openai")
    return dict(vlm_provider="deepseek", gpt_model="deepseek-flash", gpt_reasoning_effort="high")


def test_workbench_catalog_and_start(tmp_path, monkeypatch, deepseek):
    app = create_app(tmp_path)
    runs = app.state.run_service
    programs = []
    monkeypatch.setattr(runs, "_run_dir", lambda identifier: tmp_path / identifier)

    def start(*args, program, **kwargs):
        programs.append(program.source)
        return {"id": "new-run"}

    monkeypatch.setattr(runs, "start", start)
    with TestClient(app) as client:
        catalog = client.get("/api/catalog").json()
        providers = catalog["vlm_providers"]
        assert providers["gpt"]["vision_options"] == catalog["waypoint_sensor_gpt_options"]
        assert [m["slug"] for m in providers["deepseek"]["vision_options"]["models"]] == ["deepseek-flash"]
        assert {m["slug"] for m in providers["deepseek"]["options"]["models"]} == {"deepseek-flash", "deepseek-v4-pro"}
        status = client.get("/api/status").json()
        assert status["vlm_status"]["deepseek"]["configured"]
        request = dict(task_id="libero_spatial/0", control_mode="vlm-direct", consent=True, **deepseek)
        for change, code in [({"vlm_provider": "unknown"}, 422), ({"control_mode": "codex-tools"}, 422),
                             ({"gpt_model": "deepseek-v4-pro"}, 400), ({"gpt_model": "gpt-5"}, 400),
                             ({"gpt_reasoning_effort": "invalid"}, 400)]:
            assert client.post("/api/runs", json={**request, **change}).status_code == code
        assert not programs
        result = client.post("/api/runs", json=request)
        assert result.status_code == 201, result.text
    saved = json.loads((tmp_path / "new-run/jev/execution.json").read_text())
    assert StartRequest.model_validate(saved).vlm_provider == "deepseek"
    assert StartRequest(task_id="old").vlm_provider == "gpt"
    assert "'vlm_provider': 'deepseek'" in programs[0]
    assert "test-deepseek-key" not in json.dumps([programs, saved, status, catalog])


def test_direct_deepseek_wire(tmp_path, monkeypatch, deepseek):
    monkeypatch.setenv("JEV_ROBOT_RUN_DIR", str(tmp_path))
    policy = DirectRobot(SimRobot(), SimpleNamespace(id="libero", evaluate=lambda _: {"task_success": False}),
                         SimpleNamespace(done=False))

    def handle(request):
        assert str(request.url) == "https://api.deepseek.com/responses"
        assert request.headers["authorization"] == "Bearer test-deepseek-key"
        payload = json.loads(request.content)
        assert payload["model"] == "deepseek-flash" and payload["reasoning"] == {"effort": "high"}
        assert payload["text"]["format"]["type"] == "json_schema"
        assert [item["type"] for item in payload["input"][0]["content"]] == ["input_text"] + ["input_image"] * 3
        return model_reply([], "Done")

    report = execute(policy, options(**deepseek), transport=httpx.MockTransport(handle))
    assert report["status"] == "completed"
    assert report["gpt"]["provider"] == "deepseek" and report["gpt"]["input_tokens"] == 20


def test_grounding_and_planning_use_same_provider(tmp_path, deepseek):
    adapter = RGBDWaypointAdapter(read_camera=None, motion=None)
    args = dict(archive=tmp_path, emit=lambda *_: None, check_stop=lambda: None)
    adapter.configure(skills=SimpleNamespace(segment_object=lambda: None, start_video_tracking=lambda: None),
                      options=options(**deepseek), **args)
    planner = WaypointPlanner(max_calls=1, provider="deepseek", model="deepseek-flash", reasoning_effort="high", **args)
    try:
        for component in (adapter.grounder, planner):
            assert component.summary()["provider"] == "deepseek"
            assert component.config.base_url == "https://api.deepseek.com"
            assert component.config.supports_images and component.config.model == "deepseek-flash"
            assert component.config.reasoning_effort == "high"
    finally:
        planner.close()


def test_deepseek_grounding_counts_towards_planning_time():
    from jev_robot.waypoint_task_timing import WaypointTaskTiming

    timing = WaypointTaskTiming()
    timing.apply({"type": "understanding_request", "data": {
        "provider": "deepseek", "status": "succeeded", "call": 1,
        "started_at": "2026-12-17T00:00:00Z", "finished_at": "2026-12-17T00:00:02Z"}})
    result = timing.snapshot({"finished_at": "2026-12-17T00:00:03Z"}, {}, [])
    assert result["gpt_task_seconds"] == 2
