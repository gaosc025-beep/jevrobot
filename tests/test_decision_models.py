"""No GPU, paid calls, or simulator launches are needed for the workbench tests."""
import gzip
import json
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest
from fastapi.testclient import TestClient

from jev_robot import decision_models
from jev_robot.app import StartRequest, create_app
from jev_robot.client import JevClient, JevError
from jev_robot.local_systemone import decode


def forbidden(*args, **kwargs):
    pytest.fail("A local decision must not require the TypeSafe API")


@pytest.mark.parametrize("key", decision_models.MODELS)
def test_local_client_uses_only_its_loopback_endpoint(key, monkeypatch):
    monkeypatch.setattr("jev_robot.client.api_key", forbidden)
    monkeypatch.setenv("TYPESAFE_HTTP_PROXY", "invalid")
    spec = decision_models.MODELS[key]

    def reply(request):
        assert request.method == "POST" and str(request.url) == spec.url + "/v1/systemone"
        assert request.headers["Authorization"] == "Bearer local-only"
        assert request.headers["Content-Encoding"] == "gzip"
        payload = json.loads(gzip.decompress(request.content))
        assert payload["model"] == "jev-latest" and payload["state"]["text"].startswith("xyz")
        return httpx.Response(200, json={"model": spec.repo, "usage": {"input_tokens": 14, "output_tokens": 0},
                                         "answers": {"a": {"type": "noul", "noul": .5}}})

    client = JevClient(local_model=key, transport=httpx.MockTransport(reply))
    try:
        assert client.ask({"text": "xyz" * 30000}, {"a": {"type": "noul"}})["a"]["noul"] == .5
        assert client.backend == "local/" + spec.repo
    finally:
        client.close()


def test_failed_local_request_never_falls_back(monkeypatch):
    monkeypatch.setattr("jev_robot.client.api_key", forbidden)

    def down(request):
        raise httpx.ConnectError("offline", request=request)

    client = JevClient(local_model="vlx", transport=httpx.MockTransport(down))
    try:
        with pytest.raises(JevError, match="127.0.0.1"):
            client.ask({}, {})
        assert client.calls == 1
    finally:
        client.close()


def test_adapter_reads_the_camera_asset_from_the_project_wire_format():
    body = {"model": "jev-latest", "state": {"camera": "a", "x": 1}, "questions": {"a": {"type": "choice"}},
            "assets": {"a": {"type": "image", "format": "jpg", "data_base64": "data"}}}
    for encoding in (None, "gzip"):
        raw = json.dumps(body).encode()
        assert decode(gzip.compress(raw) if encoding else raw, encoding) == (
            {"x": 1}, body["questions"], "data:image/jpeg;base64,data")


def test_local_selection_requires_an_allowed_key_and_waypoint_mode():
    for invalid in ("", "text", "http://localhost:5000", "unknown"):
        with pytest.raises(ValueError):
            StartRequest(task_id="test", decision_model=invalid)
    for mode in ("codex-tools", "vlm-direct"):
        with pytest.raises(ValueError):
            StartRequest(task_id="test", control_mode=mode, decision_model="ultra")


def test_run_pins_model_and_reuses_it_on_resume(tmp_path, monkeypatch):
    app = create_app(tmp_path)
    runs = app.state.run_service
    monkeypatch.setattr("jev_robot.app.planner_config", lambda **_: SimpleNamespace(supports_images=True))
    monkeypatch.setattr("jev_robot.app.api_key", forbidden)
    monkeypatch.setattr("jev_robot.app.require_sensor_adapter", lambda: None)
    monkeypatch.setattr(runs, "_run_dir", lambda run_id: tmp_path / run_id)
    start = Mock(side_effect=[{"id": "one"}, {"id": "two"}, {"id": "three"}])
    monkeypatch.setattr(runs, "start", start)
    select = Mock(side_effect=[4.7, 0.])
    monkeypatch.setattr(decision_models.DecisionPool, "select", select)
    request = {"task_id": "libero_spatial/0", "decision_model": "ultra", "seed": 7}
    with TestClient(app) as client:
        assert client.post("/api/runs", json=request).status_code == 400
        assert client.post("/api/runs", json={**request, "preview": True}).status_code == 201
        assert "decision_model" not in start.call_args.kwargs["program"].source
        select.assert_not_called()
        assert client.post("/api/runs", json={**request, "consent": True}).status_code == 201
        options = json.loads((tmp_path / "two/jev/execution.json").read_text())
        assert options["decision_model"] == "ultra" and options["decision_load_seconds"] == 4.7
        assert options["decision_repository"] == decision_models.MODELS["ultra"].repo
        assert "'decision_model': 'ultra'" in start.call_args.kwargs["program"].source
        assert not options["use_simulator_truth"]
        monkeypatch.setattr(runs, "get_run", lambda run_id: {"id": run_id, "mode": "run", "status": "cancelled",
                            "task_id": request["task_id"], "seed": 7, "scene": {"available": True}})
        assert client.post("/api/runs/two/resume", json={"consent": True}).status_code == 201
        again = json.loads((tmp_path / "three/jev/execution.json").read_text())
        assert again["decision_model"] == "ultra" and again["decision_load_seconds"] == 0.
        assert start.call_args.kwargs["resume_from"] == "two"


def test_switch_rejected_during_active_local_task(tmp_path, monkeypatch):
    app = create_app(tmp_path)
    runs = app.state.run_service
    (tmp_path / "jev").mkdir(exist_ok=True)
    (tmp_path / "jev/execution.json").write_text('{"decision_model":"one4"}')
    monkeypatch.setattr(runs, "_run_dir", lambda _: tmp_path)
    monkeypatch.setattr(runs, "list_runs", lambda: [{"id": "active", "status": "running"}])
    with TestClient(app) as client:
        for model in (None, "vlx"):
            assert client.post("/api/decision-model", json={"model": model}).status_code == 409
        assert client.post("/api/decision-model", json={"model": None},
                           headers={"origin": "http://other.invalid"}).status_code == 403
        monkeypatch.setattr(runs, "list_runs", lambda: [])
        assert client.post("/api/decision-model", json={"model": "text"}).status_code == 400
        assert client.post("/api/decision-model", json={"model": None}).status_code == 200


def test_offline_model_process_does_not_inherit_api_credentials(monkeypatch):
    for name in ("OPENAI_API_KEY", "TYPESAFE_API_KEY", "TYPESAFE_HTTP_PROXY", "HTTP_PROXY", "HF_TOKEN"):
        monkeypatch.setenv(name, "private")
    for key in decision_models.MODELS:
        env = decision_models._environment(key)
        assert "private" not in env.values()
        assert env["HF_HUB_OFFLINE"] == "1"
