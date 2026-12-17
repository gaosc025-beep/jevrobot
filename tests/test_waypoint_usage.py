import json

import httpx
import pytest

from cap_policy.agents.agent_client import AgentConfig
from jev_robot.client import MODEL, JevClient, JevError
from jev_robot.understanding import SegmentationRefinement, TaskInterpreter


def grounding_client(tmp_path, replies, provider="gpt"):
    return TaskInterpreter(
        provider=provider, archive=tmp_path, emit=lambda *_: None, check_stop=lambda: None,
        config=AgentConfig(base_url="https://relay.invalid", api_key="test-secret", model="test-model"),
        transport=httpx.MockTransport(lambda _: next(replies)),
    )


@pytest.mark.parametrize("provider", ["gpt", "deepseek"])
def test_grounding_usage_counts_reported_attempts_once(tmp_path, monkeypatch, provider):
    monkeypatch.setattr("cap_policy.agents.agent_client.MODEL_SERVICE_RETRY_DELAYS", (0,))
    replies = iter([
        httpx.Response(503, json={"usage": {"input_tokens": 100, "output_tokens": 2,
                                           "input_tokens_details": {"cached_tokens": 25}}}),
        httpx.Response(200, json={
            "status": "completed",
            "usage": {"input_tokens": 200, "output_tokens": 10, "cached_tokens": 50},
            "output": [{"type": "message", "content": [{"type": "output_text",
                "text": '{"segmentation_prompt":"mug","reason":"visible handle"}'}]}],
        }),
    ])
    client = grounding_client(tmp_path, replies, provider)
    client._ask("Locate a mug", {}, SegmentationRefinement, "grounding")

    usage = client.summary()
    assert usage["calls"] == 2
    assert usage["input_tokens"] == 300
    assert usage["output_tokens"] == 12
    assert usage["cached_tokens"] == 75
    assert usage["usage_complete"] is True
    assert len(usage["wire_usages"]) == 2


def test_failed_grounding_keeps_partial_usage(tmp_path):
    client = grounding_client(tmp_path, iter([
        httpx.Response(400, json={"usage": {"input_tokens": 100}}),
    ]))
    with pytest.raises(JevError):
        client._ask("Locate a mug", {}, SegmentationRefinement, "grounding")

    usage = client.summary()
    assert usage["input_tokens"] == 100
    assert usage["usage_complete"] is False


def test_jev_counts_overload_and_successful_usage_once(tmp_path, monkeypatch):
    monkeypatch.setenv("TYPESAFE_API_KEY", "test-secret")
    replies = iter([
        httpx.Response(529, json={"usage": {"input_tokens": 10}}),
        httpx.Response(200, json={"model": MODEL, "usage": {"input_tokens": 30, "output_tokens": 4},
                                  "answers": {"test": {"type": "noul", "noul": 1}}}),
    ])
    with httpx.MockTransport(lambda _: next(replies)) as transport:
        client = JevClient(transport=transport, archive=tmp_path)
        monkeypatch.setattr(client, "_wait", lambda _: None)
        try:
            assert client.ask({}, {"test": {"type": "noul"}})["test"]["noul"] == 1
        finally:
            client.close()

    assert (client.calls, client.successful_calls) == (2, 1)
    assert (client.input_tokens, client.output_tokens) == (40, 4)
    assert client.usage_complete is False
    assert json.loads((tmp_path / "001-response.json").read_text())["usage"] == {"input_tokens": 10}


def test_jev_rejected_answer_can_still_report_complete_usage(monkeypatch):
    monkeypatch.setenv("TYPESAFE_API_KEY", "test-secret")
    response = {"model": MODEL, "usage": {"input_tokens": 30, "output_tokens": 4}, "answers": {}}
    client = JevClient(transport=httpx.MockTransport(lambda _: httpx.Response(200, json=response)))
    try:
        with pytest.raises(JevError):
            client.ask({}, {"test": {"type": "noul"}})
    finally:
        client.close()

    assert (client.calls, client.successful_calls) == (1, 0)
    assert (client.input_tokens, client.output_tokens) == (30, 4)
    assert client.usage_complete is True
