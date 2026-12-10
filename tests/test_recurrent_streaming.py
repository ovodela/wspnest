import importlib.util
import io
import json
from pathlib import Path

import pytest


@pytest.fixture
def agent(monkeypatch):
    pytest.importorskip("harbor.agents.base")
    path = Path(__file__).parents[1] / "tasks" / "recurrent-memory-localize" / "single_call_agent.py"
    spec = importlib.util.spec_from_file_location("recurrent_streaming_agent", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setenv("WSP_INFERENCE_API_KEY", "test-secret")
    monkeypatch.setenv("WSP_INFERENCE_BASE_URL", "http://localhost:8317/v1")
    return module


def chunk(content=None, finish=None, **delta):
    if content is not None:
        delta["content"] = content
    return {"id": "response-1", "model": "test-model", "choices": [
        {"index": 0, "delta": delta, "finish_reason": finish}]}


def sse(*events):
    return b"".join(("data: " + (event if isinstance(event, str) else json.dumps(event)) + "\n\n").encode()
                    for event in events)


def invoke(agent, monkeypatch, data, **kwargs):
    sent = []

    def respond(request, timeout):
        sent.append((json.loads(request.data), timeout))
        return io.BytesIO(data)

    monkeypatch.setattr(agent.urllib.request, "urlopen", respond)
    answer, record = agent.request_answer("public weights", "test-model", stream=True, **kwargs)
    assert len(sent) == 1
    assert "test-secret" not in json.dumps(record)
    return answer, record, sent[0]


def test_stream_collects_usage_after_finish_without_reasoning(agent, monkeypatch):
    data = b": keepalive\n\n" + sse(
        chunk(role="assistant"), chunk(reasoning_content="private reasoning"),
        chunk("Some analysis.\n{\"units\":"), chunk(" [2, 7]}"), chunk(finish="stop"),
        {"id": "response-1", "model": "test-model", "choices": [],
         "usage": {"prompt_tokens": 20, "completion_tokens": 30, "total_tokens": 50}}, "[DONE]",
    )
    answer, record, (payload, timeout) = invoke(agent, monkeypatch, data, max_tokens=65536, timeout=1700)
    assert answer == '{"units": [2, 7]}'
    assert record["usage"]["completion_tokens"] == 30
    assert record["response_id"] == "response-1"
    assert record["model_returned"] == "test-model"
    assert record["streaming"] and record["stream_complete"]
    assert record["stream_error"] is None
    assert record["api_calls"] == 1 and not record["tools_supplied"]
    assert "private reasoning" not in json.dumps(record)
    assert payload == {"model": "test-model", "messages": [{"role": "user", "content": "public weights"}],
                       "max_tokens": 65536, "reasoning_effort": "high", "stream": True,
                       "stream_options": {"include_usage": True}}
    assert timeout == 1700


@pytest.mark.parametrize("delta", [
    {"tool_calls": [{"index": 0, "function": {"name": "python"}}]},
    {"function_call": {"name": "python"}},
])
def test_tool_deltas_never_become_valid_answers(agent, monkeypatch, delta):
    answer, record, _ = invoke(agent, monkeypatch, sse(
        chunk('{"units":[1]}'), chunk(**delta), chunk(finish="stop"), "[DONE]"))
    assert answer == ""
    assert record["stream_complete"]
    assert record["tool_calls_detected"]


@pytest.mark.parametrize("data,error", [
    (sse(chunk('{"units":[1]}'), "[DONE]"), "missing_finish_reason"),
    (sse(chunk('{"units":[1]}', finish="stop")), "missing_done_event"),
    (sse(chunk('{"units":[1]}'), "{broken"), "malformed_stream_event"),
    (sse({"choices": [chunk()["choices"][0], chunk()["choices"][0]]}), "multiple_or_invalid_choices"),
    (sse({"choices": [{"index": 1, "delta": {"content": '{"units":[1]}'}, "finish_reason": "stop"}]}), "unexpected_choice_index"),
    (sse({"choices": [], "usage": {"completion_tokens": float("nan")}}), "nonfinite_stream_value"),
])
def test_incomplete_or_malformed_stream_has_no_answer(agent, monkeypatch, data, error):
    answer, record, _ = invoke(agent, monkeypatch, data)
    assert answer == ""
    assert not record["stream_complete"]
    assert record["stream_error"] == error


def test_connection_drop_records_partial_text_without_retry(agent, monkeypatch):
    class DroppedResponse(io.BytesIO):
        def __next__(self):
            line = self.readline()
            if not line:
                raise ConnectionResetError("upstream disconnected")
            return line

    calls = []

    def respond(*args, **kwargs):
        calls.append(1)
        return DroppedResponse(sse(chunk('{"units":[1]}')))

    monkeypatch.setattr(agent.urllib.request, "urlopen", respond)
    answer, record = agent.request_answer("public weights", "test-model", stream=True)
    assert answer == "" and record["content"] == '{"units":[1]}'
    assert record["stream_error"] == "stream_interrupted"
    assert calls == [1]


def test_token_truncation_is_not_a_completed_answer(agent, monkeypatch):
    answer, record, _ = invoke(agent, monkeypatch, sse(chunk('{"units":[1]}', finish="length"), "[DONE]"))
    assert answer == ""
    assert record["stream_complete"] and record["finish_reason"] == "length"


def test_multiline_sse_and_final_done_without_blank_separator(agent, monkeypatch):
    event = chunk('{"units":[2]}', finish="stop")
    encoded = json.dumps(event, indent=2)
    data = ("event: message\n" + "\n".join("data: " + line for line in encoded.splitlines())
            + "\n\ndata:[DONE]").encode()
    answer, record, _ = invoke(agent, monkeypatch, data)
    assert answer == '{"units":[2]}' and record["stream_complete"]


@pytest.mark.parametrize("value,want", [(True, True), (False, False), ("true", True), ("false", False), ("TRUE", True)])
def test_harbor_stream_argument_parses_explicitly(agent, tmp_path, value, want):
    reader = agent.SingleCallReader(logs_dir=tmp_path, model="test-model", stream=value)
    assert reader.stream is want


@pytest.mark.parametrize("value", ["yes", "0", 0, None])
def test_ambiguous_stream_arguments_are_rejected(agent, value):
    with pytest.raises(ValueError, match="stream must be true or false"):
        agent._stream_flag(value)


def test_default_transport_stays_nonstreaming(agent, monkeypatch):
    sent = []

    def respond(request, timeout):
        sent.append(json.loads(request.data))
        return io.BytesIO(json.dumps({"choices": [{"message": {"content": '{"units":[3]}'},
                                                  "finish_reason": "stop"}]}).encode())

    monkeypatch.setattr(agent.urllib.request, "urlopen", respond)
    answer, record = agent.request_answer("weights", "test-model")
    assert answer == '{"units":[3]}'
    assert not record["streaming"] and sent[0]["stream"] is False
    assert "stream_options" not in sent[0]
