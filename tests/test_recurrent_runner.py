import importlib.util
import json
from pathlib import Path

import pytest


def load(name):
    path = Path(__file__).parents[1] / "tasks" / "recurrent-memory-localize" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"test_{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_single_call_protocol_and_final_answer(monkeypatch):
    pytest.importorskip("harbor.agents.base")
    import io

    agent = load("single_call_agent")
    monkeypatch.setenv("WSP_INFERENCE_API_KEY", "test-secret")
    monkeypatch.setenv("WSP_INFERENCE_BASE_URL", "http://localhost:8317/v1")
    sent = []

    def fake(request, timeout):
        sent.append(json.loads(request.data))
        return io.BytesIO(json.dumps({
            "model": "test-model",
            "choices": [{"finish_reason": "stop", "message": {
                "content": 'Some analysis.\n{"units": [2, 7]}'}}],
            "usage": {"prompt_tokens": 20, "completion_tokens": 30},
        }).encode())

    monkeypatch.setattr(agent.urllib.request, "urlopen", fake)
    answer, record = agent.request_answer("public weights only", "test-model")
    assert answer == '{"units": [2, 7]}'
    assert len(sent) == 1
    assert sent[0]["messages"] == [{"role": "user", "content": "public weights only"}]
    assert "tools" not in sent[0]
    assert "test-secret" not in json.dumps(record)


@pytest.mark.parametrize("finish,tool_calls", [("length", None), ("stop", [{"function": "x"}])])
def test_truncated_or_tool_call_is_not_a_submission(monkeypatch, finish, tool_calls):
    pytest.importorskip("harbor.agents.base")
    import io

    agent = load("single_call_agent")
    monkeypatch.setenv("WSP_INFERENCE_API_KEY", "test-secret")
    monkeypatch.setenv("WSP_INFERENCE_BASE_URL", "http://localhost:8317/v1")
    reply = {"choices": [{"finish_reason": finish, "message": {
        "content": '{"units": [1]}', "tool_calls": tool_calls}}]}
    monkeypatch.setattr(agent.urllib.request, "urlopen", lambda *a, **kw: io.BytesIO(json.dumps(reply).encode()))
    assert agent.request_answer("weights", "test-model")[0] == ""


def test_summary_does_not_publish_partial_score(tmp_path):
    summary = load("summarize_runs")
    trial = tmp_path / "trial-1"
    trial.mkdir()
    (trial / "result.json").write_text(json.dumps({
        "trial_name": "trial-1", "task_name": "wspnest/a",
        "verifier_result": {"rewards": {"reward": 1.0}},
        "exception_info": None,
    }))
    result = summary.summarize(tmp_path, ["wspnest/a", "wspnest/b"], protocol="control")
    assert result["missing"] == ["wspnest/b"]
    assert result["mean"] is None
    assert not result["complete"]
    result = summary.summarize(tmp_path, ["wspnest/a"], protocol="control")
    assert result["complete"]
    assert result["mean"] == 1.0


def test_hidden_control_removes_weights_before_request(monkeypatch, tmp_path):
    pytest.importorskip("harbor.agents.base")
    import asyncio
    from types import SimpleNamespace

    task = Path(__file__).parents[1] / "tasks" / "recurrent-memory-localize"
    monkeypatch.syspath_prepend(str(task))
    spec = importlib.util.spec_from_file_location("hidden_control", task / "audit" / "weights_hidden_agent.py")
    hidden = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hidden)
    sent = []

    async def fake_run(self, instruction, environment, context):
        sent.append(instruction)
        context.metadata = {}
        (self.logs_dir / "response.json").write_text("{}")

    monkeypatch.setattr(hidden.SingleCallReader, "run", fake_run)
    reader = hidden.WeightsHiddenReader(logs_dir=tmp_path, model="test")
    instruction = 'Network weights are given exactly as JSON.\n```json\n' + json.dumps({
        "weights": {"W_hh": [[222.975]]}, "calibration": [[0, 1]]}) + '\n```\n'
    context = SimpleNamespace(metadata=None)
    asyncio.run(reader.run(instruction, None, context))
    assert "222.975" not in sent[0]
    assert '"calibration":[[0,1]]' in sent[0]
    assert context.metadata["input_condition"] == "weights_hidden"
