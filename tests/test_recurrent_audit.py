import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

TASK = Path(__file__).resolve().parents[1] / "tasks" / "recurrent-memory-localize"


def load(relative):
    path = TASK / relative
    spec = importlib.util.spec_from_file_location(f"audit_review_{path.stem}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_trial(directory, *, metadata=None, verifier="separate"):
    trial = directory / "trial"
    trial.mkdir()
    result = {
        "trial_name": "trial", "task_name": "wspnest/example",
        "task_checksum": "fixture-checksum",
        "config": {"agent": {"name": "single_call_agent:SingleCallReader",
                               "kwargs": {"model": "test-model", "max_tokens": 16384, "request_timeout": 60}}},
        "exception_info": None, "verifier_environment_mode": verifier,
        "verifier_result": {"rewards": {"reward": 0.75}},
        "agent_result": {"metadata": {
            "model_returned": "test-model", "api_calls": 1, "tools_supplied": False,
            "max_tokens": 16384, "finish_reason": "stop", "response_id": "response-1",
            "reasoning_effort": "high",
            "answer": '{"units":[1]}', **(metadata or {}),
        }},
    }
    (trial / "result.json").write_text(json.dumps(result))


@pytest.mark.parametrize("metadata,verifier", [
    ({"api_calls": None, "tools_supplied": None, "model_returned": None}, "separate"),
    ({"api_calls": 2}, "separate"),
    ({"tools_supplied": True}, "separate"),
    ({"model_returned": ""}, "separate"),
    ({"reasoning_effort": None}, "separate"),
    ({"reasoning_effort": "low"}, "separate"),
    ({"finish_reason": None}, "separate"),
    ({"finish_reason": ""}, "separate"),
    ({"input_condition": "weights_hidden"}, "separate"),
    ({"streaming": True, "stream_complete": False, "stream_error": "stream_interrupted"}, "separate"),
    ({}, "shared"),
])
def test_primary_summary_rejects_protocol_violations(tmp_path, metadata, verifier):
    summarize = load("summarize_runs.py").summarize
    write_trial(tmp_path, metadata=metadata, verifier=verifier)
    result = summarize(tmp_path, ["wspnest/example"])
    assert not result["complete"]
    assert result["mean"] is None
    assert result["bootstrap_95_ci"] is None


def test_scripted_control_requires_explicit_protocol(tmp_path):
    summarize = load("summarize_runs.py").summarize
    write_trial(tmp_path, metadata={"api_calls": None, "tools_supplied": None, "model_returned": None})
    assert not summarize(tmp_path, ["wspnest/example"])["complete"]
    control = summarize(tmp_path, ["wspnest/example"], protocol="control")
    assert control["complete"]
    assert control["mean"] == 0.75


def test_primary_summary_checks_declared_token_budget(tmp_path):
    summarize = load("summarize_runs.py").summarize
    write_trial(tmp_path, metadata={"max_tokens": 8192})
    assert not summarize(tmp_path, ["wspnest/example"], max_tokens=16384)["complete"]
    assert summarize(tmp_path, ["wspnest/example"], max_tokens=8192)["complete"]


@pytest.mark.parametrize("field,error", [("requested", "multiple_requested_models"),
                                         ("returned", "multiple_returned_models")])
def test_primary_summary_rejects_mixed_model_identities(tmp_path, field, error):
    summarize = load("summarize_runs.py").summarize
    write_trial(tmp_path)
    original = json.loads((tmp_path / "trial" / "result.json").read_text())
    second = tmp_path / "trial-2"
    second.mkdir()
    original["trial_name"] = "trial-2"
    original["task_name"] = "wspnest/second"
    if field == "requested":
        original["config"]["agent"]["kwargs"]["model"] = "different-model"
    else:
        original["agent_result"]["metadata"]["model_returned"] = "different-model"
    (second / "result.json").write_text(json.dumps(original))
    result = summarize(tmp_path, ["wspnest/example", "wspnest/second"], max_tokens=16384)
    assert not result["complete"] and result["mean"] is None and result["bootstrap_95_ci"] is None
    assert result["model_consistency_errors"] == [error]
    assert set(result["protocol_failures"]) == {"wspnest/example", "wspnest/second"}


def test_primary_summary_requires_configured_model_but_allows_stable_provider_alias(tmp_path):
    summarize = load("summarize_runs.py").summarize
    write_trial(tmp_path, metadata={"model_returned": "provider-model-version"})
    result = summarize(tmp_path, ["wspnest/example"])
    assert result["complete"]
    assert result["requested_models"] == ["test-model"]
    assert result["returned_models"] == ["provider-model-version"]
    path = tmp_path / "trial" / "result.json"
    trial = json.loads(path.read_text())
    trial["config"]["agent"]["kwargs"].pop("model")
    path.write_text(json.dumps(trial))
    assert not summarize(tmp_path, ["wspnest/example"])["complete"]


@pytest.mark.parametrize("finish", ["length", "tool_calls", "content_filter"])
def test_finished_invalid_answers_remain_zero_score_outcomes(tmp_path, finish):
    summarize = load("summarize_runs.py").summarize
    write_trial(tmp_path, metadata={"finish_reason": finish, "answer": ""})
    path = tmp_path / "trial" / "result.json"
    trial = json.loads(path.read_text())
    trial["verifier_result"]["rewards"]["reward"] = 0.0
    path.write_text(json.dumps(trial))
    result = summarize(tmp_path, ["wspnest/example"])
    assert result["complete"] and result["mean"] == 0.0
    assert result["n_trials"] == result["n_scored"] == 1
    assert result["finish_counts"] == {finish: 1}


def test_ablation_blocks_recurrent_transfer_before_final_readout():
    np = pytest.importorskip("numpy")
    core = load("lib/core.py")
    weights = {"W_ih": [[1], [0]], "W_hh": [[0, 0], [1, 0]], "b_h": [0, 0],
               "W_out": [[0, 1]], "b_out": [0]}
    sequence = [[[1], [0]]]
    assert core.forward(weights, sequence)[0, 0] == pytest.approx(np.tanh(np.tanh(1)), abs=1e-7)
    assert core.forward(weights, sequence, [0])[0, 0] == 0


def test_frozen_evidence_matches_data_and_source():
    manifest = json.loads((TASK / "data" / "manifest.json").read_text())
    audit = json.loads((TASK / "data" / "independent_audit.json").read_text())
    for name, record in manifest["files"].items():
        digest = hashlib.sha256((TASK / "data" / name).read_bytes()).hexdigest()
        assert digest == record["sha256"] == audit["source_sha256"]
    for relative, field in (("lib/core.py", "core_sha256"), ("lib/build_data.py", "source_sha256")):
        assert hashlib.sha256((TASK / relative).read_bytes()).hexdigest() == manifest["builder"][field]
    for relative, digest in audit["code_sha256"].items():
        assert hashlib.sha256((TASK / relative).read_bytes()).hexdigest() == digest


def retry_jobs(tmp_path, status=408):
    original, retry = tmp_path / "original", tmp_path / "retry"
    for job in (original, retry):
        job.mkdir()
        write_trial(job)
    path = original / "trial" / "result.json"
    result = json.loads(path.read_text())
    result["exception_info"] = {"exception_type": "RuntimeError",
                                "exception_message": f"inference HTTP status {status}"}
    result["agent_result"]["metadata"] = None
    result["verifier_result"]["rewards"]["reward"] = 0.0
    path.write_text(json.dumps(result))
    return original, retry


@pytest.mark.parametrize("status", [408, 429, 500, 599])
def test_transport_retry_preserves_failed_attempt_without_counting_it_as_model_zero(tmp_path, status):
    summarize = load("summarize_runs.py").summarize
    original, retry = retry_jobs(tmp_path, status)
    assert not summarize(original, ["wspnest/example"])["complete"]
    result = summarize(original, ["wspnest/example"], max_tokens=16384, retry_jobs=[retry])
    assert result["complete"] and result["mean"] == 0.75
    assert result["n_trials"] == 1 and result["n_attempts"] == 2
    assert result["infrastructure_failure_count"] == 1
    assert result["retried_tasks"] == ["wspnest/example"]
    saved = result["records"][0]["infrastructure_attempt"]
    assert saved["score"] == 0.0 and saved["exception"]["exception_message"].endswith(str(status))
    assert saved["result_sha256"] == hashlib.sha256((original / "trial" / "result.json").read_bytes()).hexdigest()
    assert len(result["retry_attempts"]) == 1


@pytest.mark.parametrize("change", ["checksum", "model", "budget", "unknown", "duplicate", "failed_retry"])
def test_retry_rejects_changed_conditions_or_ambiguous_attempts(tmp_path, change):
    summarize = load("summarize_runs.py").summarize
    original, retry = retry_jobs(tmp_path)
    path = retry / "trial" / "result.json"
    result = json.loads(path.read_text())
    if change == "checksum":
        result["task_checksum"] = "different"
    elif change in ("model", "budget"):
        result["config"]["agent"]["kwargs"]["model" if change == "model" else "max_tokens"] = "changed"
    elif change == "unknown":
        result["task_name"] = "wspnest/unknown"
    elif change == "failed_retry":
        result["exception_info"] = {"exception_type": "RuntimeError", "exception_message": "inference HTTP status 503"}
        result["agent_result"]["metadata"] = None
    path.write_text(json.dumps(result))
    result = summarize(original, ["wspnest/example"], retry_jobs=[retry, retry] if change == "duplicate" else [retry])
    assert not result["complete"] and result["mean"] is None and result["retry_errors"]


@pytest.mark.parametrize("condition", ["completed_zero", "completed_length", "response_id", "answer", "api_calls", "nonretryable"])
def test_retry_cannot_replace_completed_or_nonretryable_original(tmp_path, condition):
    summarize = load("summarize_runs.py").summarize
    original, retry = retry_jobs(tmp_path)
    path = original / "trial" / "result.json"
    result = json.loads(path.read_text())
    if condition.startswith("completed_"):
        result["exception_info"] = None
        result["agent_result"]["metadata"] = {
            "api_calls": 1, "model_returned": "test-model", "tools_supplied": False,
            "max_tokens": 16384, "finish_reason": "length" if condition.endswith("length") else "stop",
        }
    elif condition == "nonretryable":
        result["exception_info"]["exception_message"] = "inference HTTP status 401"
    else:
        result["agent_result"]["metadata"] = {condition: 1 if condition == "api_calls" else ""}
    path.write_text(json.dumps(result))
    report = summarize(original, ["wspnest/example"], retry_jobs=[retry])
    assert not report["complete"] and report["mean"] is None and report["retry_errors"]
