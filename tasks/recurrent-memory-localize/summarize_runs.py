"""Summarize complete Harbor trials without silently dropping failed items."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import tomllib

import numpy as np

CANARY = (Path(__file__).resolve().parents[2] / "CANARY").read_text().strip()


def interval(values):
    if not values:
        return None
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(94731)
    means = values[rng.integers(0, len(values), (10000, len(values)))].mean(axis=1)
    return np.quantile(means, [0.025, 0.975]).tolist()


def transport_failure(record):
    error = record["exception"] or {}
    return (error.get("exception_type") == "RuntimeError"
            and re.fullmatch(r"inference HTTP status (408|429|5\d\d)", error.get("exception_message", "")) is not None
            and all(record[key] is None for key in ("response_id", "answer", "api_calls")))


def summarize(job, expected_names, protocol="direct", max_tokens=None, retry_jobs=()):
    records, retries = [], []
    roots = [(False, Path(job)), *((True, Path(retry)) for retry in retry_jobs)]
    for is_retry, path in ((flag, path) for flag, root in roots for path in sorted(root.glob("*/result.json"))):
        trial = json.loads(path.read_text())
        if "trial_name" not in trial:
            continue
        agent = trial.get("agent_result") or {}
        metadata = agent.get("metadata") or {}
        rewards = (trial.get("verifier_result") or {}).get("rewards") or {}
        score = rewards.get("reward")
        detail_path = path.parent / "verifier" / "details.json"
        details = json.loads(detail_path.read_text()) if detail_path.exists() else {}
        config = (trial.get("config") or {}).get("agent") or {}
        kwargs = config.get("kwargs") or {}
        exception = trial.get("exception_info")
        if exception:
            exception = {key: exception.get(key) for key in
                         ("exception_type", "exception_message", "occurred_at", "policy")}
        (retries if is_retry else records).append({
            "task": trial["task_name"],
            "trial": trial["trial_name"],
            "task_checksum": trial.get("task_checksum"),
            "reader_version": (trial.get("agent_info") or {}).get("version"),
            "request_settings": {"agent": config.get("name") or config.get("import_path"),
                                 "model": kwargs.get("model") or config.get("model_name"),
                                 "max_tokens": kwargs.get("max_tokens"),
                                 "request_timeout": kwargs.get("request_timeout")},
            "started_at": trial.get("started_at"),
            "finished_at": trial.get("finished_at"),
            "score": score,
            "exception": exception,
            "verifier_environment_mode": trial.get("verifier_environment_mode"),
            "model": metadata.get("model_returned"),
            "input_condition": metadata.get("input_condition", "weights_visible"),
            "response_id": metadata.get("response_id"),
            "max_tokens": metadata.get("max_tokens"),
            "reasoning_effort": metadata.get("reasoning_effort"),
            "streaming": metadata.get("streaming", False),
            "stream_complete": metadata.get("stream_complete"),
            "stream_error": metadata.get("stream_error"),
            "finish_reason": metadata.get("finish_reason"),
            "api_calls": metadata.get("api_calls"),
            "tools_supplied": metadata.get("tools_supplied"),
            "usage": metadata.get("usage"),
            "answer": metadata.get("answer"),
            "instruction_sha256": metadata.get("instruction_sha256"),
            "details": details,
            "result_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        })
    stream_failures = [r["task"] for r in records + retries
                       if r["streaming"] and r["stream_complete"] is not True]
    infrastructure_failure_count = sum(transport_failure(record) for record in records + retries) + len(stream_failures)
    n_attempts = len(records) + len(retries)
    retry_counts = Counter(record["task"] for record in retries)
    retry_errors, retried_tasks = [], []
    for retry in retries:
        originals = [record for record in records if record["task"] == retry["task"]]
        if retry["task"] not in expected_names or len(originals) != 1 or retry_counts[retry["task"]] != 1:
            retry_errors.append(f"{retry['task']}: unknown or repeated retry task")
            continue
        original = originals[0]
        if not transport_failure(original):
            retry_errors.append(f"{retry['task']}: original was not an eligible transport failure")
        elif not original["task_checksum"] or retry["task_checksum"] != original["task_checksum"]:
            retry_errors.append(f"{retry['task']}: task checksum changed")
        elif (not original["request_settings"]["agent"] or not original["request_settings"]["model"]
              or original["request_settings"]["max_tokens"] is None
              or retry["request_settings"] != original["request_settings"]):
            retry_errors.append(f"{retry['task']}: model or request settings changed")
        elif retry["exception"] or retry["score"] is None or retry["api_calls"] != 1 or not retry["finish_reason"]:
            retry_errors.append(f"{retry['task']}: retry has no successfully completed response")
        else:
            records[records.index(original)] = {**retry, "infrastructure_attempt": original}
            retried_tasks.append(retry["task"])
    counts = Counter(r["task"] for r in records)
    missing = sorted(set(expected_names) - counts.keys())
    unexpected = sorted(counts.keys() - set(expected_names))
    duplicates = sorted(k for k, v in counts.items() if v > 1)
    failed = [r["task"] for r in records if r["exception"] or r["score"] is None]
    invalid = [r["task"] for r in records if r["score"] is not None
               and (not np.isfinite(r["score"]) or not 0 <= r["score"] <= 1)]
    requested_models = sorted({r["request_settings"]["model"] for r in records
                               if isinstance(r["request_settings"]["model"], str) and r["request_settings"]["model"]})
    returned_models = sorted({r["model"] for r in records if isinstance(r["model"], str) and r["model"]})
    model_consistency_errors = []
    protocol_failures = []
    if protocol in ("direct", "weights-hidden"):
        condition = "weights_hidden" if protocol == "weights-hidden" else "weights_visible"
        protocol_failures = [r["task"] for r in records if
                             r["verifier_environment_mode"] != "separate"
                             or r["api_calls"] != 1 or r["tools_supplied"] is not False
                             or not isinstance(r["model"], str) or not r["model"]
                             or not isinstance(r["request_settings"]["model"], str) or not r["request_settings"]["model"]
                             or r["reasoning_effort"] != "high"
                             or not isinstance(r["finish_reason"], str) or not r["finish_reason"]
                             or r["input_condition"] != condition
                             or (r["streaming"] and r["stream_complete"] is not True)
                             or (max_tokens is not None and r["max_tokens"] != max_tokens)]
        if len(requested_models) > 1:
            model_consistency_errors.append("multiple_requested_models")
        if len(returned_models) > 1:
            model_consistency_errors.append("multiple_returned_models")
        if model_consistency_errors:
            protocol_failures = sorted({*protocol_failures, *(r["task"] for r in records)})
    complete = not (missing or unexpected or duplicates or failed or invalid or protocol_failures or retry_errors)
    valid_scores = [r["score"] for r in records if r["score"] is not None
                    and np.isfinite(r["score"]) and 0 <= r["score"] <= 1]
    valid_answers = [r["details"] for r in records if r["details"].get("valid") is True]
    return {
        "canary": CANARY,
        "complete": complete,
        "protocol": protocol,
        "expected_max_tokens": max_tokens,
        "requested_models": requested_models,
        "returned_models": returned_models,
        "model_consistency_errors": model_consistency_errors,
        "protocol_failures": protocol_failures,
        "n_expected": len(expected_names),
        "n_trials": len(records),
        "n_attempts": n_attempts,
        "infrastructure_failure_count": infrastructure_failure_count,
        "stream_failures": stream_failures,
        "retried_tasks": retried_tasks,
        "retry_errors": retry_errors,
        "retry_attempts": retries,
        "n_scored": len(valid_scores),
        "missing": missing,
        "unexpected": unexpected,
        "duplicates": duplicates,
        "failed": failed,
        "invalid_rewards": invalid,
        "finish_counts": dict(Counter(r["finish_reason"] or "unavailable" for r in records)),
        "valid_submissions": len(valid_answers),
        "no_op_submissions": sum(d.get("units") == [] for d in valid_answers),
        "guard_failures": sum(d.get("guard_ok") is False for d in valid_answers),
        "mean_memory_drop_valid": float(np.mean([d["memory_drop"] for d in valid_answers])) if valid_answers else None,
        "mean_reactive_drop_valid": float(np.mean([d["reactive_drop"] for d in valid_answers])) if valid_answers else None,
        "mean": float(np.mean(valid_scores)) if complete and valid_scores else None,
        "bootstrap_95_ci": interval(valid_scores) if complete else None,
        "interval_unit": "independently trained network instance",
        "records": records,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--protocol", choices=("direct", "weights-hidden", "control"), default="direct")
    parser.add_argument("--max-tokens", type=int)
    parser.add_argument("--retry-job", type=Path, action="append", default=[])
    args = parser.parse_args()
    names = sorted(tomllib.loads(p.read_text())["task"]["name"]
                   for p in args.tasks.glob("*/task.toml"))
    if not names:
        parser.error("no generated tasks found")
    result = summarize(args.job, names, args.protocol, args.max_tokens, args.retry_job)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k not in ("records", "retry_attempts")}, indent=2))
    raise SystemExit(0 if result["complete"] else 1)


if __name__ == "__main__":
    main()
