"""Post-hoc replay of frozen native answers on the oracle's fixed fresh scenes."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import statistics
import time

HERE = Path(__file__).resolve().parent
PROTOCOL_PATH = HERE / "native-confirmation-protocol.json"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_module(name, path):
    specification = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def main():
    output = HERE / "native-confirmation.json"
    if output.exists():
        raise FileExistsError("Do not overwrite a completed confirmation")
    protocol = json.loads(PROTOCOL_PATH.read_text())
    assert digest(__file__) == protocol["runner_sha256"]
    for filename, expected in protocol["input_sha256"].items():
        assert digest(filename) == expected, filename

    # Import the unchanged confirmation helper before NumPy to retain its one-thread setup.
    confirmation = load_module("frozen_oracle_confirmation", HERE / "oracle-confirmation.py")
    import numpy as np

    oracle_protocol = json.loads((HERE / "oracle-confirmation-protocol.json").read_text())
    oracle_result = json.loads((HERE / "oracle-confirmation.json").read_text())
    oracle_by_task = {row["task"]: row for row in oracle_result["records"]}
    native_path = Path(protocol["native_regrades_path"])
    native = json.loads(native_path.read_text())
    assert native["n"] == 8, "Wait for all eight precommitted native outcomes"
    native_rows = sorted(native["rows"], key=lambda row: (row["model"], row["task"]))
    expected = [(model, case["task"]) for model in ["opus", "sol"] for case in oracle_protocol["cases"]]
    assert [(row["model"], row["task"]) for row in native_rows] == expected
    for row in native_rows:
        assert row["independent_regrade_exact"] and row["reward_valid"]
        assert row["exception_info"] is None
    for frozen in protocol["already_completed_answers"]:
        matching = next(row for row in native_rows if (row["model"], row["task"]) == (frozen["model"], frozen["task"]))
        assert matching["answer_sha256"] == frozen["answer_sha256"]

    started = time.monotonic()
    records = []
    for native_row in native_rows:
        case = next(case for case in oracle_protocol["cases"] if case["task"] == native_row["task"])
        task = Path(oracle_protocol["task_root"]) / case["task"]
        module = load_module("trusted_unet", task / "tests/lib/unet_seg.py")
        meta = json.loads((task / "tests/episode.json").read_text())
        answer = Path(protocol["jobs_root"]) / f"{native_row['model']}-four-v1" / native_row["trial"] / "artifacts/app/localization.json"
        assert digest(answer) == native_row["answer_sha256"]
        channels = json.loads(answer.read_text())["channels"]
        assert channels == native_row["details"]["submitted"]
        assert len(channels) == len(set(channels)) <= int(meta["budget_k"])
        assert all(type(channel) is int and 0 <= channel < 32 for channel in channels)
        assert meta["oracle_raw_drop"] == case["frozen_original_reference_floor"]
        # score_batch uses this field as the edit; preserve the original floor and all other metadata.
        candidate_meta = {**meta, "oracle_channels": channels}
        with np.load(task / "tests/original_model.npz", allow_pickle=False) as payload:
            weights = {key: payload[key] for key in payload.files}
        original = confirmation.score_batch(module, weights, candidate_meta, int(meta["seed"]) * 41 + 99991, 24)
        assert round(original["gated_reward"], 6) == native_row["reward"]
        replications = [confirmation.score_batch(module, weights, candidate_meta, seed, 24) for seed in case["replication_seeds"]]
        aggregate = confirmation.score_batch(module, weights, candidate_meta, case["aggregate_seed"], 256)
        oracle = oracle_by_task[case["task"]]
        for ours, reference in zip([original, *replications, aggregate], [oracle["original"], *oracle["replications_24_scenes"], oracle["aggregate_256_scenes"]]):
            assert ours["scene_hashes"] == reference["scene_hashes"]
            assert ours["base_ious"] == reference["base_ious"]
        pairs = [{
            "seed": row["seed"], "native_guard_pass": row["guard_pass"], "oracle_guard_pass": reference["guard_pass"],
            "native_gated_reward": row["gated_reward"], "oracle_gated_reward": reference["gated_reward"],
            "native_raw_relative_target_iou_drop": row["raw_relative_target_iou_drop"],
            "oracle_raw_relative_target_iou_drop": reference["raw_relative_target_iou_drop"],
        } for row, reference in zip(replications, oracle["replications_24_scenes"])]
        summary = {
            "n_replications": 10,
            "native_guard_pass_count": sum(row["guard_pass"] for row in replications),
            "oracle_guard_pass_count": oracle["summary"]["guard_pass_count"],
            "native_mean_gated_reward": statistics.mean(row["gated_reward"] for row in replications),
            "oracle_mean_gated_reward": oracle["summary"]["mean_gated_reward"],
            "native_mean_raw_relative_target_iou_drop": statistics.mean(row["raw_relative_target_iou_drop"] for row in replications),
            "oracle_mean_raw_relative_target_iou_drop": oracle["summary"]["mean_raw_relative_target_iou_drop"],
            "native_aggregate_guard_pass": aggregate["guard_pass"],
            "oracle_aggregate_guard_pass": oracle["aggregate_256_scenes"]["guard_pass"],
            "native_aggregate_gated_reward": aggregate["gated_reward"],
            "oracle_aggregate_gated_reward": oracle["aggregate_256_scenes"]["gated_reward"],
        }
        records.append({
            "model": native_row["model"], "task": case["task"], "frozen_native_channels": channels,
            "answer_sha256": native_row["answer_sha256"], "original_reward": native_row["reward"],
            "original": original, "replications_24_scenes": replications, "aggregate_256_scenes": aggregate,
            "paired_replications": pairs, "summary": summary,
        })
        print(json.dumps({"model": native_row["model"], "task": case["task"], **summary}), flush=True)

    models = {}
    for model in ["opus", "sol"]:
        selected = [record for record in records if record["model"] == model]
        models[model] = {
            "n_tasks": 4,
            "original_mean_reward": statistics.mean(record["original_reward"] for record in selected),
            "fresh_24_scene_mean_reward": statistics.mean(record["summary"]["native_mean_gated_reward"] for record in selected),
            "fresh_24_scene_guard_pass_count_of_40": sum(record["summary"]["native_guard_pass_count"] for record in selected),
            "fresh_256_scene_mean_reward": statistics.mean(record["aggregate_256_scenes"]["gated_reward"] for record in selected),
            "fresh_256_scene_guard_pass_count_of_4": sum(record["aggregate_256_scenes"]["guard_pass"] for record in selected),
        }
    result = {
        "status": "completed post-hoc matched-scene confirmation; all original answers and scores retained",
        "canary": oracle_protocol["canary"], "credit": oracle_protocol["credit"],
        "protocol_sha256": digest(PROTOCOL_PATH), "runner_sha256": digest(__file__),
        "native_regrades_sha256": digest(native_path), "n_native_answers": 8,
        "records": records, "models": models, "seconds": time.monotonic() - started,
        "numpy": np.__version__, "limitations": protocol["limitations"],
    }
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"models": models, "seconds": result["seconds"]}), flush=True)


if __name__ == "__main__":
    main()
