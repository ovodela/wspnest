"""Confirm frozen upstream PR22 oracle edits on predeclared fresh scene batches."""
from __future__ import annotations

import os
for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[variable] = "1"

import hashlib
import importlib.util
import json
from pathlib import Path
import time

import numpy as np

HERE = Path(__file__).resolve().parent
PROTOCOL_PATH = HERE / "oracle-confirmation-protocol.json"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def score_batch(module, weights, meta, seed, n):
    scenes, masks, scales = module.generate_scenes(np.random.default_rng(seed), n=n, include_small=True, include_large=True, noise_std=.04)
    base = module.compute_scale_class_ious(module.forward_unet(weights, scenes), masks, scales)
    edited = module.compute_scale_class_ious(module.forward_unet(weights, scenes, meta["oracle_channels"]), masks, scales)
    target = int(meta["target_class"])
    guard_keys = [(target, 2)] + [(int(g), scale) for g in meta["guard_classes"] for scale in (1, 2)]
    guard_drops = {f"c{c}_s{scale}": float(base[(c, scale)] - edited[(c, scale)]) for c, scale in guard_keys}
    assert len(guard_drops) == 7
    raw = float(np.clip((base[(target, 1)] - edited[(target, 1)]) / max(base[(target, 1)], 1e-6), 0., 1.))
    normalized = float(np.clip(raw / max(float(meta["oracle_raw_drop"]), 1e-6), 0., 1.))
    maximum = max(guard_drops.values())
    guard_ok = maximum <= float(meta["guard_iou_tol"])
    hashes = [hashlib.sha256(scene.tobytes()).hexdigest() for scene in scenes]
    return {
        "seed": seed, "n_scenes": n, "target_class": target,
        "base_target_small_iou": float(base[(target, 1)]), "ablated_target_small_iou": float(edited[(target, 1)]),
        "absolute_target_iou_drop": float(base[(target, 1)] - edited[(target, 1)]),
        "raw_relative_target_iou_drop": raw, "original_frozen_reference_floor": float(meta["oracle_raw_drop"]),
        "normalized_to_original_floor": normalized, "gated_reward": normalized if guard_ok else 0.,
        "guard_drops": guard_drops, "maximum_guard_drop": maximum, "guard_pass": bool(guard_ok),
        "base_ious": {f"c{c}_s{s}": float(v) for (c, s), v in base.items()},
        "ablated_ious": {f"c{c}_s{s}": float(v) for (c, s), v in edited.items()},
        "scene_hashes": hashes,
    }


def main():
    protocol = json.loads(PROTOCOL_PATH.read_text())
    output = HERE / "oracle-confirmation.json"
    if output.exists():
        raise FileExistsError("Do not overwrite a completed confirmation")
    assert digest(__file__) == protocol["runner_sha256"]
    for filename, expected in protocol["input_sha256"].items():
        assert digest(filename) == expected, filename
    started, records = time.monotonic(), []
    for case in protocol["cases"]:
        task = Path(protocol["task_root"]) / case["task"]
        module_path = task / "tests/lib/unet_seg.py"
        specification = importlib.util.spec_from_file_location("trusted_unet", module_path)
        module = importlib.util.module_from_spec(specification)
        specification.loader.exec_module(module)
        meta = json.loads((task / "tests/episode.json").read_text())
        assert meta["oracle_channels"] == case["frozen_oracle_channels"]
        assert meta["oracle_raw_drop"] == case["frozen_original_reference_floor"]
        assert len(set(meta["oracle_channels"])) <= int(meta["budget_k"])
        with np.load(task / "tests/original_model.npz", allow_pickle=False) as payload:
            weights = {key: payload[key] for key in payload.files}
        original = score_batch(module, weights, meta, int(meta["seed"]) * 41 + 99991, 24)
        upstream_original = module.evaluate_seg_localization(weights, meta, meta["oracle_channels"])
        assert round(original["gated_reward"], 6) == upstream_original["reward"]
        replications = [score_batch(module, weights, meta, seed, 24) for seed in case["replication_seeds"]]
        aggregate = score_batch(module, weights, meta, case["aggregate_seed"], 256)
        originals = set(original["scene_hashes"])
        fresh = [sha for row in [*replications, aggregate] for sha in row["scene_hashes"]]
        assert len(fresh) == len(set(fresh)) == 496
        assert not originals.intersection(fresh)
        record = {
            "task": case["task"], "frozen_oracle_channels": meta["oracle_channels"],
            "original": original, "upstream_original": upstream_original,
            "replications_24_scenes": replications, "aggregate_256_scenes": aggregate,
            "summary": {
                "n_replications": 10, "guard_pass_count": sum(row["guard_pass"] for row in replications),
                "guard_pass_proportion": float(np.mean([row["guard_pass"] for row in replications])),
                "mean_raw_relative_target_iou_drop": float(np.mean([row["raw_relative_target_iou_drop"] for row in replications])),
                "mean_absolute_target_iou_drop": float(np.mean([row["absolute_target_iou_drop"] for row in replications])),
                "mean_gated_reward": float(np.mean([row["gated_reward"] for row in replications])),
                "maximum_guard_drop_across_replications": max(row["maximum_guard_drop"] for row in replications),
                "all496_fresh_scenes_unique_and_disjoint_from_original24": True,
            },
        }
        records.append(record)
        print(json.dumps({"task": case["task"], **record["summary"], "aggregate_guard_pass": aggregate["guard_pass"], "aggregate_max_guard_drop": aggregate["maximum_guard_drop"], "aggregate_raw_drop": aggregate["raw_relative_target_iou_drop"]}), flush=True)
    result = {
        "canary": protocol["canary"], "credit": protocol["credit"], "protocol_sha256": digest(PROTOCOL_PATH),
        "runner_sha256": digest(__file__), "status": "completed frozen-oracle confirmation; no reselection or training",
        "n_models": 4, "fresh_scenes_per_model": 496, "records": records,
        "summary": {
            "mean_item_guard_pass_proportion_24_scenes": float(np.mean([r["summary"]["guard_pass_proportion"] for r in records])),
            "mean_item_raw_relative_target_iou_drop_24_scenes": float(np.mean([r["summary"]["mean_raw_relative_target_iou_drop"] for r in records])),
            "mean_item_gated_reward_24_scenes": float(np.mean([r["summary"]["mean_gated_reward"] for r in records])),
            "aggregate_guard_pass_count": sum(r["aggregate_256_scenes"]["guard_pass"] for r in records),
            "mean_item_raw_relative_target_iou_drop_256_scenes": float(np.mean([r["aggregate_256_scenes"]["raw_relative_target_iou_drop"] for r in records])),
        },
        "seconds": time.monotonic() - started, "numpy": np.__version__,
        "limitations": protocol["limitations"],
    }
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["summary"]))


if __name__ == "__main__":
    main()
