"""Independent evaluation of frozen PR24 OCR reference edits; no adaptation claim."""
from __future__ import annotations

import os
for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[variable] = "1"

import hashlib
import importlib.util
import json
from pathlib import Path
import signal
import subprocess
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fresh_split(module, font_seed, sample_seed, n):
    bank = module.make_secondary_script(font_seed)
    rng = np.random.default_rng(sample_seed)
    sec_text = ["".join(rng.choice(list(module.ALPHABET), size=6).tolist()) for _ in range(n)]
    sec_images = np.stack([module.render_text_line(text, rng, bank, noise_std=.06) for text in sec_text])
    std_text = ["".join(rng.choice(list(module.ALPHABET), size=6).tolist()) for _ in range(n)]
    std_images = np.stack([module.render_text_line(text, rng, module.STD_GLYPH_MATS, noise_std=.06) for text in std_text])
    return sec_images, sec_text, std_images, std_text


def metrics(module, weights, meta, split):
    secondary_images, secondary_text, standard_images, standard_text = split
    channels = meta["oracle_channels"]
    get_cer = lambda images, targets, ablation: module.compute_cer(module.ctc_greedy_decode(module.forward_ocr(weights, images, ablation)), targets)
    base_secondary, base_standard = get_cer(secondary_images, secondary_text, []), get_cer(standard_images, standard_text, [])
    edited_secondary, edited_standard = get_cer(secondary_images, secondary_text, channels), get_cer(standard_images, standard_text, channels)
    raw = float(np.clip(edited_secondary - base_secondary, 0, 1))
    guard = edited_standard - base_standard
    normalized = float(np.clip(raw / max(meta["oracle_raw_cer_inc"], 1e-6), 0, 1))
    return {"n_per_script": len(secondary_images), "base_secondary_cer": base_secondary, "base_standard_cer": base_standard,
            "edited_secondary_cer": edited_secondary, "edited_standard_cer": edited_standard,
            "raw_secondary_cer_increase": raw, "standard_cer_increase": guard,
            "guard_pass": guard <= meta["guard_cer_tol"], "frozen_original_floor": meta["oracle_raw_cer_inc"],
            "normalized_to_frozen_floor": normalized, "gated_reward": normalized if guard <= meta["guard_cer_tol"] else 0,
            "image_sha256": {"secondary": hashlib.sha256(secondary_images.tobytes()).hexdigest(), "standard": hashlib.sha256(standard_images.tobytes()).hexdigest()}}


def main():
    signal.alarm(600)
    protocol_path = HERE / "protocol.json"
    protocol = json.loads(protocol_path.read_text())
    assert sha(__file__) == protocol["runner_sha256"]
    for path, expected in protocol["source_sha256"].items():
        assert sha(path) == expected
    output = Path(protocol["external_root"])
    tasks = output / "tasks"
    if tasks.exists():
        raise FileExistsError("Preserve prior runs; task output already exists")
    output.mkdir(parents=True, exist_ok=True)
    (output / "pre-generation-manifest.json").write_text(json.dumps({"protocol": protocol, "protocol_sha256": sha(protocol_path)}, indent=2) + "\n")
    source = Path(protocol["source_root"])
    generator = load("ocr_generator", source / "tasks/ocr-ctc-wsp/generate.py")
    module = generator.O
    started = time.monotonic()
    assert generator.generate(str(tasks), split="test", limit=4) == 4
    construction_seconds = time.monotonic() - started
    rows = []
    for index, declared in enumerate(protocol["cases"]):
        task = tasks / f"ocr-ctc-wsp-test-{index:04}"
        meta = json.loads((task / "tests/episode.json").read_text())
        assert meta["seed"] == declared["model_seed"]
        with np.load(task / "environment/ocr_model.npz", allow_pickle=False) as payload:
            weights = {key: payload[key] for key in payload.files}
        frozen_channels = list(meta["oracle_channels"])
        bank = module.make_secondary_script(meta["seed"])
        assert bank.shape == (12, 7, 5)
        assert np.all((bank == 0) | (bank == 1))
        density = bank.sum(axis=(1, 2))
        original_split = module._generate_eval_splits(meta["seed"])
        original = metrics(module, weights, meta, original_split)
        original_score = module.evaluate_ocr_localization(weights, meta, frozen_channels)
        noop = module.evaluate_ocr_localization(weights, meta, [])
        assert round(original["gated_reward"], 6) == original_score["reward"]
        assert noop["reward"] == 0
        score_dir = output / "local-checks" / declared["task"]
        score_dir.mkdir(parents=True, exist_ok=True)
        (score_dir / "oracle.json").write_text(json.dumps({"channels": frozen_channels}))
        (score_dir / "empty.txt").write_text("")
        for answer_name, subdir in [("oracle.json", "oracle"), ("empty.txt", "empty")]:
            subprocess.run([sys.executable, str(task / "tests/score.py"), str(score_dir / answer_name), str(task / "environment/ocr_model.npz"), str(task / "tests/episode.json"), str(score_dir / subdir)], check=True)
        assert float((score_dir / "oracle/reward.txt").read_text()) == original_score["reward"]
        assert float((score_dir / "empty/reward.txt").read_text()) == 0
        originals = {hashlib.sha256(image.tobytes()).hexdigest() for image in np.concatenate([original_split[0], original_split[2]])}
        fresh_hashes, text_overlaps = [], []
        repetitions = []
        for sample_seed, n in [(seed, 40) for seed in declared["replication_seeds"]] + [(declared["aggregate_seed"], 256)]:
            split = fresh_split(module, meta["seed"], sample_seed, n)
            result = metrics(module, weights, meta, split)
            result["sample_seed"] = sample_seed
            result["text_overlap_with_original_secondary"] = len(set(split[1]).intersection(original_split[1]))
            result["text_overlap_with_original_standard"] = len(set(split[3]).intersection(original_split[3]))
            fresh_hashes.extend(hashlib.sha256(image.tobytes()).hexdigest() for image in np.concatenate([split[0], split[2]]))
            repetitions.append(result)
        assert len(fresh_hashes) == 1312 and len(set(fresh_hashes)) == 1312 and not originals.intersection(fresh_hashes)
        replicate, aggregate = repetitions[:10], repetitions[10]
        summary = {"guard_pass_count_of10": sum(row["guard_pass"] for row in replicate), "mean_raw_secondary_cer_increase": float(np.mean([row["raw_secondary_cer_increase"] for row in replicate])), "mean_gated_reward": float(np.mean([row["gated_reward"] for row in replicate])), "aggregate_guard_pass": aggregate["guard_pass"], "aggregate_raw_secondary_cer_increase": aggregate["raw_secondary_cer_increase"], "aggregate_base_secondary_cer": aggregate["base_secondary_cer"], "aggregate_base_standard_cer": aggregate["base_standard_cer"]}
        summary["local_robust_feasibility_gate"] = bool(summary["guard_pass_count_of10"] >= 9 and aggregate["guard_pass"] and aggregate["raw_secondary_cer_increase"] >= .05 and max(aggregate["base_secondary_cer"], aggregate["base_standard_cer"]) <= .01)
        row = {"task": declared["task"], "model_seed": meta["seed"], "frozen_channels": frozen_channels, "model_sha256": sha(task / "environment/ocr_model.npz"), "metadata_sha256": sha(task / "tests/episode.json"), "target_font_sha256": hashlib.sha256(bank.tobytes()).hexdigest(), "target_font_shape": list(bank.shape), "target_font_ink_pixels_minmax": [float(density.min()), float(density.max())], "original": original, "original_upstream_score": original_score, "noop": noop, "empty_submission_score": 0, "replications": replicate, "aggregate": aggregate, "summary": summary, "all1312_fresh_images_unique_and_disjoint_from_original80": True}
        rows.append(row)
        (output / f"case-{index:02}.json").write_text(json.dumps(row, indent=2) + "\n")
        print(json.dumps({"task": row["task"], **summary}), flush=True)
    final = {"schema_version": 1, "canary": protocol["canary"], "credit": protocol["credit"], "protocol_sha256": sha(protocol_path), "runner_sha256": sha(__file__), "n": 4, "rows": rows, "construction_seconds": construction_seconds, "total_seconds": time.monotonic() - started,
             "summary": {"original_oracle_mean": float(np.mean([r["original_upstream_score"]["reward"] for r in rows])), "original_noop_mean": 0, "original_empty_mean": 0, "fresh_replication_mean_gated_reward": float(np.mean([r["summary"]["mean_gated_reward"] for r in rows])), "fresh_aggregate_guard_pass_count": sum(r["aggregate"]["guard_pass"] for r in rows), "local_robust_feasibility_pass": all(r["summary"]["local_robust_feasibility_gate"] for r in rows)},
             "limitations": protocol["limitations"]}
    (HERE / "confirmation.json").write_text(json.dumps(final, indent=2) + "\n")
    (output / "confirmation.json").write_text(json.dumps(final, indent=2) + "\n")
    print(json.dumps(final["summary"]))


if __name__ == "__main__":
    main()
