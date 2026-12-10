"""Predeclared public guard-aware scaling of every frozen solver final patch."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import time

import numpy as np

import prototype as p
import sequence_data

SCALES = [0, .5, .6, .7, .8, .9, .95, 1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fixtures", type=Path, required=True)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    replay_bytes = args.replay.read_bytes()
    replay = json.loads(replay_bytes)
    if not replay["complete"] or replay["n_completed"] != replay["n_expected"]:
        raise ValueError("the faithful solver replay must finish before postprocessing")
    answers = {row["index"]: row["answer"] for row in replay["rows"]}
    rows = []
    for line in gzip.open(args.fixtures, "rt"):
        item = json.loads(line)
        started = time.perf_counter()
        weights = {key: np.asarray(value, dtype=np.float32) for key, value in item["weights"].items()}
        delta = np.zeros_like(weights["W_hh"])
        for edit in answers[item["index"]]["edits"]:
            delta[edit["row"], edit["column"]] = edit["delta"]
        seed = item["training_seed"] + 2100000
        selection = {f'{"target" if part == "target" else "guard_" + part}_{length}':
                     sequence_data.sample(seed + 100 * length + j, 1024, length, part)
                     for length in (24, 28) for j, part in enumerate(("target", "never", "reconverged"))}
        candidate_selection = []
        selected = 0
        best_reward = -1.0
        for i, scale in enumerate(SCALES):
            result = p.evaluate(weights, delta * scale, selection)
            conservative = max(result["guard_drops"].values()) <= .025
            candidate_selection.append({"scale": scale, "selection": result,
                                        "conservative_guard_pass": conservative})
            if conservative and result["reward"] > best_reward:
                selected, best_reward = i, result["reward"]
        chosen_scale = SCALES[selected]
        chosen_delta = delta * chosen_scale
        evaluation = {name: np.asarray(value) for name, value in item["evaluation"].items()}
        assert all(value.shape[1] in (20, 32) for value in evaluation.values())
        row = {"index": item["index"], "selected_scale": chosen_scale,
               "candidate_selection": candidate_selection, "delta": chosen_delta.tolist(),
               "evaluation": p.evaluate(weights, chosen_delta, evaluation),
               "seconds": time.perf_counter() - started}
        rows.append(row)
        print(json.dumps({"index": row["index"], "scale": chosen_scale,
                          "reward": row["evaluation"]["reward"],
                          "guard_ok": row["evaluation"]["guard_ok"]}), flush=True)
    report = {"canary": p.CANARY, "status": "development-only separately declared public guard-aware postprocessing",
              "n_networks": len(rows), "scales": SCALES,
              "selection": "highest public target reward passing every 0.025 guard; ties use earlier listed scale",
              "public_selection_lengths": [24, 28], "public_selection_n_per_partition": 1024,
              "public_selection_seed_offset": 2100000, "evaluation_lengths": [20, 32],
              "selection_guard_margin": .025, "evaluation_guard_margin": .05,
              "source_sha256": {Path(name).name: hashlib.sha256(Path(name).read_bytes()).hexdigest()
                                for name in (__file__, p.__file__, sequence_data.__file__)},
              "fixtures_sha256": hashlib.sha256(args.fixtures.read_bytes()).hexdigest(),
              "faithful_replay_sha256": hashlib.sha256(replay_bytes).hexdigest(),
              "mean": float(np.mean([row["evaluation"]["reward"] for row in rows])), "rows": rows}
    args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
