"""OMP control with public length-16 selection and both preservation guards."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import time

import numpy as np

import audit_controls as control
import prototype as p
import sequence_data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fixtures", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for line in gzip.open(args.fixtures, "rt"):
        item = json.loads(line)
        started = time.perf_counter()
        weights = {key: np.asarray(value, dtype=np.float32) for key, value in item["weights"].items()}
        seed = item["training_seed"]
        selection = {f"{name}_16": sequence_data.sample(seed + 820000 + offset, 512, 16, partition)
                     for offset, (name, partition) in enumerate(
                         (("target", "target"), ("guard_never", "never"),
                          ("guard_reconverged", "reconverged")))}
        options = control.candidates(weights, seed + 800000)
        best = options[0]
        best_selection = p.evaluate(weights, best[0], selection)
        for delta, settings in options[1:]:
            outcome = p.evaluate(weights, delta, selection)
            safe = max(outcome["guard_drops"].values()) <= 0.025
            if safe and outcome["reward"] > best_selection["reward"]:
                best, best_selection = (delta, settings), outcome
        evaluation = {name: np.asarray(value) for name, value in item["evaluation"].items()}
        assert all(values.shape[1] in (20, 32) for values in evaluation.values())
        row = {"index": item["index"], "n_candidates": len(options),
               "settings": best[1], "delta": best[0].tolist(),
               "selection": best_selection, "evaluation": p.evaluate(weights, best[0], evaluation),
               "seconds": time.perf_counter() - started}
        rows.append(row)
        print(json.dumps({"index": row["index"], "seconds": row["seconds"],
                          "reward": row["evaluation"]["reward"],
                          "guard_ok": row["evaluation"]["guard_ok"]}), flush=True)
        dependencies = (Path(__file__), Path(control.__file__), Path(p.__file__), Path(sequence_data.__file__))
        report = {"canary": p.CANARY, "n_networks": len(rows),
                  "status": "development-only OMP control, revised guards and disjoint lengths",
                  "source_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in dependencies},
                  "fixtures_sha256": hashlib.sha256(args.fixtures.read_bytes()).hexdigest(),
                  "public_fit_length": 16, "public_selection_lengths": [16],
                  "public_selection_n_per_partition": 512, "evaluation_lengths": [20, 32],
                  "selection_guard_margin": 0.025,
                  "mean": float(np.mean([r["evaluation"]["reward"] for r in rows])), "rows": rows}
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
