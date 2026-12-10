"""Forward-only sparse search on public lengths24/28, disjoint from scored20/32."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

import prototype as base
import refinement


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--proposals", type=int, default=8192)
    args = parser.parse_args()
    with gzip.open(args.source, "rt") as source:
        episodes = [json.loads(line) for line in source]
    rows = []
    for item in episodes:
        seed = item["training_seed"]
        weights = {key: np.asarray(value, dtype=np.float32) for key, value in item["weights"].items()}
        evaluation = {key: np.asarray(value, dtype=np.int64) for key, value in item["evaluation"].items()}
        selection = refinement.batches(seed + 1700000, [24, 28], 128)
        validation = refinement.batches(seed + 1800000, [24, 28], 512)
        starts = [np.asarray(item["deltas"][name], dtype=np.float32)
                  for name in ("canonical_state_ridge", "canonical_state_omp")]
        result = refinement.evolutionary_search(weights, seed + 1900000, selection, validation, starts, args.proposals)
        row = {"index": item["index"], "proposals": result["proposals"], "seconds": result["seconds"],
               "curve": result["curve"],
               "methods": {name: {"score": base.evaluate(weights, result[name + "_delta"], evaluation),
                                    "validation": result[name + "_validation"], "delta": result[name + "_delta"]}
                           for name in ("conservative", "nominal")}}
        rows.append(row)
        print(json.dumps({"index": row["index"], "scores": {key: value["score"]["reward"] for key, value in row["methods"].items()}}), flush=True)
    report = {"canary": base.CANARY, "n_networks": len(rows),
              "status": "development-only control", "public_search_lengths": [24, 28],
              "public_validation_lengths": [24, 28], "initialization_fit_lengths": [16],
              "scored_lengths": [20, 32], "proposals_per_episode": args.proposals,
              "source_sha256": hashlib.sha256(args.source.read_bytes()).hexdigest(),
              "code_sha256": {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                              for name in ("long_public_search.py", "refinement.py", "prototype.py", "sequence_data.py")},
              "means": {name: float(np.mean([row["methods"][name]["score"]["reward"] for row in rows]))
                        for name in ("conservative", "nominal")}, "rows": rows}
    args.out.write_text(json.dumps(report, indent=2, default=base.json_default) + "\n")


if __name__ == "__main__":
    main()
