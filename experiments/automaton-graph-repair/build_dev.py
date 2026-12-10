"""Run the ten predeclared cases only after the three-state replay gate."""
import os

for thread_variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[thread_variable] = "1"

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from graph_reference import fit_reference
from graph_runtime import PROTOCOL, evaluate, generate_graph, json_default
from graph_sequences import batches
from graph_training import train


def episode(index, seed, state_count):
    started = time.monotonic()
    graph = generate_graph(seed + PROTOCOL["graph_seed_offset"], state_count)
    evaluation = batches(graph, seed + PROTOCOL["evaluation_seed_offset"], PROTOCOL["evaluation_lengths"],
                         PROTOCOL["evaluation_items_per_partition"])
    weights, loss = train(seed, graph)
    baseline = evaluate(weights, graph, np.zeros_like(weights["W_hh"]), evaluation)
    reference_delta, reference = fit_reference(weights, graph, seed, evaluation)
    return {"canary": PROTOCOL["canary"], "index": index, "training_seed": seed, "state_count": state_count,
            "graph": graph, "weights": weights, "training_loss": loss, "evaluation": evaluation,
            "baseline": baseline, "reference_delta": reference_delta, "reference": reference,
            "seconds": time.monotonic() - started, "error": None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError("Output must be empty; preserve previous outcomes")
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = {"canary": PROTOCOL["canary"], "protocol": PROTOCOL,
                "code_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                                for path in sorted(Path(__file__).parent.glob("*.py"))},
                "protocol_sha256": hashlib.sha256(Path(__file__).with_name("protocol.json").read_bytes()).hexdigest(),
                "all_predeclared_seeds_retained": True}
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    rows = []
    started = time.monotonic()
    with gzip.GzipFile(filename=str(args.out / "dev.jsonl.gz"), mode="wb", mtime=0) as output:
        for index, (seed, state_count) in enumerate(zip(PROTOCOL["development_seeds"], PROTOCOL["state_counts"], strict=True)):
            try:
                item = episode(index, seed, state_count)
            except Exception as error:
                item = {"canary": PROTOCOL["canary"], "index": index, "training_seed": seed,
                        "state_count": state_count, "error": {"type": type(error).__name__, "message": str(error)}}
            output.write((json.dumps(item, default=json_default, separators=(",", ":")) + "\n").encode())
            output.flush()
            row = {key: value for key, value in item.items() if key not in ("weights", "evaluation", "reference_delta")}
            rows.append(row)
            print(json.dumps({"index": index, "seed": seed, "error": item["error"],
                              "reference_reward": item.get("reference", {}).get("score", {}).get("reward")}), flush=True)
    gates = PROTOCOL["development_gate"]
    complete = all(row["error"] is None for row in rows)
    base_ok = complete and all(min(partition["base_original_accuracy"] for partition in row["baseline"]["partitions"].values())
                               >= gates["base_min_final_original_accuracy_every_partition"] for row in rows)
    rewards = [row.get("reference", {}).get("score", {}).get("reward", 0.0) for row in rows]
    reference_ok = complete and min(rewards) >= gates["reference_min_reward_every_seed"] and np.mean(rewards) >= gates["reference_min_mean_reward"]
    summary = {**manifest, "n": len(rows), "rows": rows, "seconds": time.monotonic() - started,
               "mean_reference_reward_all_seeds": float(np.mean(rewards)),
               "base_gate_pass": bool(base_ok), "reference_gate_pass": bool(reference_ok),
               "strong_control_gate": "pending exact frozen solver replay; no headroom claim",
               "data_sha256": hashlib.sha256((args.out / "dev.jsonl.gz").read_bytes()).hexdigest()}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, default=json_default) + "\n")
    print(json.dumps({key: summary[key] for key in ("n", "seconds", "mean_reference_reward_all_seeds", "base_gate_pass", "reference_gate_pass")}))


if __name__ == "__main__":
    main()
