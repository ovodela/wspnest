"""Recheck graph-repair feasibility using balanced final-state sparse fitting."""
from __future__ import annotations

import os
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
PRIOR = ROOT.parent / "automaton-graph-repair"
sys.path.insert(0, str(PRIOR))
from graph_runtime import evaluate, project, states
from graph_sequences import SequenceSampler
from graph_training import torch_model


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sample_pools(graph, lengths, n, seed):
    sampler = SequenceSampler(graph)
    pools = {}
    for length in lengths:
        for i, partition in enumerate(("target", "never", "reconverged")):
            count = min(n, sampler.support_count(length, partition))
            name = "target" if partition == "target" else "guard_" + partition
            pools[f"{name}_{length}"] = sampler.sample(seed + 10 * length + i, count, length, partition)
    return pools


def fit(item, protocol, out):
    config = protocol["method"]
    seed = item["training_seed"] + config["seed_offset"]
    graph = item["graph"]
    weights = {k: np.asarray(v, dtype=np.float32) for k, v in item["weights"].items()}
    pools = sample_pools(graph, config["training_lengths"], config["training_pool_per_partition"], seed)
    selection = sample_pools(graph, config["selection_lengths"], config["selection_pool_per_partition"],
                             item["training_seed"] + config["selection_seed_offset"])
    encoded = {name: torch.from_numpy(np.eye(2, dtype=np.float32)[symbols]) for name, symbols in pools.items()}
    labels = {name: torch.from_numpy(states(symbols, graph, True)[:, -1]) for name, symbols in pools.items()}
    rnn, head = torch_model(seed, graph, weights)
    for parameter in list(rnn.parameters()) + list(head.parameters()):
        parameter.requires_grad_(False)
    parameter = rnn.weight_hh_l0
    parameter.requires_grad_(True)
    original = parameter.detach().clone()
    optimizer = torch.optim.Adam([parameter], lr=config["learning_rate"])
    rng = np.random.default_rng(seed)
    candidates = [{"step": 0, "delta": np.zeros_like(weights["W_hh"])}]
    started = time.monotonic()
    stop = "updates_complete"
    loss_value = None
    for update in range(config["steps"]):
        length = config["training_lengths"][update % len(config["training_lengths"]) ]
        inputs, targets = [], []
        for partition in ("target", "guard_never", "guard_reconverged"):
            name = f"{partition}_{length}"
            ids = rng.integers(len(pools[name]), size=config["batch_per_partition"])
            inputs.append(encoded[name][ids])
            targets.append(labels[name][ids])
        logits = head(rnn(torch.cat(inputs))[0][:, -1])
        losses = torch.nn.functional.cross_entropy(logits, torch.cat(targets), reduction="none").reshape(3, -1).mean(1)
        loss = (losses * torch.tensor([1.0, 2.0, 2.0])).sum() / 5
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([parameter], config["gradient_norm_clip"])
        optimizer.step()
        budget = next(support for end, support in config["support_schedule"] if update < end)
        with torch.no_grad():
            delta = project((parameter - original).detach().numpy(), budget)
            parameter.copy_(original + torch.from_numpy(delta))
        if budget == 16 and (update + 1) % config["candidate_interval"] == 0:
            candidates.append({"step": update + 1, "delta": delta.copy()})
        loss_value = float(loss.detach())
        if time.monotonic() - started > protocol["compute"]["maximum_case_seconds"]:
            stop = "declared_case_wall_stop"
            if budget == 16:
                candidates.append({"step": update + 1, "delta": delta.copy()})
            break
    fit_seconds = time.monotonic() - started
    for candidate in candidates:
        result = evaluate(weights, graph, candidate["delta"], selection)
        excess = max(0.0, max(result["guard_drops"].values()) - 0.05)
        candidate["selection"] = result
        candidate["key"] = (result["reward"], result["raw_mean_target_recovery"] - 4 * excess)
    chosen = max(candidates, key=lambda c: c["key"])
    answer = out / f"graph-{item['index']:04d}.npy"
    np.save(answer, chosen["delta"], allow_pickle=False)
    evaluation = {k: np.asarray(v, dtype=np.int64) for k, v in item["evaluation"].items()}
    result = evaluate(weights, graph, chosen["delta"], evaluation)
    confirmation_config = protocol["confirmation"]
    confirmation = sample_pools(graph, confirmation_config["lengths"], confirmation_config["items_per_partition"],
                                 item["training_seed"] + confirmation_config["seed_offset"])
    confirm_result = evaluate(weights, graph, chosen["delta"], confirmation)
    return {"index": item["index"], "training_seed": item["training_seed"], "status": stop,
            "updates": update + 1, "final_fit_loss": loss_value, "fit_seconds": fit_seconds,
            "selected_step": chosen["step"], "selection_result": chosen["selection"],
            "candidate_public_scores": [{"step": c["step"], "selection": c["selection"]} for c in candidates],
            "result": result, "confirmation": confirm_result, "answer_sha256": digest(answer),
            "original_reference_reward": item["reference"]["score"]["reward"],
            "initial_state_edge": graph["changed_edge"][0] == graph["initial_state"],
            "seconds": time.monotonic() - started}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError("Refusing to overwrite experiment output")
    args.out.mkdir(parents=True, exist_ok=True)
    protocol = json.loads((ROOT / "protocol.json").read_text())
    fixture = PRIOR / "dev/dev.jsonl.gz"
    manifest = {"protocol": protocol, "protocol_sha256": digest(ROOT / "protocol.json"),
                "runner_sha256": digest(Path(__file__)), "fixture_sha256": digest(fixture),
                "imported_source_sha256": {p.name: digest(p) for p in PRIOR.glob("*.py")},
                "numpy": np.__version__, "torch": torch.__version__}
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    rows = []
    with gzip.open(fixture, "rt") as source:
        for line in source:
            item = json.loads(line)
            try:
                row = fit(item, protocol, args.out)
            except Exception as error:
                row = {"index": item["index"], "training_seed": item["training_seed"], "error": type(error).__name__ + ": " + str(error)}
            rows.append(row)
            (args.out / f"graph-{item['index']:04d}.json").write_text(json.dumps(row, indent=2) + "\n")
            print(json.dumps({"index": item["index"], "reward": row.get("result", {}).get("reward"),
                              "confirmation": row.get("confirmation", {}).get("reward"), "error": row.get("error")}), flush=True)
    rewards = [r.get("result", {}).get("reward", 0.0) for r in rows]
    summary = {"canary": protocol["canary"], "rows": rows, "n": len(rows), "mean_reward": float(np.mean(rewards)),
               "reference_gate_pass": bool(len(rows) == 10 and min(rewards) >= 0.9 and np.mean(rewards) >= 0.95),
               "historical_fixture_unchanged": digest(fixture) == manifest["fixture_sha256"]}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}))


if __name__ == "__main__":
    main()
