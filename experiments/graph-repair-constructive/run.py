"""Construct and screen a fixed cohort of jointly trained editable DFA RNNs."""
from __future__ import annotations

import os
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[variable] = "1"

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
DEPENDENCIES = HERE.parent / "automaton-graph-repair"
sys.path.insert(0, str(DEPENDENCIES))
from graph_runtime import evaluate, generate_graph, project, states
from graph_sequences import SequenceSampler, batches
from graph_training import extract, torch_model

PROTOCOL = json.loads((HERE / "protocol.json").read_text())


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def minibatch(rng, graph, sampler, length, counts):
    pieces = [rng.integers(2, size=(counts["uniform"], length))]
    for partition in ("never", "target"):
        count = min(counts[partition], sampler.support_count(length, partition))
        pieces.append(sampler.sample(int(rng.integers(2**31)), count, length, partition))
        if count < counts[partition]:
            pieces.append(rng.integers(2, size=(counts[partition] - count, length)))
    return np.concatenate(pieces)


def edited_logits(rnn, head, inputs, delta):
    result, _ = torch.func.functional_call(rnn, {"weight_hh_l0": rnn.weight_hh_l0 + delta}, (inputs,))
    return head(result[:, -1])


def construct(seed, graph):
    config = PROTOCOL["construction"]
    rnn, head = torch_model(seed, graph)
    sampler, rng = SequenceSampler(graph), np.random.default_rng(seed)
    support_rng = np.random.default_rng(seed + PROTOCOL["support_seed_offset"])
    selected = support_rng.choice(256, 16, replace=False)
    mask = torch.zeros((16, 16))
    mask.reshape(-1)[selected] = 1.0
    delta = torch.nn.Parameter(mask * torch.tensor(support_rng.choice([-0.2, 0.2], (16, 16)), dtype=torch.float32))
    parameters = list(rnn.parameters()) + list(head.parameters()) + [delta]
    optimizer = torch.optim.Adam(parameters, lr=config["learning_rate"])
    started = time.monotonic()
    for step in range(config["steps"]):
        length = config["lengths"][min(step // config["steps_per_length"], len(config["lengths"]) - 1)]
        symbols = minibatch(rng, graph, sampler, length, config["batch"])
        inputs = torch.from_numpy(np.eye(2, dtype=np.float32)[symbols])
        old = torch.from_numpy(states(symbols, graph)[:, -1])
        new = torch.from_numpy(states(symbols, graph, True)[:, -1])
        base_logits = head(rnn(inputs)[0][:, -1])
        patch_logits = edited_logits(rnn, head, inputs, delta * mask)
        loss = 0.5 * (torch.nn.functional.cross_entropy(base_logits, old) + torch.nn.functional.cross_entropy(patch_logits, new))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, config["gradient_norm_clip"])
        optimizer.step()
        with torch.no_grad():
            delta.mul_(mask).clamp_(-1.5, 1.5)
    return extract(rnn, head), delta.detach().numpy(), {"seconds": time.monotonic() - started, "final_loss": float(loss.detach()), "support": selected.tolist()}


def public_gradient(weights, graph, seed, schedule):
    config = PROTOCOL["public_controls"]
    rnn, head = torch_model(seed, graph, weights)
    for parameter in list(rnn.parameters()) + list(head.parameters()):
        parameter.requires_grad_(False)
    parameter = rnn.weight_hh_l0
    parameter.requires_grad_(True)
    original = parameter.detach().clone()
    optimizer = torch.optim.Adam([parameter], lr=config["learning_rate"])
    rng, sampler = np.random.default_rng(seed), SequenceSampler(graph)
    started = time.monotonic()
    for step in range(config["steps_each"]):
        length = config["lengths"][min(step // config["steps_per_length"], len(config["lengths"]) - 1)]
        symbols = minibatch(rng, graph, sampler, length, config["batch"])
        inputs = torch.from_numpy(np.eye(2, dtype=np.float32)[symbols])
        expected = torch.from_numpy(states(symbols, graph, True)[:, -1])
        logits = head(rnn(inputs)[0][:, -1])
        loss = torch.nn.functional.cross_entropy(logits, expected)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([parameter], config["gradient_norm_clip"])
        optimizer.step()
        budget = 16 if schedule == "immediate" or step >= 1600 else max(16, 128 - 16 * (step // 200))
        with torch.no_grad():
            delta = project((parameter - original).detach().numpy(), budget)
            parameter.copy_(original + torch.from_numpy(delta))
    return project((parameter - original).detach().numpy()), {"seconds": time.monotonic() - started, "final_loss": float(loss.detach()), "schedule": schedule}


def norm_control(weights, graph, public):
    original = weights["W_hh"]
    support = np.argsort(-np.abs(original).ravel(), kind="stable")[:16]
    recipes = [-original, np.full_like(original, .75), np.full_like(original, -.75), 1.5 * np.sign(original), -1.5 * np.sign(original)]
    deltas, scores = [], []
    for recipe in recipes:
        delta = np.zeros_like(original)
        delta.ravel()[support] = np.clip(recipe.ravel()[support], -1.5, 1.5)
        deltas.append(delta)
        scores.append(evaluate(weights, graph, delta, public)["reward"])
    selected = int(np.argmax(scores))
    return deltas[selected], {"public_selection_rewards": scores, "selected_recipe": selected}


def main(output):
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Preserve all previous runs; output must be empty")
    output.mkdir(parents=True, exist_ok=True)
    sources = [HERE / "run.py", HERE / "protocol.json"] + [DEPENDENCIES / name for name in ("graph_runtime.py", "graph_sequences.py", "graph_training.py", "protocol.json")]
    manifest = {"protocol": PROTOCOL, "source_sha256": {str(path.relative_to(HERE.parent)): digest(path) for path in sources}, "numpy": np.__version__, "torch": torch.__version__}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    rows, started = [], time.monotonic()
    for index, (seed, count) in enumerate(zip(PROTOCOL["seeds"], PROTOCOL["state_counts"], strict=True)):
        graph = generate_graph(seed + PROTOCOL["graph_seed_offset"], count)
        confirmation = batches(graph, seed + PROTOCOL["confirmation_seed_offset"], [20, 32], 512)
        public = batches(graph, seed + PROTOCOL["public_selection_seed_offset"], [19, 31], 512)
        weights, reference, details = construct(seed, graph)
        np.savez_compressed(output / f"public-{index:02}.npz", **weights)
        np.save(output / f"reference-{index:02}.npy", reference)
        np.savez_compressed(output / f"confirmation-{index:02}.npz", **confirmation)
        row = {"index": index, "seed": seed, "graph": graph, "construction": details, "baseline": evaluate(weights, graph, np.zeros_like(reference), confirmation), "reference": evaluate(weights, graph, reference, confirmation), "controls": {}}
        for offset, schedule in enumerate(PROTOCOL["public_controls"]["gradient_schedules"]):
            delta, fit = public_gradient(weights, graph, seed + PROTOCOL["public_control_seed_offset"] + offset, schedule)
            np.save(output / f"{schedule}-{index:02}.npy", delta)
            row["controls"][schedule] = {"fit": fit, "confirmation": evaluate(weights, graph, delta, confirmation)}
        delta, fit = norm_control(weights, graph, public)
        np.save(output / f"norm-{index:02}.npy", delta)
        row["controls"]["norm"] = {"fit": fit, "confirmation": evaluate(weights, graph, delta, confirmation)}
        rows.append(row)
        (output / f"case-{index:02}.json").write_text(json.dumps(row, indent=2) + "\n")
        print(json.dumps({"case": index, "reference": row["reference"]["reward"], "controls": {name: value["confirmation"]["reward"] for name, value in row["controls"].items()}}), flush=True)
    refs = [row["reference"]["reward"] for row in rows]
    base = all(min(part["base_original_accuracy"] for part in row["baseline"]["partitions"].values()) >= .995 for row in rows)
    controls = {name: float(np.mean([row["controls"][name]["confirmation"]["reward"] for row in rows])) for name in ("immediate", "gradual", "norm")}
    summary = {"canary": PROTOCOL["canary"], "n": len(rows), "rows": rows, "base_gate": base, "reference_gate": bool(min(refs) >= .9 and np.mean(refs) >= .95), "reference_mean": float(np.mean(refs)), "control_means": controls, "generic_control_gate": max(controls.values()) < .65, "seconds": time.monotonic() - started}
    summary["status"] = "eligible for further audit; not yet hard" if all(summary[key] for key in ("base_gate", "reference_gate", "generic_control_gate")) else "rejected engineering candidate"
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({key: value for key, value in summary.items() if key != "rows"}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    main(parser.parse_args().out)
