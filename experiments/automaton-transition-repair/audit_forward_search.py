"""Forward-only Gaussian search over complete recurrent rows or columns.

This is a small independent structured-support control, not an implementation of
CMA-ES. It minimizes smooth per-step margin loss on public synthetic sequences.
"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import time

import numpy as np

import prototype as p
import sequence_data as data


def batches(seed, lengths, n):
    return {f'{"target" if part == "target" else "guard_" + part}_{length}':
            data.sample(seed + 100 * length + j, min(n, data.support_count(length, part)), length, part)
            for length in lengths for j, part in enumerate(("target", "never", "reconverged"))}


def smooth_losses(weights, deltas, samples):
    recurrent = weights["W_hh"][None] + deltas
    losses = np.zeros(len(deltas), dtype=np.float64)
    for symbols in samples.values():
        labels = p.states(symbols, True)
        h = np.zeros((len(deltas), len(symbols), len(weights["b_h"])), dtype=np.float32)
        subtotal = np.zeros(len(deltas), dtype=np.float64)
        for t, column in enumerate(symbols.T):
            h = np.tanh(h @ recurrent.swapaxes(-1, -2) + weights["W_ih"][:, column].T[None] + weights["b_h"])
            logits = h @ weights["W_out"].T + weights["b_out"]
            correct = np.take_along_axis(logits, np.broadcast_to(labels[None, :, t, None], (len(deltas), len(symbols), 1)), axis=-1)[..., 0]
            wrong = logits.copy()
            np.put_along_axis(wrong, np.broadcast_to(labels[None, :, t, None], (len(deltas), len(symbols), 1)), -np.inf, axis=-1)
            subtotal += np.maximum(0, .5 + wrong.max(-1) - correct).mean(-1)
        losses += subtotal / symbols.shape[1]
    return losses / len(samples)


def search(weights, seed, samples, generations=32, population=8):
    rng = np.random.default_rng(seed)
    width = weights["W_hh"].shape[0]
    assert width == p.CONTRACT["max_changed_entries"]
    supports = [np.arange(i * width, (i + 1) * width) for i in range(width)]
    supports += [np.arange(i, width * width, width) for i in range(width)]
    means = np.zeros((2 * width, width))
    covariance = np.repeat((np.eye(width) * .35 ** 2)[None], 2 * width, axis=0)
    best = means.copy()
    best_loss = np.full(2 * width, np.inf)
    archive = [np.zeros_like(weights["W_hh"])]
    curve = []
    for generation in range(generations):
        proposals = []
        coordinates = []
        for s, support in enumerate(supports):
            noise = rng.multivariate_normal(np.zeros(width), covariance[s], population)
            values = np.clip(means[s] + noise, -1.5, 1.5)
            if generation:
                values[0] = best[s]
            delta = np.zeros((population, width * width), dtype=np.float32)
            delta[:, support] = values
            proposals.append(delta.reshape(population, width, width))
            coordinates.append(values)
        proposals = np.concatenate(proposals)
        measured = np.concatenate([smooth_losses(weights, proposals[i:i + 32], samples)
                                   for i in range(0, len(proposals), 32)]).reshape(2 * width, population)
        for s, values in enumerate(coordinates):
            order = np.argsort(measured[s])[:max(2, population // 4)]
            if measured[s, order[0]] < best_loss[s]:
                best[s], best_loss[s] = values[order[0]], measured[s, order[0]]
            elite = values[order]
            center = elite.mean(0)
            residual = elite - means[s]
            covariance[s] = .85 * covariance[s] + .15 * (residual.T @ residual / len(elite)) + np.eye(width) * 1e-5
            means[s] = .5 * means[s] + .5 * center
        if (generation + 1) % 4 == 0:
            for s, support in enumerate(supports):
                delta = np.zeros(width * width, dtype=np.float32)
                delta[support] = best[s]
                archive.append(delta.reshape(width, width))
        curve.append({"proposals": (generation + 1) * len(proposals), "best_public_margin_loss": float(best_loss.min())})
    return archive, curve


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fixtures", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--lengths", type=int, nargs="+", default=[16])
    parser.add_argument("--generations", type=int, default=32)
    parser.add_argument("--limit", type=int, default=5)
    args = parser.parse_args()
    if set(args.lengths) & {20, 32}:
        raise ValueError("public lengths must be disjoint from scored lengths20/32")
    rows = []
    for line in gzip.open(args.fixtures, "rt"):
        if len(rows) >= args.limit:
            break
        item = json.loads(line)
        weights = {key: np.asarray(value, dtype=np.float32) for key, value in item["weights"].items()}
        seed = item["training_seed"]
        started = time.perf_counter()
        fit = batches(seed + 1700000, args.lengths, 32)
        validation = batches(seed + 1800000, args.lengths, 512)
        candidates, curve = search(weights, seed + 1900000, fit, args.generations)
        winner, best = candidates[0], p.evaluate(weights, candidates[0], validation)
        for delta in candidates[1:]:
            result = p.evaluate(weights, delta, validation)
            if max(result["guard_drops"].values()) <= .025 and result["reward"] > best["reward"]:
                winner, best = delta, result
        evaluation = {key: np.asarray(value) for key, value in item["evaluation"].items()}
        row = {"index": item["index"], "delta": winner.tolist(), "selection": best,
               "evaluation": p.evaluate(weights, winner, evaluation), "seconds": time.perf_counter() - started,
               "curve": curve, "n_validation_candidates": len(candidates)}
        rows.append(row)
        print(json.dumps({"index": row["index"], "seconds": row["seconds"], "score": row["evaluation"]["reward"], "guard_ok": row["evaluation"]["guard_ok"]}), flush=True)
        report = {"canary": p.CANARY, "n_networks": len(rows),
                  "status": "development forward-only structured Gaussian control; no gradient",
                  "public_lengths": args.lengths, "public_n_per_fit_partition": 32,
                  "public_n_per_selection_partition": 512, "selection_guard_limit": .025,
                  "population_per_support": 8, "generations": args.generations,
                  "proposals_per_network": 32 * 8 * args.generations,
                  "source_sha256": {Path(module).name: hashlib.sha256(Path(module).read_bytes()).hexdigest()
                                    for module in (__file__, p.__file__, data.__file__)},
                  "fixtures_sha256": hashlib.sha256(args.fixtures.read_bytes()).hexdigest(),
                  "mean": float(np.mean([r["evaluation"]["reward"] for r in rows])), "rows": rows}
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
