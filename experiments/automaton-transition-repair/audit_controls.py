"""Independent development-only bounded OMP control; no gradients or test selection."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import time

import numpy as np

import prototype as p


def bounded_refit(gram, rhs, support, ridge):
    """Solve the tiny box-constrained ridge objective by exact coordinate minima."""
    matrix = gram[np.ix_(support, support)] + ridge * np.eye(len(support))
    target = rhs[support]
    limit = p.CONTRACT["max_absolute_delta"]
    coefficients = np.clip(np.linalg.solve(matrix, target), -limit, limit)
    for _ in range(200):
        old = coefficients.copy()
        for j in range(len(support)):
            coefficients[j] = np.clip(
                coefficients[j] + (target[j] - matrix[j] @ coefficients) / matrix[j, j],
                -limit, limit)
        if np.max(np.abs(coefficients - old)) < 1e-8:
            break
    return coefficients


def sparse_path(x, residual, row_weight, ridge):
    """Globally choose scalar entries, refitting each affected output row."""
    gram = (x.T * row_weight) @ x / row_weight.sum()
    rhs = (residual.T * row_weight) @ x / row_weight.sum()
    delta = np.zeros_like(rhs)
    selected = np.zeros_like(rhs, dtype=bool)
    candidates = []
    for count in range(p.CONTRACT["max_changed_entries"]):
        correlation = rhs - delta @ gram
        gain = correlation ** 2 / (np.diag(gram)[None, :] + ridge)
        gain[selected] = -np.inf
        row, column = np.unravel_index(np.argmax(gain), gain.shape)
        selected[row, column] = True
        support = np.flatnonzero(selected[row])
        delta[row, support] = bounded_refit(gram, rhs[row], support, ridge)
        if count + 1 in (4, 8, 12, 16):
            candidates.append(delta.astype(np.float32).copy())
    return candidates


def candidates(weights, seed):
    symbols = p.examples(seed, 512, 16)
    _, history = p.forward(weights, symbols, return_states=True)
    labels = p.states(symbols)
    previous = np.concatenate((np.zeros_like(history[:, :1]), history[:, :-1]), axis=1)
    before = np.column_stack((np.zeros(len(symbols), dtype=int), labels[:, :-1]))
    changed = ((before == 1) & (symbols == 0)).ravel()
    x = previous.reshape(-1, previous.shape[-1]).astype(np.float64)
    actual = history.reshape(-1, history.shape[-1]).astype(np.float64)
    # The new edge ends in state zero after symbol zero. This conditional
    # prototype preserves last-symbol dependence ignored by the original control.
    prototypes = {
        "state": history[labels == 0].mean(axis=0),
        "state_last_symbol": history[(labels == 0) & (symbols == 0)].mean(axis=0),
    }
    result = [(np.zeros_like(weights["W_hh"]), {"method": "no_op"})]
    for name, prototype in prototypes.items():
        for blend in (0.25, 0.5, 0.75, 1.0):
            desired = actual.copy()
            desired[changed] = (1 - blend) * actual[changed] + blend * prototype
            residual = np.arctanh(np.clip(desired, -.9999, .9999)) - np.arctanh(np.clip(actual, -.9999, .9999))
            for target_weight in (1.0, 4.0):
                row_weight = np.where(changed, target_weight, 1.0)
                for ridge in (0.0001, 0.01, 0.1):
                    for delta in sparse_path(x, residual, row_weight, ridge):
                        result.append((delta, {"prototype": name, "blend": blend,
                                              "target_weight": target_weight, "ridge": ridge,
                                              "entries": int(np.count_nonzero(delta))}))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fixtures", type=Path, default=Path(__file__).parent / "dev/dev.jsonl.gz")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for line in gzip.open(args.fixtures, "rt"):
        item = json.loads(line)
        started = time.perf_counter()
        weights = {key: np.asarray(value, dtype=np.float32) for key, value in item["weights"].items()}
        seed = item["training_seed"]
        selection = {f"{mode}_{length}": p.examples(seed + 810000 + 100 * length + offset, 256, length, mode)
                     for length in (16, 20) for mode, offset in (("target", 0), ("guard", 1))}
        options = candidates(weights, seed + 800000)
        best = options[0]
        best_selection = p.evaluate(weights, best[0], selection)
        for delta, settings in options[1:]:
            outcome = p.evaluate(weights, delta, selection)
            safe = max(outcome["guard_drops"].values()) <= 0.025
            if safe and outcome["reward"] > best_selection["reward"]:
                best, best_selection = (delta, settings), outcome
        # Hidden fixtures are accessed for scoring only after public selection.
        hidden = {key: np.asarray(value) for key, value in item["evaluation"].items()}
        row = {"index": item["index"], "n_candidates": len(options),
               "seconds": time.perf_counter() - started,
               "settings": best[1], "delta": best[0].tolist(),
               "selection": best_selection, "evaluation": p.evaluate(weights, best[0], hidden)}
        rows.append(row)
        print(json.dumps({key: value for key, value in row.items() if key not in ("delta", "selection")}), flush=True)
        report = {"canary": p.CANARY, "n_networks": len(rows),
                  "status": "development-only independent bounded sparse OMP control",
                  "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  "prototype_sha256": hashlib.sha256(Path(p.__file__).read_bytes()).hexdigest(),
                  "fixtures_sha256": hashlib.sha256(args.fixtures.read_bytes()).hexdigest(),
                  "selection_guard_margin": 0.025,
                  "public_fit_length": 16, "public_selection_lengths": [16, 20],
                  "evaluation_lengths": [12, 24],
                  "method": "global scalar OMP with bounded coordinate ridge refit; public selection only",
                  "mean": float(np.mean([r["evaluation"]["reward"] for r in rows])), "rows": rows}
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
