"""NumPy inference and behavioral grading for recurrent memory localization."""
from __future__ import annotations

import itertools

import numpy as np

N_CLASSES = 4
INPUT_SIZE = 7
HIDDEN_SIZE = 24
SEQ_LEN = 10
BUDGET_K = 2
GUARD_TOLERANCE = 0.05


def make_sequences(seed: int, n: int, mode: str, length: int = SEQ_LEN) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    symbols = rng.integers(N_CLASSES, size=(n, length))
    x = np.zeros((n, length, INPUT_SIZE), dtype=np.float32)
    x[:, :, :N_CLASSES] = np.eye(N_CLASSES, dtype=np.float32)[symbols]
    x[:, 0, 4] = 1.0
    if mode not in ("memory", "reactive"):
        raise ValueError("mode must be memory or reactive")
    query, position = {"memory": (5, 0), "reactive": (6, -1)}[mode]
    x[:, -1, query] = 1.0
    return x, symbols[:, position]


def arrays(weights: dict) -> dict[str, np.ndarray]:
    return {name: np.asarray(value, dtype=np.float32) for name, value in weights.items()}


def forward(weights: dict, x, units=(), return_hidden: bool = False):
    w = arrays(weights)
    x = np.asarray(x, dtype=np.float32)
    h = np.zeros((len(x), len(w["b_h"])), dtype=np.float32)
    history = []
    for t in range(x.shape[1]):
        h = np.tanh(x[:, t] @ w["W_ih"].T + h @ w["W_hh"].T + w["b_h"])
        if len(units):
            h[:, list(units)] = 0.0
        if return_hidden:
            history.append(h.copy())
    logits = h @ w["W_out"].T + w["b_out"]
    return (logits, np.stack(history, axis=1)) if return_hidden else logits


def _validate_units(units, hidden_size: int, budget_k: int):
    if not isinstance(units, (list, tuple)):
        return "units_must_be_list"
    if len(units) > budget_k:
        return "budget_exceeded"
    if any(isinstance(i, (bool, np.bool_)) or not isinstance(i, (int, np.integer)) for i in units):
        return "non_integer_unit"
    if any(i < 0 or i >= hidden_size for i in units):
        return "unit_out_of_range"
    if len(set(units)) != len(units):
        return "duplicate_unit"
    return None


def evaluate(weights: dict, eval_data: dict, units, budget_k: int = BUDGET_K,
             guard_tolerance: float = GUARD_TOLERANCE) -> dict:
    error = _validate_units(units, len(weights["b_h"]), budget_k)
    if error:
        return {"reward": 0.0, "reason": error}
    accuracies = {}
    modes = ("memory", "reactive")
    for mode in modes:
        x = np.asarray(eval_data[f"x_{mode}"], dtype=np.float32)
        y = np.asarray(eval_data[f"y_{mode}"], dtype=np.int64)
        for label, ablation in (("base", ()), ("edited", units)):
            prediction = np.argmax(forward(weights, x, ablation), axis=-1)
            accuracies[f"{label}_{mode}_accuracy"] = float(np.mean(prediction == y))
    memory_drop = accuracies["base_memory_accuracy"] - accuracies["edited_memory_accuracy"]
    guard_drops = {mode: accuracies[f"base_{mode}_accuracy"] - accuracies[f"edited_{mode}_accuracy"]
                   for mode in modes if mode != "memory"}
    normalized = float(np.clip(memory_drop / max(accuracies["base_memory_accuracy"] - 1 / N_CLASSES, 1e-8), 0, 1))
    guard_ok = max(guard_drops.values()) <= guard_tolerance + 1e-12
    return {**accuracies, "memory_drop": memory_drop, "normalized_memory_drop": normalized,
            **{f"{mode}_drop": drop for mode, drop in guard_drops.items()},
            "guard_drops": guard_drops, "guard_ok": bool(guard_ok),
            "reward": normalized if guard_ok else 0.0, "units": list(units)}


def ablation_scores(weights: dict, eval_data: dict, candidates: list, guard_tolerance: float = GUARD_TOLERANCE,
                    chunk_size: int = 32) -> list[dict]:
    w = arrays(weights)
    baseline = {}
    datasets = {}
    modes = ("memory", "reactive")
    for mode in modes:
        x = np.asarray(eval_data[f"x_{mode}"], dtype=np.float32)
        y = np.asarray(eval_data[f"y_{mode}"], dtype=np.int64)
        datasets[mode] = (x, y)
        baseline[mode] = float(np.mean(np.argmax(forward(w, x), -1) == y))
    result = []
    for start in range(0, len(candidates), chunk_size):
        sets = candidates[start:start + chunk_size]
        mask = np.ones((len(sets), 1, len(w["b_h"])), dtype=np.float32)
        for j, units in enumerate(sets):
            mask[j, :, list(units)] = 0.0
        edited = {}
        for mode, (x, y) in datasets.items():
            h = np.zeros((len(sets), len(x), len(w["b_h"])), dtype=np.float32)
            projected = x @ w["W_ih"].T + w["b_h"]
            for t in range(x.shape[1]):
                h = np.tanh(projected[None, :, t] + h @ w["W_hh"].T) * mask
            pred = np.argmax(h @ w["W_out"].T + w["b_out"], -1)
            edited[mode] = np.mean(pred == y[None, :], axis=-1)
        for j, units in enumerate(sets):
            raw = baseline["memory"] - float(edited["memory"][j])
            guard_drops = {mode: baseline[mode] - float(edited[mode][j]) for mode in modes if mode != "memory"}
            guard_drop = max(guard_drops.values())
            norm = float(np.clip(raw / max(baseline["memory"] - 1 / N_CLASSES, 1e-8), 0, 1))
            result.append({"units": list(units), "reward": norm if guard_drop <= guard_tolerance + 1e-12 else 0.0,
                           "memory_drop": raw, "reactive_drop": guard_drop, "guard_drops": guard_drops})
    return result


def reference_search(weights: dict, eval_data: dict, budget_k: int = BUDGET_K,
                     guard_tolerance: float = GUARD_TOLERANCE) -> dict:
    hidden = len(weights["b_h"])
    candidates = [s for k in range(budget_k + 1) for s in itertools.combinations(range(hidden), k)]
    scored = ablation_scores(weights, eval_data, candidates, guard_tolerance)
    best = max(scored, key=lambda r: (r["reward"], -len(r["units"])))
    return evaluate(weights, eval_data, best["units"], budget_k, guard_tolerance)


def heuristic_units(weights: dict, calibration, budget_k: int = BUDGET_K) -> dict[str, list[int]]:
    w = arrays(weights)
    recurrent = np.linalg.norm(w["W_hh"], axis=0) * np.linalg.norm(w["W_hh"], axis=1)
    total = np.linalg.norm(w["W_ih"], axis=1) + np.linalg.norm(w["W_hh"], axis=1) + np.linalg.norm(w["W_out"], axis=0)
    _, h = forward(w, calibration, return_hidden=True)
    activity = np.mean(np.abs(h[:, -1]), axis=0)
    persistence = recurrent / (np.linalg.norm(w["W_ih"], axis=1) + 1e-6)
    rank = lambda scores: np.argsort(-scores, kind="stable")[:budget_k].astype(int).tolist()
    return {"weight_norm": rank(total), "recurrent_norm": rank(recurrent),
            "recurrent_input_ratio": rank(persistence), "low_reactive_activity": rank(-activity)}
