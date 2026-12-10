"""Independent algebraic heuristics and public-data search controls.

Search runs model forward passes and is outside the single-call direct protocol.
Algebraic rankings use weights only, without labels or hidden evaluation data.
"""
from __future__ import annotations

import itertools
import numpy as np


def independent_logits(weights: dict, sequences, units=()):
    w = {key: np.asarray(value, dtype=np.float64) for key, value in weights.items()}
    x = np.asarray(sequences, dtype=np.float64)
    h = np.zeros((len(x), len(w["b_h"])), dtype=np.float64)
    for step in range(x.shape[1]):
        h = np.tanh(np.einsum("bi,hi->bh", x[:, step], w["W_ih"])
                    + np.einsum("bi,hi->bh", h, w["W_hh"]) + w["b_h"])
        h[:, list(units)] = 0
    return h @ w["W_out"].T + w["b_out"]


def algebraic_rankings(weights: dict, budget: int = 4, length: int = 10) -> dict[str, list[int]]:
    w = {key: np.asarray(value, dtype=np.float64) for key, value in weights.items()}
    recurrence, inputs, outputs = w["W_hh"], w["W_ih"][:, :4], w["W_out"]
    inputs = inputs - inputs.mean(axis=1, keepdims=True)
    outputs = outputs - outputs.mean(axis=0, keepdims=True)
    output_norm = np.linalg.norm(outputs, axis=0)
    rank = lambda value: np.argsort(-np.nan_to_num(value), kind="stable")[:budget].astype(int).tolist()

    eigenvalues, right = np.linalg.eig(recurrence)
    left = np.linalg.pinv(right)
    importance = np.abs(eigenvalues) ** (length - 1)
    participation = (np.abs(right * left.T) * importance[None, :]).sum(axis=1)

    powers = [np.eye(len(recurrence))]
    for _ in range(length - 1):
        powers.append(powers[-1] @ recurrence)
    path = np.zeros(len(recurrence))
    for step in range(length):
        entering = np.linalg.norm(powers[step] @ inputs, axis=1)
        leaving = np.linalg.norm(outputs @ powers[length - 1 - step], axis=0)
        path += entering * leaving
    immediate = output_norm * np.linalg.norm(inputs, axis=1)

    query_index = 6 if w["W_ih"].shape[1] == 9 else 5
    guards = list(range(query_index + 1, w["W_ih"].shape[1]))
    memory_slope = 1 - np.tanh(w["b_h"] + w["W_ih"][:, query_index]) ** 2
    guard_slope = np.max(1 - np.tanh(w["b_h"][:, None] + w["W_ih"][:, guards]) ** 2, axis=1)
    query_ratio = memory_slope / (guard_slope + 0.05)
    return {
        "spectral_participation": rank(participation),
        "linear_memory_path": rank(path),
        "linear_memory_reactive_ratio": rank(path / (immediate + 0.05)),
        "query_saturation_ratio": rank(query_ratio),
        "query_weight_difference": rank(np.min(np.abs(w["W_ih"][:, guards]), axis=1)
                                       - np.abs(w["W_ih"][:, query_index])),
        "query_weighted_memory_path": rank(path * query_ratio),
        "query_weighted_spectral": rank(participation * query_ratio),
    }


def public_sequences(seed: int, n: int, length: int = 10, input_size: int = 9) -> dict:
    rng = np.random.default_rng(seed)
    result = {}
    modes = ("memory", "secondary", "reactive") if input_size == 9 else ("memory", "reactive")
    for mode_index, mode in enumerate(modes):
        symbols = rng.integers(0, 4, size=(n, length))
        x = np.zeros((n, length, input_size), dtype=np.float32)
        for step in range(length):
            x[np.arange(n), step, symbols[:, step]] = 1
        x[:, 0, 4] = 1
        if input_size == 9:
            x[:, 3, 5] = 1
        x[:, -1, (6 if input_size == 9 else 5) + mode_index] = 1
        result[f"x_{mode}"] = x
        result[f"y_{mode}"] = symbols[:, {"memory": 0, "secondary": 3, "reactive": -1}[mode]]
    return result


def pair_operator_rankings(weights: dict, length: int = 10) -> dict[str, list[int]]:
    """Rank pairs by linearized recurrent transfer, without executing the RNN."""
    w = {key: np.asarray(value, dtype=np.float64) for key, value in weights.items()}
    hidden = len(w["b_h"])
    inputs = w["W_ih"][:, :4]
    inputs = inputs - inputs.mean(axis=1, keepdims=True)
    outputs = w["W_out"] - w["W_out"].mean(axis=0, keepdims=True)
    query = 6 if w["W_ih"].shape[1] == 9 else 5
    slopes = [1 - np.tanh(w["b_h"] + w["W_ih"][:, i]) ** 2
              for i in range(query, w["W_ih"].shape[1])]

    def transfer(units):
        mask = np.ones(hidden)
        mask[list(units)] = 0
        state = np.linalg.matrix_power(mask[:, None] * w["W_hh"], length - 1) @ (mask[:, None] * inputs)
        memory = (outputs * slopes[0]) @ state
        guards = [(outputs * slope * mask) @ inputs for slope in slopes[1:]]
        return memory, guards

    original_memory, original_guards = transfer(())
    memory_scale = max(np.linalg.norm(original_memory), 1e-8)
    guard_scale = [max(np.linalg.norm(guard), 1e-8) for guard in original_guards]
    results = []
    for units in itertools.combinations(range(hidden), 2):
        memory, guards = transfer(units)
        guard_change = max(np.linalg.norm(guard - base) / scale
                           for guard, base, scale in zip(guards, original_guards, guard_scale))
        memory_change = np.linalg.norm(memory - original_memory) / memory_scale
        memory_suppression = 1 - np.linalg.norm(memory) / memory_scale
        results.append((units, memory_change, memory_suppression, guard_change))
    return {
        "linear_pair_disruption_guard_penalty": list(max(results, key=lambda r: r[1] - 4 * r[3])[0]),
        "linear_pair_suppression_guard_penalty": list(max(results, key=lambda r: r[2] - 4 * r[3])[0]),
    }
