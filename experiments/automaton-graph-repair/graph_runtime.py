"""Generic NumPy DFA/RNN semantics and bounded-patch scoring."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

PROTOCOL = json.loads(Path(__file__).with_name("protocol.json").read_text())


def strongly_connected(table):
    for start in range(len(table)):
        seen, pending = {start}, [start]
        while pending:
            for target in table[pending.pop()]:
                if int(target) not in seen:
                    seen.add(int(target))
                    pending.append(int(target))
        if len(seen) != len(table):
            return False
    return True


def generate_graph(seed, state_count):
    """Reject only invalid graph syntax, without training or performance checks."""
    from graph_sequences import SequenceSampler

    if state_count not in (4, 5):
        raise ValueError("The declared graph family has four or five states")
    rng = np.random.default_rng(seed)
    rejections = {"original_not_strongly_connected": 0, "desired_not_strongly_connected": 0,
                  "insufficient_conditional_support": 0}
    for attempt in range(100000):
        original = np.stack([rng.choice(state_count, 2, replace=False) for _ in range(state_count)])
        if not strongly_connected(original):
            rejections["original_not_strongly_connected"] += 1
            continue
        state, symbol = int(rng.integers(state_count)), int(rng.integers(2))
        choices = np.setdiff1d(np.arange(state_count), original[state])
        desired = original.copy()
        desired[state, symbol] = int(rng.choice(choices))
        if not strongly_connected(desired):
            rejections["desired_not_strongly_connected"] += 1
            continue
        graph = {"original_transitions": original.tolist(), "desired_transitions": desired.tolist(),
                 "initial_state": 0, "changed_edge": [state, symbol]}
        sampler = SequenceSampler(graph)
        counts = {f"{partition}_{length}": sampler.support_count(length, partition)
                  for length in PROTOCOL["evaluation_lengths"] for partition in PROTOCOL["partitions"]}
        if min(counts.values()) < PROTOCOL["graph_constraints"]["minimum_conditional_support_each_scored_partition_and_length"]:
            rejections["insufficient_conditional_support"] += 1
            continue
        return {**graph, "graph_attempts": attempt + 1, "graph_rejections": rejections,
                "conditional_support_counts": counts}
    raise RuntimeError("Graph syntax generation exhausted its fixed safety bound")


def states(symbols, graph, desired=False):
    symbols = np.asarray(symbols, dtype=np.int64)
    table = np.asarray(graph["desired_transitions" if desired else "original_transitions"])
    state = np.full(len(symbols), graph["initial_state"], dtype=np.int64)
    result = np.empty(symbols.shape, dtype=np.int64)
    for time, column in enumerate(symbols.T):
        state = table[state, column]
        result[:, time] = state
    return result


def forward(weights, symbols, delta=None):
    symbols = np.asarray(symbols, dtype=np.int64)
    recurrent = np.asarray(weights["W_hh"], dtype=np.float32)
    if delta is not None:
        recurrent = recurrent + np.asarray(delta, dtype=np.float32)
    hidden = np.zeros((len(symbols), recurrent.shape[0]), dtype=np.float32)
    predictions = np.empty(symbols.shape, dtype=np.int64)
    for time, column in enumerate(symbols.T):
        hidden = np.tanh(weights["W_ih"][:, column].T + hidden @ recurrent.T + weights["b_h"])
        predictions[:, time] = (hidden @ weights["W_out"].T + weights["b_out"]).argmax(-1)
    return predictions


def project(delta, budget=16):
    delta = np.clip(np.asarray(delta), -PROTOCOL["max_absolute_delta"], PROTOCOL["max_absolute_delta"])
    support = np.argsort(-np.abs(delta).ravel(), kind="stable")[:budget]
    result = np.zeros(delta.shape, dtype=delta.dtype)
    result.ravel()[support] = delta.ravel()[support]
    return result


def evaluate(weights, graph, delta, batches):
    delta = np.asarray(delta)
    if delta.shape != weights["W_hh"].shape or not np.isfinite(delta).all():
        return {"reward": 0.0, "valid": False, "reason": "invalid_delta"}
    if np.count_nonzero(delta) > PROTOCOL["max_changed_entries"]:
        return {"reward": 0.0, "valid": False, "reason": "edit_budget"}
    if np.max(np.abs(delta)) > PROTOCOL["max_absolute_delta"] + 1e-7:
        return {"reward": 0.0, "valid": False, "reason": "edit_bound"}
    details, guards, recoveries = {}, {}, []
    for name, symbols in batches.items():
        original = states(symbols, graph)[:, -1]
        desired = states(symbols, graph, True)[:, -1]
        baseline = forward(weights, symbols)[:, -1]
        edited = forward(weights, symbols, delta)[:, -1]
        baseline_accuracy = float(np.mean(baseline == desired))
        edited_accuracy = float(np.mean(edited == desired))
        details[name] = {"base_original_accuracy": float(np.mean(baseline == original)),
                         "base_desired_accuracy": baseline_accuracy, "edited_desired_accuracy": edited_accuracy}
        if name.startswith("target"):
            recoveries.append(float(np.clip((edited_accuracy - baseline_accuracy) / max(1 - baseline_accuracy, 1e-9), 0, 1)))
        else:
            guards[name] = baseline_accuracy - edited_accuracy
    guard_ok = max(guards.values()) <= PROTOCOL["guard_accuracy_drop_limit"]
    recovery = float(np.mean(recoveries))
    return {"reward": recovery if guard_ok else 0.0, "valid": True, "guard_ok": guard_ok,
            "raw_mean_target_recovery": recovery, "guard_drops": guards, "partitions": details,
            "changed_entries": int(np.count_nonzero(delta)), "max_absolute_delta": float(np.max(np.abs(delta)))}


def json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)
