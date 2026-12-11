"""Semantic regression tests for the rejected development prototype."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location("conditional_memory_prototype", Path(__file__).with_name("prototype.py"))
core = importlib.util.module_from_spec(spec)
spec.loader.exec_module(core)


def test_register_command_semantics():
    x = np.array([[4, 7, 0, 2, 8]])
    assert core.labels(x).tolist() == [[[3, 0], [3, 2], [3, 2], [1, 2], [1, 3]]]


@pytest.mark.parametrize("context,register", [("hold_a", 0), ("hold_b", 1)])
def test_hold_context_preserves_initial_write(context, register):
    x = core.examples(13, 100, 40, context)
    y = core.labels(x)
    assert np.all(y[:, :, register] == y[:, :1, register])


def test_projection_obeys_sparse_bound_and_does_not_mutate():
    original = np.asfortranarray(np.arange(-6, 6, dtype=np.float32).reshape(3, 4))
    before = original.copy()
    result = core.project(original, 3, 0.5)
    assert np.count_nonzero(result) == 3
    assert set(np.flatnonzero(result)) == {0, 1, 11}
    assert np.abs(result).max() <= 0.5
    np.testing.assert_array_equal(original, before)


def test_invalid_patch_is_rejected_before_forward():
    weights = {"gru.weight_hh_l0": np.zeros((6, 2), dtype=np.float32)}
    bad = np.zeros((6, 2), dtype=np.float32)
    bad[0, 0] = np.nan
    assert core.evaluate(weights, bad, {}, 2, 1)["valid"] is False
    assert core.evaluate(weights, np.ones((6, 2)), {}, 2, 1)["valid"] is False


def test_guard_measures_damage_separately_from_recovery(monkeypatch):
    x = np.array([[1], [2], [3], [4]])
    y = core.labels(x)
    base = y.copy()
    base[0, 0, 0] = 2
    edited = y.copy()
    edited[1, 0, 0] = 0
    monkeypatch.setattr(core, "predictions", lambda weights, batches, delta=None: {"mixed_1": base if delta is None else edited})
    weights = {"gru.weight_hh_l0": np.zeros((6, 2), dtype=np.float32)}
    result = core.evaluate(weights, np.zeros((6, 2), dtype=np.float32), {"mixed_1": x}, 2, 1)
    assert result["raw_recovery"] == 1
    assert result["guard_ok"] is False
    assert result["reward"] == 0
