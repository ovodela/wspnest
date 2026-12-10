"""Regression checks for sparse edits and corrected development scoring."""
import gzip
import json
from pathlib import Path

import numpy as np
import pytest

import prototype as base
import refinement


@pytest.fixture(scope="module")
def episode():
    with gzip.open(Path(__file__).parent / "dev/dev.jsonl.gz", "rt") as source:
        item = json.loads(next(source))
    weights = {key: np.asarray(value, dtype=np.float32) for key, value in item["weights"].items()}
    return weights, np.asarray(item["reference_delta"], dtype=np.float32)


def test_projection_preserves_largest_entries_for_fortran_input():
    candidate = np.asfortranarray(np.arange(256, dtype=np.float32).reshape(16, 16) / 200)
    delta = base.project(candidate)
    assert np.count_nonzero(delta) == 16
    np.testing.assert_array_equal(np.flatnonzero(delta), np.arange(240, 256))
    np.testing.assert_array_equal(delta.flat[240:], candidate.flat[240:])


def test_batched_scorer_matches_scalar_evaluator(episode):
    weights, reference = episode
    data = refinement.batches(321, [16, 20], 64)
    candidates = [np.zeros_like(reference), reference,
                  base.project(np.random.default_rng(42).normal(size=reference.shape))]
    measured = refinement.PublicScorer(weights, data).score(candidates)
    for index, delta in enumerate(candidates):
        expected = base.evaluate(weights, delta, data)
        assert measured["reward"][index] == expected["reward"]
        assert measured["recovery"][index] == expected["raw_mean_target_recovery"]
        assert measured["guard"][index] == max(expected["guard_drops"].values())


def test_exhaustive_partition_diagnostic_accounts_for_all_sequences(episode):
    weights, reference = episode
    result = refinement.exhaustive_diagnostic(weights, reference)
    assert result["n"] == 4096
    assert {key: value["n"] for key, value in result["partitions"].items()} == {
        "target": 2868, "never": 377, "reconverged": 851}


def test_search_respects_budget_and_edit_constraints(episode):
    weights, _ = episode
    data = refinement.batches(987, [16], 32)
    result = refinement.evolutionary_search(weights, 456, data, data, [], 256)
    assert result["proposals"] == 256
    for delta in result["candidate_pool"]:
        assert np.count_nonzero(delta) <= 16
        assert np.max(np.abs(delta)) <= 1.5


def test_scalar_evaluator_rejects_illegal_patches(episode):
    weights, reference = episode
    data = refinement.batches(654, [20], 32)
    invalid = np.zeros_like(reference)
    invalid.flat[:17] = 0.1
    assert base.evaluate(weights, invalid, data)["reason"] == "edit_budget"
    invalid[:] = 0
    invalid[0, 0] = 1.51
    assert base.evaluate(weights, invalid, data)["reason"] == "edit_bound"
