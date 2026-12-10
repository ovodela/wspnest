"""Scaffold checks use unrelated toy seeds and never train development models."""
import itertools

import numpy as np
import pytest

from graph_runtime import forward, generate_graph, project, states, strongly_connected
from graph_sequences import SequenceSampler


@pytest.mark.parametrize("state_count", [4, 5])
def test_graph_syntax_and_reproducibility(state_count):
    for seed in range(10):
        graph = generate_graph(seed, state_count)
        assert graph == generate_graph(seed, state_count)
        original = np.asarray(graph["original_transitions"])
        desired = np.asarray(graph["desired_transitions"])
        assert strongly_connected(original) and strongly_connected(desired)
        assert np.all(original[:, 0] != original[:, 1])
        assert np.all(desired[:, 0] != desired[:, 1])
        assert np.count_nonzero(original != desired) == 1
        row, symbol = graph["changed_edge"]
        assert desired[row, symbol] not in original[row]
        assert min(graph["conditional_support_counts"].values()) >= 512
        assert sum(graph["graph_rejections"].values()) == graph["graph_attempts"] - 1


@pytest.mark.parametrize("state_count", [4, 5])
def test_exact_conditional_counts_and_unranking_against_enumeration(state_count):
    graph = generate_graph(123, state_count)
    sampler = SequenceSampler(graph)
    for length in range(9):
        symbols = np.asarray(list(itertools.product((0, 1), repeat=length)), dtype=int).reshape(2**length, length)
        labels = []
        for row in symbols:
            old = new = 0
            visited = False
            for symbol in row:
                visited |= [old, int(symbol)] == graph["changed_edge"]
                old = graph["original_transitions"][old][symbol]
                new = graph["desired_transitions"][new][symbol]
            labels.append("target" if old != new else "reconverged" if visited else "never")
        for partition in ("target", "never", "reconverged"):
            expected = [tuple(row) for row, label in zip(symbols, labels) if label == partition]
            assert sampler.support_count(length, partition) == len(expected)
            assert [tuple(sampler.unrank(rank, length, partition)) for rank in range(len(expected))] == expected
            sampled = sampler.sample(99, len(expected), length, partition)
            assert set(map(tuple, sampled)) == set(expected)


@pytest.mark.parametrize("state_count", [4, 5])
def test_long_samples_unique_and_correct(state_count):
    graph = generate_graph(456, state_count)
    sampler = SequenceSampler(graph)
    for length in (16, 20, 32):
        for partition in ("target", "never", "reconverged"):
            count = min(128, sampler.support_count(length, partition))
            sampled = sampler.sample(789, count, length, partition)
            assert len(set(map(tuple, sampled))) == count
            assert (sampler.labels(sampled) == partition).all()
            np.testing.assert_array_equal(sampled, sampler.sample(789, count, length, partition))
            if partition != "target":
                np.testing.assert_array_equal(states(sampled, graph)[:, -1], states(sampled, graph, True)[:, -1])


def test_project_handles_fortran_layout_and_bounds():
    delta = np.asfortranarray(np.arange(256, dtype=np.float32).reshape(16, 16) / 200)
    result = project(delta)
    assert np.count_nonzero(result) == 16
    np.testing.assert_array_equal(np.flatnonzero(result), np.arange(240, 256))
    assert np.max(project(delta * 100)) == 1.5


def test_exhaustion_is_explicit():
    sampler = SequenceSampler(generate_graph(321, 4))
    with pytest.raises(ValueError):
        sampler.sample(123, sampler.support_count(4, "target") + 1, 4, "target")


def test_sampling_support_rejection_precedes_any_model_training():
    # Before the sampling-validity rule, toy seed21 produced only one never-edge string.
    graph = generate_graph(21, 4)
    assert graph["graph_rejections"]["insufficient_conditional_support"] >= 1
    assert min(graph["conditional_support_counts"].values()) >= 512


@pytest.mark.parametrize("state_count", [4, 5])
def test_numpy_runtime_matches_torch_and_round_tripped_weights(state_count):
    import torch
    from graph_training import extract, torch_model

    graph = generate_graph(654, state_count)
    rnn, head = torch_model(987, graph)
    weights = extract(rnn, head)
    symbols = np.random.default_rng(321).integers(2, size=(32, 24))
    with torch.no_grad():
        prediction = head(rnn(torch.from_numpy(np.eye(2, dtype=np.float32)[symbols]))[0]).argmax(-1).numpy()
    np.testing.assert_array_equal(forward(weights, symbols), prediction)
    restored_rnn, restored_head = torch_model(111, graph, weights)
    restored_weights = extract(restored_rnn, restored_head)
    for key in weights:
        np.testing.assert_array_equal(restored_weights[key], weights[key])
