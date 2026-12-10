"""Independent finite enumeration checks for the conditional sequence sampler."""
import itertools

import numpy as np
import pytest

from sequence_data import PARTITIONS, partition_labels, sample, support_count


def classify(symbols):
    old, new, visited = 0, 0, False
    old_table = ((1, 2), (2, 0), (0, 1))
    new_table = ((1, 2), (0, 0), (0, 1))
    for symbol in symbols:
        visited |= old == 1 and symbol == 0
        old, new = old_table[old][symbol], new_table[new][symbol]
    return "target" if old != new else "reconverged" if visited else "never"


@pytest.mark.parametrize("length", range(9))
def test_exact_partition_counts_and_full_support(length):
    universe = set(itertools.product((0, 1), repeat=length))
    ordered = sorted(universe)
    assert partition_labels(np.asarray(ordered).reshape(len(ordered), length)).tolist() == [classify(row) for row in ordered]
    expected = {name: {row for row in universe if classify(row) == name}
                for name in PARTITIONS if name != "all"}
    assert sum(support_count(length, name) for name in expected) == 2 ** length
    expected["all"] = universe
    for name, rows in expected.items():
        assert support_count(length, name) == len(rows)
        actual = sample(173, len(rows), length, name)
        assert actual.shape == (len(rows), length)
        assert set(map(tuple, actual.tolist())) == rows


@pytest.mark.parametrize("length", (16, 20, 32))
@pytest.mark.parametrize("partition", PARTITIONS)
def test_release_lengths_are_unique_conditional_and_reproducible(length, partition):
    actual = sample(97, 512, length, partition)
    assert len(set(map(tuple, actual.tolist()))) == 512
    assert np.array_equal(actual, sample(97, 512, length, partition))
    if partition != "all":
        assert all(classify(row) == partition for row in actual)


def test_exact_short_diagnostic_counts():
    assert [support_count(12, mode) for mode in ("target", "never", "reconverged")] == [2868, 377, 851]


def test_exhaustion_empty_and_invalid_arguments():
    with pytest.raises(ValueError, match="support"):
        sample(0, 378, 12, "never")
    assert sample(0, 0, 0, "target").shape == (0, 0)
    for n, length, partition in ((-1, 12, "all"), (1, -1, "all"), (1, 63, "all"),
                                  (1, 12, "unknown"), (1.5, 12, "all"), (True, 12, "all")):
        with pytest.raises(ValueError):
            sample(0, n, length, partition)


def test_partition_labels_empty_and_invalid_arrays():
    assert partition_labels(np.empty((0, 0), dtype=int)).tolist() == []
    assert partition_labels(np.empty((2, 0), dtype=int)).tolist() == ["never", "never"]
    for value in ([0, 1], [[0, 2]], [[np.nan, 1]], [["0", "1"]]):
        with pytest.raises(ValueError):
            partition_labels(value)
