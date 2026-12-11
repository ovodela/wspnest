"""Semantic checks for the rejected program-extraction engineering screen."""
import importlib.util
from pathlib import Path
import numpy as np

p = Path(__file__).with_name('prototype.py')
s = importlib.util.spec_from_file_location('latent_proto', p)
m = importlib.util.module_from_spec(s)
s.loader.exec_module(m)


def test_scalar_transition_semantics():
    trans = np.array([[1, 2, 0], [2, 0, 1], [0, 1, 2]])
    out = np.array([0, 1, 1])
    seq = np.array([[0, 0, 2, 1], [1, 2, 0, 0]])
    actual = m.program_batch(trans, out, seq)
    expected = []
    for row in seq:
        state = 0
        trace = []
        for symbol in row:
            state = trans[state, symbol]
            trace.append(out[state])
        expected.append(trace)
    np.testing.assert_array_equal(actual, expected)


def test_query_extractor_only_needs_outputs():
    trans = np.array([[1, 2, 0], [2, 0, 1], [0, 1, 2]])
    out = np.array([0, 1, 1])
    answer, meta = m.query_extract(lambda seq: m.program_batch(trans, out, np.array(seq)))
    assert meta['status'] == 'complete'
    rng = np.random.default_rng(7)
    seq = rng.integers(3, size=(200, 40))
    np.testing.assert_array_equal(m.program_batch(*answer, seq), m.program_batch(trans, out, seq))
