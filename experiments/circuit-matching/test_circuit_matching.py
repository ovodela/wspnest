import importlib.util
from pathlib import Path

import numpy as np


def load():
    path = Path(__file__).with_name("prototype.py")
    spec = importlib.util.spec_from_file_location("circuit_matching_prototype", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_matching_requires_same_changed_class_not_just_same_changed_inputs():
    prototype = load()
    source = (np.array([0, 0]), np.array([[1, 0]]))
    different_transition = (np.array([0, 0]), np.array([[2, 0]]))
    identical_transition = (np.array([0, 0]), np.array([[1, 0]]))
    assert prototype.causal_jaccard(source, different_transition).item() == 0
    assert prototype.causal_jaccard(source, identical_transition).item() == 1


def test_unmatched_side_effects_reduce_transition_agreement():
    prototype = load()
    source = (np.array([0, 0]), np.array([[1, 0]]))
    target = (np.array([0, 0]), np.array([[1, 2]]))
    assert prototype.causal_jaccard(source, target).item() == 0.5


def test_changed_base_class_does_not_count_as_same_transition():
    prototype = load()
    source = (np.array([0]), np.array([[2]]))
    target = (np.array([1]), np.array([[2]]))
    assert prototype.causal_jaccard(source, target).item() == 0


def test_hidden_permutation_and_positive_rescaling_preserve_causal_profiles():
    prototype = load()
    rng = np.random.default_rng(53)
    weights = {"W1": rng.normal(size=(5, 3)), "b1": rng.normal(size=5),
               "W2": rng.normal(size=(4, 5)), "b2": rng.normal(size=4),
               "W3": rng.normal(size=(3, 4)), "b3": rng.normal(size=3)}
    permutation = np.array([2, 4, 0, 1, 3])
    scale = np.array([0.5, 3.0, 1.7, 0.3, 2.0])
    transformed = {**weights, "W1": weights["W1"][permutation] * scale[:, None],
                   "b1": weights["b1"][permutation] * scale,
                   "W2": weights["W2"][:, permutation] / scale[None, :]}
    x = rng.normal(size=(128, 3))
    np.testing.assert_allclose(prototype.logits(weights, x), prototype.logits(transformed, x), atol=1e-10)
    original = prototype.signatures(weights, x)
    changed = prototype.signatures(transformed, x)
    np.testing.assert_array_equal(original[0], changed[0])
    np.testing.assert_array_equal(original[1][permutation], changed[1])
