"""Independent forward parity for the public instruction implementation."""
import importlib.util
from pathlib import Path
import numpy as np
import pytest
import torch

spec = importlib.util.spec_from_file_location('vision_public_control', Path(__file__).with_name('public_control.py'))
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def numpy_conv(x, weights, bias):
    n, h, w, _ = x.shape
    padded = np.pad(x, ((0, 0), (1, 1), (1, 1), (0, 0)))
    result = np.zeros((n, h, w, len(bias)), dtype=np.float32) + bias
    for row in range(3):
        for col in range(3):
            result += padded[:, row:row+h, col:col+w] @ weights[:, row, col, :].T
    return np.maximum(result, 0)


@pytest.mark.parametrize('channels', [(), (1, 7, 19), tuple(range(32))])
@pytest.mark.parametrize('implementation', ['direct', 'cached'])
def test_forward_matches_independent_numpy(channels, implementation):
    torch.set_num_threads(1)
    rng = np.random.default_rng(412)
    shapes = {'W_enc_fine': (32, 3, 3, 3), 'b_enc_fine': (32,), 'W_enc_coarse': (24, 3, 3, 32),
              'b_enc_coarse': (24,), 'W_dec': (56, 32), 'b_dec': (32,), 'W_seg': (32, 5), 'b_seg': (5,)}
    weights = {name: rng.normal(0, .1, shape).astype(np.float32) for name, shape in shapes.items()}
    images = rng.uniform(0, 1, size=(2, 24, 24, 3)).astype(np.float32)
    fine = numpy_conv(images, weights['W_enc_fine'], weights['b_enc_fine'])
    fine[:, :, :, list(channels)] = 0
    pooled = fine.reshape(2, 12, 2, 12, 2, 32).mean((2, 4))
    coarse = numpy_conv(pooled, weights['W_enc_coarse'], weights['b_enc_coarse']).repeat(2, 1).repeat(2, 2)
    decoded = np.maximum(np.concatenate([fine, coarse], 3) @ weights['W_dec'] + weights['b_dec'], 0)
    expected = (decoded @ weights['W_seg'] + weights['b_seg']).argmax(-1)
    if implementation == 'direct':
        forward = m.PublicForward
    else:
        cached_spec = importlib.util.spec_from_file_location('vision_public_control_v2', Path(__file__).with_name('public_control_v2.py'))
        cached = importlib.util.module_from_spec(cached_spec)
        cached_spec.loader.exec_module(cached)
        forward = cached.CachedForward
    actual = forward(weights, images).predict(channels)
    np.testing.assert_array_equal(actual, expected)
