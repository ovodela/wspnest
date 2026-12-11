"""Parser/metric contracts and independent public-forward parity checks."""
from pathlib import Path
import importlib.util
import json
import sys
import numpy as np
import pytest
import torch
from torch.nn import functional as F

HERE = Path(__file__).parent


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


score = load('robust_ocr_native_score_test', HERE / 'score.py')
public = load('robust_ocr_native_public_test', HERE / 'public_model.py')


@pytest.mark.parametrize('raw', [
    '', '{}', '[]', '{"channels":null}', '{"channels":true}', '{"channels":[true]}',
    '{"channels":[1.0]}', '{"channels":[-1]}', '{"channels":[32]}', '{"channels":[1,1]}',
    '{"channels":[0,1,2,3,4,5,6]}', '{"channels":[],"extra":0}',
    '{"channels":[],"channels":[1]}', '{"channels":[NaN]}', '{"channels":[Infinity]}',
])
def test_invalid_submissions(raw):
    with pytest.raises(ValueError):
        score.parse_channels(raw)


def test_submission_size_and_valid_noop():
    assert score.parse_channels('{"channels":[]}') == []
    assert score.parse_channels('{"channels":[31,0,7,2,1,9]}') == [0, 1, 2, 7, 9, 31]
    with pytest.raises(ValueError):
        score.parse_channels(' ' * 65537)
    with pytest.raises(ValueError):
        score.parse_channels('[' * 2000 + '0' + ']' * 2000)


def test_invalid_cli_writes_zero_without_loading_private_inputs(tmp_path, monkeypatch):
    answer = tmp_path / 'localization.json'
    answer.write_text('{"channels":[true]}')
    output = tmp_path / 'grade'
    monkeypatch.setattr(sys, 'argv', ['score.py', str(answer), '/nonexistent/model.npz', '/nonexistent/corpus.npz', str(output)])
    score.main()
    assert float((output / 'reward.txt').read_text()) == 0
    assert json.loads((output / 'details.json').read_text())['reason'] == 'invalid_submission'


def test_reward_scale_guard_and_no_oracle_normalization():
    assert score.reward_from_cers(0, .125, 0, .04)['reward'] == .5
    assert score.reward_from_cers(0, .25, 0, .040000001)['reward'] == 0
    assert score.reward_from_cers(.02, .52, .1, .11)['reward'] == 1
    assert score.reward_from_cers(.5, .4, .1, .1)['reward'] == 0
    assert score.reward_from_cers(0, 0, 0, 0)['reward'] == 0
    with pytest.raises(ValueError):
        score.reward_from_cers(float('nan'), 0, 0, 0)


def test_ctc_repeat_blank_and_cer_insertions():
    tokens = [0, 0, 12, 0, 1, 1, 12, 1]
    logits = np.full((1, len(tokens), 13), -1.)
    logits[0, np.arange(len(tokens)), tokens] = 1
    assert public.ctc_greedy_decode(logits) == ['0011']
    assert public.compute_cer(['012345'], ['0']) == 5
    assert public.compute_cer(['', '0A'], ['01', '01']) == .75


def torch_forward(weights, images, removed):
    t = {k: torch.from_numpy(v.copy()).double() for k, v in weights.items()}
    x = torch.from_numpy(images.copy()).double()[:, None]
    h = torch.relu(F.conv2d(x, t['W_conv1'][:, None], t['b_conv1'])).squeeze(2)
    h[:, removed] = 0
    h = torch.relu(F.conv1d(h, t['W_conv2'].permute(0, 2, 1), t['b_conv2'], padding=1))
    return (h.transpose(1, 2) @ t['W_ctc'] + t['b_ctc']).numpy()


@pytest.mark.parametrize('removed', [[], [0], [1, 3, 9, 15, 23, 31]])
def test_public_forward_matches_independent_torch(removed):
    rng = np.random.default_rng(103)
    weights = {name: rng.normal(0, .1, shape).astype(np.float64) for name, shape in [
        ('W_conv1', (32, 9, 5)), ('b_conv1', (32,)), ('W_conv2', (32, 3, 32)),
        ('b_conv2', (32,)), ('W_ctc', (32, 13)), ('b_ctc', (13,))]}
    images = rng.uniform(0, 1, (3, 9, 48))
    np.testing.assert_allclose(public.forward_ocr(weights, images, removed), torch_forward(weights, images, removed), rtol=1e-12, atol=1e-12)


def test_pinned_upstream_forward_render_and_metric_parity():
    source = Path('/tmp/wspnest-pr24-review/tasks/ocr-ctc-wsp/lib/ocr_model.py')
    if not source.exists():
        pytest.skip('Pinned upstream checkout unavailable')
    upstream = load('robust_ocr_parity_upstream', source)
    import hashlib
    assert hashlib.sha256(source.read_bytes()).hexdigest() == 'acaf06bfd321f2d55f05ce3358a97441f3e8b2e536f2e7356f694474e585fa99'
    for seed in [13, 29]:
        before = upstream.render_text_line('001A9E', np.random.default_rng(seed), upstream.STD_GLYPH_MATS, .06)
        after = public.render_text_line('001A9E', np.random.default_rng(seed), upstream.STD_GLYPH_MATS, .06)
        np.testing.assert_array_equal(before, after)
    root = HERE.resolve().parents[3] / 'evaluation-artifacts/robust-ocr-localization-v1/public'
    if not root.exists():
        pytest.skip('Public four-checkpoint diagnostic files unavailable')
    for case in range(4):
        folder = root / f'case-{case:02}'
        with np.load(folder / 'model.npz', allow_pickle=False) as z:
            weights = dict(z)
        images = np.load(folder / 'standard.npy', allow_pickle=False)
        targets = json.loads((folder / 'standard_text.json').read_text())
        for removed in [[], [0, 6, 9, 17, 21, 31]]:
            expected = upstream.forward_ocr(weights, images, removed)
            actual = public.forward_ocr(weights, images, removed)
            np.testing.assert_array_equal(expected, actual)
            assert upstream.ctc_greedy_decode(expected) == public.ctc_greedy_decode(actual)
            assert upstream.compute_cer(public.ctc_greedy_decode(actual), targets) == public.compute_cer(public.ctc_greedy_decode(actual), targets)
