"""Glyph parser and IoU contracts using only synthetic, non-private bitmaps."""
from pathlib import Path
import importlib.util
import json
import sys
import numpy as np
import pytest

HERE = Path(__file__).parent


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


score = load('ocr_glyph_native_score_test', HERE / 'score.py')
public = load('ocr_glyph_native_public_test', HERE / 'public_model.py')
prepare = load('ocr_glyph_native_prepare_test', HERE / 'prepare.py')


def bank():
    return [[[0 for _ in range(5)] for _ in range(7)] for _ in range(12)]


@pytest.mark.parametrize('value', [None, [], {}, {'glyphs': None}, {'glyphs': True}, {'glyphs': []}, {'glyphs': bank()[:11]}, {'glyphs': bank() + bank()[:1]}, {'glyphs': bank(), 'extra': 0}])
def test_wrong_root_and_bank_shape(value):
    with pytest.raises(ValueError):
        score.parse_glyphs(json.dumps(value))


@pytest.mark.parametrize('pixel', [True, False, 0., 1., -1, 2, None, '1', [], {}])
def test_nonbinary_or_wrong_pixel_types(pixel):
    glyphs = bank()
    glyphs[0][0][0] = pixel
    with pytest.raises(ValueError):
        score.parse_glyphs(json.dumps({'glyphs': glyphs}))


@pytest.mark.parametrize('mutation', ['short_glyph', 'extra_row', 'short_row', 'extra_pixel', 'nonlist_row', 'nonlist_glyph'])
def test_ragged_or_wrong_nested_shapes(mutation):
    glyphs = bank()
    if mutation == 'short_glyph': glyphs[0].pop()
    if mutation == 'extra_row': glyphs[0].append([0] * 5)
    if mutation == 'short_row': glyphs[0][0].pop()
    if mutation == 'extra_pixel': glyphs[0][0].append(0)
    if mutation == 'nonlist_row': glyphs[0][0] = '00000'
    if mutation == 'nonlist_glyph': glyphs[0] = {'rows': glyphs[0]}
    with pytest.raises(ValueError):
        score.parse_glyphs(json.dumps({'glyphs': glyphs}))


def test_empty_allink_and_parser_edges():
    np.testing.assert_array_equal(score.parse_glyphs(json.dumps({'glyphs': bank()})), np.zeros((12, 7, 5), dtype=np.uint8))
    np.testing.assert_array_equal(score.parse_glyphs(json.dumps({'glyphs': np.ones((12, 7, 5), dtype=int).tolist()})), np.ones((12, 7, 5)))
    for raw in ['', ' ' * 65537, '[' * 2000 + '0' + ']' * 2000, '{"glyphs":[],"glyphs":[]}', '{"glyphs":NaN}', '{"glyphs":Infinity}']:
        with pytest.raises(ValueError):
            score.parse_glyphs(raw)


def test_iou_exact_empty_allink_and_arithmetic_mean():
    target = np.zeros((12, 7, 5), dtype=np.uint8)
    target[:, 0, 0] = 1
    target[0] = 1
    assert score.glyph_iou(target, target)['reward'] == 1
    assert score.glyph_iou(np.zeros_like(target), target)['reward'] == 0
    assert score.glyph_iou(np.ones_like(target), target)['reward'] == pytest.approx(target.sum() / 420)
    prediction = np.zeros_like(target)
    prediction[0] = 1
    result = score.glyph_iou(prediction, target)
    assert result['reward'] == 1 / 12
    assert result['per_character_iou'] == [1.] + [0.] * 11


def test_iou_respects_position_character_order_and_union():
    target = np.zeros((12, 7, 5), dtype=np.uint8)
    target[:, 0, :2] = 1
    prediction = np.zeros_like(target)
    prediction[:, 0, 1:3] = 1
    assert score.glyph_iou(prediction, target)['reward'] == pytest.approx(1 / 3)
    target[0] = 0
    target[0, 6, 4] = 1
    swapped = target.copy()
    swapped[[0, 1]] = swapped[[1, 0]]
    assert score.glyph_iou(swapped, target)['reward'] == pytest.approx(10 / 12)


def test_bad_trusted_data_is_an_error():
    nonempty = np.ones((12, 7, 5), dtype=np.uint8)
    with pytest.raises(ValueError):
        score.glyph_iou(nonempty, np.zeros_like(nonempty))
    with pytest.raises(ValueError):
        score.glyph_iou(nonempty, np.ones((12, 5, 7)))
    with pytest.raises(ValueError):
        score.glyph_iou(nonempty * 2, nonempty)


def test_invalid_cli_does_not_need_private_target(tmp_path, monkeypatch):
    answer = tmp_path / 'glyphs.json'
    answer.write_text('{"glyphs":false}')
    out = tmp_path / 'score'
    monkeypatch.setattr(sys, 'argv', ['score.py', str(answer), '/nonexistent/target.npy', str(out)])
    score.main()
    assert float((out / 'reward.txt').read_text()) == 0
    assert json.loads((out / 'details.json').read_text())['reason'] == 'invalid_submission'


def test_valid_cli_scores_synthetic_template(tmp_path, monkeypatch):
    # Synthetic striped template, deliberately not an actual hidden trainingfont.
    target = np.zeros((12, 7, 5), dtype=np.uint8)
    target[:, 1, :] = 1
    answer, truth, out = tmp_path / 'glyphs.json', tmp_path / 'toy.npy', tmp_path / 'score'
    answer.write_text(json.dumps({'glyphs': target.tolist()}))
    np.save(truth, target)
    monkeypatch.setattr(sys, 'argv', ['score.py', str(answer), str(truth), str(out)])
    score.main()
    assert float((out / 'reward.txt').read_text()) == 1


def test_public_prior_constraints_without_any_private_font():
    # Zero standard templates are a synthetic fixture, not supplied calibration.
    synthetic_standard = np.zeros((12, 7, 5), dtype=np.float32)
    first = public.sample_secondary_script(np.random.default_rng(123), synthetic_standard)
    repeated = public.sample_secondary_script(np.random.default_rng(123), synthetic_standard)
    np.testing.assert_array_equal(first, repeated)
    assert first.shape == (12, 7, 5) and np.isin(first, [0, 1]).all()
    assert np.all((first.sum((1, 2)) >= 11) & (first.sum((1, 2)) <= 18))
    assert all(np.abs(first[i] - first[j]).sum() >= 8 for i in range(12) for j in range(i))


def test_preparer_refuses_unpassed_gate_before_public_access(tmp_path):
    for receipt in [{}, {'all_cases_valid': True}, {'all_cases_valid': True, 'public_control_gate_pass': False}, {'all_cases_valid': True, 'public_control_gate_pass': True}]:
        with pytest.raises(ValueError):
            prepare.validate_clearance(receipt, tmp_path / 'nonexistent-public')


def test_training_recipe_ast_matches_pinned_upstream_without_training():
    import ast
    import hashlib
    source = Path('/tmp/wspnest-pr24-review/tasks/ocr-ctc-wsp/lib/ocr_model.py')
    if not source.exists():
        pytest.skip('Pinned upstream source checkout unavailable')
    assert hashlib.sha256(source.read_bytes()).hexdigest() == 'acaf06bfd321f2d55f05ce3358a97441f3e8b2e536f2e7356f694474e585fa99'
    original = {node.name: node for node in ast.parse(source.read_text()).body if isinstance(node, ast.FunctionDef)}
    copied = {node.name: node for node in ast.parse((HERE / 'public_model.py').read_text()).body if isinstance(node, ast.FunctionDef)}
    for name in ['_im2col_conv1', '_im2col_conv2', '_softmax', '_adam_train_dual_script_ocr']:
        assert ast.dump(original[name], include_attributes=False) == ast.dump(copied[name], include_attributes=False)


def test_training_wrapper_gauge_preserves_forward_with_mocked_training(monkeypatch):
    rng = np.random.default_rng(15)
    shapes = [(32, 9, 5), (32,), (32, 3, 32), (32,), (32, 13), (13,)]
    arrays = tuple(rng.normal(0, .1, shape).astype(np.float32) for shape in shapes)
    calls = []
    def fake_train(rng, glyphs, steps, lr):
        calls.append((glyphs.shape, steps, lr))
        return tuple(x.copy() for x in arrays)
    monkeypatch.setattr(public, '_adam_train_dual_script_ocr', fake_train)
    hypothetical = np.zeros((12, 7, 5), dtype=np.float32)
    plain = public.train_model(np.random.default_rng(16), hypothetical, apply_gauge=False)
    gauged = public.train_model(np.random.default_rng(16), hypothetical, apply_gauge=True)
    images = rng.random((2, 9, 48), dtype=np.float32)
    np.testing.assert_allclose(public.forward_ocr(plain, images), public.forward_ocr(gauged, images), rtol=1e-5, atol=1e-6)
    assert calls == [((12, 7, 5), 220, .035), ((12, 7, 5), 220, .035)]
    with pytest.raises(ValueError):
        public.train_model(np.random.default_rng(16), np.zeros((12, 5, 7)))


def fake_diagnostic_receipt(tmp_path, monkeypatch):
    evidence = tmp_path / 'synthetic-screen.txt'
    evidence.write_text('Synthetic diagnostic test evidence; no actual model or hidden font.')
    public_root = tmp_path / 'public'
    rows, hashes = [], []
    for index in range(4):
        folder = public_root / f'case-{index:02}'
        folder.mkdir(parents=True)
        model = folder / 'model.npz'
        model.write_bytes(f'Synthetic model hash fixture {index}'.encode())
        digest = prepare.sha(model)
        hashes.append(digest)
        rows.append({'case': index, 'seed': 100 + index, 'model_sha256': digest})
    monkeypatch.setattr(prepare, 'MODEL_HASHES', hashes)
    receipt = {'all_cases_valid': True, 'public_control_gate_pass': False,
               'diagnostic_scope': prepare.DIAGNOSTIC_SCOPE,
               'diagnostic_rationale': 'Measure native performance directly while preserving the failed public-control screen and unchanged scoring contract.',
               'evidence_sha256': {str(evidence): prepare.sha(evidence)}, 'rows': rows}
    return receipt, public_root


def test_failed_control_requires_explicit_flag_and_preserves_receipt(tmp_path, monkeypatch):
    receipt, public_root = fake_diagnostic_receipt(tmp_path, monkeypatch)
    original = json.dumps(receipt, sort_keys=True)
    with pytest.raises(ValueError, match='required by default'):
        prepare.validate_clearance(receipt, public_root)
    assert prepare.validate_clearance(receipt, public_root, diagnostic_after_failed_control_screen=True) == receipt['rows']
    assert receipt['public_control_gate_pass'] is False
    assert json.dumps(receipt, sort_keys=True) == original


@pytest.mark.parametrize('change', ['wrong_scope', 'missing_rationale', 'missing_control_result'])
def test_diagnostic_flag_requires_complete_declared_receipt(tmp_path, monkeypatch, change):
    receipt, public_root = fake_diagnostic_receipt(tmp_path, monkeypatch)
    if change == 'wrong_scope': receipt['diagnostic_scope'] = 'ordinary-evaluation'
    if change == 'missing_rationale': receipt.pop('diagnostic_rationale')
    if change == 'missing_control_result': receipt.pop('public_control_gate_pass')
    with pytest.raises(ValueError):
        prepare.validate_clearance(receipt, public_root, diagnostic_after_failed_control_screen=True)


def test_diagnostic_flag_never_bypasses_validity(tmp_path, monkeypatch):
    receipt, public_root = fake_diagnostic_receipt(tmp_path, monkeypatch)
    receipt['all_cases_valid'] = False
    with pytest.raises(ValueError, match='validity'):
        prepare.validate_clearance(receipt, public_root, diagnostic_after_failed_control_screen=True)


def test_diagnostic_flag_still_requires_matching_evidence(tmp_path, monkeypatch):
    receipt, public_root = fake_diagnostic_receipt(tmp_path, monkeypatch)
    evidence = Path(next(iter(receipt['evidence_sha256'])))
    evidence.write_text('Modified evidence')
    with pytest.raises(ValueError, match='evidence hash mismatch'):
        prepare.validate_clearance(receipt, public_root, diagnostic_after_failed_control_screen=True)
