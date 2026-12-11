"""Synthetic parser/IoU checks; no private training template is read or generated."""
from pathlib import Path
import hashlib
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


score = load('large_glyph_native_score_test', HERE / 'score.py')
prepare = load('large_glyph_native_prepare_test', HERE / 'prepare.py')
launcher = load('large_glyph_native_launcher_test', HERE / 'native_eval.py')
CONFIG = json.loads((HERE / 'scoring-config.json').read_text())


def zeros():
    return np.zeros((12, 9, 7), dtype=int).tolist()


@pytest.mark.parametrize('value', [None, [], {}, {'glyphs': None}, {'glyphs': True}, {'glyphs': []}, {'glyphs': zeros()[:11]}, {'glyphs': zeros(), 'shape': [12, 7, 5]}])
def test_wrong_root_or_count(value):
    with pytest.raises(ValueError):
        score.parse_glyphs(json.dumps(value), CONFIG)


@pytest.mark.parametrize('value', [True, False, 0., 1., -1, 2, None, '1'])
def test_binary_integer_only(value):
    bank = zeros()
    bank[0][0][0] = value
    with pytest.raises(ValueError):
        score.parse_glyphs(json.dumps({'glyphs': bank}), CONFIG)


@pytest.mark.parametrize('shape', [(12, 7, 5), (12, 7, 9), (12, 9, 8), (12, 8, 7), (13, 9, 7)])
def test_wrong_shape_including_previous_task(shape):
    with pytest.raises(ValueError):
        score.parse_glyphs(json.dumps({'glyphs': np.zeros(shape, dtype=int).tolist()}), CONFIG)


def test_ragged_arrays_and_json_edge_cases():
    bank = zeros()
    bank[1][2].pop()
    raw = json.dumps({'glyphs': bank})
    for value in [raw, '', '{"glyphs":[],"glyphs":[]}', '{"glyphs":NaN}', '{"glyphs":Infinity}', ' ' * 65537, '[' * 2000 + '0' + ']' * 2000]:
        with pytest.raises(ValueError):
            score.parse_glyphs(value, CONFIG)


def test_empty_prediction_is_legal_and_not_pixel_accuracy():
    parsed = score.parse_glyphs(json.dumps({'glyphs': zeros()}), CONFIG)
    target = np.zeros((12, 9, 7), dtype=np.uint8)
    target[:, 0, 0] = 1
    assert score.glyph_iou(parsed, target, CONFIG)['reward'] == 0
    assert score.glyph_iou(target, target, CONFIG)['reward'] == 1


def test_literal_intersection_union_fraction():
    target = np.zeros((12, 9, 7), dtype=np.uint8)
    predicted = target.copy()
    target[:, 0, :2] = 1
    predicted[:, 0, 1:3] = 1
    assert score.glyph_iou(predicted, target, CONFIG)['reward'] == pytest.approx(1 / 3)
    target.fill(0)
    predicted.fill(0)
    target[:, 0, :4] = 1
    predicted[:, 0, :] = 1
    assert score.glyph_iou(predicted, target, CONFIG)['reward'] == pytest.approx(4 / 7)


def test_arithmetic_per_character_mean_and_allink_fraction():
    target = np.zeros((12, 9, 7), dtype=np.uint8)
    target[:, 0, 0] = 1
    target[0] = 1
    prediction = np.zeros_like(target)
    prediction[0] = 1
    assert score.glyph_iou(prediction, target, CONFIG)['reward'] == 1 / 12
    assert score.glyph_iou(np.ones_like(target), target, CONFIG)['reward'] == pytest.approx(37 / 378)


def test_fixed_character_order_and_pixel_location():
    target = np.zeros((12, 9, 7), dtype=np.uint8)
    target[:, 0, 0] = 1
    target[0] = 0
    target[0, 8, 6] = 1
    swapped = target.copy()
    swapped[[0, 1]] = swapped[[1, 0]]
    assert score.glyph_iou(swapped, target, CONFIG)['reward'] == pytest.approx(5 / 6)


def test_generic_trusted_shape_has_literal_expected_score():
    config = {'shape': [2, 2, 3], 'alphabet': 'AB', 'max_answer_bytes': 65536}
    target = np.array([[[1, 1, 0], [0, 0, 0]], [[1, 1, 1], [0, 0, 0]]])
    prediction = np.array([[[1, 0, 0], [0, 0, 0]], [[1, 1, 0], [0, 0, 0]]])
    parsed = score.parse_glyphs(json.dumps({'glyphs': prediction.tolist()}), config)
    assert score.glyph_iou(parsed, target, config)['reward'] == pytest.approx(7 / 12)


def test_bad_trusted_config_or_template_raises():
    for config in [{}, {'shape': [12, 9, True], 'alphabet': '0123456789AE', 'max_answer_bytes': 65536}, {'shape': [12, 9, 7], 'alphabet': 'AA', 'max_answer_bytes': 65536}]:
        with pytest.raises(ValueError):
            score.validate_config(config)
    with pytest.raises(ValueError):
        score.glyph_iou(np.ones((12, 9, 7)), np.zeros((12, 9, 7)), CONFIG)
    with pytest.raises(ValueError):
        score.glyph_iou(np.ones((12, 9, 7)) * 2, np.ones((12, 9, 7)), CONFIG)


def test_cli_invalid_does_not_read_hidden_reference(tmp_path, monkeypatch):
    answer = tmp_path / 'glyphs.json'
    answer.write_text('{"glyphs":false}')
    config = tmp_path / 'config.json'
    config.write_text(json.dumps(CONFIG))
    output = tmp_path / 'grade'
    monkeypatch.setattr(sys, 'argv', ['score.py', str(answer), '/nonexistent/reference.npy', str(config), str(output)])
    score.main()
    assert float((output / 'reward.txt').read_text()) == 0


def test_cli_synthetic_target_and_trusted_shape(tmp_path, monkeypatch):
    target = np.zeros((12, 9, 7), dtype=np.uint8)
    target[:, 0, :2] = 1
    prediction = np.zeros_like(target)
    prediction[:, 0, 1:3] = 1
    answer, truth, config, output = [tmp_path / name for name in ['glyphs.json', 'synthetic.npy', 'config.json', 'grade']]
    answer.write_text(json.dumps({'glyphs': prediction.tolist()}))
    np.save(truth, target)
    config.write_text(json.dumps(CONFIG))
    monkeypatch.setattr(sys, 'argv', ['score.py', str(answer), str(truth), str(config), str(output)])
    score.main()
    assert float((output / 'reward.txt').read_text()) == pytest.approx(1 / 3)


@pytest.mark.parametrize('receipt', [{}, {'all_cases_valid': True}, {'all_cases_valid': False, 'public_control_gate_pass': True}, {'all_cases_valid': True, 'public_control_gate_pass': False}])
def test_no_gate_override_or_private_reference_access(tmp_path, receipt):
    with pytest.raises(ValueError, match='no diagnostic override'):
        prepare.validate_clearance(receipt, tmp_path / 'nonexistent-public', {})


def test_copied_public_utility_unchanged():
    expected = '52547f2d3ff7b94747a75ff4b3b14cada94775a19da6551128c2af0b1488bc16'
    assert hashlib.sha256((HERE / 'public_model.py').read_bytes()).hexdigest() == expected
    source = HERE.parent / 'public-screen/public_model.py'
    assert hashlib.sha256(source.read_bytes()).hexdigest() == expected


def test_large_launcher_exact_one_literal_change():
    source = HERE.parents[1] / 'harder-task-screen/native_eval.py'
    original = source.read_text()
    assert hashlib.sha256(source.read_bytes()).hexdigest() == '7aac002759bee5b9daccc43741f0da981925f7ef0f4109c3c86ecc14887f0db4'
    assert original.count('"memory_mb": 4096') == 1
    assert (HERE / 'native_eval.py').read_text() == original.replace('"memory_mb": 4096', '"memory_mb": 8192')


def test_launcher_inventory_accepts8gib_rejects4gib_without_credentials(tmp_path, monkeypatch):
    def no_credentials(*args, **kwargs):
        raise AssertionError('Inventory must never resolve credentials')
    monkeypatch.setattr(launcher, 'credential', no_credentials)
    task = tmp_path / 'synthetic-task'
    task.mkdir()
    toml = prepare.TOML.format(name='synthetic-task', canary=prepare.CANARY)
    (task / 'task.toml').write_text(toml)
    (task / 'instruction.md').write_text('Synthetic metadata fixture ' + prepare.CANARY)
    assert list(launcher.inventory(tmp_path)) == ['synthetic-task']
    (task / 'task.toml').write_text(toml.replace('memory_mb = 8192', 'memory_mb = 4096'))
    with pytest.raises(ValueError, match='resource contract mismatch'):
        launcher.inventory(tmp_path)
