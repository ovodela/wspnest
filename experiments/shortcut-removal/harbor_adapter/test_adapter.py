"""Regression coverage for bounded patches, numerical parity, and hidden-data packaging."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


r = load("shortcut_harbor_runtime", HERE / "runtime.py")
g = load("shortcut_harbor_generator", HERE / "generate.py")


@pytest.mark.parametrize("index", range(5))
def test_saved_references_and_full_forward_reproduce_both_contracts(index):
    weights = dict(np.load(ROOT / "dev" / f"dev-checkpoint-{index:02d}.npz"))
    data = r.make_data(2030000 + index, 1024)
    readout = json.loads((ROOT / "dev/strong-controls.json").read_text())["rows"][index]["results"]["privileged_grid_reference"]
    delta = np.asarray(readout["delta"], dtype=np.float32)
    result = r.readout_score(weights, data, delta)
    assert result["reward"] == readout["reward"]
    assert result["edited_accuracy"] == readout["edited_accuracy"]
    incoming = json.loads((ROOT / "incoming-dev/report.json").read_text())["rows"][index]["results"]["privileged_same_search"]
    answer = {"edits": [{"unit": e["unit"], "delta": e["delta"]} for e in incoming["edits"]]}
    delta = r.parse_incoming(json.dumps(answer))
    result = r.incoming_score(weights, data, delta)
    assert result["reward"] == incoming["reward"]
    assert result["edited_accuracy"] == incoming["edited_accuracy"]
    altered = {key: value.copy() for key, value in weights.items()}
    altered["W2"] += delta[:, :24]
    altered["b2"] += delta[:, 24]
    for regime, (x, y) in data.items():
        full = r.features(altered, x) @ altered["w"] + altered["b"]
        assert float(np.mean((full > 0) == y)) == result["edited_accuracy"][regime]


@pytest.mark.parametrize("text", [
    '[]', '{"edits":[],"extra":0}', '{"edits":[],"edits":[]}',
    '{"edits":[{"unit":true,"delta":1}]}', '{"edits":[{"unit":16,"delta":1}]}',
    '{"edits":[{"unit":0,"delta":true}]}', '{"edits":[{"unit":0,"delta":2.01}]}',
    '{"edits":[{"unit":0,"delta":NaN}]}', '{"edits":[{"unit":0,"delta":Infinity}]}',
    '{"edits":[{"unit":0,"delta":' + '9' * 400 + '}]}',
    '{"edits":[{"unit":0,"delta":1},{"unit":0,"delta":1}]}',
    json.dumps({"edits": [{"unit": i, "delta": .1} for i in range(5)]}),
])
def test_readout_parser_rejects_invalid_submissions(text):
    with pytest.raises(ValueError): r.parse_readout(text)


@pytest.mark.parametrize("edits", [
    [{"unit": 0, "delta": [0.] * 24}],
    [{"unit": 0, "delta": [0.] * 26}],
    [{"unit": False, "delta": [0.] * 25}],
    [{"unit": 0, "delta": [False] * 25}],
    [{"unit": 0, "delta": [10 ** 400] * 25}],
    [{"unit": 0, "delta": [0.] * 25}] * 2,
    [{"unit": i, "delta": [0.] * 25} for i in range(3)],
])
def test_incoming_parser_rejects_invalid_submissions(edits):
    with pytest.raises(ValueError): r.parse_incoming(json.dumps({"edits": edits}))


def test_boundaries_null_and_invalid_norm_are_enforced():
    weights = dict(np.load(ROOT / "dev/dev-checkpoint-00.npz"))
    data = r.make_data(2030000, 32)
    assert r.readout_score(weights, data, np.zeros(16))["reward"] == 0
    assert r.incoming_score(weights, data, np.zeros((16, 25)))["reward"] == 0
    assert np.max(r.parse_readout('{"edits":[{"unit":0,"delta":2}]}')) == 2
    vector = np.r_[weights["W2"][0], weights["b2"][0]]
    delta = np.zeros((16, 25), dtype=np.float32)
    delta[0] = vector * .75
    assert r.incoming_score(weights, data, delta)["valid"]
    delta[0] = vector * .751
    assert not r.incoming_score(weights, data, delta)["valid"]
    delta[:] = 0; delta[:3, 0] = .001
    assert not r.incoming_score(weights, data, delta)["valid"]


def test_packaging_excludes_private_data_and_preserves_resources(tmp_path):
    manifest = g.generate(tmp_path / "tasks")
    assert manifest["n_tasks"] == 10
    for record in manifest["records"]:
        task = tmp_path / "tasks" / record["name"]
        public = json.loads((task / "environment/weights.json").read_text())
        assert set(public) == {"canary", "W1", "b1", "W2", "b2", "w", "b"}
        private = json.loads((task / "tests/item.json").read_text())
        calibration = json.loads((task / "environment/calibration.json").read_text())["regimes"]
        for regime in r.REGIMES:
            hidden = {tuple(row) for row in private["evaluation"][regime]["x"]}
            assert not hidden.intersection(map(tuple, calibration[regime]["x"]))
        toml = (task / "task.toml").read_text()
        assert 'environment_mode = "separate"' in toml
        assert 'cpus = 2' in toml and 'memory_mb = 4096' in toml
        assert 'artifacts = ["/app/answer.json"]' in toml
        assert 'python3 -I -B' in (task / "tests/test.sh").read_text()
        assert 'OPENBLAS_NUM_THREADS=1' in (task / "environment/Dockerfile").read_text()
        assert not any('torch' in path.read_text().lower() for path in (task / "environment").glob('*.py'))
