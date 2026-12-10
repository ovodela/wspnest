import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tomllib

import pytest

TASK = Path(__file__).resolve().parents[1] / "tasks" / "recurrent-memory-localize"


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def generator():
    return load_module("rmem_generate_test", TASK / "generate.py")


@pytest.fixture
def scorer():
    return load_module("rmem_score_test", TASK / "verifier" / "score.py")


@pytest.fixture
def frozen_fixture(tmp_path, generator, monkeypatch):
    root = tmp_path / "recipe"
    (root / "data").mkdir(parents=True)
    shutil.copytree(TASK / "lib", root / "lib", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(TASK / "verifier", root / "verifier", ignore=shutil.ignore_patterns("__pycache__"))
    weights = {
        "W_ih": [[int(i == j) for j in range(9)] for i in range(4)],
        "W_hh": [[0] * 4 for _ in range(4)], "b_h": [0] * 4,
        "W_out": [[int(i == j) for j in range(4)] for i in range(4)], "b_out": [0] * 4,
    }
    x_memory = [[[int(i == j) for j in range(9)]] for i in range(4)]
    x_guard = [[[0] * 9] for _ in range(4)]
    item = {
        "id": "hidden-fixture-id", "canary": generator.CANARY,
        "weights": weights, "calibration": x_guard,
        "specification": "Synthetic regression fixture with four classes and two guard behaviors.",
        "budget_k": 2, "guard_tolerance": 0.05,
        "eval_data": {"x_memory": x_memory, "y_memory": [0, 1, 2, 3],
                      "x_reactive": x_guard, "y_reactive": [0] * 4,
                      "x_secondary": x_guard, "y_secondary": [0] * 4},
        "reference": {"units": [1, 2], "reward": 2 / 3},
        "training": {"seed": 91370041},
    }
    dataset = root / "data" / "test.jsonl"
    dataset.write_text(json.dumps(item) + "\n")
    (root / "data" / "manifest.json").write_text(json.dumps({
        "canary": generator.CANARY,
        "files": {"test.jsonl": {"sha256": hashlib.sha256(dataset.read_bytes()).hexdigest(), "count": 1}},
    }))
    monkeypatch.setattr(generator, "HERE", root)
    return root, item


@pytest.mark.parametrize("answer", [
    "", "[]", "null", '{"units":null}', '{"units":"1"}', '{"units":[true]}',
    '{"units":[1.0]}', '{"units":[NaN]}', '{"units":[Infinity]}', '{"units":[-1]}',
    '{"units":[4]}', '{"units":[1,1]}', '{"units":[0,1,2]}', '{"units":[],"extra":1}',
    '{"units":[],"units":[1]}', '```json\n{"units":[]}\n```',
])
def test_submission_rejects_ambiguous_or_invalid_indices(scorer, answer):
    with pytest.raises(ValueError):
        scorer.parse_submission(answer, hidden_size=4, budget=2)


def test_submission_accepts_exact_valid_schema(scorer):
    assert scorer.parse_submission('{"units": [2, 1]}', 4, 2) == [2, 1]
    assert scorer.parse_submission('{"units": []}', 4, 2) == []


def test_generation_keeps_hidden_state_out_of_public_artifacts(generator, frozen_fixture, tmp_path):
    _, item = frozen_fixture
    out = tmp_path / "generated"
    assert generator.generate(out) == 1
    task = out / "rmem-0000"
    config = tomllib.loads((task / "task.toml").read_text())
    assert config["verifier"]["environment_mode"] == "separate"
    assert config["artifacts"] == ["/app/answer.txt"]
    assert config["environment"]["allow_internet"] is False
    public = json.loads((task / "environment" / "public.json").read_text())
    assert public["weights"] == item["weights"]
    assert set(public) == {"weights", "calibration", "specification", "budget_k", "guard_tolerance", "canary"}
    visible = (task / "instruction.md").read_text() + json.dumps(public)
    for secret in ("hidden-fixture-id", "91370041", '"reference"', '"eval_data"'):
        assert secret not in visible
    for name in ("test.sh", "score.py", "item.json"):
        assert generator.CANARY in (task / "tests" / name).read_text()
    with pytest.raises(FileExistsError):
        generator.generate(out)


def test_frozen_dataset_is_checked_before_generation(generator, frozen_fixture, tmp_path):
    root, _ = frozen_fixture
    with (root / "data" / "test.jsonl").open("a") as stream:
        stream.write("\n")
    with pytest.raises(ValueError, match="checksum"):
        generator.generate(tmp_path / "generated")


def test_standalone_verifier_uses_trusted_weights(generator, frozen_fixture, tmp_path):
    pytest.importorskip("numpy")
    generator.generate(tmp_path / "generated")
    task = tmp_path / "generated" / "rmem-0000"
    (task / "environment" / "public.json").write_text('{"weights": "tampered"}')
    answer = tmp_path / "answer.txt"
    for index, (payload, expected) in enumerate([
        ('{"units":[1,2]}', 2 / 3), ('{"units":[]}', 0.0),
        ('{"units":[true]}', 0.0), (" " * 4097, 0.0),
        ("[" * 1500 + "0" + "]" * 1500, 0.0), (None, 0.0),
    ]):
        if payload is None:
            answer.unlink(missing_ok=True)
        else:
            answer.write_text(payload)
        output = tmp_path / f"score-{index}"
        subprocess.run([
            sys.executable, "-I", str(task / "tests" / "score.py"), str(answer),
            str(task / "tests" / "item.json"), str(output),
        ], check=True)
        assert float((output / "reward.txt").read_text()) == pytest.approx(expected, abs=1e-9)


def test_harbor_result_audit_rejects_missing_failed_or_shared_trials(tmp_path):
    check = load_module("rmem_check_test", TASK / "selfcheck.py")
    trial = tmp_path / "rmem-0000__trial"
    trial.mkdir()
    result = {"task_name": "rmem-0000", "verifier_environment_mode": "separate",
              "verifier_result": {"rewards": {"reward": 0.5}}, "exception_info": None}
    path = trial / "result.json"
    path.write_text(json.dumps(result))
    rewards, errors = check.read_harbor_pass(tmp_path, {"rmem-0000": 0.5})
    assert rewards == {"rmem-0000": 0.5} and not errors
    _, errors = check.read_harbor_pass(tmp_path, {"rmem-0000": 0.5, "rmem-0001": 0.5})
    assert any("missing" in error for error in errors)
    result.update(exception_info={"exception_type": "Example"}, verifier_environment_mode="shared")
    path.write_text(json.dumps(result))
    _, errors = check.read_harbor_pass(tmp_path, {"rmem-0000": 0.5})
    assert any("exception" in error for error in errors)
    assert any("not separate" in error for error in errors)
