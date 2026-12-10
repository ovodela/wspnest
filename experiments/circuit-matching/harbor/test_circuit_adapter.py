import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("payload", [
    "[]", "null", '{"matches":null}', '{"matches":[],"other":1}',
    '{"matches":[],"matches":[]}', '{"matches":[{"source_unit":true,"target_unit":0}]}',
    '{"matches":[{"source_unit":0.0,"target_unit":0}]}',
])
def test_invalid_schema(payload):
    scorer = load("circuit_score_parser", HERE / "score.py")
    with pytest.raises(ValueError):
        scorer.parse_answer(payload, [0], 22)


def test_reference_and_duplicate_rejection():
    scorer = load("circuit_score_bounds", HERE / "score.py")
    assert scorer.parse_answer('{"matches":[{"source_unit":4,"target_unit":18}]}', [4], 22) == {4: 18}
    with pytest.raises(ValueError):
        scorer.parse_answer('{"matches":[{"source_unit":4,"target_unit":18},{"source_unit":4,"target_unit":19}]}', [4, 5], 22)


@pytest.mark.parametrize("target", [True, 0.0, -1, 22, 10**400, "1", None])
def test_target_requires_bounded_integer(target):
    scorer = load("circuit_target_bounds", HERE / "score.py")
    with pytest.raises(ValueError):
        scorer.parse_answer(json.dumps({"matches": [{"source_unit": 0, "target_unit": target}]}), [0], 22)


@pytest.mark.parametrize("payload", [None, b' ' * 8193, b'[' * 2000 + b']' * 2000, b'\xff',
    b'{"matches":[{"source_unit":0,"target_unit":' + b'9' * 400 + b'}]}'])
def test_malformed_answers_write_zero(tmp_path, payload):
    scorer = load("circuit_zero_output", HERE / "score.py")
    private = tmp_path / "item.json"
    private.write_text(json.dumps({"source_units": [0], "target_weights": {"b1": [0] * 22}}))
    answer = tmp_path / "answer.json"
    if payload is not None:
        answer.write_bytes(payload)
    output = tmp_path / "verifier"
    result = scorer.score(answer, private, output)
    assert result["valid"] is False and float((output / "reward.txt").read_text()) == 0


def test_all_frozen_similarity_scores_and_pair_weighting():
    generator = load("circuit_fixture_read", HERE / "generate.py")
    core = load("circuit_exact_core", HERE / "core.py")
    items, summary, _ = generator.load_items(HERE.parent / "dev/dev.jsonl.gz")
    rewards = []
    for item in items:
        source = {k: np.asarray(v, dtype=np.float32) for k, v in item["source_weights"].items()}
        target = {k: np.asarray(v, dtype=np.float32) for k, v in item["target_weights"].items()}
        x = np.asarray(item["evaluation"]["x"], dtype=np.float32)
        similarity = core.causal_jaccard(core.signatures(source, x), core.signatures(target, x))
        accepted_public_search = []
        for row in item["report"]["rows"]:
            observed = similarity[row["source_unit"]]
            np.testing.assert_array_equal(observed, row["evaluation_jaccard"])
            accepted = np.flatnonzero(observed >= observed.max() - 0.01).tolist()
            assert accepted == row["accepted_target_units"]
            accepted_public_search.append(row["methods"]["public_causal_search"]["unit"] in accepted)
        rewards.append(np.mean(accepted_public_search))
    assert float(np.mean(rewards)) == summary["summary"]["public_causal_search"]["top1_mean_equal_pair_weight"]


def test_generated_task_contract_and_public_allowlist(tmp_path):
    generator = load("circuit_generate", HERE / "generate.py")
    source = HERE.parent / "dev/dev.jsonl.gz"
    generator.generate(source, tmp_path / "tasks")
    tasks = sorted((tmp_path / "tasks").iterdir())
    assert len(tasks) == 8
    for task in tasks:
        config = (task / "task.toml").read_text()
        assert 'environment_mode = "separate"' in config and "cpus = 2" in config and "memory_mb = 4096" in config
        public = json.loads((task / "environment/public.json").read_text())
        assert set(public) == generator.PUBLIC_FIELDS
        private = json.loads((task / "tests/item.json").read_text())
        assert "evaluation_x" in private and "accepted_target_units" not in json.dumps(public)
    # Scoring must not trust agent-writable weights, helper code, or public data.
    items, _, _ = generator.load_items(source)
    task = tasks[0]
    (task / "environment/public.json").write_text('{"tampered":true}')
    (task / "environment/model.py").write_text('raise RuntimeError("untrusted helper")')
    answer = tmp_path / "answer.json"
    answer.write_text(json.dumps(generator.reference_answer(items[0])))
    output = tmp_path / "verifier"
    subprocess.run([sys.executable, "-I", str(task / "tests/score.py"), str(answer),
                    str(task / "tests/item.json"), str(output)], check=True)
    assert float((output / "reward.txt").read_text()) == 1.0
