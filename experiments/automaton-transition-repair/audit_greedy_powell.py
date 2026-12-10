"""Replay the frozen model-generated public solver, from scratch, in Docker."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import gzip
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np

import prototype as core

SOLVER_SHA256 = "11dc5ae7049d28f982a95453b68444b63b6dcf8269264dfc93ec09de75223b41"
IMAGE = "sha256:88ec8c68e2ce95ece6fe25f0159fc7f2f0d65b0fb56dbb4d42b6d0ce38fa694d"


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def replay(item, work, solver, helper, timeout):
    index = item["index"]
    case = work / f"case-{index:04d}"
    case.mkdir(parents=True, exist_ok=False)
    (case / "solver.py").write_bytes(solver)
    (case / "model.py").write_text(helper)
    public = {"canary": core.CANARY, "weights": item["weights"],
              **{key: item["contract"][key] for key in
                 ("initial_state", "original_transitions", "desired_transitions")}}
    (case / "public.json").write_text(json.dumps(public, separators=(",", ":")))
    name = f"wsp-greedy-audit-{os.getpid()}-{index}"
    command = ["docker", "run", "--rm", "--name", name, "--network", "none",
               "--cpus", "2", "--memory", "4g", "--pids-limit", "256",
               "--env", "OPENBLAS_NUM_THREADS=1", "--env", "OMP_NUM_THREADS=1",
               "--env", "MKL_NUM_THREADS=1", "--env", "NUMEXPR_NUM_THREADS=1",
               "--mount", f"type=bind,src={case.resolve()},dst=/app",
               IMAGE, "python", "/app/solver.py"]
    started = time.monotonic()
    timed_out = False
    with (case / "solver.log").open("w") as log:
        try:
            process = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=timeout)
            exit_code = process.returncode
        except subprocess.TimeoutExpired:
            timed_out = True
            subprocess.run(["docker", "kill", name], capture_output=True, check=False)
            exit_code = None
    result = {"index": index, "seconds": time.monotonic() - started,
              "exit_code": exit_code, "timed_out": timed_out,
              "public_input_sha256": hashlib.sha256((case / "public.json").read_bytes()).hexdigest(),
              "solver_log_sha256": hashlib.sha256((case / "solver.log").read_bytes()).hexdigest()}
    if exit_code != 0 or timed_out or not (case / "answer2.json").exists():
        result.update(complete=False, reward=None)
        return result
    text = (case / "answer2.json").read_text()
    parser = module(Path(__file__).parent / "harbor/score.py", f"patch_parser_{index}")
    delta = parser.patch_from_text(text, 16, 16, 1.5)
    weights = {key: np.asarray(value, dtype=np.float32) for key, value in item["weights"].items()}
    evaluation = {key: np.asarray(value, dtype=np.int64) for key, value in item["evaluation"].items()}
    # No evaluation data entered the solver container; only this final patch is graded.
    scored = core.evaluate(weights, delta, evaluation)
    training = {tuple(row) for row in np.random.default_rng(5).integers(0, 2, (300, 32)).tolist()}
    overlaps = {key: sum(tuple(row) in training for row in values.tolist())
                for key, values in evaluation.items() if values.shape[1] == 32}
    result.update(complete=True, reward=scored["reward"], score=scored,
                  answer=json.loads(text), answer_sha256=hashlib.sha256(text.encode()).hexdigest(),
                  actual_training_evaluation_string_overlap=overlaps)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fixtures", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--timeout", type=int, default=1800)
    args = parser.parse_args()
    root = Path(__file__).parent
    solver_path = root / "audit_frozen_greedy_powell.py"
    solver = solver_path.read_bytes()
    assert hashlib.sha256(solver).hexdigest() == SOLVER_SHA256
    generator = module(root / "harbor/generate.py", "public_generator")
    with gzip.open(args.fixtures, "rt") as stream:
        items = [json.loads(line) for line in stream]
    args.work.mkdir(parents=True, exist_ok=True)
    rows = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(replay, item, args.work, solver, generator.PUBLIC_MODEL, args.timeout)
                   for item in items]
        for future in as_completed(futures):
            row = future.result()
            rows.append(row)
            print(json.dumps({key: row[key] for key in ("index", "complete", "reward", "seconds")}), flush=True)
            complete = len(rows) == len(items) and all(r["complete"] for r in rows)
            report = {"canary": core.CANARY, "status": "development-only frozen public solver replay",
                      "n_expected": len(items), "n_completed": sum(r["complete"] for r in rows),
                      "complete": complete, "mean": float(np.mean([r["reward"] for r in rows])) if complete else None,
                      "selection": "exact final answer2.json; no intermediate or hidden-guided selection",
                      "public_training": {"seed": 5, "n": 300, "length": 32,
                                          "labels": "desired DFA states computed from public transition tables"},
                      "resources": {"docker_image_id": IMAGE, "cpu_limit": 2, "memory_bytes": 4 * 1024 ** 3,
                                    "blas_threads": 1, "network": "none", "workers": args.workers,
                                    "timeout_seconds_per_network": args.timeout,
                                    "numpy": "2.4.6", "scipy": "1.18.1"},
                      "source_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                                        for path in (Path(__file__), solver_path, Path(core.__file__), root / "harbor/score.py", root / "harbor/generate.py")},
                      "fixtures_sha256": hashlib.sha256(args.fixtures.read_bytes()).hexdigest(),
                      "rows": sorted(rows, key=lambda row: row["index"])}
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
