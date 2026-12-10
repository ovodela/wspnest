"""Final declared balanced Powell control, with public-only candidate selection."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np

import audit_greedy_powell as replay
import prototype as p
import sequence_data

IMAGE = 'sha256:acd1106643d12588feb37b202009ca3cf2fc4f0af894d7fbed04a7e0a67ebaab'


def public_batches(seed, n):
    return {f'{"target" if part == "target" else "guard_" + part}_{length}':
            sequence_data.sample(seed + 100 * length + j, n, length, part)
            for length in (24, 28) for j, part in enumerate(("target", "never", "reconverged"))}


def run_case(item, initial_answer, work, worker, helper, timeout):
    index, seed = item['index'], item['training_seed']
    case = work / f'case-{index:04d}'
    case.mkdir(parents=True, exist_ok=False)
    (case / 'worker.py').write_bytes(worker)
    (case / 'model.py').write_text(helper)
    public = {'canary': p.CANARY, 'weights': item['weights'],
              **{key: item['contract'][key] for key in ('initial_state', 'original_transitions', 'desired_transitions')}}
    (case / 'public.json').write_text(json.dumps(public, separators=(',', ':')))
    (case / 'initial_answer.json').write_text(json.dumps(initial_answer))
    fit = public_batches(seed + 2200000, 256)
    (case / 'fit.json').write_text(json.dumps({'canary': p.CANARY, 'partitions': {k: v.tolist() for k, v in fit.items()}}, separators=(',', ':')))
    name = f'wsp-balanced-powell-{os.getpid()}-{index}'
    command = ['docker', 'run', '--rm', '--name', name, '--network', 'none',
               '--cpus', '2', '--memory', '4g', '--pids-limit', '256',
               '--env', 'OPENBLAS_NUM_THREADS=1', '--env', 'OMP_NUM_THREADS=1',
               '--env', 'MKL_NUM_THREADS=1', '--env', 'NUMEXPR_NUM_THREADS=1',
               '--mount', f'type=bind,src={case.resolve()},dst=/app', IMAGE,
               'python', '/app/worker.py']
    started = time.monotonic()
    with (case / 'worker.log').open('w') as log:
        try:
            process = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=timeout)
            code = process.returncode
        except subprocess.TimeoutExpired:
            subprocess.run(['docker', 'kill', name], capture_output=True, check=False)
            code = None
    row = {'index': index, 'seconds': time.monotonic() - started, 'exit_code': code,
           'public_input_sha256': hashlib.sha256((case / 'public.json').read_bytes()).hexdigest(),
           'fit_sha256': hashlib.sha256((case / 'fit.json').read_bytes()).hexdigest(),
           'log_sha256': hashlib.sha256((case / 'worker.log').read_bytes()).hexdigest()}
    if code != 0 or not (case / 'refined_answer.json').exists():
        return {**row, 'complete': False, 'reward': None}
    root = Path(__file__).parent
    parser = replay.module(root / 'harbor/score.py', f'balanced_patch_parser_{index}')
    refined_text = (case / 'refined_answer.json').read_text()
    candidates = {
        'original': parser.patch_from_text(json.dumps(initial_answer), 16, 16, 1.5),
        'refined': parser.patch_from_text(refined_text, 16, 16, 1.5),
        'zero': np.zeros((16, 16), dtype=np.float32),
    }
    weights = {key: np.asarray(value, dtype=np.float32) for key, value in item['weights'].items()}
    validation = public_batches(seed + 2300000, 1024)
    selections = {name: p.evaluate(weights, delta, validation) for name, delta in candidates.items()}
    valid = [name for name in candidates if max(selections[name]['guard_drops'].values()) <= .025]
    selected = max(valid, key=lambda name: selections[name]['reward'])
    # The selected name is fixed before accessing or evaluating hidden sequences.
    evaluation = {key: np.asarray(value) for key, value in item['evaluation'].items()}
    evaluations = {name: p.evaluate(weights, delta, evaluation) for name, delta in candidates.items()}
    row.update(complete=True, reward=evaluations[selected]['reward'], selected=selected,
               optimization=json.loads((case / 'optimization.json').read_text()),
               initial_answer=initial_answer, refined_answer=json.loads(refined_text),
               public_selection=selections, evaluation=evaluations)
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--fixtures', type=Path, required=True)
    parser.add_argument('--replay', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--timeout', type=int, default=1800)
    args = parser.parse_args()
    root = Path(__file__).parent
    initial = json.loads(args.replay.read_text())
    assert initial['complete'] and initial['n_completed'] == 5
    answers = {row['index']: row['answer'] for row in initial['rows']}
    with gzip.open(args.fixtures, 'rt') as stream:
        items = [json.loads(line) for line in stream]
    worker_path = root / 'audit_balanced_powell_worker.py'
    worker = worker_path.read_bytes()
    helper = replay.module(root / 'harbor/generate.py', 'balanced_public_generator').PUBLIC_MODEL
    args.work.mkdir(parents=True, exist_ok=True)
    rows = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run_case, item, answers[item['index']], args.work, worker, helper, args.timeout) for item in items]
        for future in as_completed(futures):
            row = future.result()
            rows.append(row)
            print(json.dumps({key: row.get(key) for key in ('index', 'complete', 'selected', 'reward', 'seconds')}), flush=True)
            complete = len(rows) == len(items) and all(row['complete'] for row in rows)
            dependencies = (Path(__file__), worker_path, Path(replay.__file__), Path(p.__file__),
                            Path(sequence_data.__file__), root / 'harbor/score.py', root / 'harbor/generate.py')
            report = {'canary': p.CANARY, 'status': 'development-only final declared balanced fixed-support Powell control',
                      'complete': complete, 'n_expected': len(items), 'n_completed': sum(row['complete'] for row in rows),
                      'mean': float(np.mean([row['reward'] for row in rows])) if complete else None,
                      'public_fit': {'lengths': [24, 28], 'n_per_partition': 256, 'seed_offset': 2200000,
                                     'target_weight': 1, 'guard_weight': 4, 'per_step_margin': 2},
                      'public_selection': {'lengths': [24, 28], 'n_per_partition': 1024, 'seed_offset': 2300000,
                                           'guard_margin': .025, 'candidates': ['original', 'refined', 'zero'],
                                           'rule': 'highest public target reward passing all guards; earlier-listed tie winner'},
                      'optimizer': {'method': 'Powell', 'maxfev': 4000, 'xtol': 1e-3, 'ftol': 1e-7,
                                    'support': 'fixed coordinates of faithful final solver patch', 'gradient_used': False},
                      'resources': {'docker_image_id': IMAGE, 'cpu_limit': 2, 'memory_bytes': 4 * 1024 ** 3,
                                    'blas_threads': 1, 'network': 'none', 'workers': args.workers,
                                    'timeout_seconds_per_network': args.timeout, 'numpy': '2.4.6', 'scipy': '1.18.1'},
                      'source_sha256': {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in dependencies},
                      'fixtures_sha256': hashlib.sha256(args.fixtures.read_bytes()).hexdigest(),
                      'faithful_replay_sha256': hashlib.sha256(args.replay.read_bytes()).hexdigest(),
                      'infrastructure_note': 'An earlier startup-only attempt on all five cases failed because Harbor had removed the temporary image; no optimizer ran. This runtime has identical pinned NumPy/SciPy versions.',
                      'rows': sorted(rows, key=lambda row: row['index'])}
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
