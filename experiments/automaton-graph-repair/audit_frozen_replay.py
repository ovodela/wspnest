"""Exact public-solver replay, gated on all predeclared feasibility checks."""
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

import graph_runtime as runtime

IMAGE = 'sha256:acd1106643d12588feb37b202009ca3cf2fc4f0af894d7fbed04a7e0a67ebaab'
PRIOR = Path(__file__).parent.parent / 'automaton-transition-repair'


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_eligible_development(fixtures, summary_path):
    summary = json.loads(summary_path.read_text())
    if not summary.get('base_gate_pass') or not summary.get('reference_gate_pass'):
        raise ValueError('Replay prohibited: every predeclared base/reference feasibility gate must pass')
    if hashlib.sha256(fixtures.read_bytes()).hexdigest() != summary['data_sha256']:
        raise ValueError('Fixture digest does not match the completed development summary')
    protocol_digest = hashlib.sha256(Path(runtime.__file__).with_name('protocol.json').read_bytes()).hexdigest()
    if protocol_digest != summary['protocol_sha256']:
        raise ValueError('The declared protocol changed after generation')
    with gzip.open(fixtures, 'rt') as stream:
        items = [json.loads(line) for line in stream]
    seeds = runtime.PROTOCOL['development_seeds']
    counts = runtime.PROTOCOL['state_counts']
    if len(items) != len(seeds) or summary['n'] != len(seeds):
        raise ValueError('Every predeclared development seed must be present')
    for index, (item, seed, states) in enumerate(zip(items, seeds, counts, strict=True)):
        if item['index'] != index or item['training_seed'] != seed or item['state_count'] != states or item['error'] is not None:
            raise ValueError('Development cases are incomplete, replaced, reordered, or failed')
    return items, summary


def replay_case(item, work, solver, helper, timeout):
    case = work / f"case-{item['index']:04d}"
    case.mkdir(parents=True, exist_ok=False)
    (case / 'solver.py').write_bytes(solver)
    (case / 'model.py').write_text(helper)
    graph = item['graph']
    public = {'canary': runtime.PROTOCOL['canary'], 'weights': item['weights'],
              **{key: graph[key] for key in ('initial_state', 'original_transitions', 'desired_transitions')}}
    (case / 'public.json').write_text(json.dumps(public, separators=(',', ':')))
    name = f"wsp-graph-audit-{os.getpid()}-{item['index']}"
    command = ['docker', 'run', '--rm', '--name', name, '--network', 'none',
               '--cpus', '2', '--memory', '4g', '--pids-limit', '256',
               '--env', 'OPENBLAS_NUM_THREADS=1', '--env', 'OMP_NUM_THREADS=1',
               '--env', 'MKL_NUM_THREADS=1', '--env', 'NUMEXPR_NUM_THREADS=1',
               '--mount', f'type=bind,src={case.resolve()},dst=/app', IMAGE,
               'python', '/app/solver.py']
    started = time.monotonic()
    with (case / 'solver.log').open('w') as stream:
        try:
            exit_code = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, timeout=timeout).returncode
        except subprocess.TimeoutExpired:
            subprocess.run(['docker', 'kill', name], capture_output=True, check=False)
            exit_code = None
    row = {'index': item['index'], 'training_seed': item['training_seed'], 'state_count': item['state_count'],
           'seconds': time.monotonic() - started, 'exit_code': exit_code,
           'public_input_sha256': hashlib.sha256((case / 'public.json').read_bytes()).hexdigest(),
           'log_sha256': hashlib.sha256((case / 'solver.log').read_bytes()).hexdigest()}
    if exit_code != 0 or not (case / 'answer2.json').exists():
        return {**row, 'complete': False, 'reward': None}
    patch_parser = load_module(PRIOR / 'harbor/score.py', f"graph_patch_parser_{item['index']}")
    text = (case / 'answer2.json').read_text()
    delta = patch_parser.patch_from_text(text, runtime.PROTOCOL['hidden_size'],
                                        runtime.PROTOCOL['max_changed_entries'], runtime.PROTOCOL['max_absolute_delta'])
    weights = {key: np.asarray(value, dtype=np.float32) for key, value in item['weights'].items()}
    evaluation = {key: np.asarray(value, dtype=np.int64) for key, value in item['evaluation'].items()}
    score = runtime.evaluate(weights, graph, delta, evaluation)
    training = {tuple(row) for row in np.random.default_rng(5).integers(0, 2, (300, 32)).tolist()}
    overlap = {key: sum(tuple(row) in training for row in symbols.tolist())
               for key, symbols in evaluation.items() if symbols.shape[1] == 32}
    return {**row, 'complete': True, 'reward': score['reward'], 'score': score,
            'answer': json.loads(text), 'answer_sha256': hashlib.sha256(text.encode()).hexdigest(),
            'actual_training_evaluation_string_overlap': overlap}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--fixtures', type=Path, required=True)
    parser.add_argument('--summary', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--timeout', type=int, default=1800)
    args = parser.parse_args()
    items, summary = load_eligible_development(args.fixtures, args.summary)
    if args.out.exists():
        raise FileExistsError('Preserve existing outcomes; choose a new output path')
    solver_path = PRIOR / 'audit_frozen_greedy_powell.py'
    solver = solver_path.read_bytes()
    if hashlib.sha256(solver).hexdigest() != runtime.PROTOCOL['strong_control']['source_sha256']:
        raise ValueError('The frozen public optimizer changed')
    generator = load_module(PRIOR / 'harbor/generate.py', 'graph_public_generator')
    args.work.mkdir(parents=True, exist_ok=True)
    rows = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(replay_case, item, args.work, solver, generator.PUBLIC_MODEL, args.timeout) for item in items]
        for future in as_completed(futures):
            row = future.result()
            rows.append(row)
            print(json.dumps({key: row[key] for key in ('index', 'state_count', 'complete', 'reward', 'seconds')}), flush=True)
            complete = len(rows) == len(items) and all(row['complete'] for row in rows)
            mean = float(np.mean([row['reward'] for row in rows])) if complete else None
            gap = summary['mean_reference_reward_all_seeds'] - mean if complete else None
            gate = runtime.PROTOCOL['development_gate']
            passed = complete and mean < gate['strong_control_max_mean_reward_exclusive'] and gap >= gate['minimum_reference_minus_control_mean']
            sources = {'audit_frozen_replay.py': Path(__file__), 'graph_runtime.py': Path(runtime.__file__),
                       'prior/audit_frozen_greedy_powell.py': solver_path,
                       'prior/harbor/generate.py': PRIOR / 'harbor/generate.py',
                       'prior/harbor/score.py': PRIOR / 'harbor/score.py'}
            report = {'canary': runtime.PROTOCOL['canary'], 'status': 'predeclared graph-development exact frozen solver replay',
                      'complete': complete, 'n_expected': len(items), 'n_completed': sum(row['complete'] for row in rows),
                      'mean': mean, 'reference_minus_control_mean': gap,
                      'control_gate': ('pass' if passed else 'fail') if complete else 'inconclusive',
                      'selection': 'final answer2.json only; no optimizer modification or hidden-guided selection',
                      'adaptation': 'public helper receives per-case four/five-state graph tables; final grading uses graph_runtime.evaluate',
                      'resources': {'docker_image_id': IMAGE, 'cpu_limit': 2, 'memory_bytes': 4 * 1024 ** 3,
                                    'blas_threads': 1, 'network': 'none', 'workers': args.workers,
                                    'timeout_seconds_per_network': args.timeout, 'numpy': '2.4.6', 'scipy': '1.18.1'},
                      'source_sha256': {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in sources.items()},
                      'fixtures_sha256': hashlib.sha256(args.fixtures.read_bytes()).hexdigest(),
                      'development_summary_sha256': hashlib.sha256(args.summary.read_bytes()).hexdigest(),
                      'protocol_sha256': summary['protocol_sha256'], 'rows': sorted(rows, key=lambda row: row['index'])}
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
