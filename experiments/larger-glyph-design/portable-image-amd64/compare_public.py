"""Cross-architecture public-only numerical comparison; no hidden templates."""
from __future__ import annotations
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import numpy as np

UTILITY_SHA = '52547f2d3ff7b94747a75ff4b3b14cada94775a19da6551128c2af0b1488bc16'
RTOL = 1e-5
ATOL = 1e-4


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--public', type=Path, default=Path('/opt/public'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--reference', type=Path)
    args = parser.parse_args()
    source = Path('/opt/portable/public_model.py')
    assert hashlib.sha256(source.read_bytes()).hexdigest() == UTILITY_SHA
    spec = importlib.util.spec_from_file_location('public_ocr', source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    rng = np.random.default_rng(20261211)
    shapes = [('W_conv1', (48, 11, 7)), ('b_conv1', (48,)), ('W_conv2', (48, 3, 48)),
              ('b_conv2', (48,)), ('W_ctc', (48, 13)), ('b_ctc', (13,))]
    weights = {name: rng.normal(0, .05, shape).astype(np.float32) for name, shape in shapes}
    arrays = {'synthetic': module.forward_ocr(weights, rng.random((2, 11, 60), dtype=np.float32))}
    for index in range(4):
        case = args.public / f'case-{index:02}'
        with np.load(case / 'model.npz', allow_pickle=False) as payload:
            weights = dict(payload)
        images = np.load(case / 'standard.npy', allow_pickle=False)
        arrays[f'case-{index:02}'] = module.forward_ocr(weights, images)
    assert all(np.isfinite(value).all() for value in arrays.values())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **arrays)
    rows = []
    expected = dict(np.load(args.reference, allow_pickle=False)) if args.reference else None
    for name, value in arrays.items():
        row = {'name': name, 'shape': list(value.shape), 'logits_sha256': hashlib.sha256(value.tobytes()).hexdigest(),
               'predictions_sha256': hashlib.sha256(value.argmax(-1).tobytes()).hexdigest()}
        if expected is not None:
            reference = expected[name]
            delta = np.abs(value.astype(np.float64) - reference.astype(np.float64))
            row.update({'exact_logits': bool(np.array_equal(value, reference)),
                        'max_absolute_error': float(delta.max()), 'mean_absolute_error': float(delta.mean()),
                        'tolerant_logits_pass': bool(np.allclose(value, reference, rtol=RTOL, atol=ATOL)),
                        'exact_argmax_predictions': bool(np.array_equal(value.argmax(-1), reference.argmax(-1))),
                        'changed_argmax_positions': int(np.count_nonzero(value.argmax(-1) != reference.argmax(-1)))})
        rows.append(row)
    passed = expected is None or all(row['tolerant_logits_pass'] and row['exact_argmax_predictions'] for row in rows)
    result = {'status': 'pass' if passed else 'numerical_difference', 'utility_sha256': UTILITY_SHA,
              'tolerances_declared_before_comparison': {'rtol': RTOL, 'atol': ATOL}, 'rows': rows,
              'numpy': np.__version__, 'reference': str(args.reference) if args.reference else None,
              'output_sha256': hashlib.sha256(args.out.read_bytes()).hexdigest()}
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if passed else 1)


if __name__ == '__main__':
    main()
