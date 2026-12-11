"""Independent NumPy replay of the fixed selective-deletion engineering cohort."""
from pathlib import Path
import hashlib
import json
import numpy as np


def sample(seed, n):
    rng = np.random.default_rng(seed)
    b = rng.integers(0, 2, (n, 8))
    x = (2 * b - 1 + rng.normal(0, .04, (n, 8))).astype(np.float32)
    y = np.empty((n, 3), bool)
    y[:, 0] = b[:, 0] != b[:, 1]
    y[:, 1] = b[:, 2] != b[:, 3]
    y[:, 2] = np.count_nonzero(b[:, 4:], axis=1) >= 3
    return x, y


def forward(w, x, removed):
    mask = np.ones(128)
    assert len(set(removed)) == len(removed) <= 12
    assert all(isinstance(i, int) and 0 <= i < 128 for i in removed)
    mask[removed] = 0
    h = np.tanh(x.astype(np.float64) @ w['l1.weight'].T + w['l1.bias']) * mask[:64]
    h = np.tanh(h @ w['l2.weight'].T + w['l2.bias']) * mask[64:]
    return (h @ w['l3.weight'].T + w['l3.bias']) >= 0


def check(w, batch, removed, expected):
    x, y = batch
    before = np.mean(forward(w, x, []) != y, axis=0)
    after = np.mean(forward(w, x, removed) != y, axis=0)
    delta = after - before
    guard = bool(np.max(delta[1:]) <= .02)
    raw = float(np.clip(2 * delta[0], 0, 1))
    assert before.tolist() == expected['base_error']
    assert after.tolist() == expected['edited_error']
    assert delta[1:].tolist() == expected['preservation_drop']
    assert raw == expected['raw_reward']
    assert guard == expected['guard']
    assert (raw if guard else 0.) == expected['reward']


def main():
    root = Path(__file__).parent
    out = root / 'dev'
    protocol = json.loads((root / 'protocol.json').read_text())
    manifest = json.loads((out / 'manifest.json').read_text())
    h = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    assert h(root / 'prototype.py') == manifest['source_sha256']
    assert h(root / 'protocol.json') == manifest['protocol_sha256']
    checks, rows = 0, []
    for seed in protocol['seeds']:
        with np.load(out / f'model-{seed}.npz', allow_pickle=False) as z:
            assert set(z.files) == {f'l{i}.{name}' for i in [1, 2, 3] for name in ['weight', 'bias']}
            weights = {k: z[k].astype(np.float64) for k in z.files}
        row = json.loads((out / f'case-{seed}.json').read_text())
        batch = sample(seed + 6000, 16384)
        with np.load(out / f'confirmation-{seed}.npz', allow_pickle=False) as z:
            assert np.array_equal(batch[0], z['x']) and np.array_equal(batch[1], z['y'])
        check(weights, batch, [], row['base'])
        checks += 1
        for name in ['reference', 'public_control']:
            record = row['methods'][name]
            check(weights, batch, record['removed'], record['confirmation'])
            checks += 1
            selection = sample(seed + protocol[name]['selection_seed_offset'], 4096)
            assert hashlib.sha256(selection[0].tobytes()).hexdigest() == record['fit']['selection_input_sha256']
            check(weights, selection, record['removed'], record['fit']['selection'])
            checks += 1
            for candidate in record['fit']['candidates']:
                check(weights, selection, candidate['removed'], candidate['selection'])
                checks += 1
            for i, fresh in enumerate(record['fresh_batches']):
                fresh_batch = sample(seed + 7000 + i, 1024)
                check(weights, fresh_batch, record['removed'], fresh)
                checks += 1
            assert record['fresh_guard_passes'] == sum(r['guard'] for r in record['fresh_batches'])
            assert record['fresh_mean_reward'] == np.mean([r['reward'] for r in record['fresh_batches']])
        rng = np.random.default_rng(seed + 5000)
        for random in row['random']:
            check(weights, batch, rng.choice(128, 12, replace=False).tolist(), random)
            checks += 1
        # Distinct bytes across every independently generated selection/confirmation example.
        inputs = np.concatenate([sample(seed + 1000, 4096)[0], sample(seed + 3000, 4096)[0], batch[0]] + [sample(seed + 7000 + i, 1024)[0] for i in range(10)])
        assert len(np.unique(inputs, axis=0)) == len(inputs)
        rows.append({"seed": seed, "exact_arrays_unique": len(inputs), "public_payload_has_only_model_tensors": True})
    result = {"canary": protocol['canary'], "status": "pass", "independent_float64_replays": checks, "source_protocol_hashes_match": True, "all_masks_legal": True, "all_recorded_predictions_metrics_rewards_exact": True, "rows": rows}
    (out / 'independent-replay.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
