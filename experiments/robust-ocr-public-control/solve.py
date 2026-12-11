"""Blind, public-only fixed control. No imports from the task implementation."""
from pathlib import Path
import hashlib
import itertools
import json
import time

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path('/Users/omkarv/Documents/basin/rl-envs/evaluation-artifacts/robust-ocr-localization-v1/public')
OUT = Path(__file__).resolve().parent
CHARS = '0123456789AE'
torch.set_num_threads(1)
torch.set_num_interop_threads(1)


class Model:
    def __init__(self, path):
        data = np.load(path)
        self.w = {k: torch.tensor(data[k], dtype=torch.float32) for k in data.files}
    def first(self, x):
        return F.relu(F.conv1d(x, self.w['W_conv1'], self.w['b_conv1']))
    def last(self, h):
        h = F.relu(F.conv1d(h, self.w['W_conv2'].permute(0, 2, 1), self.w['b_conv2'], padding=1))
        return h.transpose(1, 2) @ self.w['W_ctc'] + self.w['b_ctc']
    def __call__(self, x):
        return self.last(self.first(x))


def decode(pred):
    return [''.join(CHARS[c] for c, _ in itertools.groupby(row) if c != 12) for row in pred]


def edit(a, b):
    v = list(range(len(b) + 1))
    for i, ca in enumerate(a):
        nxt = [i + 1]
        for j, cb in enumerate(b):
            nxt.append(min(nxt[-1] + 1, v[j + 1] + 1, v[j] + (ca != cb)))
        v = nxt
    return v[-1]


def cer(pred, truth):
    return sum(edit(a, b) for a, b in zip(pred, truth)) / max(1, sum(map(len, truth)))


def render(rng, bank, n):
    labels = rng.integers(12, size=(n, 6))
    background = rng.uniform(.06, .16, size=(n, 1, 1))
    contrast = rng.uniform(.72, .92, size=(n, 1, 1))
    ink = np.zeros((n, 9, 48), dtype=np.float32)
    for i in range(n):
        for j, c in enumerate(labels[i]):
            glyph = bank[c] if bank.ndim == 3 else bank[c, rng.integers(len(bank[c]))]
            ink[i, 1:8, 2 + 7*j:7 + 7*j] = glyph
    x = np.clip(background + contrast * ink + rng.normal(0, .06, ink.shape), 0, 1).astype(np.float32)
    return torch.tensor(x), [''.join(CHARS[c] for c in row) for row in labels]


def valid(bits, standard):
    count = bits.sum(-1)
    dist = np.count_nonzero(bits[:, None, :] != standard[None, :, :], axis=-1).min(-1)
    return (count >= 11) & (count <= 18) & (dist >= 8)


def random_bits(rng, n, standard):
    bits = rng.random((n, 35)) < .42
    ok = valid(bits, standard)
    while not ok.all():
        bits[~ok] = rng.random(((~ok).sum(), 35)) < .42
        ok = valid(bits, standard)
    return bits


def invert(model, rng, standard):
    target = np.repeat(np.arange(12), 128)
    bits = random_bits(rng, len(target), standard.reshape(12, 35))
    def score(b):
        x = np.full((len(b), 9, 9), .11, dtype=np.float32)
        x[:, 1:8, 2:7] += .82*b.reshape(-1, 7, 5)
        logits = model(torch.tensor(x))
        central = logits[:, 2].numpy()
        desired = central[np.arange(len(b)), target]
        central[np.arange(len(b)), target] = -1e6
        margin = desired - np.logaddexp.reduce(central, axis=-1)
        peripheral = F.log_softmax(logits[:, [0, 1, 3, 4]], dim=-1)[:, :, 12].mean(-1).numpy()
        return margin + .10*peripheral
    value = score(bits)
    history = []
    for step in range(160):
        proposal = bits.copy()
        ix = np.arange(len(bits))
        flip = rng.integers(35, size=len(bits))
        proposal[ix, flip] ^= True
        if step % 3 != 0:
            flip2 = rng.integers(35, size=len(bits))
            proposal[ix, flip2] ^= True
        new_value = score(proposal)
        keep = valid(proposal, standard.reshape(12, 35)) & (new_value > value)
        bits[keep] = proposal[keep]
        value[keep] = new_value[keep]
        if step % 40 == 39:
            history.append(float(value.mean()))
    bank = []
    for c in range(12):
        rows = np.flatnonzero(target == c)
        rows = rows[np.argsort(-value[rows])]
        chosen = []
        for row in rows:
            if all(np.count_nonzero(bits[row] != bits[j]) >= 3 for j in chosen):
                chosen.append(row)
            if len(chosen) == 16:
                break
        for row in rows:
            if len(chosen) >= 16:
                break
            if row not in chosen:
                chosen.append(row)
        bank.append(bits[chosen].reshape(16, 7, 5))
    return np.array(bank), {'mean_optimization_score': history, 'best_margin_each_class': [float(value[target == c].max()) for c in range(12)]}


def beam(model, h, truths, sizes, baseline, deadline, kind):
    n = sum(sizes)
    cache = {}
    standard_n, synthetic_n, proxy_n = sizes
    stops = [standard_n, standard_n + synthetic_n, n]
    def evaluate(sets):
        results = []
        for start in range(0, len(sets), 8):
            chunk = sets[start:start+8]
            mask = torch.ones((len(chunk), 1, 32, 1))
            for i, selected in enumerate(chunk):
                mask[i, :, list(selected), :] = 0
            logits = model.last((h[None] * mask).reshape(-1, 32, 44)).reshape(len(chunk), n, 44, 13)
            pred = logits.argmax(-1).numpy()
            for i, selected in enumerate(chunk):
                strings = decode(pred[i])
                values = []
                lower = 0
                for upper, truth in zip(stops, truths):
                    values.append(cer(strings[lower:upper], truth))
                    lower = upper
                feasible = values[0] - baseline[0] <= .026 + 1e-9 and values[1] - baseline[1] <= .035 + 1e-9
                # Mean true-class central margin breaks ties without changing CER ordering.
                proxy_logits = logits[i, stops[1]:, 2:38:7]
                if all(len(t) == 6 for t in truths[2]):
                    target = torch.tensor([[CHARS.index(c) for c in t] for t in truths[2]])
                    lp = F.log_softmax(proxy_logits, dim=-1)
                    margin_loss = float(-lp.gather(-1, target[..., None]).mean())
                else:
                    margin_loss = 0.
                objective = values[2] - baseline[2] + .00001*margin_loss
                record = {'channels': list(selected), 'cer': values, 'delta': [a-b for a,b in zip(values,baseline)], 'objective': objective, 'feasible': feasible}
                cache[selected] = record
                results.append(record)
        return results
    current = [()]
    best = evaluate([()])[0]
    depths = []
    for depth in range(1, 7):
        sets = sorted({tuple(sorted((*s, c))) for s in current for c in range(32) if c not in s} - cache.keys())
        records = evaluate(sets)
        feasible = sorted([r for r in records if r['feasible']], key=lambda r: (-r['objective'], r['channels']))
        if not feasible:
            break
        current = [tuple(r['channels']) for r in feasible[:8]]
        if feasible[0]['objective'] > best['objective']:
            best = feasible[0]
        depths.append({'depth': depth, 'evaluated': len(sets), 'best': feasible[0]})
        print(kind, depth, best, flush=True)
        if time.monotonic() > deadline:
            break
    return {'answer': best['channels'], 'best': best, 'baseline_cer': baseline, 'depths': depths, 'evaluations': len(cache)}


@torch.no_grad()
def solve(case):
    start = time.monotonic()
    seed = 10301 + case
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    path = ROOT / f'case-{case:02d}'
    dest = OUT / f'case-{case:02d}'
    dest.mkdir(exist_ok=True)
    model = Model(path / 'model.npz')
    standard = np.load(path / 'standard_glyphs.npy').astype(bool)
    x = torch.tensor(np.load(path / 'standard.npy'), dtype=torch.float32)
    truth = json.loads((path / 'standard_text.json').read_text())
    bank, inverse_stats = invert(model, rng, standard)
    np.save(dest / 'inverted_glyphs.npy', bank)
    extra, extra_truth = render(rng, standard, 64)
    proxy, proxy_truth = render(rng, bank, 96)
    random_bank = random_bits(rng, 12*16, standard.reshape(12, 35)).reshape(12, 16, 7, 5)
    random_x, _ = render(rng, random_bank, 64)
    random_truth = decode(model(random_x).argmax(-1).numpy())
    h_standard = model.first(torch.cat([x, extra]))
    h_proxy = model.first(proxy)
    h_random = model.first(random_x)
    baseline_standard = cer(decode(model.last(h_standard[:64]).argmax(-1).numpy()), truth)
    baseline_extra = cer(decode(model.last(h_standard[64:]).argmax(-1).numpy()), extra_truth)
    baseline_proxy = cer(decode(model.last(h_proxy).argmax(-1).numpy()), proxy_truth)
    strong = beam(model, torch.cat([h_standard, h_proxy]), [truth, extra_truth, proxy_truth], [64,64,96], [baseline_standard,baseline_extra,baseline_proxy], start+120, 'inversion')
    simple = beam(model, torch.cat([h_standard, h_random]), [truth,extra_truth,random_truth], [64,64,64], [baseline_standard,baseline_extra,0.], start+170, 'random')
    result = {'case': f'case-{case:02d}', 'seed': seed, 'runtime_seconds': time.monotonic()-start, 'inversion': inverse_stats, 'strong_control': strong, 'random_control': simple, 'input_sha256': {name: hashlib.sha256((path/name).read_bytes()).hexdigest() for name in ['model.npz','standard.npy','standard_text.json','standard_glyphs.npy']}, 'solver_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (dest / 'results.json').write_text(json.dumps(result, indent=2)+'\n')
    (dest / 'answer.json').write_text(json.dumps({'channels': strong['answer']})+'\n')
    (dest / 'random-answer.json').write_text(json.dumps({'channels': simple['answer']})+'\n')
    print('FROZEN', case, result['runtime_seconds'], strong['answer'], simple['answer'], flush=True)


if __name__ == '__main__':
    for case in range(4):
        solve(case)
    manifest = {f'case-{i:02d}': {name: hashlib.sha256((OUT/f'case-{i:02d}'/name).read_bytes()).hexdigest() for name in ['answer.json','random-answer.json','results.json']} for i in range(4)}
    (OUT / 'frozen-manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
