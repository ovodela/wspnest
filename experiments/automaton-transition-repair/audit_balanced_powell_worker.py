"""One fixed-support, forward-only Powell refinement on public balanced data."""
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from model import WEIGHTS, expected_states

weights = {name: value.astype(np.float64) for name, value in WEIGHTS.items()}
initial = json.loads(Path('/app/initial_answer.json').read_text())
support = [(edit['row'], edit['column']) for edit in initial['edits']]
initial_values = np.asarray([edit['delta'] for edit in initial['edits']], dtype=np.float64)
fit = json.loads(Path('/app/fit.json').read_text())['partitions']
groups = []
for name, values in fit.items():
    symbols = np.asarray(values, dtype=np.int64)
    groups.append((symbols, expected_states(symbols, True), 1 if name.startswith('target') else 4))


def loss(values):
    delta = np.zeros((16, 16))
    for (row, column), value in zip(support, values):
        delta[row, column] = value
    recurrent = weights['W_hh'] + delta
    objective, weight_sum = 0., 0.
    for symbols, expected, weight in groups:
        hidden = np.zeros((len(symbols), 16))
        subtotal = 0.
        for t, column in enumerate(symbols.T):
            hidden = np.tanh(weights['W_ih'][:, column].T + hidden @ recurrent.T + weights['b_h'])
            logits = hidden @ weights['W_out'].T + weights['b_out']
            correct = logits[np.arange(len(symbols)), expected[:, t]].copy()
            logits[np.arange(len(symbols)), expected[:, t]] = -np.inf
            subtotal += np.maximum(0, 2 - (correct - logits.max(1))).mean()
        objective += weight * subtotal / symbols.shape[1]
        weight_sum += weight
    return objective / weight_sum


initial_loss = float(loss(initial_values))
result = minimize(loss, initial_values, method='Powell', bounds=[(-1.5, 1.5)] * len(support),
                  options={'maxfev': 4000, 'xtol': 1e-3, 'ftol': 1e-7})
answer = {'edits': [{'row': int(row), 'column': int(column), 'delta': float(value)}
                    for (row, column), value in zip(support, result.x)]}
Path('/app/refined_answer.json').write_text(json.dumps(answer))
Path('/app/optimization.json').write_text(json.dumps({
    'initial_loss': initial_loss, 'final_loss': float(result.fun), 'nfev': int(result.nfev),
    'nit': int(result.nit), 'success': bool(result.success), 'status': int(result.status),
    'message': str(result.message), 'guard_weight': 4, 'target_weight': 1, 'margin': 2,
    'maxfev': 4000, 'support_entries': len(support), 'gradient_used': False,
}))
print(json.dumps({'initial_loss': initial_loss, 'final_loss': float(result.fun), 'nfev': int(result.nfev)}), flush=True)
