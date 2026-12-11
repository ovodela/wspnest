# Blind secondary glyph reconstruction

This is a separate public-only READ control. It reconstructs exactly one binary 7×5 template per character from the unchanged trained weights and supplied standard glyphs. It does not use hidden glyphs, hidden seeds, task source, grading results, images altered for submission, model calls, or APIs. The prior ablation-control artifacts remain unchanged.

`protocol.json` was declared before candidate generation/scoring. `solve.py` enumerates all distinct bitmaps supported by the exact public 3-or-4-stroke generator. It uses 149 individual primitives, analytically accounts for repeated primitive draws, and aggregates the exact generator probability of each bitmap. It then applies the public density and distance-from-standard constraints.

All remaining candidates are scored with the public model. The central-frame receptive field fits entirely inside the isolated 9×9 glyph patch at the public character spacing. Per class, the 2,048 highest-scoring templates are rescored under 16 random nuisance renderings with the public background, contrast and noise law. A heuristic posterior weights each template by its generator probability times the exponential of its average classifier margin (temperature one). The selected template maximizes expected IoU against that posterior and is constrained to remain at least eight bits from previously selected classes. This posterior is a public scoring heuristic, not a calibrated probability of the hidden font.

Each `case-XX/` contains:

- `answer.npy` and `answer.json`: primary 12×7×5 binary reconstruction, in `0123456789AE` order.
- `support-maximum-margin.npy`: separate baseline choosing the largest average classifier margin within exact generator support.
- `old-maximum-margin.npy`: unchanged top-ranked template per class from the earlier unrestricted public inversion bank.
- `results.json`: public metrics, timing and provenance hashes.
- `posterior-00.npz` through `posterior-11.npz`: retained public candidates and their scores/probabilities.

`frozen-manifest.json` hashes all submitted banks and per-case results before hidden grading. `exact-support.npz` is generated solely from the public stroke law; `support.json` reports its size and construction time. Hidden outcomes must be stored separately without modifying these frozen outputs.

Limitations: a discriminative classifier does not identify its training templates uniquely. High-margin glyphs can still be adversarial even under the exact structural prior. Posterior truncation to 2,048 candidates, the fixed temperature and greedy enforcement of pairwise distance may miss a better joint reconstruction. The highest-margin baselines do not enforce inter-class distance. The public generator's class-order rejection also induces dependencies that are not captured by the independent per-glyph prior.

Run from `wspnest` using `/tmp/wspnest-venv/bin/python experiments/ocr-glyph-public-control/solve.py`.
