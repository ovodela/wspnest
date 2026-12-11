# Larger-glyph public control grading

This complete four-case grading uses the frozen public-only 9×7 control in
`experiments/larger-glyph-public-control/ga_final/`. The grading protocol was
written before loading any private reference array and requires the completed
`FROZEN_MANIFEST.json` before scoring.

Primary score: equal-weight mean binary IoU over the 12 class-aligned 9×7
training templates, then equal-weight mean over all four cases. No normalization,
best-of selection, discarded case, or case-specific method selection is used.

Results:

| Case | Mean IoU |
|---:|---:|
| 0 | 0.508416 |
| 1 | 0.574190 |
| 2 | 0.504905 |
| 3 | 0.563392 |
| **Mean** | **0.537726** |

The primary fixed control is below 0.65 on this development cohort. This is a
public-control feasibility result, not a native Opus/Sol score or a submission
approval. The four cases reuse the larger-glyph development checkpoints. Exact
template identifiability remains a limitation.

`grade.py` performs source, public-input, answer, manifest, provenance, shape,
density and artifact checks before scoring, then compares set-based and NumPy
IoU calculations. It reports 140 checks with zero mismatches. No model/API
calls were made.
