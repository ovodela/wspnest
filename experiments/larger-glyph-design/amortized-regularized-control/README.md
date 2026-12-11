# Regularized amortized follow-up

The synthetic-validation-selected primary (`mlp_wd0p0001_step50`) reached **0.555386 original** and **0.561887 fresh** mean IoU. The first frozen last-step control remains unchanged at 0.478908 and 0.476355. This follow-up improves that bounded control but does not reproduce the reported native Sol score near 0.732 or close the broader method-family gap.

This explicitly new postdevelopment follow-up reused the immutable 512 fit / 64 validation shadow dataset and deterministic public features. It added no synthetic models. Before fitting or new public predictions, `protocol.json` fixed three ridge penalties and three MLP weight decays with four checkpoints each. Primary selection was solely maximum synthetic-validation expected IoU, then validation threshold-0.5, then lexical name. All 15 candidates and both decision rules are retained.

Runtime was 20.26 seconds; peak RSS was 443,023,360 bytes. One CPU thread, no APIs, Docker, native logs, native answers, or model calls.

| Candidate | Validation expected-IoU | Original expected-IoU | Fresh expected-IoU | Original threshold 0.5 | Fresh threshold 0.5 |
|---|---:|---:|---:|---:|---:|
| ridge_0p1 | 0.522355 | 0.524242 | 0.523189 | 0.524582 | 0.525224 |
| ridge_1p0 | 0.523136 | 0.525232 | 0.523889 | 0.523964 | 0.524387 |
| ridge_10p0 | 0.526344 | 0.531405 | 0.526425 | 0.523928 | 0.527194 |
| mlp_wd0p0001_step50 (primary) | 0.553941 | 0.555386 | 0.561887 | 0.535810 | 0.548137 |
| mlp_wd0p0001_step100 | 0.540279 | 0.560974 | 0.543082 | 0.536591 | 0.533305 |
| mlp_wd0p0001_step200 | 0.508577 | 0.515622 | 0.510237 | 0.506611 | 0.506245 |
| mlp_wd0p0001_step400 | 0.489520 | 0.495663 | 0.482476 | 0.490543 | 0.478487 |
| mlp_wd0p001_step50 | 0.534525 | 0.543502 | 0.538183 | 0.515424 | 0.521141 |
| mlp_wd0p001_step100 | 0.549469 | 0.563565 | 0.552628 | 0.535819 | 0.539896 |
| mlp_wd0p001_step200 | 0.544398 | 0.572370 | 0.549549 | 0.550358 | 0.535300 |
| mlp_wd0p001_step400 | 0.542435 | 0.565393 | 0.548765 | 0.555527 | 0.529517 |
| mlp_wd0p01_step50 | 0.384189 | 0.380845 | 0.385646 | 0.178570 | 0.166521 |
| mlp_wd0p01_step100 | 0.385041 | 0.381069 | 0.385712 | 0.177945 | 0.165402 |
| mlp_wd0p01_step200 | 0.385158 | 0.381317 | 0.385448 | 0.187413 | 0.166387 |
| mlp_wd0p01_step400 | 0.385059 | 0.381687 | 0.386086 | 0.190893 | 0.168729 |

Primary expected-IoU descriptive 95% bootstrap intervals: original **[0.519635, 0.579109]** (all 256 resamples); fresh **[0.534892, 0.590155]** (100,000 resamples, seed 760998). Per-case/per-class scores and intervals for every candidate and both rules are in `results.json`.

Before any new target grading, `selection-freeze.json` fixed the validation-selected candidate and `freeze.json` fixed all 180 candidate/bundle predictions. `independent-check.json` replayed all 15 synthetic validation metrics and all 180 public predictions and verified the selection/hash chain, without reading private targets. `grade.py` then opened all 12 references once, compared independent set and NumPy IoU arithmetic, and retained every case. No target-score retuning or selection occurred.

This follow-up was motivated by known aggregate results and observed overfitting of the previous control, so it is not pristine blind evaluation. Synthetic validation has been used for model selection, and confidence intervals are descriptive cohort resampling, not guarantees of benchmark generalization. This small data regime and fixed feature family may be insufficient to match a stronger shadow-model method. No further search or family changes are implied.

Artifacts: `protocol.json`, `run.py`, `selection-freeze.json`, `freeze.json`, `fit-results.json`, `independent-check.py/json`, `grade.py`, `results.json`, all 15 parameter archives, and all 12 answer files.
