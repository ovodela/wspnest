# Unique task research plan

This directory records prospective task designs. Existing GitHub PRs and reviews are evidence only; neither task copies their contract or artifact.

The live public GitHub snapshot on 2026-12-13 has open task PRs for Hopper, Walker2d, UAV landing, dense U-Net localization, Transformer circuit localization and OCR CTC localization. Those are excluded as task templates. The saved Discord snapshot is historical; live Discord messages were not readable because the API returned 401 without an authenticated connector.

## Candidate A: trainset-provenance-read

An agent receives a tiny deterministic network's architecture, initialization, optimizer schedule, a public pool of 256 labeled synthetic examples, and final weights. Exactly 32 pool examples were used for training. It returns inclusion probabilities or a ranked list.

The verifier independently replays the final checkpoint and scores top-k precision, recall and Jaccard against the hidden subset, with calibration reported separately. The task remains valid only if the final weights are deterministic and the selected subset is identifiable above metadata and output-only controls.

Source foundation: TRAK, MadryLab, MIT, pinned commit `35f8446f05342f116b798fcd918a0718cac0d597`, https://github.com/MadryLab/trak/tree/35f8446f05342f116b798fcd918a0718cac0d597, arXiv:2303.14186. Synthetic pool data is newly generated and license-clean.

Feasibility pilot: three seeds; 128 candidates with 16 selected; 2-layer 32-unit ReLU MLP; 200 fixed SGD steps. Compare TRAK influence, per-example gradient similarity, loss/activation similarity, leave-one-out or exhaustive small-k controls and random ranking. Reject if replay is not exact, provenance is not identifiable, or a cheap public control reaches the reference.

Main risks: weights may not encode enough provenance; examples may be non-identifiable; gradients/retraining may make the task easy. No native call until those are measured.

## Candidate B: robust-controller-certificate-write

An agent writes both neural controller weights and a Lyapunov certificate for a small nonlinear plant under a frozen parameter uncertainty family. The verifier checks certificate inequalities, inner-goal containment and closed-loop behavior over fresh parameter/start cohorts. The score separates certificate validity, recovery and robustness.

Source foundation: Two-Stage Learning of Stabilizing Neural Controllers, MIT, pinned repository commit `d64e9879bd013c2c31a94bf8dda9269a714f4f8e`, https://github.com/Verified-Intelligence/Two-Stage_Neural_Controller_Training/tree/d64e9879bd013c2c31a94bf8dda9269a714f4f8e, arXiv:2506.01356.

Feasibility pilot: reproduce a pinned nominal artifact; then freeze 2–3 parameter variants and a bounded uncertainty family before fitting. Compare the published two-stage method, LQR/classical control, random weights and direct simulation optimization. Verify that the certificate's inner set lies inside the physical goal and that the theorem's assumptions match the implementation.

Main risks: nominal control is easy; a poorly chosen uncertainty family can be infeasible or artificially hard; certificate verification can become a numerical proxy. No native call until a valid robust reference and independent verifier exist.

## Shared gates before native evaluation

- Pin source revisions and licenses; obtain original-author consent before adapting source code into a PR.
- Build a Harbor task with a canary, independent verifier, oracle, no-op/random controls and at least 50 scored items or a confidence interval.
- Allow full coding, gradients and public research. Do not ban the solver methods that make the task easy; measure them as baselines.
- Test metadata, output-shape, retraining, exhaustive-small-case and public-optimizer shortcuts.
- Use the current task contract's fixed harness, at least three trials, side-effect/guard reporting, and baseline-anchored normalization where appropriate.
- Run fresh Sol first. Launch Opus only if the task is valid and the first model result warrants it. Preserve every high and low result; never average model scores.

The biped branch remains review-only and separate. It is not a substitute for either prospective task.

## Current feasibility decision

The provenance family is rejected for this sprint. The newly implemented three-seed pilot has exact replay, but random ranking outperforms both simple attribution controls, and the repository already contains an exhaustive synthetic membership screen that recovers every hidden subset exactly. A larger pool or more rows would repeat the same algebraic shortcut risk.

The controller/certificate direction remains deferred because the prior nominal small-controller study was easy for LQR and its certificate path was not yet valid under uncertainty. It needs a new uncertainty contract and a real certificate-feasibility experiment before task work.

## New research direction: cross-model functional circuit transfer

Give the agent a source model, a separately trained target model, a behavioral description of a source subcomputation, and a bounded output format for a sparse edge mapping or target-model intervention. The source and target implement the same task but have independent initialization, channel permutations, residual gauges and mild width/layout differences. The verifier measures the target model's behavior after applying the proposed mapping/intervention on held-out inputs, plus guard-task preservation.

This is distinct from PR23/PR24 neuron localization: the target is a cross-model functional transfer, not identifying a sparse subset in one model. It is also distinct from Edge Pruning's published clean/corrupted activation-mixing protocol; the task must define standalone target-model behavior and disclose whether interventions are runtime masks or written parameters.

Feasibility pilot: tiny 2-layer Transformer or MLP pair, 4 operations/tasks, fresh seeds and gauge disguises. Compare cosine matching, activation correlation, gradient/Jacobian matching, exhaustive small edge search and a causal oracle. Reject if a raw cosine or layer-index heuristic solves it, if source/target mechanisms are not identifiable, or if guard preservation is unstable. Use continuous mapping precision/recall plus behavioral recovery and guard score. No native spend until the strongest public control trails the oracle on fresh seeds.

Source leads: Auto-WSP Part 1 cross-layer reading discussion (https://atharva-naik.github.io/blog/awsp-part-1/) and Edge Pruning (https://github.com/princeton-nlp/Edge-Pruning, https://arxiv.org/abs/2406.16778). These are attribution and method foundations only; do not copy their task or artifacts. Check consent and licenses before any adapter or vendored code.
