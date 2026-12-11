# Conditional memory repair: rejected engineering screen

This directory contains a development-only screen for a proposed tools-enabled
weight-space task. It is **not** a Harbor task, frontier release, or claim of
model difficulty. The task was designed to avoid the old two-unit ablation's
301-choice exhaustive search: an agent would receive a trained recurrent model
whose recurrent matrix had a disclosed-budget sparse corruption, and would
recover a bounded patch using mixed, hold-register-A and hold-register-B command
streams. The score measures recovery of corrupted final register predictions,
with a five-point damage gate on items the corrupted model still got right.

The inverse corruption is an exact construction witness. The agent would see
the corrupted checkpoint and public command semantics, but not the clean
checkpoint or private evaluation sequences. All optimization, including
automatic differentiation and numerical gradients, was allowed in this screen;
there was no artificial no-tools restriction.

## Screening results

Each row is one explicitly labeled engineering smoke using one seed. The same
seed and training recipe were used within a row; no failed seed was replaced.
The public and evaluation samplers use lengths 24 and 40 and three contexts.
The final reference is the exact inverse patch and scores 1.0. The strongest
gradient control is allowed to select the sparse support during fitting.

| Variant | Hidden units | Corruption entries | Training steps | Fit steps | Corrupted construction accuracy | Norm control | Immediate sparse Adam | Pruned sparse Adam |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| additive-32 | 32 | 24 | 300 | 300 | 0.9054 | 0.0000 | **0.9841** | 0.9309 |
| signflip-48 | 48 | 48 | 400 | 500 | 0.9262 | 0.0000 | **1.0000** | 0.9951 |
| signflip-64 | 64 | 96 | 500 | 800 | 0.9957 | 0.0000 | 0.9926 | **1.0000** |

All rows had clean base accuracy 1.0 in the reported evaluation
contexts and exact inverse reward 1.0. The corrupted-model construction score
is not the task reward; it is a diagnostic of whether the corruption damaged the
model. Increasing width and corruption budget did not produce a hard instance:
the strongest allowed gradient controls recovered behavior at rewards 0.9841–1.0.
This does not assert recovery of the original weight entries. The larger
variant was more robust to corruption. These results reject this family for the
current contribution and do not justify native Opus or Sol runs.

Artifacts are retained under `smoke/` with the runner copies, protocol files,
public checkpoints, private evaluation arrays and control outputs. The source
runner hash is recorded in `smoke/current-runner-sha256.txt`. The semantic tests
in `test_conditional_memory.py` pass (6 tests). No task card, release entry or hidden
benchmark split was created.

## Better direction

A materially different candidate should make difficulty arise from discovering
and composing a nontrivial streaming algorithm, not undoing a sparse numerical
corruption. One possible direction is a recurrent network implementing a
bounded-register transducer with a stack-like delimiter protocol and several
interacting operations. The task would ask for a bounded intervention that
changes one operation while preserving all other operations and long-horizon
compositions. Generate the legal witness by compiling the desired finite-state
transducer into the recurrent weights, then independently verify it on fresh
conditional sequences. Before any model run, require strong public search and
gradient controls below the target score, exact witnesses on every declared
pair, and no hidden-operation or no-tools restriction. This is only a proposal;
no cases or difficulty measurements exist yet.
