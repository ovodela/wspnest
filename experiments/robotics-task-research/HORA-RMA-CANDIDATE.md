# Robotics candidate: HORA/RMA adaptation-module weight writing (2026-12-14)

## Source and license

- Repository: <https://github.com/HaozhiQi/hora>
- Pinned HEAD inspected: `410d95824dd28b198f6d6910cb4c09330a6303be`
- Paper: Qi et al., *In-Hand Object Rotation via Rapid Motor Adaptation*, CoRL 2022, <https://arxiv.org/abs/2210.04887>
- Repository license: MIT (`LICENSE` SHA256 `a3712180ead764eaa0c5f6d55d7cfebf56320d81107219dd238d4854c3c79a99`). WSPNest still requires explicit original-author opt-in before publishing an adapter/task.

## Proposed contract

Freeze the stage-1 privileged actor, its input normalization, the object assets, and the IsaacGym Preview 4 simulation. The agent receives a source stage-2 checkpoint and a deterministic public adaptation cohort. It may write only the `adapt_tconv` tensors in `ProprioAdaptTConv` (channel MLP, three temporal Conv1d layers, and the 96-to-8 projection; roughly 15k parameters). The actor, privileged MLP, normalization statistics, environment files and optimizer state are immutable.

The target cohort changes object scale/shape, mass, COM, friction, and PD gains within a predeclared range. The verifier runs fresh object/initial-grasp seeds and scores successful rotation episodes, while reporting resets from object drops, torque/work penalties, and action/latent finiteness. A hard guard rejects edits that improve rotation by causing excessive slip, contact-force spikes, or energy use. Confirmation uses a seed range disjoint from adaptation data.

The reference is privileged latent-supervision adaptation from HORA's released `ProprioAdapt` path, but trained only on the public adaptation cohort and evaluated on held-out dynamics/object seeds. This is a genuine weight-space edit: the upstream implementation freezes every parameter except `adapt_tconv` and optimizes its weights with latent MSE. Controls should include unchanged source module, random module, linear latent regression, last-layer-only adaptation, and a fixed budget of adaptation steps. Full actor changes are rejected by the verifier allowlist and reported as an invalid control, not a score.

## Why it is distinct and potentially hard

This is high-dimensional contact-rich manipulation rather than locomotion. The agent must infer object extrinsics from a 30-step proprioceptive history and write a temporal convolutional module whose latent is consumed by a frozen 16-DOF Allegro actor. The hidden target uses contact dynamics and object geometry, so reading a single weight norm or matching a neuron index does not solve it. It differs from WSPNest's contact-biped candidate, which asks for direct policy/controller recovery in a planar locomotion environment.

The released task code randomizes mass `[.01,.25]`, COM `[-.01,.01]`, friction `[.3,3.0]`, scale list `[.70,.72,...,.86]`, and PD gains near `(3,.1)`. `ProprioAdapt` explicitly trains only names containing `adapt_tconv` (see `hora/algo/padapt/padapt.py`). The adaptation architecture is in `hora/algo/models/models.py`.

## Feasibility and risks

1. IsaacGym Preview 4 and the 109 MB grasp cache are required. A Mint RTX 3070 preflight must load one environment, run a one-step stage-2 inference, and execute a short batch of episodes before any model calls.
2. The README's pretrained stage-2 archive and grasp cache are external downloads; record immutable URLs, hashes, and redistribution permissions. Do not commit the private archive if its terms are unclear.
3. Ask Haozhi Qi and Ashish Kumar for WSPNest opt-in. MIT covers code, not necessarily pretrained weights, grasp files, or paper data.
4. First reproduce the released source checkpoint on a fixed public seed cohort. Reject the candidate if the source checkpoint fails or if a no-op already solves the proposed shifted cohort.
5. Require an independent NumPy/Torch inference parity check, a canary, hidden confirmation seeds, and an allowlist verifier for adaptation tensors.
6. Use at least 50 scored episodes or report a bootstrap interval over independent object/seed groups. Preserve every failed native run and trajectory.

## Required source-backed references

- HORA README and configs: object randomization and stage-1/stage-2 procedures.
- HORA `hora/algo/padapt/padapt.py`: only `adapt_tconv` receives gradients.
- HORA `hora/algo/models/models.py`: exact adaptation architecture.
- CoRL paper and project page for the RMA objective and held-out object adaptation claim.
