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

## New arXiv robotics-WSP leads (2026-12-14)

These papers are research leads, not cleared adapters. Their authors and any artifact owners must opt in before a WSPNest task uses the protocol or redistributed data.

### EDIT — direct locomotion policy repair

- Paper: Cho, Kim, Han, *Large Language Models Can Edit Robot Policies in Weight Space*, arXiv `2612.14417v1` (2026-12-09), <https://arxiv.org/abs/2612.14417>.
- Artifact status: the arXiv HTML exposes no code/checkpoint repository or license link. The paper specifies the policy and simulator protocol but does not release a reproducible WSPNest fixture in the inspected page.
- Proposed original contract: provide a frozen three-layer `64→64→action` tanh/clipped MLP, MuJoCo robot description, and short pre/post fault rollouts containing state, action, and reward records. The agent writes a new weight file without gradients. Hidden evaluation injects one of several predeclared faults (one actuator polarity reversal, one velocity-sensor sign flip, compound reversal, or ±0.5-radian angle offset) and scores return recovery against the pre-fault baseline over 100 held-out episodes. Allow full numerical tooling; enforce tensor allowlists, finite values, and a side-effect/fall-rate guard.
- Validity: this directly measures weight-space programming under closed-loop physical consequences and is distinct from simple sensor-dropout or actuator-derating repairs because the fault is hidden and must be inferred jointly from trajectories and weights. It is potentially hard enough because the agent receives no fault label and must preserve the rest of the policy. It remains unpublishable until the authors provide opt-in or we implement a wholly original fixture with no copied artifacts. Strong baselines must include no-op, analytic sign compensation, last-layer/linear patch, random edit, and budget-matched gradient repair.

### Patch, Don't Retrain — SmolVLA calibration repair

- Paper: Koterov, Singh, Torshizi, Tokekar, *Patch, Don't Retrain: Can LLM Agents Program the Weights of a Complex Robot Policy?*, arXiv `2612.10458v1` (2026-12-07), <https://arxiv.org/abs/2612.10458>.
- Artifact status: no public code/checkpoint link appeared in the inspected arXiv HTML. The result is preliminary; the paper reports a simulated SO-101/SmolVLA calibration repair from 15/60 to 49/60 and a fourfold jitter reduction, while explicitly reporting failures on outside-workspace and handle-grasp missions. No redistribution license or author opt-in was found.
- Proposed original contract: freeze a vision-language-action policy and SO-101 simulator; provide public calibration rollouts with a deterministic base-pose or numerical setup error. The agent edits only policy tensors and must restore held-out grasp success while keeping action jitter, collision rate, and workspace constraints within guards. Use separate hidden errors and held-out object/goal seeds; score at least 60 episodes with confidence intervals. Controls: no-op, affine calibration patch, final-layer-only, random edit, and budget-matched gradient/fine-tuning.
- Validity: manipulation and VLA policy editing are materially different from WSPNest's current low-dimensional locomotion/controller tasks. However the published task is close to a benchmark adapter and its preliminary artifact is unavailable; do not copy its reported fixtures or claim parity without author consent and a released checkpoint.

### Sim-to-Real Policy Repair using WSP

- Paper: Raza, Xing, Javed, Pajarinen, *Sim-to-Real Policy Repair using Weight-Space Programming*, arXiv `2612.17806v1` (2026-12-11), <https://arxiv.org/abs/2612.17806>.
- Artifact status: the paper links a public conversation-log repository, <https://github.com/MinahilRaza/sim2realwsp_logs>, pinned at commit `7623497dde94632a123a68e380f855a2993fb17f`. The repository contains 9,000+ turn logs for lift, door, pick-place, two-arm lift, and Spot real-robot studies, but no policy checkpoints, simulator, evaluator, or explicit license (`GitHub API reports no license`). Treat logs as read-only research evidence; do not redistribute or adapt them without author permission.
- Proposed original contract: give the agent a frozen MLP policy, a small public set of nominal and deployment rollouts, robot/state/action specifications, and a hidden structured dynamics shift. Require direct weight edits under a finite tensor allowlist. Hidden tests cover unseen shifts and seeds; score task success, action smoothness, falls/collisions, and preservation on nominal rollouts. A sim-only version can use MuJoCo and 16 prospective manipulation shifts; a later real-robot version is out of scope for the first WSPNest package.
- Validity: this is the strongest robotics-WSP research lead because the task couples fault diagnosis, weight attribution, and closed-loop repair. It differs from PR10/11/14 by using sparse deployment logs and hidden sim-to-real dynamics shifts rather than a disclosed sensor/actuator transformation. It is not yet a valid adapter: the logs alone cannot reproduce the task, no license is declared, no checkpoint/evaluator is public, and the authors must opt in. Build an original fixture and compare no-op, analytic/last-layer, random, and budget-matched gradient controls before any native model calls.

### Overlap and triage

- EDIT overlaps conceptually with current sensor-dropout/actuator-derating repair PRs and the contact-biped controller prototype; hidden-fault diagnosis and trajectory evidence are the differentiating contract elements.
- Patch, Don't Retrain overlaps manipulation policy repair but adds VLA calibration and action-jitter guards; it requires a newly authored public fixture to avoid adapter/consent problems.
- Sim-to-Real WSP overlaps policy repair PR14 but is a stronger research direction if rebuilt as an original sim-only cohort with hidden dynamics shifts and a strict weight allowlist.
- HORA remains the most immediately reproducible source-backed candidate because its MIT code, architecture, randomization config, and adaptation-only training path are public. EDIT and Sim-to-Real are higher novelty but currently artifact/consent blocked.
