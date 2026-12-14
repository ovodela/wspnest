# Separate visible-course training prototype

This prepares one 41-input policy to see varying platform/gap geometry. It does
not modify the active flat environment or start training. No 1,024-course
training bank has been generated, and no family-wide reference or hardness
claim exists. Root must first assess the flat pilot and new-range baselines.

`PLAN.json` was frozen before the six fixed audit courses. It proposes an
eventual 1,024-course IID bank (seed 20261330), gaps .3–.8 m and middle-platform
lengths 1–1.6 m. Those are an author-baseline sampling choice, not a restriction
on an agent generating fresh continuous training data. Future evaluation must
use independently drawn, frozen courses outside that training bank.

## Model-field proof

Fresh CPU `Course` models differ in exactly five MJX fields. `geom_pos`,
`geom_size` and `geom_rbound` are dynamic JAX arrays and are replaced from the
fresh model's float32 packet. `geom_aabb` and `geom_rbound_hfield` are static
metadata. Exact pure MJX3.3 code never reads AABB for dynamics; the second field
is read only by the heightfield path, absent from this robot/course model.
The static fields intentionally retain base values. **Full Model byte equality,
Warp, heightfield and rendering compatibility are not claimed.**

The six-course FIELD-DIFFERENCES.json enumerates every model-field difference.
FIELD-PHYSICS-PROOF.json checks separate compiled one-hold calls against each
fresh CPU model's MJX conversion. qpos/qvel/warmstart/constraint forces and
contact geometry were bit-exact; lowered HLO was identical for each pair.
This differs from the rejected Euler-cache optimization, whose separate full
trajectories did not remain equivalent. The present proof is specifically about
geometry-field substitution under unchanged dynamics. It is not proof that a
new training graph or CPU/GPU backend will produce identical long rollouts.

All 28 potential box/capsule pairs and 56 contact points remain available.
Robot masses, gears, joints, friction and scoring rules are unchanged. Packet
edges and goal correspond to the selected CPU `Course`; float32 edges versus
center±half-width roundoff is reported (<2e-6 m), not concealed as exact-real
geometry precision.

## Implementation and checks

`context_env.py` uses a shallow **local copy** to bind the selected packet,
edges and goal while calling the reviewed baseline methods. It never mutates
the base object, global model or active baseline source while tracing. This
follows the model/in_axes idea in the retained official Playground examples,
with stronger object isolation. The selected course index is trusted metadata;
all its physical consequences are visible through the existing edges/goal
inputs. The actor still sees exactly 41 inputs.

CONTEXT-SMOKE.json verifies six batched resets and one hold: actual platform
positions match the selected packets, observation edges/goal match exactly,
indices persist, the output is finite and no tracer leaks or base mutations
occur. CONTEXT-AUTORESET.json verifies that stock Brax autoresets clear all
task history while restoring the same selected world and initial observation.
Courses are resampled by explicit epoch/environment resets; standard autoresets
reuse each environment's initial world within an epoch.

After those functional checks, a guard-only change rejects unreviewed global
JAX float64 mode. PRECISION-GUARD.json records both branches and the earlier
functional source hash. No float32 dynamics or observation computation changed.

`CourseBank.from_courses` constructs host-side numeric geometry from explicit
courses. `proposed_training_bank` is an **uncalled** future root-owned generator;
there is no import-time bank, optimizer, GPU launch or model call. `save` writes
only geometry/parameters/edges/goal. A later constructor must freeze and retain
that bank, source hashes and training plan before fitting.

## Required future gates

- Measure contextual GPU throughput/memory and compare with fresh static-course
  dynamics and independent CPU grading; do not assume flat resource parity.
- Test the strongest flat policy transfer and public contextual PPO/classical
  planning/distillation baselines before claiming difficulty.
- If author stage2 restores the Gaussian policy, critic and normalizer, give
  agents the identical full checkpoint and loading recipe. A six-array mean
  policy alone is not the same warmstart. Otherwise author and agents must share
  a declared mean-only initialization for all omitted state.
- Validate the legal network on fresh full-family courses and report both raw
  four-subgoal score and complete-course rate. A fixed-course expert is not a
  family-wide reference. Native scores below .65 for each model remain unmeasured.
