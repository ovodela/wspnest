# One contingency: fully observed planar biped gap crossing

**Recommend one feasibility pilot: a planar biped must cross a short visible gap
course and finish standing on the terminal platform. This is not a qualified
hard task, and there is no verified 8 GB neural reference yet.** It changes the
control problem substantially from Acrobot: multiple actuators, unilateral
contacts, alternating support, flight, foot placement and repeated landing.
It also differs from PR10/11's planted sensor/output repairs: the submitted
weights must implement terrain-conditioned behavior, rather than invert a
known low-dimensional corruption.

This was a bounded official-source audit. No downloaded code/checkpoint was
executed, no package installed, and no training, GPU, model or cloud call made.
The immutable source URLs, content hashes and inert copies are in SOURCES.json.

## Verified source foundation

The official [dm_control gap task](https://github.com/google-deepmind/dm_control/blob/21a9dec6f27944d357ac10dd67188de049e6ac70/dm_control/locomotion/examples/basic_cmu_2019.py)
already implements `cmu_humanoid_run_gaps`: a position-controlled humanoid on
`GapsCorridor`, randomized platforms of length 0.3–2.5 m, randomized gaps of
0.5–1.25 m, target speed 3 m/s, physics timestep .005 s, control timestep .03 s,
and a 30 s episode. Its [terrain generator](https://github.com/google-deepmind/dm_control/blob/21a9dec6f27944d357ac10dd67188de049e6ac70/dm_control/locomotion/arenas/corridors.py)
creates rigid box platforms and puts the invisible underlying floor at z=-10.
Both are Apache-2.0 code. This is a concrete existing biped/contact-gap example,
not an invented terrain task or a claim that walking on a plane is hard.

For a cheaper author reference, the [MuJoCo Playground planar walker](https://github.com/google-deepmind/mujoco_playground/blob/5b407ae3cf9c84d77ff4fac4503ef0e1c1846c8f/rss2025/mujoco_playground/_src/dm_control_suite/walker.py)
has nine generalized positions, nine velocities and six motor actions. Its
XML fixes hip/knee/ankle gears to 100/50/20 on each side, controls to [-1,1],
and the wrapper uses .025 s control holds and .0025 s integration. Its body
model and six torque actuators are small enough to justify a bounded 8 GB
feasibility attempt, but size alone is not a measured VRAM result.

**There is no already integrated small stepping-stone biped in the inspected
Playground tree.** The proposal ports the official gap geometry into the small
walker and implements the observation/goal wrapper. It does not silently treat
the CMU humanoid's published dimensions or success as planar-walker evidence.

All retained Playground code is Apache-2.0. Its current main branch changed to
a newer framework; the inspected JAX/MJX benchmark code now resides under
`rss2025`. The README says it is no longer uploaded after `playground==0.2.0`.
Installing latest PyPI and assuming it matches the paper would be wrong.

## Important negative evidence: the public recipe is fast

[MuJoCo Playground, arXiv:2502.08844](https://arxiv.org/html/2502.08844)
reports that most state-based tasks train in under ten minutes on one GPU.
Appendix A, Table IV gives WalkerWalk **139,818 ±1,267 PPO environment steps/s**
on one A100 across five seeds. The pinned configuration trains WalkerWalk for
60 million steps with 2,048 parallel environments, batch 1,024, unroll 30,
32 minibatches and 16 updates per batch. Dividing steps by reported throughput
gives about **7.15 minutes**, excluding any ambiguity about compilation/startup.
WalkerRun uses 100 million steps and reports 141,581 steps/s, about 11.8 minutes.
These are source-reported flat-ground measurements, not local reproductions.

Thus unchanged walking, standing or copying its PPO script is not credible
evidence of below-.65 native difficulty. The source's large humanoid claims
also do not establish 8 GB feasibility: its sim-to-real biped training used two
RTX4090s, with under 15 minutes reported for Berkeley Humanoid and under
30 minutes for G1/T1. No task-specific 8 GB peak VRAM measurement was located.

The paper warns that JIT compilation takes 1–3 minutes and JAX contact cost
scales with *possible* contacts. Adding many platforms can increase memory and
runtime even when only two feet touch the terrain. A short fixed-size course
is preferable for the first experiment. Contact masks must preserve every
physically possible collision; disabling relevant contacts to accelerate it
would change the task.

## Proposed original contract, before any native evaluation

Use the small planar model with a finite three-gap course and a terminal
standing area. Expose the full qpos/qvel, any actuator/filter state, and all
platform edge/height coordinates to the actor. The whole course is known;
camera occlusion, hidden terrain and memory requirements supply no difficulty.
Use a conventional adequately sized numeric feedforward actor, initially two
256-wide layers and six outputs, with all normalization constants counted.
Any reference must actually fit this architecture; increase capacity before
freezing if the architecture itself is the bottleneck.

Do not simply import the source observation vector. In the inspected planar
wrapper `_get_obs` names an orientation-matrix entry `height`; it is not torso
translation. Full explicit qpos/qvel plus course geometry avoids inheriting
that missing physical coordinate. This is a source-audit observation, not proof
that the published original task is broken.

Choose a conservative course envelope using robot dimensions and a real
successful controller before freezing it; the CMU humanoid's .5–1.25 m gaps
are **not** a demonstrated feasible range for this planar robot. Freeze
gap/landing ranges, start distributions, horizon, motor limits and success
semantics before model evaluation. Include crossing and terminal balance in
the physical objective. Report distance, platforms reached and fall times
alongside raw course-completion fraction so a binary reward does not hide
progress. Do not remap earlier failures to fit the requested .65 threshold.

## The strongest baseline is mandatory

1. Run or transfer the official flat-walking PPO policy. A generic gait might
   already clear modest gaps; that result must be retained, not tuned away.
2. Run the public PPO recipe with terrain context and an explicit curriculum
   from flat ground to the prospectively declared course family. Give native
   agents the same warmstart and tools. Source PPO plus curriculum is a legal
   constructive solution, not an oracle method to conceal.
3. Also allow trajectory optimization or footstep MPC with landing feedback,
   followed by neural distillation. A runtime planner is not the submitted
   numeric actor, but it is a legitimate training teacher. Check export/local
   feedback preservation and complete rollout behavior, as Acrobot showed.
4. Admit all these results. If a straightforward public recipe reaches the
   task goal quickly, reject the hardness proposal rather than shrinking the
   policy or banning that optimizer.

To retain the current 1,800-second native resource contract, first show that
the author can construct the terrain policy from the same disclosed flat
warmstart on the same 8 GB machine within that envelope. Otherwise enlarge the
common budget prospectively or reject the candidate; do not compare a multi-hour
secret constructor against a 30-minute agent and call the gap intrinsic.

## Cost, integration and go/no-go gates

**Engineering estimate, not measurement:** small-model physics/observation and
terrain integration plus proper parity checks are roughly one working day;
first reference training may take 1–4 RTX3070-hours with 256–512 environments.
The published 7.15-minute A100 flat task does not imply that runtime for gaps,
nor prove the 8 GB fit. Do a bounded compile/throughput/peak-memory probe first,
then a flat-ground positive control. No expensive humanoid run or multi-GPU
allocation is justified before the smaller experiment.

Validate contact solver/timestep convergence and CPU MuJoCo versus training
backend parity before scoring; contact-rich trajectories can diverge even
when both simulators use the same XML. Use a trusted frozen evaluator and
expose its implementation. Reject infeasible courses and simulator exploits
before native trials, without selecting heldout instances for solver failure.

A legal neural artifact must pass >=.95 physical success on frozen independent
development/heldout cohorts before any difficulty experiment. Then fresh
full-tool Sol first, followed by Opus only if warranted, must each score <.65;
neither generic RL difficulty nor source timing establishes that criterion.

WSPNest also requires upstream author consent linked in the PR, separate code
and asset license checks, a pinned/canary-bearing task, random/no-op baselines,
side-effect reporting, deterministic verifier, GPU selfcheck and a valid oracle.
No source author was contacted in this research, and consent is not inferred
from the Apache license.

**Decision:** this is a concrete, structurally different research candidate
with real official gap-task code and a small public baseline. It is not ready
for submission, and it is not a promise of a hard task within the current sprint.
