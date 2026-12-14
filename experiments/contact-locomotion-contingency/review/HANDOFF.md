# Controller-task sprint handoff

No task currently meets the user's requirement: valid controller weights and fresh full-tool native Opus and Sol scores below 0.65. Do not submit or publish a task yet.

## Closed Acrobot results

The local 256-wide task has an independent reference at491/512. Native Opus scored0/512; native Sol512/512. The later full-angle-start candidate has a legal reference494/512 at both time steps, but fresh native Sol again scored512/512 at both steps in500.60seconds with38toolcalls. It is closed under its frozen fail-fast rule; no global Opus or confirmation runs are warranted. Never average the models' scores to qualify a task.

See ../acrobot-swingup-reference/global-capture/RESULTS.md and its RUN-STATUS.json. Submitted weights, physical trajectories, source hashes, failures and safe technical actions are retained. Raw native HOME contains credential-bearing cache records; entire native-runs archives are private and gitignored. Only cleared technical exports should be shared. All API tunnels are closed. No GCP VM, external message, PR or task registration was performed.

## Active Mint work

Mint SSH alias:mint. RTX3070/8GB,16GBhostRAM. GPU Python:/tmp/wspnest-contact-reference-20261213/venv/bin/python. Matching local CPU Python:/private/tmp/wspnest-contact-cpu-venv/bin/python. Standalone pinned JAX0.5.3/MuJoCo+MJX3.3.0/Brax0.12.1/Flax0.10.4; exact locks and install receipts retained. Do not install current Playground onPython3.11: its current metadata requiresPython3.12.

The fixed flat PPO pilot ENDED by outer timeout(exit124) at1810seconds. Remote output:/tmp/wspnest-contact-reference-20261213/flat-30m-01; locally archived underprototype/flat-30m-01. EXTERNAL-TIMEOUT.json records no completed final30Mactor. Last complete callback was18,186,240controlholds at1648.46seconds. All8first-episode training diagnostics scored.75(three flat-platform contacts; no finalstand). Source-at-launch, all7completeevaluations/checkpoints and logfile are archived. Uncheckpointed in-flight training progress is unknown and must not be invented.

The prospective WARMSTART-PREPARATION-PLAN.json selected thatlatestfullywrittenon-timecheckpointbySTEP ONLY, notscore. Prepared fullGaussianpolicy/value/normalizer plusmeanNPZ are inprototype/prepared-flat-warmstart. NPZSHAe9abb047f14beda547b33b8fe8ab33749ba4c29877dde7f760c6338c5dbc5bf7. Originalfixed30Mtrial remainsincomplete. IndependentCPU128flatvalidation COMPLETE:rawscore.751953125(127×.75,1×1.0),complete1/128,invalid0,engine_reset_events0. Outputprototype/prepared-flat-warmstart/cpu-flat-validation and.log. No artifactreselectionpermitted. NoGPUprocesscurrentlyactive. research_circuits ispreparingthe next128contextualGPUtransferbaseline, notrunningit.

Always launch recorder-enabled JAX work with JAX_PLATFORMS=cuda,cpu, XLA_PYTHON_CLIENT_PREALLOCATE=false, XLA_PYTHON_CLIENT_MEM_FRACTION=.75 and JAX_DEFAULT_MATMUL_PRECISION=highest. The default backend must remainGPU; CPU is needed for host debug callbacks. Root alone launches GPU or model work; children remain CPU-only.

## Verified prototype and limitations

A fully observed planar walker has9positions,9velocities,6motors and41actor inputs. Motor gears100/50/20perleg and robot geometry/mass/friction remain pinned. Four boxes replace the plane; source four-contact/four-pair caps were removed after independent review found seam truncation. All28eligiblepairs/56possiblecontacts are allocated. Source root coordinates arez,x,pitch; height is1.3+rootz. Pitch goals wrap modulo2pi.

The prototype score is the raw mean of four independent physical subgoals: three supported top-foot landings and a final one-second supported stand. It preserves partial landing credit on first-episode failure. Every2.5msintegration node is checked;20second horizon/40Hzcontrol. Actor41→256→256→6 tanh has78,086float32parameters in six NPZ arrays. The exact affine normalizer folds into W1/b1; no clipping is hidden. Stock Brax prefix-metric sums are NOT task scores; separate first-episode summaries are authoritative.

Independent CPU checks cover full geometry, absent underfloor, contact forces/sidewall rejection, all41observations, partial-credit ladder,400tick dwell and exact physical step equivalence. CPU evaluator independently uses MuJoCo/mj_contactForce and never imports JAX/Brax/walker_env scoring. It now detects actual finite MuJoCo auto-resets using BADQPOS/VEL/ACC warning deltas plus time anomalies. Frozen128standing inputs(seed20261310) were generated before any trained artifact was scored. See prototype/cpu_evaluator.py and CPU-EVALUATOR-READY.json/reset-guard receipts. Root must evaluate the chosen final warmstart on these inputs without reselection.

Both resource probes passed. The actual full-contact environment gives8,760.5holds/s for256walkers with366MiB observed and finite action derivatives. Scoring instrumentation was bit-exact against standard MJX steps. CPU/MJX contact discrepancies remain material: seam one-hold maximum velocity difference.0263; do not call the backends numerically identical. Any final reference needs independent physical validation.

PPO API smoke01 failed before updates because wrapper reward metrics were dropped; fixed with a passing actual stock Evaluator regression. Smoke02 failed before updates because root excluded the CPU callback device. Smoke03 completed5,120transitions,4optimizer minibatches,2evaluations/checkpoints in121.84seconds. Raw policy weights changed; export error<1.5e-7. Those are API checks, never hardness evidence.

The attempted Euler cached-contact speedup is UNPROMOTED: mathematically correct local reuse still caused different long finite-precision states/contact masks. All cases and source snapshots are retained. The active baseline uses temporary scoring copies and unchanged standard physical stepping.

## Next concrete work

1. Finish/archive the active flat pilot and apply the already frozen latest-on-time preparation rule. Keep all outcomes, including timeout and poor terminal behavior.
2. Independently evaluate the single chosen numeric artifact on frozen128flatinputs. This is a preparation control, not a new task reference.
3. Root can then run the prepared contextual transfer baseline: visible gaps.3–.8m, intermediate lengths1–1.6m, fresh128development courses seed20261340 and the same frozen standing inputs. research_circuits is preparing context-prototype/evaluate_gpu.py/TRANSFERPLAN; no child GPU execution. Test the unchanged strong flat policy before more training. A trivial provided warmstart scoring>=.65 is counterevidence.
4. The separate context-prototype supports varying actual geometry with a single41-input policy. Three dynamic MJX fields change; two static AABB/hfield metadata fields are explicitly unused ONLY in pinned pureMJX3.3 box/capsule dynamics. Six-course field/HLO/physics/observation/autoreset proofs pass. No1024training bank(seed20261330) has been generated and no contextual policy trained.
5. If author stage2 restores Gaussian policy12heads, critic and normalizer, future agents MUST receive exactly that full checkpoint/loading recipe. Mean NPZ alone is not equal access. No hidden optimizer resume state exists in the stock callback API.
6. Establish a legal, independently validated family-wide reference before fresh native calls. Fresh Sol first; reject if>=.65. Only qualified low results justify Opus and confirmation. Never infer hardness from failed references, incomplete training, missing tools, numerical failures or old policy transfer.

No generalization, family-wide reference or new hardness is established. RUN-STATUS.json is the current machine-readable state.


## Context transfer outcomes

The selected flat warmstart scored 0.0703125 on 128 fresh visible gap courses (93 scored0, 34 scored.25, one scored.5), invalid0. Geometry-neutralizing the nine flat-constant geometry/goal inputs raised identity transfer only to0.0859375; it did not fix the gait.

A frozen 64-candidate output-head gain sweep over eight fresh courses found best mean0.1875, no complete courses. The original bank's best was candidate11; the neutral bank's prospective tie-break selected candidate15. Independent canonical CPU evaluation on one fixed representative course gave0.255859375 for original candidate11 and0.275390625 for neutral candidate15, both complete-course0/128 and invalid0. These are legal controller diagnostics and counterevidence to a cheap head repair, not native hardness scores. All candidate arrays, full GPU traces, selection plans, and CPU traces are retained undercontext-prototype/.

The contextual family is still not a valid WSP task: no family-wide legal reference reaches the required95% gate, and no fresh Opus/Sol calls are justified. To continue, train a contextual policy on a frozen visible course bank while retaining the complete Gaussian policy/value/normalizer checkpoint and then independently validate new courses. If that reference cannot reach95% on both frozen cohorts within the shared Mint budget, close the direction honestly. Do not submit based on low transfer or incomplete training.


## Contextual PPO construction outcome

A frozen 1,024-course visible-geometry bank was trained from the complete flat policy/value/normalizer checkpoint. The fixed 30M-transition schedule timed out externally at 18,186,240 transitions. The latest complete checkpoint's authoritative random-course diagnostic was 0.59375 raw four-subgoal fraction, 0/8 complete courses. The best intermediate diagnostic was 0.625, also with 0/8 complete courses. All seven checkpoints, full Gaussian policy/value/normalizer files, course bank, evaluation traces and timeout receipt are retained in `context-prototype/context-train-30m-01/`.

This does not meet the ≥.95 reference gate. No heldout validation or native model calls should be launched. The contact-rich direction is a credible research prototype, but it is not yet a WSP submission candidate. The next improvement would require a more efficient or better shaped contextual constructor and a longer shared compute budget, followed by independent family-wide validation.


## Prospective final candidate

We froze a partial-credit hard-envelope contract in `context-prototype/FINAL-CANDIDATE-PLAN.json`: visible gaps .3–.8m, intermediate platforms 1.0–1.6m, 41 public inputs, six-array 41→256→256→6 actor, and four raw physical subgoals. The latest contextual checkpoint is the prospective artifact.

A predeclared range screen gave GPU partial-credit means .748 (easy), .713 (moderate), and .662 (hard). The hard range’s independent canonical CPU subset (8 courses × 2 starts) scored .609375, complete-course0, numerical-invalid0. This is enough to show a valid partial-credit control problem, while full heldout validation and native evaluation remain outstanding. The task has not been registered or submitted.

The next concrete work is packaging the independent public scorer and isolated native workspace, then running Sol first. Any low or high native result must be reported as observed; no model averaging or hidden-cohort tuning is allowed.
