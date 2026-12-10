# Recurrent-memory tools diagnostic

This variant evaluates the first five cases of the original frozen recurrent-memory task with code and tool access. It is a separately labeled interaction protocol, not a replacement for the original single-call, no-tools task.

The same weights, specification, unlabeled guard calibration, two-unit ablation budget, five-percentage-point guard tolerance and continuous reward are retained. The original trusted scorer and runtime are copied byte-for-byte into a separate verifier. Only `/app/answer.txt` transfers from the agent. Public files contain no evaluation arrays, reference solutions, training seeds or baseline scores.

Agents may execute code, inspect hidden trajectories, synthesize sequences from the public specification, and search over candidate ablations. The public forward helper reproduces the original runtime. Tasks use 2 CPUs, 4 GB RAM, one BLAS thread and a 1,800-second limit, with no internet or GPU.

```sh
python experiments/recurrent-memory-tools/check.py \
  --work /absolute/path/evaluation-artifacts/recurrent-memory-tools --harbor
```

The checker verifies the recorded continuous reference scores twice, missing/no-op/invalid answer behavior, and two actual Harbor oracle passes plus a null pass at concurrency one. Generated task/source hashes and all run artifacts are stored under `evaluation-artifacts/recurrent-memory-tools/`. Model jobs are managed separately; this adapter never invokes a model API.

## Protocol status

This diagnostic is evidence about a tools-enabled protocol, not a revision of the
original frontier result. The original card explicitly measures one no-tools
response; its frozen scores and `RESULTS.md` remain unchanged. Because the public
specification supports executable search, the tools protocol must be reported
separately until a full pilot establishes headroom against the exhaustive
reference. The current public-search control reaches 0.8755729167 versus the
0.9051822917 reference mean on all 50 networks (96.73% of the attainable score),
so the original frontier claim should be treated as provisional. The remaining
mean gap is only 0.029609375. This ratio is a headroom warning, not proof that the
literal 0.9-of-maximum rule in `QUALITY.md` has been violated: the public control
is below 0.9 on the nominal reward scale.

The five-case native Claude Code diagnostic is complete. With `claude-opus-5-5`
at high effort, it scored **0.85** against the same five networks' exhaustive
reference mean of **0.8861979167**. The descriptive 95% percentile bootstrap
interval is **[0.7763020833, 0.9260416667]**, enumerating all 3,125 resamples of
the five network instances. All five trusted scorer reruns exactly matched the
saved verifier details; all used separate verifiers. Public command inspection
found exhaustive one- and two-unit ablation searches on synthetic sequences,
followed by public calibration checks. The curated
[result record](model-claude-native.json) contains per-case scores, hashes,
protocol metadata, and the excluded infrastructure-only smoke attempt. Native
Claude Code 2.1.337 used Harbor 0.28.0, 2 CPUs, 4 GiB RAM, one BLAS thread, and
1,800 seconds per case; its native harness had no explicit step or per-call
output-token cap.

Native Codex 0.175.0 with GPT-6.2 Sol completed the same five cases at mean
**0.8528645833**, with all five answers independently regraded and methods reviewed
without observed violations. Its per-item record is in
[the complete Sol report](../model-evaluations/sol-native-results.json).

The original no-tools task is now marked `retired` in the local registry and
removed from the frontier listing. Its frozen weights, scores, scoring protocol
and version remain unchanged. These five-case diagnostics leave little measured
headroom against the same-case exhaustive reference; they are development
evidence, not a new held-out population estimate or an isolated causal test of
tool access. A new frontier submission needs a harder tools-enabled contract.
