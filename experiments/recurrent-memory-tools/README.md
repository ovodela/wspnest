# Recurrent-memory tools diagnostic

This variant evaluates the first five cases of the original frozen recurrent-memory task with code and tool access. It is a separately labeled interaction protocol, not a replacement for the original single-call, no-tools task.

The same weights, specification, unlabeled guard calibration, two-unit ablation budget, five-percentage-point guard tolerance and continuous reward are retained. The original trusted scorer and runtime are copied byte-for-byte into a separate verifier. Only `/app/answer.txt` transfers from the agent. Public files contain no evaluation arrays, reference solutions, training seeds or baseline scores.

Agents may execute code, inspect hidden trajectories, synthesize sequences from the public specification, and search over candidate ablations. The public forward helper reproduces the original runtime. Tasks use 2 CPUs, 4 GB RAM, one BLAS thread and a 1,800-second limit, with no internet or GPU.

```sh
python experiments/recurrent-memory-tools/check.py \
  --work /absolute/path/evaluation-artifacts/recurrent-memory-tools --harbor
```

The checker verifies the recorded continuous reference scores twice, missing/no-op/invalid answer behavior, and two actual Harbor oracle passes plus a null pass at concurrency one. Generated task/source hashes and all run artifacts are stored under `evaluation-artifacts/recurrent-memory-tools/`. Model jobs are managed separately; this adapter never invokes a model API.
