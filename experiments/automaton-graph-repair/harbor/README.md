# Diagnostic graph evaluation

This adapter packages all ten existing graph-development cases for tools-enabled agent evaluation. It does not repair the failed reference-feasibility gate or claim a frontier benchmark. Graphs, seeds, weights, reference patches, edit limits and scores remain unchanged; low and zero reference scores are retained.

The public container receives only weights, transition tables and the generic NumPy forward helper. A separate verifier receives the trusted per-case graph, checkpoint and evaluation arrays. Only `/app/answer.json` transfers from the agent. The strict transition-task JSON parser is reused, while scoring calls the original generic graph runtime with each episode's own graph.

Each task specifies 2 CPUs, 4 GB RAM, one BLAS thread, no GPU, no internet, and a 1,800-second agent limit. The check runner explicitly enforces CPU and memory limits and runs one container trial at a time. It compares every oracle score to the recorded continuous reference, rather than requiring a perfect score, and runs two oracle passes plus one null pass.

```sh
python harbor/graph_check.py --data dev/dev.jsonl.gz \
  --work /absolute/path/evaluation-artifacts/automaton-graph-diagnostic --harbor
```

The generated-task manifest binds source and generated files to the unchanged dataset digest. Durable checks, logs and Harbor jobs live in `evaluation-artifacts/automaton-graph-diagnostic/`. A prior sandbox-only startup failure, which created no trials, is preserved in `startup-failure-1/` and is not a task score. Model jobs are managed separately; this adapter never invokes a model API.
