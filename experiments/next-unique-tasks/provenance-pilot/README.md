# Trainset-provenance pilot

This is a CPU feasibility pilot for a new read-only WSP task. It is not a Harbor task or native evaluation.

A deterministic 2-layer ReLU MLP is trained on a hidden subset of a public synthetic pool. The pilot measures exact replay, subset identifiability, and simple full-tool attribution controls. It rejects the task if alternate subsets produce indistinguishable final behavior or if a cheap control reaches the reference.
