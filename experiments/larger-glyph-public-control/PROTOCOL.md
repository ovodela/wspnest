# Blind public-only reconstruction control (frozen 2026-12-10 UTC)

Inputs permitted: each case's `public_model.py`, `model.npz`, standard assets, and public manifest/license under `evaluation-artifacts/larger-glyph-public-screen/public/case-00..03`; no hidden/private outputs or other experiment directories.

Method: generate a shared candidate pool by sampling 4–6 primitive unions from `primitives(9,7)`, retaining only `valid` density/hamming candidates, deduplicated. Score each candidate through the supplied forward model as a six-character repeated line, at frame starts 2+9j, using four fixed nuisance settings (background/scale): (0.07,0.76), (0.10,0.84), (0.13,0.91), (0.11,0.82), with no added noise. Candidate score per class is mean logit(class)-logit(blank) over six aligned frames and nuisance settings. Independently retain top 120 candidates per class; beam-select one candidate per alphabet character maximizing summed score subject to pairwise Hamming >=12. All four seeds/cases are run and retained. No hidden feedback is used.

The 1,000-candidate case-00 smoke pilot ran before this freeze and is retained as a separately identifiable pilot; final control runs use this frozen protocol.
