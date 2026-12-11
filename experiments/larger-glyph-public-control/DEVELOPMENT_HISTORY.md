# Development record and deviations

Only public case files and this control's own newly created files were read. An initial broad `find` command also listed names of workspace files; no nonpublic file contents were read. No private targets, seeds, native outputs, sibling experiments, old solvers or hidden scores were accessed.

1. Read the full case-00 public model and public asset shapes.
2. Initial pilot source `recon.py` failed before inference with a renderer broadcasting error: attempted assignment of shape (256,1,9,7) to (256,9,7). The offending expression was `scale*glyphs[:,None,:,:]`, corrected to `scale*glyphs`.
3. The corrected public-only 1,000-candidate case-00 pilot scored before protocol freeze. This was immediately disclosed to the parent. Its font, candidate pool and provenance remain in this directory as `case-00-*`; `recon.py` is retained.
4. Scored the known public standard templates with the same pilot objective to inspect class ranks. This was not hidden feedback.
5. Frozen initial random-sampling baseline under `final/`; ran 30,000 case-00 candidates there. That complete baseline output is retained separately and is not the stronger control.
6. `ga_final/ga_recon.py` and `ga_final/PROTOCOL.md` were drafts that were hashed but never executed. They are superseded by `strong_control.py` and `STRONG_PROTOCOL.md`.
7. Definitive stronger source/protocol were hashed and sent to the parent before stronger-control execution. All cases used the identical source and fixed hyperparameters. The control is a development follow-up, not a pristine preregistered experiment.
8. Torch/NumPy forward verification used only the first four supplied case-00 standard images, yielding maximum absolute logit difference 7.62939453125e-6 and identical greedy predictions. This brief verification process ran while the one-thread case-00 process was active; each process itself used one CPU thread.

Frozen stronger source SHA256: a0cc8be164a545d7f3b6d2507da605a39a8aa5936724c99edc98c76c5ad69980
Frozen stronger protocol SHA256: 312d69aa58ed23ec0994c2c3070e4fa1255bc5c3124fd668135974edc42a8f52
