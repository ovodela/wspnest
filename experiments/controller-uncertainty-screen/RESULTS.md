# Uncertain Van der Pol controller/certificate screen

This is a feasibility screen, not a native task or submission. It uses the pinned published Van der Pol checkpoint from `small-controller-reference` and evaluates the fixed certificate band `c1=0.0106, c2=0.989` over a parameterized plant

`x1'=x2; x2'=-x1 + mu*(1-x1^2)*x2 + u`, `|u|<=1`.

The published certificate has zero sampled Vdot violations at nominal `mu=1` on 200,000 uniformly sampled states in the physical box. It fails as soon as the plant is uncertain: sampled violation rates are 2.32% (`mu=.8`), .37% (`.9`), .0018% (`.95`), .066% (`1.05`), .28% (`1.1`), 1.07% (`1.2`), 11.3% (`1.5`), 17.4% (`2`), and 22.4% (`4`). The maximum positive Vdot reaches 3.05 at `mu=4`.

The controller's physical behavior is much less discriminating: the existing fixed screen reports 521/521 recovery for the published controller at `mu<=2,U=1`, while cheap LQR/sliding controls also solve many cases. At `mu=4,U=1`, the published network recovers only 18/521 and strong analytic controls remain available, so physical-only scoring is unsuitable.

A 1,200-step CPU experiment fine-tuned only the certificate against sampled `mu in [.8,1.2]` states while holding the controller fixed. It reduced sampled violations to approximately .0023 (`.8`), .00022 (`.9`), .00012 (`1`), .00006 (`1.1`), and .00216 (`1.2`). This does **not** establish a certificate: the run used empirical samples, no outward-rounded uncertain-parameter verifier, and no independent holdout proof. It is evidence that a narrow uncertainty contract may be feasible, pending a real verifier and reference/strong-control screen.

No native model calls or task packaging were performed.
