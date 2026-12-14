# Independent CPU review of the contact prototype

The current core geometry, state mapping, one-hold dynamics and physical scoring
checks pass. This is a prototype validation, not a successful controller,
whole-course feasibility result or native-model difficulty measurement.

Two material implementation issues were found and corrected before training:

- Feeding a separate `mjx.forward` result into `mjx.step` updated the truncated
  solver warmstart twice. Scoring now inspects a temporary forward result and
  advances the original state. The physical output is bit-exact to ten standard
  MJX steps for qpos, qvel and qacc_warmstart.
- The source plane's four-contact cap was too small for eight real foot contacts
  at a flat box seam. Both inherited allocation caps are removed. MJX now
  allocates all 28 eligible box/capsule pairs and 56 potential contact points.

The source robot keeps its nine positions, nine velocities, six motor gears,
joint limits, masses, inertias, geometry and friction. Generated boxes have
the requested edges, top z=0, depth .4 and half-width .8, with no underfloor.
A walker over an open gap free-falls with zero contacts, as expected.

Contact counterexamples accept support on each platform top, reject a loaded
vertical-sidewall contact while torso height exceeds 1 m, reject underside
contacts, and accept upright pitch 0 and 2pi equivalently. Normal force uses
the correct sum of four pyramidal constraint coefficients per contact.

The 41 inputs include every physical/solver coordinate and visible course,
clock, landing history and dwell progress. Reset joint angles remain inside
the compiled radian limits. Controlled physical-state/history cases produce
the expected 0/.25/.5/.75 progress ladder. Terminal balance needs 400 integration
ticks; 399 fails, 400 succeeds, and velocity or goal-position violations reset
the streak. These are scoring checks with constructed histories, not trained
policy demonstrations.

Receipts: BASE-MODEL.json, GEOMETRY.json, CONTACTS.json, STATE-AND-STEP.json and
SCORE-CALIBRATION.json. The first geometry-only review before the contact-cap
fix is retained as GEOMETRY-INITIAL-CAPPED.json. Each receipt binds the source
version it checked. No child optimizer update, training, GPU, model/provider
call or heldout evaluation occurred.

The original flat-model GPU preflight's CPU/MJX contact discrepancy—about
.000787 m in qpos and .01094 in qvel after one hold—remains disclosed. It is
not an exact simulator parity result and does not establish full-course
agreement or convergence at smaller timesteps.
