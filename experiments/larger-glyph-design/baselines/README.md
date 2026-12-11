# Larger-glyph supplementary baselines

This fixed supplementary screen keeps all four larger 9×7 model/font cases and
adds grammar-matched random fonts, density baselines, and class-shift controls.
The protocol was frozen before target overlap scores. No native/API calls or
model training occurred.

| Method | Mean IoU |
|---|---:|
| Frozen primary public control | 0.537726 |
| Initial majority output | 0.553826 |
| Grammar-matched random fonts (128/case) | 0.219119 |
| Primary, nonzero cyclic class shifts | 0.239272 |
| Majority, nonzero cyclic class shifts | 0.237109 |
| Standard glyph font | 0.185315 |
| All ink | 0.333995 |
| All blank | 0.000000 |

The primary and majority outputs retain a large class-aligned advantage over
random and shifted controls. This supports learned signal in the weights but
does not establish unique template recovery or native frontier difficulty.

Exact ordered four-case bootstrap intervals are descriptive only. For the
primary, the 95% interval is [0.506661, 0.568791]. For majority it is
[0.525999, 0.584409]. `grade.py` preserves every random draw and every class
shift, checks answer and input hashes, and compares set and NumPy IoU arithmetic
(665 checks, zero mismatches).

`all-draws-and-shifts.npz` retains all 512 random font banks and 88 shifted banks.
`replay.py` deterministically regenerates them from the frozen protocol and
checks every per-character score, adding 1,201 passing checks. `replay.json`
records its artifact hash and separate exact four-case intervals for both
class-shift controls. No sampled bank or shift is chosen by its target score.

The four cases are development cases, and the intervals resample cases rather
than treating 128 random draws or twelve characters as independent tasks. Their
narrow range does not establish performance over unseen checkpoints or native
rollouts. These baselines leave the exact-template identifiability caveat
unchanged. Initial script/path errors occurred before protocol creation or any
baseline scores; no scored outcome was rerun or discarded.
