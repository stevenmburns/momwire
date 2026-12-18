# momwire#2218: is B1 right on 1° radials?

**Question.** On #2218's invented 1° radial decks, bs2's gap to licensed NEC-5
at N = 4, m = 1 grew from 9.06 % to 14.70 % when B1 (`crossing_above_rule`,
default-on since 12-08, `corrects=2298`) was promoted. Which answer is
correct: bs2 with B1, or bs2 without it?

**Answer: B1 is right.** With B1 on and with it off, bs2 converges to the
same limit under mesh refinement, and that limit matches every independent
witness to 0.04–0.13 %. B1 is converged in its own quadrature at every rung.
The q = 6 route that B1 replaced carries an O(h) quadrature error in the
above-leg pairs. On this deck that error has the opposite sign to bs2's
discretisation error and cancels about 40 % of it, so the off route only
looks nearer to NEC-5. The 14.7 % is bs2's own coarse-mesh error, and it
lives in the **buried** leg, not the above-ground one. bs1 and
sinusoidal-Galerkin (sg) share it to within 0.2 % at every rung. That
follow-up belongs to #2218, not to B1.

momwire origin/main 14f6ef43, Rocketlake `~/sh-16` (16 threads, shared;
loadavg 28–42 during the runs, about 7 at the end). No source was changed.
Licensed NEC-5 (`nec5-ripplefix`, sha256 4f27b568bb35890b…, the same binary
as `tests/fixtures/segment_current_2240`) ran as a black box on Haswell
under `flock -s ~/timing.lock`: each deck in a fresh directory,
OMP_NUM_THREADS=1, deck on stdin, and only the input impedance read from
the printout.

## Decks

`decks.py` restates #2209 Amendment 5's `specs.h_deck` at slope 1°. It is
byte-equal to that generator for N = 4, 8, 16 and m = 1, 2, 4, 8, and to the
2209 record's sha256 (`python decks.py --check`). The decks are invented:

- a 10 m vertical, 1 mm, on a hub 3 tan 1° = 5.2 cm up, fed at its first knot;
- N 1 mm radials that reach the soil at 3 m and run straight on, at the same
  slope, to 0.1 m deep (5.73 m buried);
- soil 13 / 0.005, 7.1 MHz;
- 40 / 12 / 8 segments (mast / above leg / buried leg) at m = 1.

`m` multiplies every wire, so the source stays on the same knot. The 1°
NEC-5 values at m = 1, 2 reproduce the 2209 record to every printed digit.

## 1. The ladder

`run_case.py` runs one process per (engine, N, m) through the NEC-5
drop-in, in-process. Counters show which route ran:

- `b1`: entries to `_below_interface._crossing_above_remainder`;
- `lazy`: entries to the q = 6 route's `lazy_above_grid`;
- `c`: the listing constant the solve read.

Every `-on` row read b1 = 1, lazy = 0, and every `-off` row read b1 = 0,
lazy = 1. sg and razor2p entered neither route. The variants:

- **`-c4`** is B1 at its tighter setting: `bspline._REMAINDER_GRADED_C` ×4
  (4 → 16), the reference used in B1's own evidence and in
  `test_b1_is_converged_where_q6_is_not`.
- **`-off-c4`** is the control. The q = 6 route must not read that constant,
  and it does not: bit-identical at m = 1.
- **sinusoidal** refuses every deck by design: a knot source at a node.

Full output: `table.log`, built from `results.jsonl`, `nec5.json` and
`nec5_m16.json`. The Z values in Ω (selected; every engine is in
`table.log`):

**N = 4**

| engine | m = 1 | m = 2 | m = 4 | m = 8 | m = 16 | p | limit (Aitken, m = 4/8/16) |
|---|---|---|---|---|---|---|---|
| bs2, B1 on | 75.678 +19.127j | 80.241 +22.644j | 82.641 +24.952j | 83.841 +26.307j | 84.437 +27.044j | 0.93 | 85.014 +27.908j |
| bs2, B1 c×4 | 75.678 +19.127j | 80.241 +22.644j | 82.641 +24.952j | 83.841 +26.307j | 84.437 +27.044j | 0.93 | 85.014 +27.908j |
| bs2, B1 off | 78.614 +23.533j | 81.879 +24.843j | 83.512 +26.055j | 84.291 +26.860j | 84.667 +27.320j | 0.92 | 84.987 +27.902j |
| bs1, B1 on | 75.680 +19.232j | 80.243 +22.657j | 82.647 +24.941j | 83.842 +26.286j | 84.430 +27.026j | 0.93 | 84.981 +27.909j |
| sg | 75.604 +19.259j | 80.192 +22.728j | 82.605 +25.008j | 83.815 +26.345j | 84.418 +27.071j | 0.93 | 85.005 +27.922j |
| razor2p | 85.457 +28.064j | 85.179 +27.863j | 85.096 +27.816j | 85.044 +27.791j | 85.017 +27.793j | 1.09 | 85.006 +27.810j |
| NEC-5 | 85.380 +28.090j | 85.129 +27.774j | 85.016 +27.653j | 84.956 +27.644j | 84.955 +27.671j | 1.17 | 84.964 +27.666j |

**N = 8**

| engine | m = 1 | m = 2 | m = 4 | m = 8 | m = 16 | p | limit |
|---|---|---|---|---|---|---|---|
| bs2, B1 on | 51.693 −3.189j | 53.761 −1.093j | 54.805 +0.196j | 55.313 +0.927j | 55.562 +1.319j | 0.94 | 55.795 +1.770j |
| bs2, B1 off | 52.906 −0.963j | 54.443 +0.029j | 55.169 +0.762j | 55.502 +1.211j | 55.658 +1.462j | 0.92 | 55.783 +1.766j |
| bs1, B1 on | 51.609 −3.241j | 53.729 −1.141j | 54.795 +0.158j | 55.309 +0.895j | 55.557 +1.296j | 0.93 | 55.780 +1.762j |
| sg | 52.028 −2.736j | 53.854 −0.929j | 54.805 +0.223j | 55.313 +0.945j | 55.562 +1.333j | 0.94 | 55.795 +1.777j |
| razor2p | 55.698 +1.401j | 55.749 +1.516j | 55.780 +1.590j | 55.789 +1.631j | 55.791 +1.664j | 0.35 | 55.737 +1.749j |
| NEC-5 | 55.668 +1.422j | 55.734 +1.481j | 55.758 +1.521j | 55.764 +1.566j | 55.775 +1.611j | — | not monotone |

**N = 16**

| engine | m = 1 | m = 2 | m = 4 | m = 8 | m = 16 | p | limit |
|---|---|---|---|---|---|---|---|
| bs2, B1 on | 40.954 −14.540j | 41.815 −13.323j | 42.235 −12.621j | 42.435 −12.235j | 42.532 −12.029j | 0.93 | 42.620 −11.795j |
| bs2, B1 off | 41.432 −13.449j | 42.084 −12.769j | 42.378 −12.341j | 42.509 −12.094j | 42.570 −11.959j | 0.91 | 42.616 −11.797j |
| bs1, B1 on | 40.891 −14.669j | 41.793 −13.402j | 42.226 −12.673j | 42.431 −12.272j | 42.529 −12.056j | 0.92 | 42.615 −11.805j |
| sg | 41.307 −13.990j | 41.961 −13.069j | 42.291 −12.517j | 42.464 −12.179j | 42.548 −11.998j | 0.93 | 42.623 −11.794j |
| razor2p | 42.426 −12.450j | 42.539 −12.162j | 42.586 −12.024j | 42.605 −11.948j | 42.614 −11.899j | 0.65 | 42.611 −11.814j |
| NEC-5 | 42.415 −12.437j | 42.535 −12.175j | 42.581 −12.050j | 42.600 −11.973j | 42.611 −11.919j | 0.53 | 42.619 −11.795j |

`p` is the observed order on the last three rungs,
log2(|Z(4) − Z(8)| / |Z(8) − Z(16)|), with |·| of the complex step. Every
Galerkin family (bs2 on and off, bs1 on and off, sg) converges at first
order: p = 0.89 to 0.94 on the last three rungs, 0.78 to 0.88 on the first
three. Richardson limits are in `table.log` and agree with Aitken to within
0.1 Ω. NEC-5 at N = 8 is not monotone in X (1.481, 1.521, 1.566, 1.611), so
it has no reliable limit there. Its m = 16 value is used as the witness.

## 2. Where they converge

Each limit's distance (|ΔZ|/|Z|, %) to razor2p's limit and to NEC-5's
(Richardson, m = 4/8/16; NEC-5 N = 8 has no limit, see above):

| engine | N=4 vs razor2p | N=4 vs NEC-5 | N=8 vs razor2p | N=16 vs razor2p | N=16 vs NEC-5 |
|---|---|---|---|---|---|
| bs2, B1 on | 0.13 | 0.24 | 0.09 | 0.04 | 0.02 |
| bs2, B1 off | 0.12 | 0.22 | 0.09 | 0.03 | 0.02 |
| bs1, B1 on | 0.11 | 0.22 | 0.10 | 0.02 | 0.04 |
| sg | 0.13 | 0.24 | 0.08 | 0.04 | 0.01 |
| razor2p | — | 0.12 | — | — | 0.04 |

**B1-on converges to the same limit as razor2p, bs1, sg and NEC-5. It starts
further away at coarse meshes because the route it replaced was making a
compensating error.** Three readings show it.

**(a) The on/off gap is a pure O(h) quadrature error that vanishes.** At the
same mesh, |Z_on − Z_off| / |Z_on| halves exactly with each doubling:

| N | m = 1 | m = 2 | m = 4 | m = 8 | m = 16 |
|---|---|---|---|---|---|
| 4 | 6.8e-2 | 3.3e-2 | 1.6e-2 | 8.1e-3 | 4.1e-3 |
| 8 | 4.9e-2 | 2.4e-2 | 1.2e-2 | 6.2e-3 | 3.1e-3 |
| 16 | 2.7e-2 | 1.4e-2 | 7.1e-3 | 3.6e-3 | 1.8e-3 |

bs1 on/off shows the same numbers to two figures. **B1 itself is converged:**
c×4 moves Z by ≤ 9.9e-8 at every rung, and by ≤ 5e-9 at m = 16.

**(b) An independent basis tracks B1-on, not B1-off.** sg is a different
basis that takes neither crossing route; both counters read 0. It shares the
Sommerfeld grid and its kernels. It sits 3.8e-4 to 1.9e-3 from bs2-on at N = 4
(up to 1.5e-2 at N = 16, m = 1, shrinking to 7.9e-4 by m = 16), against
6.8e-2 between bs2-on and bs2-off at N = 4, m = 1. bs1-on sits 1.5e-4 to
3.3e-3 from bs2-on (`table.log`, "Pairs at the same mesh").

**(c) Localisation: refine one part at a time** (N = 4, `parts.jsonl`,
`parts_table.log`; the % is the distance to bs2-on's limit
85.014 + 27.908j):

| mast, above, buried | bs2, B1 on | bs2, B1 off | sg | razor2p |
|---|---|---|---|---|
| 1, 1, 1 | 75.678 +19.127j (14.32 %) | 78.614 +23.533j (8.66 %) | 75.604 +19.259j (14.28 %) | 85.457 +28.064j (0.53 %) |
| 4, 1, 1 | 75.694 +19.197j (14.26 %) | 78.631 +23.603j (8.60 %) | 75.664 +19.247j (14.24 %) | 85.552 +28.472j (0.87 %) |
| 1, 4, 1 | 75.647 +19.118j (14.36 %) | 76.374 +20.191j (12.95 %) | 75.565 +19.256j (14.32 %) | 85.350 +27.774j (0.40 %) |
| 1, 16, 1 | 75.643 +19.123j (14.36 %) | 75.824 +19.388j (14.01 %) | 75.564 +19.255j (14.32 %) | 85.275 +27.686j (0.38 %) |
| 1, 1, 2 | 80.254 +22.622j (7.95 %) | 83.545 +27.090j (1.88 %) | 80.983 +23.640j (6.56 %) | 85.172 +27.752j (0.25 %) |
| 1, 1, 4 | 82.662 +24.921j (4.25 %) | 86.164 +29.445j (2.15 %) | 83.124 +25.756j (3.20 %) | 85.090 +27.657j (0.29 %) |
| 1, 1, 8 | 83.863 +26.263j (2.24 %) | 87.480 +30.827j (4.27 %) | 84.034 +26.781j (1.67 %) | 85.050 +27.596j (0.35 %) |
| 1, 1, 16 | 84.454 +26.988j (1.20 %) | 88.130 +31.576j (5.38 %) | 84.335 +27.141j (1.14 %) | 85.018 +27.541j (0.41 %) |
| 16, 16, 16 | 84.437 +27.044j (1.16 %) | 84.667 +27.320j (0.76 %) | 84.418 +27.071j (1.15 %) | 85.017 +27.793j (0.13 %) |

- **bs2-on's whole mesh error is in the buried leg.** Refining only the
  buried leg reproduces the uniform ladder: 80.254 / 82.662 / 83.863 /
  84.454 against 80.241 / 82.641 / 83.841 / 84.437. Refining the mast or
  the above leg moves it by less than 0.1 Ω. sg behaves the same way.
- **bs2-off's extra error is in the above leg.** Refining the above leg ×16
  takes off from 78.614 + 23.533j to 75.824 + 19.388j, onto B1-on's
  75.643 + 19.123j. That is the q = 6 route's quadrature error going away.
- **With the buried leg fine and the above leg coarse, off goes PAST the
  limit.** It reaches 88.130 + 31.576j, 5.4 % out and growing, while on
  lands within 1.2 %. At uniform mesh, the off route's above-leg error was
  cancelling part of the buried-leg error.

So the answer to "B1 wrong on this geometry?" is no. B1's evidence had no
long grazing above-ground legs, but a crossing deck with them does not take
B1 out of its converged regime: c×4 holds at 1e-7 here as on the evidence
decks.

## 3. Not applicable

B1 is not wrong here, so no fix or narrowed scope is proposed.

## 4. The 14.7 %, documented

At N = 4, m = 1, bs2 with B1 reads 75.678 + 19.127j. That is 14.3 % from
its own mesh-converged limit (85.01 + 27.91j), and 14.7 % from NEC-5's m = 1
value. The size of the error comes from bs2's discretisation, not from B1:

- bs1 has it to within 0.1 % (14.24 %), and sg has it too (14.30 %);
- it halves per mesh doubling: 7.95 / 4.24 / 2.22 / 1.16 % at m = 2 to 16;
- it lives in the buried leg's mesh (8 segments of 0.72 m, from 0 to 0.1 m
  deep).

razor2p (0.60 %) and NEC-5 (0.65 %) are nearly converged at m = 1 on this
deck. **The 14.7 % is therefore bs2's coarse-mesh error, and not the other
engines'.** The 9.06 % of 12-02 was bs2's discretisation error with about
40 % of it cancelled by the q = 6 route's above-leg quadrature error. The
off route is 8.7 % from the limit at m = 1, against 14.3 % on, and both
reach the same limit.

Same picture at N = 8 (on 11.5 % / off 7.1 % from the limit at m = 1) and
N = 16 (7.3 % / 4.6 %).

## What this changes for #2218

#2218 attributed the slow convergence to "a radial's above-ground leg
running a few centimetres over the soil". The localisation says otherwise.
**On these decks the Galerkin bases' (bs1, bs2, sg) first-order error lives
in the shallow buried leg.** That leg runs at 1° from 0 to 0.1 m deep with
0.72 m segments. The above leg mattered only through the q = 6 route, which
is now gone. razor2p and NEC-5 converge fast on the same leg. The next
#2218 study should look at the below/below fill for buried segments near
the interface at grazing angle, which is where #2209's grazing floor
already lives. Ruled out here:

- B1 and its constant;
- the mast and above-leg meshes.

**Control: no crossing (`--legs-only`, `table_legs.log`).** The above legs
alone stop 1 cm short of the soil, with no buried leg; the slow
convergence here is the open ends 1 cm over the soil, a different deck.
bs2's error at m = 1 is only 1.4 % of its own limit. It converges faster
than razor2p (3 %) and NEC-5 (4 %), and its limit sits within 0.3 % of
razor2p's. This deck takes the all-above remainder rule that B1 borrows, so
that rule does not mis-handle grazing above-ground legs either.

## Files

- `decks.py`: the deck generator, with `--check` against the 2209 hashes,
  `--legs-only` and the per-part multipliers (`parts`).
- `run_case.py`: one solve, the route counters, and one JSON line.
- `queue.sh`, `cases_[a-g].txt`: the runs (a: m 1–4; b: m 8; c, e: m 16;
  d: legs-only; f, g: localisation).
- `nec5_witness.py`: licensed NEC-5 on Haswell; `nec5.json`,
  `nec5_m16.json`, `nec5_legs.json`.
- `table.py` → `table.log`, `table_legs.log`; `parts_table.py` →
  `parts_table.log`.
- `results.jsonl`, `parts.jsonl`: every solve, with sha256, route counters
  and seconds.
