# HCA2 (hca2-1209): a VECTORISED half-space Chebyshev atlas, timed (STUDY)

Registered 2026-12-09 ~07:00 local, BEFORE any timed run of this study (load1 < 1,
medians of 3). Study only: clone ~/mw-hca2 (Rocketlake), branch
study/hca2-1209 off momwire origin/main 3600a782 (#2301 B1 default, #2302 razor2p
per-pair above rule in), never pushed. Shipped baselines are a detached worktree of
the same commit, ~/mw-hca2-ship, built unmodified (exe-ship-rz, exe-ship-bs2).

## 0. What was built before this file (bring-up, NOT blind)

- `src/momwire/_hca2_atlas_inline.h`: reads probe 0's HCA1 tables (rf soil, 7 MHz,
  above 30 leaves / 2502 nodes, below 21 leaves / 1948 nodes, unchanged files).
  O(1) location: dyadic shell = binary exponent (frexp) of R1 / R_base (polar) or
  rho / rho_0 (slab), then a per-shell uniform cell grid listing <= 6 candidate
  leaves, neighbour shells on a rounding miss. The 4 complex surfaces of a read are
  one 8-double vector per coefficient: AVX2 two 4-lane FMAs, SSE2 four 2-lane
  mul+add, scalar 8. Batched entry `eval_soa_rt` (64 reads, R1/theta reused from the
  lanes' geometry stage, SoA out, two reads of one leaf interleaved on AVX2) feeds the
  shipped lanes' projection unchanged. MW_HCA2_PATH=avx2|sse2|scalar at run time.
- Hooks: `proj_core` (every scalar above read), the above and below LANES paths
  (kept on: the stencil + surfaces stage replaced by the batch), `proj_one_below` and
  the below scalar stages. With the atlas on, the shipped lazy grids are NEVER FILLED:
  `ensure_nodes` / `census_pays_view` / `field_proj_nodes` / `graded_inner_nodes`
  return at once (above), and the below remainder runs once with no census, no
  `ensure_for`, no `fill_and_run` (below). A read outside the atlas goes to the exact
  pointwise evaluator (above six integrals at rtol 1e-11, below `iv_surfaces`) and
  is counted; params come from `get_grid_lazy` / the below grid's key.
- below_prep: the per-source Bernstein rule (probe 0's MW_HCA_TAU) was the serial
  cost (196 ms of rf32 T=1, 168 ms at T=8: an O(obs x src) complex-root scan). Now
  the focal-sum form (real roots, same rho_B) over OpenMP: 46 ms at T=1, 8 ms at T=8,
  Zin bit-identical.
- Phase timers MW_HCA2_PROF=1 (above_part, below_part, fill_*_medium,
  below_rem_project, above_field_proj_batch, above_graded_inner, cross_and_load).

Bring-up measurements (box NOT quiet, load 1-4; informative only):
- point level: every path vs probe 0's scalar reader <= 1.1e-15 of max|S| over 2e5
  domain reads, both families; batched ns/read (rf above, leaf-coherent order) avx2 73,
  sse2 105, scalar-in-avx2-build 73 (auto-vectorised), sse2 build 115; random order
  avx2 87, scalar 104. Mean 98 terms a read.
- Zin rf32: avx2 vs sse2 vs scalar paths 2e-16 rel; new reader vs probe 0's reader
  (same tables, same rule) 1e-16.
- Main's below rule fails with the atlas (rf32 1.8e-6, rf16 4.3e-6 vs REF-2x); the
  per-source Bernstein rule (MW_HCA_TAU) at tau 1e-4 passes (rf32 1.0e-7) and
  tau 1e-4 -> 1e-9 moves Zin 2.3e-9. Main's above per-pair rule passes as is.
- Re-tiling the atlas at load into k x k children with tail truncation
  (MW_HCA2_RETILE, MW_HCA2_TRUNC) did not lower the term count at 1e-12 truncation
  (97.6 -> 94.5 at k=2): the stored coefficients' tails sit at the build's 1e-9 metric,
  not at round-off. Left OFF.

## 1. Configurations (fixed here)

| name | exe | env |
|---|---|---|
| ship | exe-ship-rz (main, unmodified) | cold grids (MOMWIRE_SOMM_CACHE=0) |
| shipcc | exe-ship-rz | + MOMWIRE_X_CROSSING_CHEB=1, cold |
| shipcc-warm | exe-ship-rz | + crossing_cheb, Sommerfeld disk cache primed in a private dir |
| HCA2 | exe-rz (this branch) | MOMWIRE_X_CROSSING_CHEB=1, MW_HCA2_ABOVE/BELOW = the rf tables, MW_HCA_TAU=1e-4 (below per-source Bernstein rule), MOMWIRE_SOMM_CACHE=0 |
| nec5simd / nec5x13 | /tmp/n5bin/*-static | fresh temp dir per run |

The atlas is read from its file in every HCA2 run (the "warm" atlas); its cold
build is costed separately (section 4). x13 is single-threaded: T=1 only.

## 2. Bars (from the brief, unchanged)

- Accuracy: razor2p Zin within 1e-6 of converged (REF-2x of probe 0) on rf16, rf32,
  rf64, sr32, dip01; vectorised reader vs scalar reader within 1e-12.
- Speed: rf32 and rf64 whole-engine wall at T = 1, 2, 8 vs NEC-5 SIMD and x13.
  Target <= 1.5x NEC-5 SIMD on rf32 at T=1 and T=8. KILL: no better than the
  shipped crossing_cheb route (3.70 / 0.69 s rf32 T=1 / T=8 from the xtab study;
  today's shipcc re-measured in the same batch is the line used).
- Memory: RSS vs NEC-5 and shipped.
- bs2: wire it if feasible (B1 default on crossing decks); accuracy and time or why not.
- Cold start: atlas build time per (frequency, soil) from scratch.

## 3. Predictions (registered before any timed run)

T1. rf32 HCA2: T=1 3.3-3.7 s, T=2 1.9-2.2 s, T=8 0.62-0.72 s.
T2. rf32 shipcc: T=1 2.9-3.3 s, T=8 0.57-0.64 s. So HCA2 is SLOWER than shipcc by
    10-20 % at T=1 and within +-10 % at T=8: on speed alone the KILL line is hit
    (HCA2 does not beat shipcc). At EQUAL accuracy it is not comparable: shipcc is
    3.9e-5 off on rf32 (6.6e-5 rf16, 3.1e-5 rf64), HCA2 1e-7.
T3. vs NEC-5 SIMD (rf32 2.41 / 0.47 s in the MUP batch): HCA2 1.4-1.55x at T=1
    (the 1.5x target passed narrowly or missed), 1.3-1.55x at T=8.
T4. rf64 HCA2: T=1 13-17 s, T=8 2.6-3.2 s; NEC-5 SIMD 9.0 s at T=1 -> 1.5-1.9x.
T5. Where the time goes (rf32 T=1): the crossing contraction (cross_and_load, the
    production crossing_cheb) 55-60 %, the below medium 25-30 % (atlas reads ~9e6),
    the above medium 5-7 %, factor 4 %.
T6. RSS: rf32 ~120-140 MB (NEC-5 45-55 MB; ship 377 MB); rf64 ~380 MB (NEC-5 145 MB;
    ship 1.7 GB).
T7. Cold atlas build in C++ from scratch (nodes x the shipped evaluator at rtol
    1e-12, OpenMP): rf above + below 0.3-1.5 s at T=8, 2-8 s at T=1; the probe-0
    Python builder took 192 s + 10 s.
T8. bs2: wired through the same hooks; the 5 % of its above reads below R1 = 1 mm
    miss the table and go to the exact evaluator, which I expect to make it
    unusable for timing (minutes) until the atlas extends below 1 mm; with a
    small-R1 extension it reaches 1e-6 on rf32 vs REF-2x (bs2's converged value
    is the same physics) but its fill stays >= 3x razor2p's.
T9. The fresh reference (section 5) agrees with the shipped evaluator at rtol 1e-12
    to <= 1e-11 (metric |dS|/|cm|) at R1 >= 5 cm and dip01's read points, and
    REFUTES the 1e-9 table bar at R1 = 1-2 mm only as far as the evaluator's own noise
    (1e-9..8e-9) goes: the atlas is within 1e-9 of the fresh reference except where
    it was fitted to that noise.

## 4. Cold start (method)

The atlas layout (leaves, degrees) is a function of the soil and k, adapted once; a
new (frequency, soil) rebuilds the nodes. Costed two ways: (a) probe 0's Python
stage-1 wall (adaptive, validated), (b) C++: every Lobatto node of the existing
layout plus 24 validation points a leaf through `six_integrals` (rtol 1e-12) /
`somm_below::iv_surfaces`, timed at T=1 and T=8 in a study tool.

## 5. Reference (method)

`scratch/hca2/ref/ref_mp.py`, written fresh: mpmath (30 digits), the six NEC-2
lambda-integrands as momwire defines them (NEC eqs 148-153 with the eqs 154-155
D1/D2), integrated on 0 -> (1+i)d -> L+id -> L (above the k2/k1 branch points,
which cut downward), then along the real axis L -> inf by `quadosc` (J0 period 2 pi/rho)
or tanh-sinh when rho is small against h. Surfaces assembled as REF-1 does. Checked by
precision (25 vs 35 digits) and contour (d, L changed). Validated against REF-1's
evaluator at dip01's read points; then evaluator and atlas against it at R1 = 1-10 mm.

## 6. Results (2026-12-09, after the runs; predictions above left as registered)

Timing medians: runs/timing-medians.md (every rep started at load1 < 1; raw in
runs/timing.log). Cold build: runs/timing2.log. Reference: ref/compare-all.txt.

- T1 HIT (3.59 / 1.99 / 0.74 s). T2 HIT: shipcc 3.17 / 0.64 s, HCA2 13 % slower at
  T=1 and 16 % at T=8, so the KILL line is hit on speed. T3: 1.49x at T=1 (target
  met narrowly) and 1.00x at T=8. T4: rf64 13.97 s (1.49x) and 2.93 s (2.03x, above
  the range). T5: cross_and_load 56 %, below medium 31 %, above medium 5 %, factor 4 %.
  T6 HIT.
- T7 MISSED by 6x: the C++ rebuild takes 43.6 s at T=1 and 6.0 s at T=8, because the
  above evaluator costs 11.8 ms an eval at rtol 1e-12. The refit reproduces the
  stored coefficients bit for bit.
- T8: the miss half held. bs2 reads go down to R1 ~ 5 um. Extending the atlas to
  7.8 um did not help: the evaluator's own noise there is 1e-6..2e-4, and bs2 still
  missed below 7.8 um and ran for more than 15 min. bs2 is NOT wired.
- T9 PARTLY REFUTED, worse than predicted.
  - dip01 points agree to about 1e-10.
  - At R1 = 1-10 mm with theta < atan(0.5) (the Hankel form), the evaluator, and so
    the atlas, is off by 3e-8..2.7e-6, scaling as about 1/R1. The Bessel form is
    good to 1e-9..1e-11 at the same points.
  - So the 1e-9 table bar is not met there, and the error comes from the
    evaluator, not the fit.
  - The forced-Bessel rebuild (FORCE_J_R1) failed to fit: 17 fails, and its domain
    error was 6e-4. Zin sensitivity is therefore not measured.
