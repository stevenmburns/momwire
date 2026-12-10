# HCA3 (hca3-1209): attack HCA2's three blockers (STUDY, probes only)

Registered 2026-12-09 ~17:10 local, BEFORE any timed run of this study. Clone
~/mw-hca3 (Rocketlake), branch study/hca3-1209 off ~/mw-hca2's study/hca2-1209
(0e2a43d3, itself off momwire origin/main 3600a782). Never pushed. Question: can ONE
half-space Chebyshev atlas replace the shipped Sommerfeld grid machinery for BOTH
razor2p and bs2, at <= ~15 % warm slowdown?

## 0. Bring-up done before this file (accuracy only, no timing; box loaded)

Everything below is momwire's PYTHON evaluator (`_sommerfeld._six_integrals`, the
same contours, rule and constants the C++ ports), rf soil (13, 0.005) at 7 MHz,
against REF-M (HCA2's mpmath 30-digit Bessel-form reference) in HCA2's metric
max |dS|/|cm| over the four surfaces. Files: probeA1..A3 (+ A1.txt).

- **Root cause 1: the D2 kernel cancels catastrophically.** NEC eq 155 as coded,
  D2 = 2/(k1^2 g2 + k2^2 g1) - 2/(g2 (k1^2+k2^2)), is a difference of two ~1/lam
  terms whose result is c3/lam^3: it loses (lam/k)^2 digits, i.e. ~1/(k R1)^2 of
  relative accuracy at the lam ~ 1/R1 that small R1 needs. Algebraically
  D2 = 2 k2^2 (k1^2-k2^2) / [(g1+g2)(k1^2 g2 + k2^2 g1) g2 (k1^2+k2^2)]
  D1 = 2 (k1^2 g2 - k2^2 g1) / [(g1+g2) g2 (k1^2+k2^2)]
  with no subtraction. Bessel form, stable kernel: <= 2.4e-12 vs REF-M at every
  REF-M point theta >= 0.05, R1 = 1e-4 .. 20 m (shipped kernel: up to 2e-4 at 10 um,
  1e-2 at 10 um theta 0.05); 1.3e-9..2.4e-9 at 10 um.
  So HCA2's "Bessel form good to 1e-9..1e-11" was true only above ~1 mm, and
  its "evaluator noise 1e-6..2e-4 at 7.8 um" (blocker 1) is THIS cancellation.
- **Root cause 2: the Hankel form's 1/R1 floor is its RIGHT TAIL's first panels.**
  Piece by piece against mpmath on the same contour (probeA3, R1 1 mm, theta 0.3):
  a->b, b->c, c->d and the left tail <= 7e-15 (rel. to the answer), the right tail
  8.4e-7 on integrands 0 and 3 (the J1/x ones) and 4.9e-10 on integrand 2. The
  right tail starts at waypoint d = 1.01 Re k1 + 0.99 j Im k1, ~1.6 % of |k1| from
  the k1 branch point, and its first panel is ONE 24-point rule 0.5 kmax long. A
  square-root point that close to a panel end is not integrated to 1e-12, and
  integrands 0/3 carry H1(2)(x)/x ~ 1/x^2 there, so the error relative to the
  O(1/R1) answer grows like 1/(k rho). Unchanged by the stable kernel and by
  rtol (1e-12 vs 1e-13 identical in HCA2) -- a fixed-rule error.
  Making every ramp panel adaptive removes ~4 decades (probeA4 ramp_ad).
  Grading from lam = 0 instead (probeA4 grade) does nothing: wrong singularity.
  Dropping the H1 pole part (its contour integral is exactly zero) is RIGHT in
  exact arithmetic but kills the tail's decay at small h (probeA5): rejected.

## 1. Predictions (registered before any timed run)

A. Evaluator.
- PA1. Stable D1/D2 + the right tail's first step graded to its distance from
  {k1, k2, 0} (then the shipped doubling) meets <= 1e-10 vs REF-M at every
  REF-M point R1 = 1 um .. 20 m, theta = 0 .. 1.3, in BOTH forms where each is
  defined; extra cost <= 10 % evaluations (a handful of short panels).
- PA2. Switch rule. Once both forms meet the bar the switch is a COST rule:
  Bessel panels ~ ln(1/tol) rho / (0.2 pi h), Hankel ~ ln(1/tol)/(0.2 pi) + the
  ramp, independent of theta. Equal near rho ~ h; predicted crossover
  rho/h in [1, 3] (the shipped rho < 2h sits inside it).
- PA3. Shipped code: the same floor IS in the shipped evaluator (C++ ports the
  same kernel and tail). Effect on shipped Zin (rebuilt grids, cold): < 1e-7
  relative on rf16/rf32/sr32/dip01/sea16 razor2p, because the shipped grid's
  own interpolation error (~1e-5 of Zin, HCA2) and its smallest R1 rows (>= mm)
  dominate. bs2: < 1e-6. I.e. a real defect with no visible Zin effect today.

B. Small R1 for bs2.
- PB1. Near R1 = 0, S = S0(theta) + R1 S1(theta) + O(R1^2 log R1) (S0 = NEC eqs
  169-172, already analytic). The atlas therefore needs no special function:
  ONE core leaf per theta band on R1 in [0, R0] with the R1 = 0 Lobatto row set
  from eqs 169-172, degree <= 4 in R1, fits to 1e-9 for k R0 <= 1.5e-4
  (R0 = 1 mm at 7 MHz). The HCA2 tables' smallest shell (1-2 mm) is kept.
- PB2. With the stable evaluator, the core leaf fits first time (no FORCE_J).
- PB3. bs2 wired to the atlas (above + below) runs rf16, rf32, sr32, dip01,
  sea16 to completion with ZERO misses; Zin within 1e-6 of the reference
  (REF-X: bs2, same mesh, every above read the exact stable evaluator, every
  below read the exact below evaluator -- a direct-integration reference).
- PB4. bs2-atlas wall rf32 T=8: 3-8 s (shipped bs2 11.7 s, mostly grid lookups
  and lazy fills that the atlas replaces), still >= 4x razor2p.

C. Cold build.
- PC1. Zin sensitivity: a table error delta (in |dS|/|cm|) moves Zin by
  <= ~delta (relative), so Zin 1e-7 needs delta ~1e-7, NOT 1e-12: fit target
  1e-8, evaluator rtol 1e-9.
- PC2. Most of HCA2's 11.8 ms/eval is the adaptive c->d segment and tail start
  hugging the k1 branch point at qtol 1e-12, plus small-R1 Bessel tails. At
  rtol 1e-9 with the graded tail: 1.5-3 ms/eval at T=1.
- PC3. Cold atlas (above + below, rf, 7 MHz): T=8 avx2 0.8-2 s, T=2 sse2 5-10 s
  -> both bars MET, narrowly. Reuse across nodes (one lambda grid shared by a
  leaf's Lobatto column) is the lever if not.
- PC4. Cache: keyed in the Sommerfeld store like a grid (eps rung, k, family,
  build tolerance); warm load < 5 ms.

D. Timing (quiet box, medians of 3, load1 < 1 at each rep start).
- PD1. rf32 T=8 avx2 warm: atlas razor2p 0.70-0.78 s (HCA2 0.74), shipcc
  0.60-0.66 s, NEC-5 SIMD 0.45-0.75 s. Atlas 10-20 % slower than shipcc.
- PD2. atlas bs2 rf32 T=8 3-8 s; shipped bs2 11-13 s; shipped bs2 +
  crossing_cheb only in the Python route (the exe refuses it), 6-12 s.
- PD3. T=2 sse2: atlas razor2p rf32 2.3-2.8 s; ratios as at T=8 +-5 %.
- PD4. Cold (atlas build included): razor2p rf32 T=8 = warm + PC3.

## 2. Configurations

**Rebase first (2026-12-09 ~17:45).** The branch sat on 3600a782, before
momwire#2305 (crossing_cheb on bs2, Python and the nec5-bs2 exe) and #2307 (eps
rungs 10 % -> 2 %). The eight study commits rebased onto github main 502d85f8
with no conflict (`_sommerfeld.py`, `_somm_grid_core*` merged clean: the study
only adds env-gated hooks, so the shipped 2 % rungs stand). Pre-rebase tip kept
as local branch `study/hca3-1209-prerebase`. `make build` (REQUIRE_ACCEL);
`MOMWIRE_FORCE_VARIANT=sse2` loads `_accelerators_sse2` (checked: `VARIANT` reads
sse2; the no-vectorize patch from 3781189f survived the rebase).

**Exes (rebuild.sh), all no-Python, Release:** study = the rebased tree;
shipped = `git archive 502d85f8 extern src standalone pyproject.toml`
(shipsrc/), so the baselines carry neither the study hooks nor stale bits.
`bin/{rz,bs2}-{v2,ship}{,-sse2}`; sse2 = `MW_EXE_VARIANT=sse2`.

**Gating checks (before any timing):**
- Atlas flags off, study exe vs plain-main exe, rf16 and sr32-gn2, razor2p and
  bs2, avx2 and sse2: all 8 printouts `cmp`-identical (runs/gated/).
  `MOMWIRE_X_CROSSING_CHEB=0` printout == unset. Shipped bs2 now accepts
  crossing_cheb (line 2 `+crossing_cheb`), study == shipped bytes with it on.
- rf32 atlas vs REF-X after the rebase (rgate.sh): bs2 2.30e-10, razor2p
  2.89e-10 -- the same Z bits as before the rebase (atlas and REF-X both).

**Lane D (timing.sh), quiet box:** load1 < 1 before EVERY run (refit, exe, NEC-5);
medians of 3; one.sh fresh short cwd per run. Lanes T=8 avx2 and T=2 sse2.
Decks rf16, rf32, sr32-gn2, sea16, rf64 (scratch/hca2/decks), 7 MHz.
Each exe configuration runs COLD (fresh `MOMWIRE_SOMM_CACHE_DIR`, store on) then
WARM (second run on the same store), within one rep; reps interleave configs.

| # | tag | exe | atlas | crossing_cheb |
|---|---|---|---|---|
| 1 | rzship | razor2p, 502d85f8 | - | off |
| 2 | rzship-cc | razor2p, 502d85f8 | - | on |
| 3 | bs2ship | bs2, 502d85f8 | - | off |
| 4 | bs2ship-cc | bs2, 502d85f8 | - | on |
| 5 | rzatlas-cc | razor2p, study | on | on |
| 6 | rzatlas | razor2p, study | on | off |
| 7 | bs2atlas-cc | bs2, study | on | on (the single-method candidate) |
| 8 | bs2atlas | bs2, study | on | off |
| 9 | nec5simd | NEC-5 SIMD d0c1383 static | - | - (fresh cwd, cold only) |

Atlas env: `MW_HCA3_EVFIX=3 MW_HCA_TAU=1e-4 MW_HCA2_ABOVE/BELOW=tables3/<soil>-{above,below}-c.bin`
(soil rf for rf*/sr32, sea for sea16). The atlas tables are read from disk in
both states; the atlas BUILD is timed apart: `build_atlas.py refit` on the
c-layouts, NTEST 0 (nodes only, no validation points: the production cost),
above rtol 1e-9, below 1e-8, both soils, both lanes, 3 reps (its internal
`wall_s`, Python start-up excluded). Cold atlas = refit (above + below) + cold run.
Shipped bs2 on sea16 is run once per lane per crossing_cheb setting to record
the refusal, no reps. Zin: HCAZ hook (17 figures) on study exes, the printout's
feed row (5 figures) on shipped exes and NEC-5.

## 3. Results

Run 2026-12-09 18:19 -> 22:02 (timing.sh, runs/timingD.log, 535 lines; tables
runs/tabD.md from tabD.py). load1 < 1 held at the start of every one of the
runs (checked over every load0 in the log). A first start at 18:08 was aborted
after rf16 rep 1: one.sh read the printout's Zin one column late (Zim, Yre);
fixed, log kept as runs/timingD-aborted-zcol.log, not used.

### 3.0 Accuracy gates

- **sea16 B gate (bgate.sh, before the rebase):** atlas vs REF-X, bs2 4.16e-11,
  razor2p 1.72e-10. REF-X ran to completion on both (bs2 1632 s, razor2p 947 s
  at T=8 on a loaded box).
- **rf32 after the rebase (rgate.sh):** bs2 2.30e-10, razor2p 2.89e-10, Z bits
  identical to the pre-rebase gate.
- **The shipped grids, against REF-X** (5-figure printout): rf16 bs2 ~5e-5,
  razor2p ~6e-5; rf32 bs2 ~3e-5. At the shipped 2 % rungs, the shipped grid is
  4-5 decades further from the direct reference than the atlas.
- **atlas avx2 vs atlas sse2 Zin:** agree to ~1e-14.
- **crossing_cheb on vs off under the atlas:** moves Zin 1e-10..3e-10, its
  registered "one part in a billion".
- **NEC-5 SIMD vs atlas razor2p:** ~1e-4.

### 3.1 Cold atlas build (refit, NTEST 0, median of 3, Python start-up excluded)

| soil @ 7 MHz | family | evals | T=8 avx2 s | T=2 sse2 s |
|---|---|---|---|---|
| rf (13, 0.005) | above | 1808 | 0.070 | 0.431 |
| rf | below | 603 | 0.016 | 0.070 |
| sea (81, 4) | above | 2387 | 0.652 | 4.153 |
| sea | below | 1243 | 0.035 | 0.160 |
| **rf total** | | | **0.086** | **0.501** |
| **sea total** | | | **0.687** | **4.313** |

The switch sweep at T=8 avx2, above rf, came out flat:
- MW_HCA3_SWITCH = 1: 0.083 s
- = 2: 0.070 s
- = 4: 0.055 s
- = 16: 0.062 s
- = 1e9: 0.078 s

That puts the cost optimum near rho/h ~ 4, against the registered PA2 window of 1-3. The differences are only about 30 %.

### 3.2 Wall, median of 3, cold / warm (s)

T=8 avx2:

| config | rf16 | rf32 | sr32-gn2 | sea16 | rf64 |
|---|---|---|---|---|---|
| 1 rzship | 1.73 / 1.45 | 5.14 / 4.81 | 0.20 / 0.17 | 5.09 / 2.20 | 26.35 / 23.91 |
| 2 rzship-cc | 0.22 / 0.19 | 0.64 / 0.61 | 0.20 / 0.18 | 4.90 / 2.89 | 2.82 / 2.81 |
| 3 bs2ship | 3.78 / 3.71 | 10.92 / 10.82 | 0.43 / 0.39 | refused | 31.18 / 30.99 |
| 4 bs2ship-cc | 0.69 / 0.62 | 2.24 / 2.16 | 0.42 / 0.39 | refused | 8.29 / 8.19 |
| 5 rzatlas-cc | 0.21 / 0.20 | 0.67 / 0.65 | 0.17 / 0.17 | 3.01 / 3.02 | 2.90 / 2.90 |
| 6 rzatlas | 1.70 / 1.46 | 5.16 / 4.86 | 0.17 / 0.16 | 3.19 / 2.32 | 26.36 / 24.02 |
| 7 bs2atlas-cc | 0.64 / 0.64 | 2.21 / 2.19 | 0.43 / 0.42 | 6.47 / 6.42 | 8.34 / 8.38 |
| 8 bs2atlas | 3.72 / 3.73 | 10.89 / 10.83 | 0.43 / 0.43 | 6.30 / 6.27 | 31.22 / 31.11 |
| 9 nec5simd (cold) | 0.23 | 0.48 | 0.24 | 0.41 | 1.46 |

T=2 sse2:

| config | rf16 | rf32 | sr32-gn2 | sea16 | rf64 |
|---|---|---|---|---|---|
| 1 rzship | 5.96 / 4.33 | 14.08 / 12.20 | 0.68 / 0.51 | 26.53 / 7.88 | 82.20 / 69.10 |
| 2 rzship-cc | 1.03 / 0.93 | 2.96 / 2.85 | 0.68 / 0.51 | 25.91 / 12.93 | 10.94 / 10.84 |
| 3 bs2ship | 14.53 / 14.14 | 38.71 / 38.10 | 1.40 / 1.18 | refused | 102.96 / 101.93 |
| 4 bs2ship-cc | 1.40 / 1.10 | 4.05 / 3.74 | 1.40 / 1.18 | refused | 14.28 / 13.94 |
| 5 rzatlas-cc | 1.05 / 1.04 | 3.30 / 3.31 | 0.66 / 0.66 | 13.21 / 13.19 | 12.61 / 12.60 |
| 6 rzatlas | 6.00 / 4.47 | 14.47 / 12.64 | 0.66 / 0.66 | 13.82 / 8.15 | 83.61 / 70.54 |
| 7 bs2atlas-cc | 1.20 / 1.20 | 4.03 / 4.03 | 1.47 / 1.47 | 27.23 / 27.05 | 14.95 / 14.94 |
| 8 bs2atlas | 14.30 / 14.24 | 38.66 / 38.30 | 1.48 / 1.47 | 27.08 / 26.90 | 103.34 / 102.73 |
| 9 nec5simd (cold) | 0.45 | 1.30 | 0.49 | 0.66 | 4.68 |

**Shipped bs2 on sea16 refuses**, both crossing_cheb settings and both lanes:
"not served by this build: a buried deck whose grazing pairs lie past the
Sommerfeld range cap". The atlas serves it.

**Zin** for every run is in runs/tabD.md. Every atlas Z is the gate's Z (3.0).
Shipped Z agrees with the atlas to the 3-6e-5 shipped-grid error of 3.0.

### 3.3 Ratios atlas / shipped, both with crossing_cheb

"Cold+build" adds the refit total for the deck's soil (3.1) to the atlas cold
run. The shipped cold run builds its own grids, so this is the like-for-like
cold number.

| pair | lane | state | rf16 | rf32 | sr32-gn2 | sea16 | rf64 |
|---|---|---|---|---|---|---|---|
| bs2 | T=8 avx2 | warm | 1.03 | 1.01 | 1.08 | (ship refuses) | 1.02 |
| bs2 | T=8 avx2 | cold run | 0.93 | 0.99 | 1.02 | - | 1.01 |
| bs2 | T=8 avx2 | cold+build | 1.05 | 1.03 | **1.23** | - | 1.02 |
| bs2 | T=2 sse2 | warm | 1.09 | 1.08 | **1.25** | - | 1.07 |
| bs2 | T=2 sse2 | cold run | 0.86 | 1.00 | 1.05 | - | 1.05 |
| bs2 | T=2 sse2 | cold+build | **1.21** | 1.12 | **1.41** | - | 1.08 |
| razor2p | T=8 avx2 | warm | 1.05 | 1.07 | 0.94 | 1.04 | 1.03 |
| razor2p | T=8 avx2 | cold run | 0.95 | 1.05 | 0.85 | 0.61 | 1.03 |
| razor2p | T=8 avx2 | cold+build | **1.35** | **1.18** | **1.28** | 0.75 | 1.06 |
| razor2p | T=2 sse2 | warm | 1.12 | **1.16** | **1.29** | 1.02 | **1.16** |
| razor2p | T=2 sse2 | cold run | 1.02 | 1.11 | 0.97 | 0.51 | 1.15 |
| razor2p | T=2 sse2 | cold+build | **1.50** | **1.28** | **1.71** | 0.68 | **1.20** |

With crossing_cheb off, the atlas tracks shipped to within 0.94-1.10 warm,
except sr32-gn2 at T=2 (1.25-1.29). With it off, fill dominates and the
remainder source does not matter.

### 3.4 Predictions against results

- **PD1 holds.** rf32 T=8 warm: atlas razor2p 0.65 s, shipcc 0.61 s, so the
  atlas is 7 % slower. NEC-5 0.48 s.
- **PB4/PD2 fail.** Atlas bs2 rf32 at T=8 is 10.9 s, against a predicted 3-8 s.
  It equals shipped bs2 (10.9 s). bs2's fill time is not grid lookups. With
  crossing_cheb on, both take 2.2 s, so the crossing pairs were the cost, and
  #2305 already removed it on main.
- **PD3 holds in kind.** At T=2 sse2, atlas razor2p rf32 runs 3.3 s, against a
  predicted 2.3-2.8 s. The ratio is 1.16 rather than T=8's 1.07: worse at T=2
  than the +-5 % predicted.
- **PC3 holds, by margin.** The cold build is 0.09 / 0.50 s on rf and
  0.69 / 4.3 s on sea, against bars of 2 / 10 s.
- **Not root-caused:** the atlas runs' cold == warm, while the shipped warm
  saves 0.1-0.3 s on small decks. Something the shipped store saves is still
  computed on every atlas run (sr32-gn2's 1.25-1.29 at T=2). Under crossing_cheb
  on sea16, the shipped razor2p warm run is slower than off (12.9 vs 7.9 s at
  T=2). That is a shipped-path oddity, noted here and not chased.

### 3.5 Verdict

- **(a) bs2 + crossing_cheb, atlas vs shipped.**
  - Warm: within 15 % at T=8 avx2 on every deck (1.01-1.08). At T=2 sse2 it is
    within 15 % on rf16/rf32/rf64 (1.07-1.09), but NOT on sr32-gn2 (1.25,
    +0.29 s on 1.18 s).
  - Cold including the atlas build: within 15 % at T=8 except sr32-gn2 (1.23).
    At T=2 sse2 only rf32/rf64 pass (1.12 / 1.08); rf16 is 1.21 and sr32 1.41.
  - On sea16 the atlas is strictly better: shipped refuses and the atlas
    answers to 4e-11 of REF-X.
  - **So: yes on large decks, no on small decks**, where a fixed ~0.2-0.5 s of
    per-run atlas cost (build at T=2, and the store saving it does not get)
    dominates.
- **(b) razor2p + crossing_cheb.**
  - Warm: within 15 % at T=8 (0.94-1.07). At T=2 sse2 it is borderline (1.12,
    1.16, 1.16) and fails on sr32-gn2 (1.29).
  - Cold including the build: fails on the rf-soil decks, at T=8 on rf16,
    rf32 and sr32 (1.18-1.35; rf64 passes at 1.06) and at T=2 on all four
    (1.20-1.71). It wins clearly on sea16 (0.68-0.75),
    where the shipped grid's cold fill is itself expensive.
  - razor2p's shipped path is so cheap (0.2-0.6 s) that the atlas's fixed costs
    show. **No, not within 15 % cold.**
- **(c) Cold atlas build per (frequency, soil).** rf: 0.086 s at T=8 avx2,
  0.50 s at T=2 sse2. Sea: 0.69 s / 4.31 s. **Both bars (<= 2 s, <= 10 s) are met
  on both soils.** Caveats:
  - This is a REFIT of an existing layout, lambda-scaled. Each soil here has its
    own adapted layout (`*-c.bin.layout.json`), and the adapt step is not in the
    cold number. A production atlas needs either one soil-generic layout or the
    adapt cost added.
  - Python start-up is excluded, as an in-process C++ build would have none.
- **(d) What one atlas would let us delete** (read at 502d85f8; group counts are
  approximate, from a read-only code map).
  - **Deletable, ~6.3k source lines plus ~2.4k test/script lines:**
    - `_somm_grid_core.cpp`, ~660 of 1252 lines: `layout_grid` with the
      near-grazing keyed rows, `fill_nodes`, `blend`, `scaled_to`, `eps_rungs`;
      the master store keys and serialisation; `Master`/`View`,
      `get_grid(_lazy)`, `ensure_nodes`, `census_pays(_view)`, `lazy_*`,
      `check_read`. Also most of `_somm_grid_core.h`.
    - `_somm_below_grid_core.{h,cpp}` whole (move `k_medium`/`lambda_m` out
      first).
    - `_somm_below_fill_core.cpp` lines ~323-1317: `make_grid`, `fill_region`,
      `fill_lazy`, the below store, the anchors, `FillSource`.
    - The census and node-mark code in `_somm_proj_core`, `_somm_field_core`,
      `_somm_below_proj_core`, `_accel_somm`, `_accel_somm_pairs`,
      `_accel_mw568`, `_bspline_fill_core` (`remainder_pair_census` and the
      `fill_buried` census blocks), `_sinusoidal_fill_core:somm_census` and
      `prepare_compose`.
    - The stencil/region parts of `_accel_somm_proj_inline.h` and
      `below_address`/`below_stencil`.
    - In Python:
      - `_sommerfeld.py`: the `_SOMM_GRID_LAYOUT`/graze/eps-bucket constants,
        `SommerfeldGrid` (keep `_lagrange4`), and the get/ensure/census
        functions, ~1k lines.
      - `_sommerfeld_below.py`: the layout constants and
        `SommerfeldGridBelow(Blended)`/`get_grid_below`/anchors, ~1.45k lines.
      - `_somm_disk_cache.py`: the grid entries.
    - The tests: `test_somm_grid_core`, `test_lazy_grids_1512`,
      `test_somm_rung_blend_902`, `test_below_grid_spacing`,
      `test_near_grid_layout_2298` and most of `test_somm_disk_cache_1224`.
  - **Must stay:**
    - The exact evaluators: `_somm_kernel_core`, the six-lane and contour lanes,
      `_somm_below_six_inline.h`, `_somm_below_fill_core` 1-322 (`iv_surfaces`,
      `six_many`), and `_sommerfeld.py` / `_sommerfeld_below.py`'s direct
      evaluators. These build the atlas.
    - The R1 = 0 limits (`iv_surfaces`/`c1_of`) and `py_quot`.
    - The shared disk store: `disk_*` and the LRU bound. Crossing sheets and
      transmitted use it.
    - **The whole transmitted family:** `_somm_transmitted_core` (~1.8k) and
      `_sommerfeld_transmitted.py` (~1.8k). Its table is 3-D over
      (z', ln R, theta), so an (R1, theta) above/below atlas cannot serve it.
    - All crossing / near-interface code (it reads no `somm_core` grid).
    - Every grid READER stays, rewired to the atlas.
  - **Needs a decision before anything is deleted:**
    - The far-table edge continuation (`far_pack`/`far_continue`) past the
      15-lambda cap.
    - The graded rule's lattice seams (`_remainder_graded*`) and pair-reuse's
      `REMAINDER_TIE_REL`. Both key on grid region breaks and would be
      re-derived for Chebyshev panel edges, which moves bs2/razor2p bits.
    - The below theta floor, grazing clamp and r1 cap refusals.
    - Every OTHER solver that reads the same grids: sinusoidal,
      sinusoidal_galerkin, hmatrix, array_block, pulse, the NE/NH near field.
      The grid code cannot go until every one of them moves.
    - The golden printouts whose bits come from grid interpolation.
- **Bottom line.**
  - Accuracy: one atlas is decisively better, 1e-10 vs the shipped grid's
    3-6e-5 of REF-X. It serves sea16, which shipped bs2 refuses, and its cold
    build is cheap.
  - Speed: it is NOT a free replacement. Warm, it costs 0-9 % on medium and
    large decks and up to ~30 % on the smallest. Cold, the small rf-soil decks
    pay 20-70 %, all of it a fixed sub-second cost.
  - Deletion is bounded by the transmitted family and the other solvers. A
    single atlas removes the above/below grid machinery (~6k lines), not the
    Sommerfeld table code as a whole.
  - Next lever, if pursued: find what the atlas run recomputes that the shipped
    warm store saves (sr32-gn2), and cache the built atlas in the store (PC4:
    keyed like a grid). That turns "cold+build" into the warm number after the
    first run.
