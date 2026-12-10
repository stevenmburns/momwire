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
(filled before the timing runs; same shapes as HCA2 section 1)

## 3. Results
(after the runs; predictions above stay as registered)
