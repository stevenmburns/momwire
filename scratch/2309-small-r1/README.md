# momwire#2309: the Sommerfeld evaluator at small R1, measured

Rocketlake (avx2), 2026-12-22. Before = main at ecb6e877, built with
`make build` and copied out of the tree (run with `PYTHONPATH=<copy>`, every
row records which `momwire/__init__.py` answered). After = 277f7984. The box
was shared by ~9 builders throughout (load 20-70 on 16 threads), so every
timing here is indicative; the per-evaluation ratios are large enough not to
care.

## The reference

`ref_mp.py` (sweep) and `tests/fixtures/somm_small_r1_2309/make_reference.py`
(the committed fixture) are the same method, written for this issue: mpmath
at 40 digits, the two-term D-pair evaluated as written (40 digits absorb its
cancellation), a contour of its own (0 -> (1+i)d -> L+id -> L, then the real
axis; `mp.quadosc` at h = 0), 48- vs 96-node Gauss-Legendre with an L1
bisection test, no momwire import. A second contour at 48 digits agrees to
<= 7e-26 at every point. Metric: max over the four surfaces of |dS| / |c1|
(the issue's), with S / c1 = R1 e^{j k2 R1} k^2 x (integral combination).

## Precision: the defect was a floor, now the error tracks rtol

Hankel form (forced), average ground (eps 13 - 12.84j at 7 MHz), `rtol_probe.py`:

| R1 | theta | main, rtol 1e-9 | 1e-11 | 1e-12 | 1e-13 | fixed, rtol 1e-9 | 1e-11 | 1e-12 | 1e-13 |
|---|---|---|---|---|---|---|---|---|---|
| 1e-2 | 0 | 7.8e-09 | 7.7e-09 | 7.7e-09 | 7.7e-09 | 1.4e-10 | 1.6e-12 | 2.1e-13 | 6.2e-14 |
| 1e-2 | 0.45 | 1.0e-09 | 9.2e-10 | 9.2e-10 | 9.2e-10 | 1.3e-10 | 1.3e-12 | 1.1e-13 | 1.2e-14 |
| 1e-3 | 0 | 7.8e-08 | 7.7e-08 | 7.7e-08 | 7.7e-08 | 1.6e-09 | 1.3e-11 | 1.4e-12 | 2.1e-13 |
| 1e-3 | 0.45 | 1.0e-08 | 9.2e-09 | 9.2e-09 | 9.2e-09 | 1.5e-09 | 1.4e-11 | 1.1e-12 | 1.3e-13 |
| 1e-4 | 0 | 7.8e-07 | 7.7e-07 | 7.7e-07 | 7.7e-07 | 1.4e-08 | 1.5e-10 | 1.1e-11 | 1.7e-12 |
| 1e-4 | 0.45 | 1.0e-07 | 9.2e-08 | 9.2e-08 | 9.2e-08 | 1.6e-08 | 1.0e-10 | 1.2e-11 | 1.4e-12 |
| 1e-5 | 0 | 7.8e-06 | 7.7e-06 | 7.7e-06 | 7.7e-06 | 1.2e-07 | 1.3e-09 | 1.3e-10 | 1.4e-11 |
| 1e-5 | 0.45 | 1.0e-06 | 1.0e-06 | 1.0e-06 | 1.0e-06 | 1.3e-07 | 1.1e-09 | 1.3e-10 | 1.5e-11 |

The committed fixture (`fixture_errs.py`; auto form = what production runs):

| ground | R1 | theta | main auto 1e-9 | main auto 1e-12 | main forced J 1e-12 | fixed auto 1e-9 | fixed auto 1e-12 | fixed forced J 1e-12 |
|---|---|---|---|---|---|---|---|---|
| average | 1e-3 | 0 | 7.8e-08 | 7.7e-08 | - | 1.6e-09 | 1.4e-12 | - |
| average | 1e-3 | 0.45 | 1.0e-08 | 9.2e-09 | 2.6e-10 | 1.5e-09 | 1.1e-12 | 2.2e-14 |
| average | 1e-3 | 1.2 | 1.6e-10 | 1.6e-10 | 1.6e-10 | 6.4e-12 | 4.5e-15 | 4.5e-15 |
| average | 1e-4 | 0 | 7.8e-07 | 7.7e-07 | - | 1.4e-08 | 1.1e-11 | - |
| average | 1e-4 | 0.45 | 1.0e-07 | 9.1e-08 | 1.4e-08 | 1.6e-08 | 1.2e-11 | 2.2e-14 |
| average | 1e-4 | 1.2 | 1.8e-08 | 1.8e-08 | 1.8e-08 | 6.4e-12 | 4.5e-15 | 4.5e-15 |
| average | 1e-5 | 0 | 7.8e-06 | 7.6e-06 | - | 1.2e-07 | 1.3e-10 | - |
| average | 1e-5 | 0.45 | 1.3e-06 | 1.3e-06 | 1.9e-06 | 1.3e-07 | 1.3e-10 | 4.1e-11 |
| average | 1e-5 | 1.2 | 1.7e-06 | 1.7e-06 | 1.7e-06 | 3.3e-11 | 3.6e-11 | 3.6e-11 |
| sea | 1e-3 | 0 | 9.7e-09 | 9.7e-09 | - | 7.9e-12 | 4.4e-14 | - |
| sea | 1e-3 | 0.45 | 2.3e-08 | 2.3e-08 | 2.6e-11 | 8.0e-12 | 4.8e-15 | 2.4e-14 |
| sea | 1e-3 | 1.2 | 1.3e-10 | 2.5e-11 | 2.5e-11 | 7.0e-12 | 1.0e-14 | 1.0e-14 |
| sea | 1e-4 | 0 | 1.8e-08 | 1.8e-08 | - | 9.8e-12 | 5.4e-14 | - |
| sea | 1e-4 | 0.45 | 2.3e-07 | 2.3e-07 | 1.5e-08 | 7.1e-12 | 7.0e-15 | 2.4e-14 |
| sea | 1e-4 | 1.2 | 1.3e-09 | 1.4e-09 | 1.4e-09 | 7.1e-12 | 5.1e-15 | 5.1e-15 |
| sea | 1e-5 | 0 | 5.1e-07 | 5.1e-07 | - | 2.3e-11 | 1.1e-13 | - |
| sea | 1e-5 | 0.45 | 2.3e-06 | 2.3e-06 | 2.3e-06 | 2.6e-11 | 2.0e-14 | 2.3e-12 |
| sea | 1e-5 | 1.2 | 3.3e-07 | 3.3e-07 | 3.3e-07 | 7.1e-12 | 2.0e-12 | 2.0e-12 |

The Python twin agrees with the C++ walk to the printed digits in every row.
The fixed Bessel form's ~4e-11 at 10 um on average ground does not move with
rtol; it is the next floor (not chased: 4e-11 is past anything printed).

## Cost

Per evaluation (`eval_dump.py`, best of 3, one call each):

* Bessel form at R1 <= 1 mm: main 0.21-0.84 s (the D2 noise held the
  bisection at its depth of 14), fixed 0.23-0.66 ms (one 1.97 ms outlier,
  sea 10 um). The Python twin: 10-21 s against 0.01-0.03 s.
* Hankel form: fixed 0.45-0.67 ms against main's 0.35-0.72 ms at R1 <= 0.1 mm
  (the graded start adds a few ramp panels; single-shot timings on a loaded
  box), and unchanged-to-faster at 1 cm / 1 mm.

Cold renders, fresh process each, paired and ABBA-interleaved, MOMWIRE_THREADS=4,
Sommerfeld store off (`timing.sh`, `tsum.py`; rf32 is the hca2 study's invented
32-radial deck, the rest are corpus decks):

| deck | basis | pairs | main median s | fixed median s | paired fixed/main median (range) | abs(dZ)/abs(Z) |
|---|---|---|---|---|---|---|
| rf32 | razor2p | 5 | 4.874 | 4.490 | 0.934 (0.86-1.05) | 1.1e-08 |
| rf32 | bs2 | 5 | 7.361 | 6.482 | 0.939 (0.82-0.98) | 1.1e-08 |
| 0113_back-yard-dipole | bs2 | 5 | 1.770 | 1.635 | 0.924 (0.77-1.03) | 1.6e-16 |
| 0079_k5rp | razor2p | 10 | 0.701 | 0.678 | 0.974 (0.66-1.86) | 5.6e-09 |
| 0079_k5rp | bs2 | 10 | 0.748 | 0.837 | 1.256 (0.67-1.80) | 5.6e-09 |
| rf8_crossing | bs2 | 10 | 2.304 | 2.190 | 1.082 (0.63-1.43) | 1.2e-08 |

The k5rp / rf8 rows ran at load 54-62 and their pair ratios span 0.6-1.9:
no signal either way at that size. Single-thread cold `SommerfeldGrid` fill,
CPU seconds, 6 pairs (`grid_time.py`, `grid-timing.log`): average ground
r1_max 30 m 0.20 vs 0.20; sea 11.43 vs 11.11 (median). The shipped grid keeps
its smallest rows at the mm scale, which is why the per-evaluation savings
mostly do not reach a deck.

## Printed Z on the corpus

Every case of both golden corpora (`zdump.py` / `zcmp.py`, 203 cases; full-
precision feed Z through the NEC-5 seam, printouts with the generator's
masks): 5 printouts move, each by one unit in the 6th printed figure of a
wire-current cell, no feed Z at its printed precision. |dZ|/|Z|: 0079/0080
k5rp 5.6e-9 (bs2, razor2p, sg), rf8_crossing bs2 1.2e-8, every other case
<= 5.5e-16. No deck moves at the 5th significant figure.

## Against the independent oracle REF-I

REF-I (225 points, five grounds, R1 1e-5 to 0.1 wavelength, k2 = 2 pi; built
apart from this kit and from `make_reference.py`) scored with its own
`eval2309.py`: `refi-tables-main.md` (main) and `refi-tables-fixed.md` (the
fix). Surfaces, production route, digits at rtol 1e-9, theta 0:

| ground | R1/lambda | main | fixed |
|---|---|---|---|
| avg13 14 MHz | 1e-5 / 1e-4 / 1e-3 | 5.2 / 6.2 / 7.2 | 6.7 / 7.7 / 8.7 |
| poor4 28 MHz | 1e-5 / 1e-4 / 1e-3 | 4.5 / 5.5 / 6.5 | 6.0 / 7.1 / 8.0 |
| wet80 3.5 MHz | 1e-4 / 1e-3 / 1e-2 | 7.0 / 7.0 / 7.0 | 9.0 / 9.4 / 9.6 |
| g13 3.5 MHz | 1e-4 / 1e-3 / 1e-2 | 6.5 / 6.5 / 6.5 | 8.9 / 9.4 / 9.6 |

The Bessel form (theta 0.6, 1.2) goes from 7.1-7.9 digits at 1e-5 to 9.2-9.5
everywhere, at 0.2-1.0 ms instead of 77-380 ms (avg13, R1 <= 1e-4). The flat ~6.5-7 digit floor
on the two 3.5 MHz high-loss grounds is gone too: it was the same tail start
(fixed by the graded first step), not a separate defect.

What the fix does not change: at rtol 1e-6 (the production grid uses it) the
Hankel form still loses ~0.5 digit per half-decade of R1 (3.7 digits at 1e-5
on avg13, as on main). That is the tolerance, not a defect: the tails stop at
rtol times the head's peak, and the head cancels by ~1/(k R1) at small R1.
Left for a follow-up (an R1-aware tail tolerance), not taken here.
