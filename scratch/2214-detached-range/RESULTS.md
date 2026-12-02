# momwire#2214 — results

Laptop (i7-8550U), slot mw-2, branch `fix/detached-range-g8` off origin/main
5b2155d7. Prediction registered first in `PLAN.md` (a42b9055); misses are
listed at the end. Every Z names its engine: NEC5 is the licensed reference
(black box), razor2p / bs2 / sg are momwire's bases.

## Route: a longer table, not razor2p's direct cross blocks

razor2p serves a detached deck through per-pair direct transmitted
evaluation. For bs2 and sg that route would hand the contour one evaluation
per cross point pair; the table costs one per node and is shared by every
deck with the same soil, frequency and depth (and cached on disk).
Measured on r12 (`probe_route.py`, `route.json`):

| | contour evaluations | wall (cold, cache off) |
|---|---|---|
| table, r12 (2.44 λ0, one z′ rung, 1.5° θ step) | 5,124 nodes | 0.87 s fill |
| direct, bs2's cross point pairs | 300 × 30 = 9,000 | — |
| direct, sg's cross point pairs | 700 × 70 = 49,000 | — |

The direct route scales with (above nodes × below nodes); the table with
log range. The table is also the existing architecture: the change is a
constant, an edge, and a θ step, in Python and C++ alike.

## Accuracy against direct integrals (the G-U3-8 metric, bar 1e-3)

Per-surface relative error, table built to 8 λ0 on the shipped code,
sampled at band edges, random points and the half-step mid-cells of both
axes (`probe_accuracy.py`, `accuracy.json`). Columns are θ bands in degrees.

| cell (z′) | R band (λ0) | [0,3) | [3,15) | [15,45) | [45,90] |
|---|---|---|---|---|---|
| A/7 MHz (0.15) | 2–3 | 1.6e-5 | 4.1e-5 | 1.6e-6 | 4.5e-6 |
| | 3–5 | 4.5e-5 | 5.3e-5 | 2.3e-6 | 3.6e-6 |
| | 5–8 | 1.2e-4 | 1.1e-4 | 3.1e-6 | 3.0e-6 |
| B/7 MHz (0.15) | 2–3 | 1.1e-5 | 1.5e-5 | 1.3e-6 | 4.1e-6 |
| | 3–5 | 3.5e-5 | 6.3e-5 | 2.3e-6 | 3.4e-6 |
| | 5–8 | 1.1e-4 | 3.1e-4 | 3.7e-6 | 2.8e-6 |
| C/7 MHz (0.15) | 2–3 | 2.9e-4 | 4.5e-5 | 2.8e-6 | 4.8e-6 |
| | 3–5 | 4.0e-5 | 2.7e-5 | 2.4e-6 | 3.8e-6 |
| | 5–8 | 8.8e-5 | 5.4e-5 | 3.0e-6 | 3.0e-6 |
| A/7.1 MHz (0.3, r12's soil) | 2–3 | 1.5e-5 | 3.9e-5 | 1.6e-6 | 4.6e-6 |
| | 3–5 | 4.5e-5 | 5.2e-5 | 2.3e-6 | 3.7e-6 |
| | 5–8 | 1.2e-4 | 1.1e-4 | 3.1e-6 | 3.0e-6 |
| A/28.4 MHz (0.3) | 1–2 (old domain) | **5.0e-2** | **2.9e-2** | 1.6e-4 | 7.3e-6 |
| | 2–3 | **2.0e-2** | **1.1e-3** | 1.7e-6 | 4.7e-6 |
| | 3–5 | **2.1e-3** | 2.8e-5 | 1.8e-6 | 3.7e-6 |
| | 5–8 | 8.7e-5 | 6.6e-5 | 2.4e-6 | 3.0e-6 |
| C/28.4 MHz (0.05) | 1–2 (old domain) | **3.9e-2** | **7.6e-3** | 2.7e-4 | 7.6e-6 |
| | 2–3 | **6.1e-2** | **7.4e-3** | 2.4e-5 | 4.8e-6 |
| | 3–5 | **7.0e-2** | **4.5e-3** | 2.1e-6 | 3.8e-6 |
| | 5–8 | **3.3e-2** | 4.3e-4 | 2.8e-6 | 3.0e-6 |

Which axis (`probe_axis.py`, `axis_dth*.json`, θ < 15°): at 7 MHz the ln R
axis holds ≤ 3e-5 past 2 λ0 and the θ axis does not at the shipped 3°
(soil B 1.5e-3 at 3–5 λ0, 5.9e-3 at 5–8). 2° reads ≤ 4.5e-4, 1.5° ≤ 2.2e-4:
a grid tabulated past 2 λ0 takes 1.5°, one at or under it keeps 3°.

**The 28 MHz grazing rows (bold) are a pre-existing defect, not this
change's.** They are as bad INSIDE the old domain (1–2 λ0, which the shipped
table serves today) as past it, they are on the ln R axis, and they are a
resolution failure: Δln R = 0.05 cuts them 12x (`probe_rstep.py`,
`rstep_*.json`). They sit on the θ ≈ 0 row (observer on the interface); the
largest is 5e-2 relative / 1e-2 of the row's scale. Follow-up, not fixed
here (it moves the shipped lattice and every 28 MHz buried printout).

## Cost (`probe_cost.py`, `cost.jsonl`; one z′ rung, median of 3 fills)

| deck reach (λ0) | table to (λ0) | n_r × n_θ | nodes | table | fill, A/7.1 z′ 0.3 |
|---|---|---|---|---|---|
| 1.9 | 1.953 | 81 × 31 | 2,511 | 201 kB | 0.44 s |
| 2.0 | 2.000 | 82 × 31 | 2,542 | 203 kB | 0.48 s |
| 2.37 (r12) | 2.441 | 84 × 61 | 5,124 | 410 kB | 0.97 s |
| 3.0 | 3.052 | 86 × 61 | 5,246 | 420 kB | 1.02 s |
| 5.0 | 5.960 | 92 × 61 | 5,612 | 449 kB | 1.14 s |
| 8.0 | 8.000 | 95 × 61 | 5,795 | 464 kB | 1.26 s |

Ordinary buried decks (reach ≤ 2 λ0): unchanged — same key, same lattice,
same nodes (the 2 λ0 edge is kept as a bucket edge). A deck past the edge
pays 2.0–2.3x the nodes of a 2 λ0 table, almost all of it the θ step. At
z′ = 0.02 m the same rows read 0.98 s at 2 λ0 and 1.76 s at 8 λ0.

## Byte identity inside the old cap

`printouts.py`, cache off (`MOMWIRE_SOMM_CACHE=0`), origin/main build vs
this branch's build: bs2, sg and razor2p printouts of d7.1_1p9, d7.1_1p97,
d28.4_1p9, d28.4_1p97 (the 1p97 decks sit in the (1.953, 2] band the old
cap clamped; instrumented: key 2.4414, table to 2.0000 λ0, 31 θ rows),
r11 and r07 — 18 of 18 byte-identical.

## Z (`run_z.py`, `tabulate.py`, `z_table.md`)

Before (origin/main 5b2155d7): r12 and d7.1_3p0 refused by bs2 and sg with
the range sentence; razor2p 266.33−j1228.10 / 1711.02+j187.28
(`z_before_main.jsonl`).

r12 (100 m wire 2 m up fed at its END segment, 5 m wire 0.3 m deep):

| x | NEC5 | razor2p | bs2 | sg |
|---|---|---|---|---|
| 1 | 266.23−j1228.10 | 266.33−j1228.10 | 293.59−j1121.68 | 378.37−j1253.07 |
| 3 | 320.20−j1771.20 | 320.19−j1771.15 | 316.88−j1709.30 | 377.85−j1862.35 |
| dZ buried, x1 | −2.32−j0.40 | −2.33−j0.32 | −2.98−j0.01 | −3.23−j0.36 |
| dZ buried, x3 | −2.95+j0.20 | −2.95+j0.19 | −3.21+j0.45 | −3.49+j0.19 |

r12 is a poor convergence gauge: an end-segment feed moves with the mesh,
and every engine's Z walks under refinement with or without the buried
wire (no-buried control x1: NEC5 268.55−j1227.70, bs2 296.57−j1121.67 — the
same 10 % bs2/NEC5 gap, so it is the feed, not the transmitted family).
dZ = Z − Z(no buried wire) isolates the buried wire.

Centre-fed ladder (wire 2 m up, 5 m wire 0.3 m deep under its centre,
farthest above/below pair at the named reach; x3 is refinement with the
feed kept on the same point):

| deck | x | NEC5 dZ | razor2p dZ | bs2 dZ | sg dZ | bs2 Z vs NEC5 Z |
|---|---|---|---|---|---|---|
| 7.1 MHz 1.9 λ0 (old domain) | 3 | −6.37−j1.08 | −6.38−j1.08 | −6.47−j0.82 | −6.11−j1.25 | 727.5+j737.4 vs 701.2+j723.7 |
| 7.1 MHz 3.0 λ0 | 3 | −5.20+j3.96 | −5.20+j3.96 | −4.96+j3.77 | −5.61+j3.34 | 1836.6−j176.8 vs 1845.4−j100.0 |
| 7.1 MHz 5.0 λ0 | 3 | −4.40+j2.22 | −4.38+j2.15 | −4.35+j2.13 | −4.61+j1.81 | 1271.8−j247.4 vs 1287.0−j213.5 |
| 7.1 MHz 7.8 λ0 | 3 | −4.47+j0.98 | −4.42+j0.98 | −4.45+j1.07 | −4.53+j0.73 | 951.4−j32.4 vs 944.3−j25.5 |
| 7.1 MHz 8.3 λ0 | 3 | −4.45+j1.03 | −4.40+j1.02 | refused | refused | — |
| 28.4 MHz 1.9 λ0 (old domain) | 3 | 0.01+j0.20 | 0.01+j0.20 | −0.01+j0.25 | 0.03+j0.18 | 170.1−j514.7 vs 175.5−j530.0 |
| 28.4 MHz 3.0 λ0 | 3 | 1.00−j0.37 | 1.01−j0.37 | 1.05−j0.37 | 1.05−j0.37 | 220.1+j55.1 vs 216.7+j41.4 |
| 28.4 MHz 5.0 λ0 | 3 | 0.78−j0.65 | 0.76−j0.67 | 0.80−j0.70 | 0.83−j0.68 | 311.5+j29.3 vs 306.3+j10.9 |
| 28.4 MHz 7.8 λ0 | 3 | −2.42+j1.22 | −2.47+j1.13 | −2.27+j1.18 | −2.37+j1.02 | 876.0−j774.5 vs 947.7−j775.4 |
| 28.4 MHz 8.3 λ0 | 3 | −2.51+j1.04 | −2.56+j0.95 | refused | refused | — |

x1 rows are in `z_table.md`. Past the edge, bs2's buried contribution
agrees with NEC5 to |ΔdZ| = 0.05–0.31 ohm at x3, the same agreement it has
inside the old domain (0.05–0.28 ohm at 1.9 λ0). The absolute-Z gaps are the
long wire's own convergence: they shrink 4.6–9x from x1 to x3, they are the
same in the no-buried controls, and at 28.4 MHz 7.8 λ0 (15.6 wavelengths of
wire) bs2 is still 5.9 % off NEC5 in |ΔZ|/|Z| at x3.

## Prediction misses

- **θ step.** Predicted ≤ 3e-4 / ≤ 1e-4 past 2 λ0 at the shipped lattice.
  Missed at 3°: 1.5e-3 (3–5 λ0) and 5.9e-3 (5–8 λ0) on soil B. Fixed by a
  1.5° step past the edge, which also missed the cost prediction (+17 %
  nodes predicted; +102–128 % measured, the θ rows doubling).
- **28 MHz grazing rows.** Not predicted at all; pre-existing (above).
- **Route cost.** Predicted razor2p's direct route "several times dearer";
  razor2p serves r12 in 0.20 s against bs2's 1.05 s cold, because razor is
  point-matched (one point per segment). For bs2/sg's quadrature it would be
  1.8x (bs2) to 9.6x (sg) the table's evaluations, and not cacheable.
- **r12 bs2 within 0.5 % of NEC5, sg within 1 % of bs2.** Missed, in
  |ΔZ|/|Z_NEC5|: bs2 8.7 % and sg 9.1 % at x1, 3.4 % and 6.0 % at x3; sg vs
  bs2 13 % at x1. The end feed: the no-buried control carries the same gaps.
  The buried contribution dZ is the honest comparison (bs2 0.77 ohm
  from NEC5's at x1 and 0.36 at x3, on a 2.4–3.0 ohm contribution).
- **Ladder bs2 within 1 % of NEC5.** Met only for dZ (≤ 0.31 ohm); absolute
  Z is 1.0–6.4 % off at x3 (2.9 % inside the old domain), for the reason above.
