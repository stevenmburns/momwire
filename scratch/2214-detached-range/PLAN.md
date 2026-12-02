# momwire#2214 — the transmitted family past 2 free-space wavelengths

Registered 2026-12-02, BEFORE any measurement run. Misses are reported in
RESULTS.md beside this file, not edited out of here.

## Route

Two candidates:

1. **Longer table.** `_R_CAP_LAMBDA_P` 2 -> 8 on the existing log-R axis
   (Δln R = 0.10, ~7 rows per doubling). The grid is sized to each deck's
   own `r_max` (bucketed up on 1.25^n), so the cap is a CEILING, not a size:
   an ordinary buried deck never builds the extra rows.
2. **razor2p's route.** razor serves a detached deck through
   `_crossing_fill`'s direct transmitted evaluation per pair (no table). Per
   pair it is the same contour integral the table is filled from, so it
   costs (cross pairs) contour nodes against the table's
   (n_r · n_th · n_zp).

Prediction: route 1 wins. On r12 the table is one z' rung (one depth) and
~95 × 30 ≈ 3k nodes at 8 λ0; bs2's cross pairs on a 50 + 5 segment mesh
with its field rule are already ~1e4 point pairs, so the direct route is
several times dearer, and it is a new code path where route 1 moves one
constant. Measured before choosing: r12 wall time razor2p vs bs2 is
recorded, not argued.

## Byte identity inside the old cap

The bucket ladder is 1.25^n and the old cap clamped (1.953, 2.0] λ0 to
2.0. Raising the cap alone would move those decks to the 2.44 bucket, whose
grazing floor (solved at r_max) shifts the θ lattice: a drift, and a new
disk-cache key. So 2.0 stays a bucket edge: every request at or under the
old cap keeps its exact lattice and key. Prediction: every buried
golden/printout test byte-unchanged; no drift to bound.

The opt-in `transmitted_anchors` lattice keeps its own 2 λ0 cap: its
frequency blend was measured inside that range only, and past it the
anchors return None and the exact grid serves (already its fallback).

## Accuracy predictions (per-surface relative, the G-U3-8 metric and bar 1e-3)

Grid built at r_max = 8 λ0, z' = 0.15 m, sampled per band against
`t_surfaces_direct`, cells A/7MHz and B/7MHz, plus the r12 soil
(13, 0.005 S/m) at 7.1 and 28.4 MHz with z' = 0.3 m:

| R band (λ0) | θ < 3° | θ ≥ 3° |
|---|---|---|
| [2, 3) | ≤ 3e-4 | ≤ 1e-4 |
| [3, 5) | ≤ 3e-4 | ≤ 1e-4 |
| [5, 8] | ≤ 5e-4 | ≤ 1e-4 |

Reason: the divided-out surfaces carry e^{-jk_p R}/R; past 2 λ0 what is
left is a slowly varying amplitude (the measured 1.8e-5 over [0.75, 2] λ0
says the far end is the easy end). The risk is the grazing band, where the
Norton surface-wave attenuation turns over with numerical distance; that is
where a miss would show. If any band misses the 1e-3 bar the cap stops at
the last band that passed (measure, then lift only as far as it supports).

## Cost predictions

- Ordinary buried decks (r ≤ 2 λ0): zero change — same lattice, same nodes,
  same fill time (within timing noise), same memory.
- A grid tabulated to 8 λ0 vs 2 λ0 at the same z': rows +14 (~+17 %
  nodes and memory); fill time +40–80 % because far nodes run longer tails
  (panels ∝ ρ/(z+|z'|), bounded by the floor).

## Z predictions (r12: 100 m wire 2 m up, 5 m wire 0.3 m deep, 7.1 MHz)

- NEC-5 266.23 − j1228.1; razor2p 266.33 − j1228.1 (issue).
- bs2 served, within 0.5 % of NEC-5 in |Z|, and moving < 0.2 % under one
  refinement (x2 segments).
- sg served, within 1 % of bs2.
- Ladder of invented detached decks at 2, 3, 5, 8 λ0 (7.1 and 28.4 MHz):
  served by bs2/sg up to 8 λ0, refused by name just past it; bs2 within 1 %
  of NEC-5 where NEC-5 serves.
