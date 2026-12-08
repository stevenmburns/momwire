# momwire#2209 follow-up — the crossing-node separation floor below 0.25 m

`_below_interface.MIN_CROSSING_NODE_SEPARATION_M` is 0.25 m because that is
where #2209's measurement STOPPED (`scratch/2209-many-radials/PLAN.md`, "(a)
Results"): A1 held down to 0.10 m, A3 was only run at 1, 0.5, 0.35 and
0.25 m. It is not a measured failure. This study runs the same two gates,
with the same methods and bars, below 0.25 m and into the near-coincident
regime, and registers its predictions here BEFORE any number is read. A miss
is reported as a miss.

All decks are invented. Every number names its solver (bs2 / sg / razor2p).
The external oracle is the licensed NEC-5, run as a black box on the laptop
by the coordinator (this study cannot reach it); its numbers are quoted as
given and attributed "licensed NEC-5, black box".

## Instruments (the #2209 study's, unchanged)

- **P1, the floor.** `engines.floor(0.0)` from `scratch/2209-many-radials/`
  (the module global set for the run; a separation is never < 0, so every
  rung is served by the crossing serve under exactly production's code
  otherwise). The patch is checked live: every rung below 0.25 m REFUSES
  unpatched, and the record says so per rung.
- **A1 (bs2)** — `pb4.pair_decks(d, spelling)`: two `crossing_deck(1)` pairs
  (rod −2 → 0, monopole 0 → 10, node-adjacent segments 0.05 m, a = 1 mm)
  d apart at ε̃ = 1 sommerfeld, spellings A and B, n_qp_pair =
  `_COLLAPSE_N_QP`; truth = free-space bs2 with each pair ONE polyline.
  Quantity: worst |Z − Z_truth| over the 2x2 port Z.
  Bars: **PB4s** worst ≤ 1.1 × worst(8 m) = 2.227e-4 Ω; **PB4** ≤ 0.05 Ω.
- **A1sg** — the same through `SinusoidalGalerkinSolver`, reported against
  its own 2 m reference (sg refuses 8 m on its grazing floor), bar 1.1x.
- **A3 (soil A, reference-free)** — `test_razor_multi_node_1149.two(m, d)`
  (ports above on rod 1 and buried on rod 2), m = 1, 2, 4:
  razor2p |Y12 − Y21|/|Y12| falls ≥ 3.0x per doubling; every entry of the
  bs2-vs-razor2p 2-port Z gap shrinks ≤ 0.65x per doubling.
- **A3sg (reported)** — the sg-vs-razor2p gap per doubling on the same decks.
- **O (oracle)** — `decks.radial_field(32, r_cross=d/(2 sin(π/32)),
  soil="issue", refine=m)`, the 32-radial elevated-hub field whose
  neighbouring crossing nodes stand d apart, through the NEC-5 drop-in
  (`engines.z_momwire`, P1 only), bs2 / razor2p / sg at m = 1, 2, against
  the NEC-5 m = 2 numbers at d = 0.25, 0.10, 0.05, 0.02 m.

## Rungs

- **Gate rungs:** d = 0.25 (anchor: must reproduce #2209's row), 0.15, 0.10,
  0.05, 0.02, 0.01 m.
- **Near-coincident rungs:** d = 5e-3, 2e-3 (= 2a, the wire surfaces touch),
  1e-3 (= a), 5e-4, 1e-4, 1e-6, 1e-8 m, and 1e-10 m (below `_SAME_NODE_RHO`
  = 1e-9, where `_corner_v` reads the pair as ONE node's V(a)).
- The deck-level junction tolerance is `_junction_rule.JUNCTION_TOL` = 1e-9 m
  too, so through a deck two ends closer than 1e-9 are ONE junction — two
  above members at one node, which `crossing_junctions` refuses on its own
  ("more than one above member"). Merging is therefore not an available
  remedy today; the near-coincident rungs say whether it would be needed.

## Predictions (registered before any run)

1. **A1 bs2, gate rungs.** PB4s HOLDS at every gate rung down to 0.01 m. The
   corner's V(√(ρ² + a²)) is smooth in ρ and the #2209 residual was the
   one-node class floor (ΔZ11), flat to 2.5 % from 8 m to 0.10 m; nothing in
   the corner changes character until ρ is comparable to a.
2. **A1 bs2, near-coincident.** PB4 (0.05 Ω) holds at every rung; PB4s may
   MISS once d is inside the node-adjacent segment (0.05 m) by a factor of
   tens, i.e. at d ≲ 2a, where the free-space truth's two parallel wires
   overlap and its near-pair quadrature, not the crossing corner, decides
   the last digits. The 2x2 Z is continuous through d = 1e-9 (no jump at the
   `_SAME_NODE_RHO` key): |Z(1e-8) − Z(1e-10)| ≤ 1e-6 Ω.
3. **A1sg.** Flat like bs2 down to 0.01 m (shares the corner).
4. **A3, gate rungs.** Both gates HOLD at 0.15, 0.10 and 0.05 m. At 0.02 and
   0.01 m the reciprocity gate holds; the bs2-vs-razor2p gap ratio is at
   risk (the cross-node term grows as 1/ρ and the gap's entry 12 is where a
   cross-node quadrature error would show) — prediction HOLD, low confidence.
5. **A3, near-coincident.** Both gates hold down to 2a; below 2a no
   prediction is registered on whether they hold, only that the answers stay
   finite and continuous into d = 1e-10.
6. **Oracle.** razor2p within 0.02 % and bs2 within 1 % of the licensed
   NEC-5 at every d (the brief's numbers already say so at m = 2; this
   reproduces momwire's half on this clone).

## Decision rule (fixed now)

- If A1 PB4s and both A3 gates hold at every gate rung down to 0.01 m AND
  the near-coincident rungs show no failure above 2a, the floor is REMOVED as
  a fixed distance. What is left is the physical lower bound, if any, the
  near-coincident rungs show.
- If the near-coincident rungs show a gate failing only where the wire
  surfaces overlap (d < 2a, taken per pair at the larger radius of the two
  nodes' members), the rule becomes **refuse crossing nodes closer than
  2 × the larger wire radius at either node**, the refusal naming the
  reason (the two wires' surfaces overlap: one conductor drawn as two) and
  the remedy (join them into one junction — or move them apart).
- If a gate fails above 2a, the floor becomes the smallest gate rung at which
  every gate holds there and at every larger rung (#2209's own rule).
- sg follows bs2 unless A1sg or A3sg fails where bs2 holds; then sg keeps
  its own floor and that is said.

## Amendment 1 (after A1, A1sg and A3 were read; before any m ≥ 8 run)

What was read: A1 bs2 PB4s holds down to 0.01 m and misses from 0.005 m;
A1sg holds down to 1e-4 m; A3's bs2-vs-razor2p gap gate holds down to
0.005 m; **A3's razor2p reciprocity gate MISSES at 0.10, 0.05, 0.02 and
0.01 m** (m = 1→2 ratio 2.75 at 0.10 m), while the absolute non-reciprocity
at each m is SMALLER than at 0.25 m on every one of those rungs. Applied
literally, the decision rule above gives a floor of **0.15 m**. That reading
stands as registered; the results section reports it.

A side probe was also run after A1 (`freespace.py`, `fs.log`): the A1 TRUTH
decks (free space, no crossing at all) through bs2, sg and razor2p. It is a
diagnostic, not a gate, and is reported as such.

Registered now, before running it: **A3-R**, the same razor2p reciprocity
reading extended to m = 8 and 16 (`recip.py`), at d = 1, 0.25, 0.15, 0.10,
0.05, 0.02, 0.01, 0.005 m. Question: is the miss a slower PRE-ASYMPTOTIC
approach, or a decay that stops?

**Prediction.** At every rung ≥ 0.05 m the ratio for m 4→8 and 8→16 is
≥ 3.0; at 0.02 and 0.01 m the 8→16 ratio is ≥ 3.0 but 4→8 may not be. A
decay that falls BELOW 2 at 8→16 on any rung is read as a decay that stops,
and the literal floor (0.15 m) then stands.
