# momwire#2209 — the crossing serve for many radials entering the soil

An elevated-hub radial field whose radials enter the soil meets three walls in
turn: the 1 m crossing-node separation floor
(`_below_interface.MIN_CROSSING_NODE_SEPARATION_M`), the whole-side radius rule
with more than one crossing node (`crossing_side_radii`), and the two-radius x
several-nodes refusal. This plan registers what each unit predicts BEFORE it
runs (plan U9's ground rule); a miss is reported as a miss.

All decks are invented (`decks.py`). NEC-5 is the licensed binary, run on the
laptop as a black box (`~/bin/nec5-licensed`); momwire runs on Haswell from a
fresh clone at a named SHA. Every number names its solver (bs2 / razor2p).

## Probe patches (scratch only; no src edit before the units read)

- **P1, the floor.** `_below_interface.MIN_CROSSING_NODE_SEPARATION_M` set to
  the rung's value for the run (a module global, read at call time by every
  Python trunk).
- **P2, several-node members.** `crossing_junctions` and
  `crossing_above_member` wrapped so that, with several crossing nodes, the
  ABOVE side takes the node-member rule when every node's above member has one
  radius (`a_above` = that radius), and the BELOW side keeps the whole-side
  rule (so a buried spread with several nodes still refuses). Nodes whose
  above members disagree raise. The deck-level `len(crossing) > 1` two-radius
  refusal is skipped. Everything else is production.
- **P3, the candidate `a_above`.** `two_radius_crossing` returns
  `(a_forced, a_below)` — the 2192 `a_below_is` trick on the other side.

Each patch is checked live: P1/P2 by the deck being served (it refuses
unpatched), P3 by Z moving with the forced value and by a counter on
`_crossing_fill.cross_complete_blocks_two_radius` (non-zero on control AND
spread decks).

## (a) The separation floor

### A1 — bs2, the PB4 method (two-node ε̃ = 1 collapse)

`two_node_deck`'s geometry (`crossing_deck(1)` rods: rod −2 → 0, monopole
0 → 10, node-adjacent segments 0.05 m) at separation d, both spellings A and B
(B reverses pair 2, flipping σσ′), ground ε̃ = 1 sommerfeld, n_qp_pair =
`_COLLAPSE_N_QP` both sides — `test_g524_8_two_node_eps1_collapse`'s solve,
verbatim, with d as a parameter. Truth: free-space bs2 with each pair ONE
polyline. Quantity: the worst entry of |Z − Z_truth| over the 2x2 Z.

Rungs: d = 8 (reference; the banked production rung), 2, 1, 0.75, 0.5, 0.35,
0.25, 0.15, 0.10 m.

Bars:
- **PB4** as U9 registered it: worst ≤ 0.05 Ω.
- **PB4s**, the issue's stricter reading ("within 2.0e-4 Ω, as at 12 m"): the
  residual at 1 m and 12 m was the SAME number (2.031e-4 vs 2.024e-4), i.e.
  the one-node class floor, not a cross-node quantity. So the gate is that
  the cross-node term adds nothing beyond that floor: worst(d) ≤ 1.1 ×
  worst(8 m).

Why the gate is not vacuous at small d: U9 measured the cross-node corner
worth 4.70 Ω on Z12 at 12 m (dropping it); the corner is c1·V(√(ρ² + a²)) ∝
1/ρ, so it is larger, not smaller, as the nodes close.

**Prediction.** PB4s holds at every d ≥ 0.25 m; the first miss is at 0.15 or
0.10 m, where d approaches 2-3 node-adjacent segments (the cross-node pairs
then sit inside one segment length of each other and the crossing fill's
quadrature, not the free-space fill's, carries them). PB4 (0.05 Ω) holds on
every rung ≥ 0.10 m.

### A2 — razor2p, ε̃ = 1

The same decks through `RazorSolver` (nec5_quadrature=True), Z matrix against
razor's own free-space fill of the same wires (`test_eps_one_collapses_to_
razors_free_space_fill`'s quantity, bar 1e-9 relative), and the port Z
against razor's one-polyline free-space truth (reported, PB4s's form).
The node term's magnitude at ε̃ = 1 is reported alongside.

**Prediction.** ≤ 1e-9 relative at every d, and the node term at ε̃ = 1 is
zero to rounding — i.e. razor's ε̃ = 1 collapse is STRUCTURAL and cannot see
the cross-node term at any separation. Razor's floor evidence is therefore A3.

### A3 — soil A, reference-free (both bases)

Soil A (13, 0.005), `test_razor_multi_node_1149.two(m, sep)` (ports above on
rod 1 and BURIED on rod 2), refinement m = 1, 2, 4:
- **razor2p reciprocity**: |Y12 − Y21|/|Y12| falls ≥ 3.0x per doubling
  (`test_reciprocity_decays_with_asymmetric_ports`' bar).
- **bs2 vs razor2p**: every entry of the 2-port Z gap shrinks per doubling,
  ratio ≤ 0.65 (`test_z_converges_onto_bsplines_u9_route`'s bar).

Rungs: d = 1, 0.5, 0.35, 0.25 m.

**Prediction.** Both hold at every rung.

### Floor rule (fixed now)

The new floor is the smallest rung d* such that A1's PB4s holds at d* and at
every larger rung, AND A3 holds on both gates at every rung ≥ d* that A3 ran.
If nothing below 1 m qualifies, the floor stays at 1 m.

## (b) The node-member rule with several crossing nodes

### B1 — the differential (#1140's instrument, several nodes)

Family: `radial_field(N, grade=True)` with N = 2, 4, 8 radials, hub 1.0 m up,
crossing at r = 1.5 m (N = 8 neighbours 1.15 m apart, so B does not lean on
(a)), buried on to 0.3 m deep; every radial wire fat, a_n = 1e-2, node
pieces graded to h = 25 mm (h/a = 2.5, #1140's discriminating class), mast
5 m, no top section, feed at the mast's first knot, 7 MHz.

    SPREAD   mast a_far,          radials above a_n, buried a_n (1 - 1e-9)
    CONTROL  mast a_n,            radials above a_n, buried a_n (1 - 1e-9)

The buried hair-off makes BOTH decks two-radius, so both take the same fill
(the #1140 control trick; at equal radii the one- and two-radius paths
differ by more than the quantity measured). Every card at and below the
nodes is byte-identical between the pair; only the mast's radius moves.

    E(c) = [Z_mw(c, SPREAD) − Z_nec5(SPREAD)] − [Z_mw(CONTROL) − Z_nec5(CONTROL)]

Candidates: `node` (a_above = a_n, the rule P2 serves) and `far` (a_above =
a_far). S = |Z_node − Z_far|. Soils poor and A; a_far = a_n/16 and 4 a_n
(the issue's direction: mast fatter than radials); refine 1 and 2 (far mesh;
node mesh held).

Plus a continuous **sweep** of a_above at N = 4, poor soil, a_far ∈ {a_n/16,
a_n/4, 4 a_n}: argmin of |E|.

**Prediction.**
- E_node < E_far on every rung.
- S/E_node ≥ 5 on every poor-soil a_far = a_n/16 rung (the #1140 headline
  class read 52.7 with one node).
- The sweep's argmin a_above/a_n lies in [0.7, 1.4] for all three a_far, i.e.
  it does not track the mast.
- S grows with N (each node's line tests carry the knob).

### B2 — what stays refused

Several nodes whose above members disagree (two radials at different radii)
refuse under P2 by name; a buried spread with several nodes refuses on the
whole-side rule. Checked on the production path after the src change.

### Reading rules

- B1's `node` verdict on every rung AND the sweep's argmin not tracking
  a_far: lift (b)/(c) for the above side as P2 spells it.
- A `far` verdict on any rung with S/E ≥ 2, or an argmin that tracks a_far:
  no lift; report.
- Weak rungs (S/E < 2) are reported and do not decide.

## (c) End to end — the issue's reproduction, N = 8, 16, 24, 32

`radial_field(N)` defaults: 10 m vertical on a hub 0.2 m up (7 m at 20 mm,
3 m top section at 5 mm), N radials at 1 mm crossing at 3.5 m and running on
to 0.1 m deep (tip radius 5.25 m), soil 15 / 0.01 S/m, 7 MHz. Neighbouring
nodes: 2.68 / 1.37 / 0.914 / 0.686 m.

NEC-5 (laptop) at refine 1, 2, 4. bs2 and razor2p (Haswell, P1 at the (a)
floor, P2) at refine 1, 2, and 4 where affordable.

**Prediction.**
- Unpatched production refuses N = 24 and 32 on the floor, and all four on
  the two-radius rule (the issue's walls 1-3, in that order of N).
- Patched, both bases serve N = 8 and 16; N = 24 and 32 are served iff the
  (a) floor is ≤ 0.91 / 0.69 m.
- A fourth wall (bs2's grazing floor) is NOT predicted either way; if one
  fires it is reported, not lifted.
- Agreement at the finest common refinement: bs2 within 4 %, razor2p within
  2 % of NEC-5 (the 2192 table's spread for these families).
- Convergence: the refine 1 → 2 step ≤ 2 % of |Z| for each base, and the
  2 → 4 step smaller than 1 → 2.

## Amendment 1 (before any run): sg

The floor constant and the radius scope are SHARED by every crossing family
(`crossing_junctions` is one function), so lowering them reaches sg too. sg
gets A1's decks through `SinusoidalGalerkinSolver` on both sides (A1sg) and
the (c) ladder, both reported. **Prediction:** A1sg's residual is flat in d
down to 0.25 m like bs2's (sg shares `_crossing_fill`'s corner), at its own
class level. If A1sg or (c) shows sg failing where bs2 holds, sg keeps the
1 m floor / the refusal through a per-family argument, and that is said.

## (a) Results [2026-12-02, Haswell, momwire 62b15850 / 87975710 (src = origin/main 5b2155d7)]

Records: `a1.log/json`, `a1sg.log/json`, `a2.log/json`, `a3.log/json`.
Every rung below 1 m was served only under P1 (production refuses it), so the
patched path is the one measured. Spellings A and B agree to the digit.

### A1 — bs2, two-node ε̃ = 1 collapse (worst |ΔZ| over the 2x2 Z, Ω)

| d (m) | worst | ΔZ11 | ΔZ12 | Z12 (A) | PB4s (≤ 2.227e-4) |
|---|---|---|---|---|---|
| 8 (ref) | 2.0243e-4 | 2.024e-4 | 2.20e-6 | 12.960 − 8.020j | — |
| 2 | 2.0258e-4 | 2.026e-4 | 7.32e-6 | 17.137 − 43.660j | HIT |
| 1 | 2.0314e-4 | 2.031e-4 | 1.20e-5 | 17.321 − 88.025j | HIT |
| 0.75 | 2.0354e-4 | 2.035e-4 | 1.36e-5 | 17.345 − 110.089j | HIT |
| 0.5 | 2.0424e-4 | 2.042e-4 | 1.51e-5 | 17.366 − 143.818j | HIT |
| 0.35 | 2.0496e-4 | 2.050e-4 | 1.59e-5 | 17.384 − 175.447j | HIT |
| 0.25 | 2.0571e-4 | 2.057e-4 | 1.66e-5 | 17.401 − 206.534j | HIT |
| 0.15 | 2.0684e-4 | 2.068e-4 | 1.69e-5 | 17.430 − 255.365j | HIT |
| 0.10 | 2.0754e-4 | 2.075e-4 | 1.49e-5 | 17.452 − 295.097j | HIT |

- The 1 m row reproduces U9's PB4 (2.031e-4) to the digit.
- **Prediction MISSED (favourably):** PB4s was predicted to fail at 0.15 or
  0.10 m; it holds on every rung, the residual rising only 2.5 % from 8 m to
  0.10 m while Z12 moves 290 Ω. The residual is the one-node class floor
  (ΔZ11); the cross-node entry ΔZ12 stays ≤ 1.7e-5 Ω. PB4 (0.05 Ω) holds
  everywhere, as predicted.

### A1sg — sg (reported)

8 m is refused by sg's own grazing floor (θ = 0.0142°), so sg's reference is
2 m: worst 3.006e-5 → 3.052e-5 at 0.25 m (+1.5 %) → 3.092e-5 at 0.10 m
(+2.9 %). Flat like bs2's, at sg's lower class level. **Prediction HIT.**

### A2 — razor2p, ε̃ = 1

Z matrix against razor's own free-space fill 6.84e-13 relative and the port
Z against the one-polyline truth ≤ 1.4e-11 Ω, on every rung; the node term
at ε̃ = 1 is |q|max = 2.3e-10, i.e. zero to rounding. **Prediction HIT**:
razor's ε̃ = 1 collapse is structural and does not see the cross-node term;
its floor evidence is A3.

### A3 — soil A, reference-free

| d (m) | razor2p nonrec m=1/2/4 | ratios | bs2−razor2p gap ratios (11, 22, 12) |
|---|---|---|---|
| 1 | 1.18e-3 / 2.91e-4 / 7.32e-5 | 4.06, 3.97 | 0.48–0.56 |
| 0.5 | 1.25e-3 / 3.09e-4 / 7.78e-5 | 4.04, 3.97 | 0.49–0.56 |
| 0.35 | 1.22e-3 / 3.09e-4 / 7.78e-5 | 3.95, 3.97 | 0.49–0.55 |
| 0.25 | 1.14e-3 / 3.06e-4 / 7.74e-5 | 3.73, 3.95 | 0.49–0.55 |

Both gates HIT at every rung (bars ≥ 3.0 and ≤ 0.65). **Prediction HIT.**

### Floor

Read literally, the floor rule admits 0.10 m (A1 holds there, and A3 holds
at every rung it ran, the smallest being 0.25 m). **The floor is set to
0.25 m**, the smallest separation at which BOTH the ε̃ = 1 collapse and the
soil-side gates were measured; 0.10–0.15 m have A1 evidence only. 0.25 m
serves a radial field of up to 2π r / 0.25 ≈ 25 r radials (88 at r = 3.5 m).

## Amendment 2 (after (a), before any (c) number is read): a fourth wall, and a second reading

The (c) run's first rows show a wall the issue did not list: with the floor
lowered and P2 on, **bs2 and sg refuse every N on the grazing floor**
(θ = 0.0079° bs2, 0.0046° sg at refine 1, halving with refinement): the
straight-continuation reading puts the buried pieces' node-adjacent
segments a fraction of a millimetre deep (slope 0.057), and pairs of them
across the field fall under the 0.0167° floor of the below/below tables.
razor2p serves (its remainder pairs stay deeper, `test_razor_multi_node_1149`).
This wall is momwire#553 U2's follow-up (the log-spaced grazing band) and is
NOT lifted here.

The issue's sentence ("continue buried to 0.1 m deep") does not fix the
buried shape, so a second invented reading is added: **C2**, each buried
piece dropping at 45° from its node to 0.1 m (one segment per refine) and
running level to the same 5.25 m tip (a knee: an ordinary below-below
junction). Same N, same everything above ground. NEC-5 at refine 1, 2, 4;
momwire at 1, 2.

**Prediction (C2).** bs2 and sg are served at every N at refine 1 (if a
grazing wall fires at refine 2 it is reported); razor2p serves all. bs2
within 4 %, razor2p within 2 % of NEC-5; refine 1 → 2 step ≤ 2 % of |Z|.

## (b) B1 results [Haswell, 87975710; records `b_diff.log/json`, `b_table.log`]

**B1 is BLIND — every prediction misses, and the rungs decide nothing.**

- S (the knob: bs2 Z with a_above = a_n against a_above = the mast's
  radius) is 0.008–0.21 Ω, ~20–500x below #1140's headline 4.6 Ω.
- E_node is 0.25–3.5 Ω, and does not fall with the far mesh (m = 2 is often
  worse). The control does not cancel the engines' disagreement: moving the
  5 m mast's radius 16x moves NEC-5 by 100–200 Ω, and momwire tracks that
  response only to ~1 %, which is the whole of E. The differential works
  when the far wire's radius step is a response both engines reproduce to
  far better than S; here it is not.
- S/E ≤ 0.23 on every rung, so by the reading rules no rung decides
  (verdicts split 2 node / 22 far, all weak). The sweep's |E| is monotone in
  a_above across [a_n/8, 8 a_n] (argmin at the grid edge), i.e. the
  instrument has no minimum to read: it cannot see the knob.
- razor2p's own differential residual on the same pairs is 0.003–0.03 Ω
  (reported; razor has no node-radius knob).

Why S is small here: the radials cross at 34° with 25 mm node pieces at
a = 10 mm, and #1140's knob was strongest on a VERTICAL fat stub through the
interface; the elevated-radial geometry does not discriminate.

## Amendment 3 (before any B2 run): B2, #1140's own instrument, replicated

B1 cannot decide, so (b)/(c) are not lifted on it. B2 runs #1140's own
discriminating deck several times over: `decks.rod_field(N)` — #1140's step
rod (a buried rise a hair under a_node to its crossing node, a 75 mm stub of
3 x 25 mm segments at a_node = 1e-2 standing at the node, the radiator above
at a_rad), N copies on a 1.5 m ring (N = 8: neighbours 1.15 m apart), ONLY
rod 0 fed (a knot 25 mm above its node), the others parasitic. Every node's
above member is its stub, so P2's rule gives a_above = a_node; the far
candidate gives a_rad. N = 1 is the one-node class (#1140's headline, on
this spelling) as the baseline. Soils poor and A, a_rad = a_n/16 and a_n/4,
far mesh refine 1 and 2. Sweep at N = 4, poor soil, a_rad = a_n/16 and a_n/4.

**Prediction.** N = 1 reproduces #1140's class: S of order 1–5 Ω on poor
soil and S/E_node ≥ 5. For N = 2, 4, 8: E_node < E_far on every poor-soil
rung with S/E_node ≥ 5 at a_rad = a_n/16; the sweep's argmin a_above/a_n in
[0.7, 1.4] for both a_rad. Soil A is predicted weaker (#1140: S/E 2–10) and
reported. Reading rules as for B1.

## (b) B2 results [Haswell, 7e7da6b4; records `r_diff.log/json`, `r_table.log`, NEC-5 `nec5_r.json`]

**Every prediction HITS; the node-member rule holds with several nodes.**

| N | poor, a_rad = a_n/16 (m=1 / m=2) S/E | poor, a_n/4 S/E | soil A S/E range |
|---|---|---|---|
| 1 | 14.2 / 15.7 | 14.0 / 14.7 | 1.3–2.3 |
| 2 | 15.7 / 16.2 | 14.9 / 14.7 | 1.6–2.5 |
| 4 | 17.3 / 16.6 | 15.4 / 14.9 | 1.7–2.5 |
| 8 | 16.0 / 15.7 | 14.1 / 13.9 | 1.8–2.6 |

- Poor soil: S = 3.30–3.31 Ω (a_n/16) and 2.33–2.34 Ω (a_n/4), the same at
  every N; E_node 0.15–0.23 Ω against E_far 2.47–3.50 Ω. Verdict `node` on
  all 32 rungs (soil A included, where S/E is 1.3–2.6: weak, as predicted).
- Sweep (N = 4, poor): |E| is a V with its minimum AT a_above = a_n
  (|E| 0.191 / 0.151) for both a_rad, rising to 0.61–0.63 Ω at 1.41 a_n and
  0.86–0.89 at 0.71 a_n; the radiator's radius moved 4x and the minimum
  stayed put.
- razor2p's own differential residual: 0.001–0.012 Ω.

By the reading rules this lifts (b)/(c) for the ABOVE side as P2 spells it:
several crossing nodes are served at two radii when every node's above member
has one radius. The below side keeps the whole-side rule with several nodes
(unmeasured; refused by name).

## (c) Results [Haswell, d2ded7bc (C) / d2ded7bc (C2); NEC-5 in a fresh temp dir per deck]

Records: `c_ladder.*`, `c2_ladder.*`, `c_table.log`, `c2_table.log`,
`nec5.json`, `nec5_c2.json`. Production (no patch) refuses every N on all
three bases with the issue's walls (N = 8, 16: the whole-side radius rule;
N = 24, 32: the 1 m floor first). With P1 (0.25 m) + P2:

**C (straight reading):** bs2 and sg refuse every N on the grazing floor
(Amendment 2's fourth wall); razor2p serves all four.

| N | NEC-5 (m=4) | razor2p m=1 | razor2p m=2 | vs NEC-5 same m |
|---|---|---|---|---|
| 8 | 44.497 − 27.160j | 44.473 − 27.557j | 44.502 − 27.314j | 0.04 % / 0.01 % |
| 16 | 38.926 − 39.048j | 38.929 − 39.474j | 38.944 − 39.223j | 0.02 % / 0.01 % |
| 24 | 37.290 − 42.532j | 37.301 − 42.969j | 37.312 − 42.714j | 0.02 % / 0.01 % |
| 32 | 36.532 − 44.140j | 36.547 − 44.582j | 36.554 − 44.325j | 0.02 % / 0.01 % |

**C2 (45° bend at the node):**

| N | NEC-5 m=1 / m=2 / m=4 | bs2 m=1 / m=2 (vs NEC-5 same m) | razor2p m=1 / m=2 | sg m=1 |
|---|---|---|---|---|
| 8 | 43.799−26.873j / 43.825−26.665j / 43.821−26.528j | 44.145−25.900j (2.01 %) / 44.038−26.071j (1.23 %) | 43.797−26.887j / 43.824−26.671j (≤0.03 %) | 44.010−26.469j (0.89 %) |
| 16 | 38.696−39.046j / 38.710−38.812j / 38.695−38.648j | 38.992−38.352j (1.37 %) / 38.908−38.378j (0.87 %) | 38.696−39.056j / 38.712−38.817j | 38.949−38.698j (0.78 %) |
| 24 | 37.198−42.630j / 37.209−42.387j / 37.191−42.214j | 37.477−42.023j (1.18 %) / 37.400−42.004j (0.76 %) | 37.200−42.638j / 37.211−42.391j | 37.459−42.300j (0.74 %) |
| 32 | 36.501−44.289j / 36.509−44.040j / 36.491−43.864j | 36.770−43.725j (1.09 %) / 36.697−43.683j (0.71 %) | 36.503−44.296j / 36.512−44.045j | 36.764−43.967j (0.72 %) |

sg refuses C2 at m = 2 on its grazing floor (θ = 0.01625°).

Against the predictions: bs2 ≤ 4 % HIT (≤ 2.01 %), razor2p ≤ 2 % HIT
(≤ 0.04 %), served at m = 1 on every base HIT; the refine 1 → 2 step is
≤ 0.3 Ω (≤ 0.6 % of |Z|) on every base, HIT. bs2's gap to NEC-5 halves-ish
with refinement (2.0 → 1.2 % at N = 8), which is the convergence check.

## Amendment 4 (before any G1 run): G1, the below/below grazing floor on crossing decks

Coordinator's scope addition. The (c) straight reading and an audit deck
show the wall: a buried leg leaving a crossing node puts quadrature points a
fraction of a millimetre below the plane, and pairs between legs of two
different nodes sit at near-zero elevation, under the 0.0167° floor of the
below/below tables. `plan_buried` exempts crossing decks from the
above/below angle floor; the below/below floor has no such exemption.

Candidate rule: serve a sub-floor below/below pair at the FLOOR's angle (the
C++ projection kernel already clamps θ into the table; only the plan and
`_refuse_out_of_domain` refuse). Probe patches P4 (clamp) and P5 (P4, then
every sub-floor pair's remainder zeroed): |Z_P4 − Z_P5| is everything those
pairs carry, so it bounds the clamp's error up to the surfaces' measured
grazing drift (1.1–3.3x of scale between 2° and 0.05°).

Family (`specs.g_deck`, invented): 10 m 1 mm vertical on a 0.2 m hub, N =
4, 8, 16 radials (1 mm) reaching the soil at 3 m, buried straight to 0.1 m
at slopes 1, 2, 3, 5°; soil 13 / 0.005, 7.1 MHz; mesh m = 1, 2 (NEC-5 also
m = 4).

**Prediction.**
- Production bs2 refuses the 1° and 2° rungs (θ under the floor); 5° serves.
- |Z_P4 − Z_P5| ≤ 0.1 Ω on every rung (so the clamp's error, at most ~2.3x
  that, is inside #1672's 0.3 Ω precedent).
- P4 bs2 within 2 % of NEC-5 at the same m, and within 2 % of razor2p.
- P4's refine 1 → 2 step ≤ 2 % of |Z|.
If |Z_P4 − Z_P5| > 0.3 Ω anywhere, G1 is not lifted and is reported.

## Gates moved back by hand [Haswell, 85eaabab]

`~/antennas/moveback_2209.sh` (on the box; recorded here): each gate moved
back in the Python source, the pins run, the source restored
(`git diff -- src` empty afterwards).

- Floor back to 1.0 m: 6 fail — `test_g2209_crossing_nodes_from_a_quarter_
  metre_are_served[0.25/0.5/0.75]`, `test_g2209_two_node_eps1_collapse_at_
  the_floor[A/B]`, `test_g524_2_close_crossing_nodes_are_refused_by_name`
  (its sentence names the 0.25 m floor).
- Several-node member rule back (`crossing_above_member` answering None for
  several nodes): 4 fail — `test_g2209_several_crossing_nodes_share_one_
  above_member_radius`, `test_g2209_a_two_radius_deck_with_two_nodes_is_
  served`, `test_g2209_a_buried_spread_with_two_nodes_keeps_the_whole_side_
  rule`, razor's `test_two_radii_with_several_nodes_are_served_when_the_
  members_agree`.
- The C++ copies are pinned by `test_the_many_radial_crossing_decks_print_
  as_python` (bs2 and razor2p printout drivers, byte for byte with Python on
  6 nodes 0.4 m apart, two radii above). Checked by hand below.

C++ copies, by hand (`~/antennas/moveback_cxx_2209.sh` on the box, at
76733309): `test_the_many_radial_crossing_decks_print_as_python` passes as
committed (325 s with the driver build); with `_bspline_front_core.cpp`'s
`kMinCrossingNodeSeparationM` back at 1.0 it FAILS (the C++ printout stops
where Python prints the structure — the C++ refuses the 0.4 m nodes), and
likewise with `_razor_front_core.cpp`'s; source restored after each.

## Suites [Haswell]

- **Full PR suite** (`make test`, i.e. `-m "not slow and not memgate and not
  integration"`) at 85eaabab (src = 69e18d52): 47 failed, 15900 passed, 1380
  skipped. The same 47 IDs on a fresh clone of origin/main 5b2155d7 built the
  same way on the same box: 46 fail (`suite_fail_change.txt`,
  `suite_fail_main.txt`). They are this box's toolchain, not this change:
  libmvec vector math in the sse2 build (`test_glibc_floor`), the CPU guard,
  and last-bit kernel/printout byte gates (`test_reg_cplx_accel_1752` x26,
  `test_somm_lanes_1441` x7, ...). The one ID that passed on main,
  `test_stable_path_tripwire[...0231_dipole-10m-gn2.nec[nec4-sinusoidal]]`
  (a free-space sinusoidal NEC-4.2 dipole, no crossing), passes on the change
  run alone, twice: a flake under xdist load.
- **Crossing / buried / front files with every marker** (`-m ""`:
  test_crossing_serve_524, test_razor_multi_node_1149,
  test_refusals_are_declared, test_crossing_below_member_2192,
  test_razor_core_standalone, test_sinusoidal_front_core,
  test_razor_cxx_front, test_grazing_past_cap_1187) at 85eaabab: 409 passed,
  6 failed, all six in `test_razor_core_standalone` transmitted / mixed
  byte gates (no crossing node in any of their decks); the same six IDs fail
  on the origin/main clone too (run separately, `-m ""`).

## G1 results [Haswell, src 69e18d52, g1.py a037be6c; records `g1.log/json`, `g1_table.log`, NEC-5 `nec5_g.json`]

A first run read P5 wrong (the below/below block projects PAIRWISE and the
probe skipped that shape silently, counter 0): fixed (an unread shape now
fails), rerun; the bad run is not read.

| | result | prediction |
|---|---|---|
| production bs2 | refuses ALL 24 rungs, 5° included | MISS (5° predicted served) |
| \|Z_P4 − Z_P5\| | ≤ 0.0014 Ω on every rung (0 at m = 1) | HIT (≤ 0.1 Ω) |
| P4 bs2 vs NEC-5, same m | m=1 1.25–2.17 %, m=2 0.60–1.09 % | m=1 MISS at one rung (N=4, 2°: 2.17 %), m=2 HIT |
| P4 bs2 vs razor2p | m=1 ≤ 2.25 %, m=2 ≤ 1.12 % | same split |
| P4 refine 1 → 2 step | ≤ 0.39 Ω (≤ 0.7 % of \|Z\|) | HIT |

razor2p (served in production) sits within 0.11 % of NEC-5 on every rung.

Two facts change the shape of the lift:

1. **At m = 1 the fill never evaluates a sub-floor pair.** The smallest θ
   any below/below remainder query reads is 0.026° (> 0.0167°), so the
   plan's refusal is over-strict there and P4 changes nothing in the fill;
   the plan's node set (the union with the raised-order nodes) is what dips
   under the floor. At m = 2 the fill does read 2–56 sub-floor pairs, and
   they carry ≤ 0.0014 Ω.
2. **P4 bypasses the raised-order backoff.** `plan_buried` halves the
   raised #1672 orders on a grazing refusal before it refuses; P4 never
   refuses, so the measured spelling kept every raised order. A shipped
   rule must choose between "halve first, clamp only at the base order"
   (keeps every currently served crossing deck's bytes, but is NOT what was
   measured) and P4's spelling (what was measured, but it moves currently
   served crossing decks that reach the floor only through raised pairs).

**Not lifted in this branch.** The measurement supports serving these pairs
(they carry ~1e-3 Ω), but the lift needs that choice, a re-measurement on
the chosen spelling, the bs2 C++ fill's copy of the backoff loop
(`_bspline_fill_core.cpp` ~5330–5400) and the preflight
(`bspline.below_reach_refusal`), and it moves pinned crossing-deck refusals
(`test_g524_2_a_two_node_deck_meets_the_grazing_floor_by_name`,
`test_grazing_past_cap_1187`'s two-node decks) — whose below/below floor
was the decision U9 (c) left to Steve. Reported as a follow-up instead.

## Amendment 5 (before any run): G1 option B, owner's decision

Owner decision (relayed by the coordinator): **option B** — the raised
#1672 orders halve first, exactly as today; only when nothing is left to
halve does a CROSSING deck serve its sub-floor below/below pairs at the
floor (θ clamped into the table, its own R1 and divide-out). New fact from
the coordinator: razor2p also refuses on this floor for shallow fields (32
radials, ~1.8° both sides: 0.0133° on razor2p), so B covers razor2p and sg
too. razor2p and sg have no raised orders, so for them B is "a crossing deck
serves at the floor". A point in or above the plane (θ ≤ 0) still refuses;
a deck with no crossing node still refuses.

Copies: Python (`serve_plan(clamp_grazing=)`, `plan_buried`'s backoff,
`grazing_clamp_rule`, the projection's `clamp_grazing`, razor's
`_below_plane_grazing_refusal`, sg's `_mixed_serve_plan`); C++ (bs2 fill's
backoff loop, razor's `grazing_refusal`, sg fill's `serve_plan_below`).

**B1, byte identity** (`bytes.py`, Rocketlake, base e99dffb8 vs the change,
same box): every (deck, base) that production SERVES at e99dffb8 among the
(c) C/C2 decks, the G1 decks, the H decks (N ≤ 16, m = 1) and the B2 rods,
on bs2 / razor2p / sg, has bit-identical Z at the change. Prediction: 0
moved. Plus the golden / printout / tripwire tests in the full suite.

**B2, the measurement** (`g1.py --family H --production`): `specs.h_deck`,
N = 4, 8, 16, 32 radials, BOTH legs at 1, 1.5, 1.8, 3, 5° (hub at
3 tan(slope)), buried to 0.1 m, soil 13 / 0.005, 7.1 MHz, m = 1, 2; NEC-5 at
m = 1, 2, 4 (fresh temp dir per deck, short name). Production at the change
(no P4), plus P5 (sub-floor pairs zeroed) on top for |Z_B − Z_B+P5|.

**Prediction.**
- Production at the change serves every rung on bs2 and razor2p.
- |Z_B − Z_B+P5| ≤ 0.01 Ω on every rung, both bases (A read ≤ 0.0014 Ω).
- bs2 within 2.5 % of NEC-5 at m = 1 and 1.5 % at m = 2; razor2p within
  0.2 % at both.
- bs2's refine 1 → 2 step ≤ 1 % of |Z|.

## Option B results, part 1 [Rocketlake 16-thread, gcc 13.3 / glibc 2.39]

**B1, byte identity — HIT.** `bytes.py` at base caf11888 (src = e99dffb8)
and at the change 212eb4da (the rule; 39900293 only adds the Python switch
and tests), same box: 111 (deck, base) cases over the C / C2 / G / H (N ≤ 16,
m = 1) / B2-rod decks on bs2, razor2p and sg. **51 served at the base, 0
moved** (repr equality, i.e. bit-identical Z); 60 refused at the base and
served at the change (bs2 and sg on every grazing radial field; razor2p
served all of them at both); 0 refused at both. Records `bytes_base.*`,
`bytes_chg.*`, `bytes_diff.log`.

Option B is not P4: on the G1 rung N = 4, 2°, m = 1, B (raised orders
halved first) gives bs2 58.947 + 17.933j against P4's 59.613 + 20.254j
(no halving); NEC-5 reads 59.273 + 18.949j, razor2p 59.255 + 18.902j, so B
is the nearer (1.7 % vs 2.2 %).

**Targeted files on the change** (test_grazing_clamp_crossing_2209,
test_crossing_serve_524, test_razor_multi_node_1149, test_grazing_past_cap_
1187, test_buried_serve_553, the two C++ parity pins; `-m ""`): 173 passed,
4 xfailed. Before the switch, 13 failed there: every one a pin of the floor
REFUSING a crossing deck (U9's two-node 12 m deck, #1187's inside-the-cap
pair and the Beverage cap control, razor's pre-flight sentence at 128/64/48
m, razor's parity claim). They now ask the floor with
`_below_interface.GRAZING_CLAMP` off and still read the refusal.

**Pins moved back by hand** (`moveback_b.log`): `GRAZING_CLAMP = False` →
4 of the G1 pins fail (bs2 and sg served-at-the-floor, the rule's
crossing-only test, razor's clamp); bs2's C++ backoff line reverted (refuse
at the base order again) → `test_the_grazing_clamped_crossing_decks_print_
as_python` fails. Sources restored.

**razor2p.** No field in my invented families (N up to 32, slopes 0.3–5°,
r_cross 3–10 m, 2–12 segments per leg) reaches razor2p's own floor: its plan
reads its remainder pairs (testing-path points) deeper than bs2's nodes. So
the coordinator's 0.0133° case is not reproduced here; razor's rule (Python
and C++) is in, its Python plan is pinned with the floor raised for the
test, and its C++ copy has no deck-level pin.

## Option B results, part 2: the measurement [Rocketlake, 212eb4da / 39900293]

`g1.py --family H --production` (no patch; P5 zeroes the sub-floor pairs on
top), N = 4–16 in one run (`h_b.*`), N = 32 at m = 1 one process per slope
(`h32_<slope>.*`; their m = 2 rows died on the 8 GB per-process cap and are
rerun alone, `h32_m2.*`). NEC-5 per deck in a fresh temp dir (`nec5_h.*`).
Table: `h_table.log` (Z, % against NEC-5 at the same mesh, |Z_B − Z_B+P5|,
pairs zeroed).

| prediction | result |
|---|---|
| production serves every rung, bs2 and razor2p | **HIT** (all 35 rows read so far) |
| \|Z_B − Z_B+P5\| ≤ 0.01 Ω | **HIT**: ≤ 0.0014 Ω (bs2), 0.0000 (razor2p); at m = 1 the fill reads no sub-floor pair at all (0 zeroed) |
| razor2p within 0.2 % of NEC-5 | **HIT**: ≤ 0.10 % |
| bs2 within 2.5 % (m=1) / 1.5 % (m=2) | **MISS at 1° (and N=4 at 1.5°)**: 1° reads 9.06 / 4.87 % (N=4), 6.46 / 3.43 % (N=8), 3.09 / 1.62 % (N=16), 0.79 % (N=32, m=1); 1.5° N=4 2.50 / 1.32 %. Every other rung ≤ 1.27 % (m=1), ≤ 0.69 % (m=2) |
| bs2 refine 1 → 2 step ≤ 1 % of \|Z\| | **MISS at 1°** (N=4: 3.8 Ω on 82 Ω) for the same rungs; HIT elsewhere |

**What the 1° misses are, and are not.** Not the clamp: the sub-floor pairs
carry ≤ 1.4 mΩ there, and at m = 1 the fill reads none. They are bs2's own
convergence on an ABOVE-ground leg running 5 cm over the soil for 3 m (hub
at 3 tan 1° = 0.052 m): the gap to NEC-5 halves per mesh doubling (9.06 →
4.87 %, 6.46 → 3.43 %, 3.09 → 1.62 %) and razor2p sits on NEC-5 throughout.
The buried-slope-only G1 family (hub 0.2 m) never showed it. Those decks
were refused before the rule, so the clamp exposes a bs2 accuracy limit for
near-plane above-ground legs rather than introducing an error; it is
reported as a follow-up, not hidden behind the floor.

N = 32 at m = 2 was run for the 1° rung only (`h32_m2.*`): bs2 36.666 −
19.447j against NEC-5 36.783 − 19.331j (0.40 %), |Z_B − Z_B+P5| = 0.0012 Ω
with 208 sub-floor pairs read, razor2p 0.01 %. Each bs2 solve there took
~16 min on 12 threads (and the parallel per-slope m = 2 runs died at an
8 GB address-space cap), so the 1.5 / 1.8 / 3 / 5° rungs at N = 32, m = 2
were not run; every other cell of the grid was.

**Full PR suite on Rocketlake** (`make test`) at 6f4ded24: 15957 passed,
0 failed (`fullsuite_rocketlake.log`). At 39900293 it had found 3 more floor
pins on crossing decks (#910's hub deck, #1464's raised-floor fan, #700's
site-3 audit deck); each now asks with `GRAZING_CLAMP` off, and #700's also
checks the clamp's reading.

## Amendment 6 (before any run): a razor2p reactance gap, bisected on an invented look-alike

The coordinator reported a razor2p reactance discrepancy against NEC-5 on a
private field that option B now serves; nothing from that field is used or
recorded here. An INVENTED look-alike carries the features my families
lacked (`specs.l_deck`): 0.83 mm radials, a hub 0.15 m up, both legs at
1.8°, crossing at 4.77 m and buried on to 0.15 m deep, FINE buried
segmentation (11 above, 10 / 20 / 33 buried), a 0.28 m 5.5 mm feed wire under
a 9.8 m 24 mm radiator, 7 MHz, soil 13 / 0.005. Every numeric field is at
most 11 characters (NEC-5 reads only the first 20).

Bisection (`lookalike.py`, Rocketlake; NEC-5 on the laptop, fresh temp dir
per deck): N = 8 / 16 / 32 × buried segments 10 / 20 / 33 × slope 1.8° / 5°
at m = 1, and N = 32 × {10, 33} × both slopes at m = 2. Per deck on razor2p:
Z, whether its plan clamped, |Z − Z_P5| (sub-floor pairs zeroed), and Z
with `GRAZING_CLAMP` off. bs2 (Rocketlake) on N = 32, 1.8°, 33 segments.

**Predictions.**
- P6a: razor2p is > 1 % of |Z| from NEC-5, mostly in X, on N = 32, 1.8°,
  33 buried segments; the gap shrinks with fewer buried segments and at 5°.
- P6b: razor2p's plan clamps on the fine 1.8° decks and not at 5°; with the
  clamp off those decks refuse.
- P6c: the clamp is NOT the cause: |Z − Z_P5| ≤ 0.05 Ω where it clamps, far
  under the gap. (If it is of the gap's size, the clamp IS the cause and
  option B's razor half is wrong for this class.)
- P6d: razor2p's refinement ×2 moves it toward NEC-5 by less than half the
  gap; NEC-5's own ×2 step is reported.
- P6e: bs2 lands within 2 % of NEC-5 on N = 32, 1.8°, 33 segments.

## Amendment 6 results [Rocketlake, 4d270902; `l_table.log`, `l_razor.*`, `lc_razor.*`, NEC-5 `nec5_l.*`, `nec5_lc.*`]

**The reactance gap does not reproduce on the look-alike.** razor2p sits on
NEC-5 on every one of 26 decks: |ΔR| ≤ 0.027 Ω, |ΔX| ≤ 0.033 Ω, ≤ 0.06 % of
|Z| — at every N, both slopes, 10 / 20 / 33 buried segments, both meshes,
with and without a 51 pF series capacitor at the feed, and in free space.

| prediction | result |
|---|---|
| P6a: > 1 % gap, mostly X, on N = 32 / 1.8° / 33 segments | **MISS**: 0.02 % (ΔX −0.007 Ω) |
| P6b: razor2p clamps on the fine 1.8° decks only; refuses with the clamp off | **HALF**: it clamps on EVERY 33-segment deck, 5° included (remainder pairs at θ = 0.0136–0.0139°, 0.0068° at m = 2), on none at 10 / 20 segments; with the clamp off exactly those decks refuse |
| P6c: \|Z − Z_P5\| ≤ 0.05 Ω where it clamps | **HIT**: ≤ 0.0003 Ω (up to 34,272 sub-floor pairs read) |
| P6d: refinement | moot: razor2p tracks NEC-5's own ×2 step (+0.13 + 0.53j Ω) to 0.01 Ω |

So on this class the clamp carries ~1e-4 Ω and razor2p is NEC-5's twin; the
private field's gap comes from something the look-alike does not have. The
direct test on that field needs no copy of it: `lookalike.solve(text,
"razor2p", zero=True)` (sub-floor pairs zeroed) and `clamp=False` on the
field itself say at once whether the clamp moves its X.

**What the look-alike DID find.** Fine buried segmentation is what brings
razor2p's own remainder pairs under the floor (33 segments: θ 0.014°; 10 / 20:
0.044° / 0.022°). On that deck the razor2p C++ printout driver REFUSED where
Python served: the C++ remainder projection (`somm_below::Remainder`)
re-asks the grid's domain check on its own query extremes and had no clamp.
Fixed in bc8b76b6 for all three C++ fills (bs2's backoff, razor2p's
`grazing_refusal`, sg's `serve_plan_below` set `rem.clamp_grazing` from
their plans; unset, nothing moves), and pinned by
`test_razors_grazing_clamped_crossing_deck_prints_as_python` (8 radials, 5°,
33 buried segments; with the clamp off Python refuses it).

**P6e (bs2 on N = 32 / 1.8° / 33 segments, m = 1) — MISS.** bs2 reads
39.185 + 2.326j against NEC-5 38.716 + 1.130j (3.3 %, mostly X), razor2p
38.711 + 1.124j. Not the clamp: |Z − Z_P5| = 0.0004 Ω over 496 sub-floor
pairs. It is the shallow-leg convergence Amendment 5 found at 1°, here at
1.8° with a fat radiator and fine buried legs; bs2 took 36 min for the
three solves (`l_bs2.*`).

**C++ clamp pins moved back by hand** (`moveback_c.log`, bc8b76b6): unset
`rem.clamp_grazing` in bs2's fill → `test_the_grazing_clamped_crossing_
decks_print_as_python` FAILS (its fine deck now reads a sub-floor
projection); in razor2p's buried core → `test_razors_grazing_clamped_
crossing_deck_prints_as_python` FAILS. Sources restored.

**Full PR suite on Rocketlake at bc8b76b6 (tests at 8f8e31c1):** 15958
passed, 0 failed (`fullsuite_rocketlake_bc8b76b6.log`).
