# momwire#2314 — the crossing-node floor in wire radius and node mesh

`_below_interface.MIN_CROSSING_NODE_SEPARATION_M = 0.02` is a length in
metres, measured by #2209 (`scratch/2209-floor/`) on ONE geometry: wire
radius a = 1 mm, node-adjacent segments Δ = 0.05 m, 7 MHz. The issue's
hypothesis: near a crossing node the coupling is quasi-static, so the gates
fail at a fixed d/a or d/Δ, not at a fixed d and not at a fixed d/λ. This
study measures the failure boundary over a grid of (a, Δ) at two
frequencies, and registers its predictions here BEFORE any number is read.
A miss is reported as a miss.

All decks are invented (`cells.py`). Every number names its solver (bs2 / sg
/ razor2p). The external oracle is the licensed NEC-5, run as a black box
(deck in, printout out, each job in a fresh short temp dir); its numbers
are quoted as given and attributed "licensed NEC-5, black box".

Records: Rocketlake, clone `~/mw-2314`, branch `feat/2314-floor-ratio` at
d945b384 (momwire 0.103.0), threads pinned to 1 per job.

## Grid

- a ∈ {0.25, 1, 4, 10} mm (every wire of the deck).
- Δ ∈ {0.0125, 0.025, 0.05, 0.1} m: the node-adjacent segment. The 0.1 m
  edge on each side of the node (`two_node_deck`'s grade 1) is split into
  n = 0.1/Δ = 8, 4, 2, 1 segments; every other edge is grade 1's.
  (Δ = 0.05 IS grade 1, so the cell (1 mm, 0.05 m, 7 MHz) is #2209's deck.)
- f ∈ {7, 21} MHz (factor 3; λ = 42.8 and 14.3 m).
- d = 2^-k m, k = 0..10 (1 m … 0.98 mm). A rung with d ≤ 2a (the wire
  surfaces overlap: one conductor drawn as two) is not run; it is out of
  any scope.
- 32 cells, 11 rungs each at most.

## Gates (#2209's, same instruments, same bars)

Every rung runs under #2209's P1 (`engines.floor(0.0)`); the production
verdict (unpatched) is recorded per rung.

- **A1 bs2** — the two-node ε̃ = 1 collapse: `pair_decks` (spellings A, B)
  against the free-space two-wire truth, n_qp_pair = `_COLLAPSE_N_QP`.
  Bar PB4s: worst |ΔZ| over the 2x2 Z ≤ 1.1 × the same cell's worst at
  d = 8 m.
- **A1 sg** — the same through `SinusoidalGalerkinSolver`, against its own
  2 m reference (sg refuses 8 m on its grazing floor), bar 1.1x.
- **A3 gap** (soil A, reference-free, ports above on rod 1 and buried on
  rod 2, m = 1, 2, 4): every entry of |Z_razor2p − Z_bs2| shrinks
  ≤ 0.65x per doubling (the bar #2209 registered; the code comment's
  "≤ 0.55x" is a summary of that study's measured maxima, 0.553 at its
  anchor, so 0.55 is reported alongside, not gated). The same for sg
  (A3sg gap).
- **A3-R** — razor2p |Y12 − Y21|/|Y12| at m = 1, 2, 4, 8, 16; the finest
  doubling (8 → 16) falls ≥ 3.0x.
- **O** — the licensed NEC-5 (black box) on the 32-radial elevated-hub field
  (`scratch/2209-many-radials/decks.radial_field`) whose neighbouring nodes
  stand d apart, a_above = a_below = a, the node pieces graded to Δ
  (`grade=True`, grade_len = 2Δ, grade_n = 2), the hub raised to
  max(0.2, 8 · grade_len) m and the buried depth half that, so both node
  pieces stay ≥ 4 grade_len long. bs2, sg, razor2p at refine 1 against
  NEC-5 at refine 1 (the same text). Bar: |ΔZ|/|Z| ≤ max(1.6e-4 razor2p /
  0.7 % bs2 and sg, 1.5 × the same engine's gap at d = 0.5 m in the same
  cell). Run at each engine's boundary rung d*, at d*/2, at 0.5 m and at
  the old floor's rung region (d = 1/64 and 1/32 m), at 7 MHz for every
  (a, Δ), and at 21 MHz for the Δ = 0.05 row and the a = 1 mm column.

Per gate and cell, the **boundary d\*** is #2209's rule: the smallest rung at
which the gate holds there AND at every larger rung. A gate that fails at
1 m is recorded "inapplicable in this cell" and does not enter the fit. Per
engine: bs2 = max(A1 bs2, A3 gap), sg = max(A1 sg, A3sg gap), razor2p =
max(A3-R, A3 gap); O is checked at those boundaries.

## Fit

The rule's form is `d ≥ max(c1 · a, c2 · Δ)`, a and Δ the larger over both
nodes' members. For each gate, c1 and c2 are the smallest constants whose
envelope covers every measured d* over all 32 cells (the rung at d* held,
the rung at d*/2 failed, so the envelope already stands one doubling above
the first measured failure). The shipped constants are those, rounded up to
a 1-2-5 value; the margin is reported as rule/d* per cell. Tightness: the
number of cells where the rule refuses more than two rungs (4x) above d*.

## Predictions (registered before any run)

1. **Anchor.** Cell (1 mm, 0.05 m, 7 MHz) reproduces #2209: A1 bs2 worst at
   0.25 m = 2.0571e-4 Ω; razor2p nonrec at 0.25 m = 1.14e-3 / 3.06e-4 /
   7.74e-5 / 1.96e-5 / 4.95e-6. Its A3-R boundary is 1/32 or 1/64 m
   (#2209: 0.02 held at 3.04, 0.01 failed).
2. **A3-R binds on d/Δ.** d*/Δ ∈ [0.15, 0.7] in every cell with a ≤ 4 mm,
   independent of a within one rung at fixed Δ.
3. **A1 bs2 binds on d/a, with Δ in it.** #2209's miss came from bs2's
   free-space close-wire fill on a coarse mesh, so: d*/a ∈ [4, 16] at
   Δ ≥ 0.05 m, and d* falls with Δ at fixed a (finer node mesh, closer d).
4. **A1 sg** holds down to d ≤ 4a in every cell (never binding).
5. **A3 gap (bs2 and sg)** holds down to d ≤ 4a in every cell; not binding
   where A3-R binds.
6. **λ does not enter.** In every cell and gate, d*(21 MHz) = d*(7 MHz)
   within one rung, with no systematic direction.
7. **The old floor is wrong both ways.** At a = 10 mm some gate fails at
   d = 1/32 m (3.1a), which 0.02 m serves; at a = 0.25 mm, Δ = 0.0125 m every
   gate holds at 1/128 m (7.8 mm), which 0.02 m refuses.
8. **O.** At every engine's d*, razor2p within the bar and bs2 / sg within
   the bar; at d*/2 no prediction.

## What falsifies the hypothesis

- **λ enters** if any gate's d* moves ≥ 2 rungs between 7 and 21 MHz in
  any cell, or ≥ 1 rung in the same direction in more than 4 of the 16
  (a, Δ) cells. Then the rule must carry d/λ (or a/λ, Δ/λ) and says so.
- **The (a, Δ) form is wrong** if the envelope over-refuses (more than two
  rungs above d*) in more than 4 cells, or if d* at fixed (a, Δ) depends on
  something the rule cannot see (an absolute length): then the rule's form
  is reported as wrong and a better one is proposed from the data.
- Prediction 2 and 3 can miss without falsifying the form; they say which
  ratio binds.

## Change (after the fit)

Python `_below_interface` holds the two constants (one source); the three C++
fronts mirror them with a comment naming the Python names, as today. The
refusal names the binding ratio, both nodes, the larger radius and the
larger node-adjacent segment, and the fixes: move apart, refine the node
mesh or thin the wire (whichever binds), or one node fan. A served deck's
bytes cannot move (the floor only serves or refuses); outcome changes are
listed by a census of every multi-crossing-node deck the test suite and the
nightly / golden corpora build, under the old and the new predicate.

## Amendment 1 (after the 32-cell sweep was read; before any run below)

What was read (`out/c_*.log`, `table.py`): the node-adjacent Δ moves no
boundary by more than one rung in any gate; the A3-R boundary is 1/32 m for
every a ≤ 1 mm at 7 MHz whatever Δ, and holds to the smallest rung run
(d > 2a) at a ≥ 4 mm; at 21 MHz both A3 gap gates fail at 1 m in every cell
(ratios 0.9-1.06), so they are inapplicable there; the A1 bars (1.1x the
8 m / 2 m residual) are crossed at 21 MHz, and by sg at a = 0.25 mm at
7 MHz, at levels that move non-monotonically with d. The 7 MHz thick-wire
cells were stopped by the d > 2a cut at 3.1a (10 mm) and 3.9a (4 mm), so
the thick-wire boundary is not yet located.

Registered now, before running them:

- **T (thick wires).** a ∈ {4, 10, 20} mm, Δ ∈ {0.0125, 0.05} m, f ∈ {7, 21}
  MHz, d/a ∈ {16, 8, 6, 5, 4, 3.5, 3, 2.5, 2.25}, same gates and bars
  (`thick.py`, same code path as `sweep.py`). Prediction: A1 bs2 and A3-R
  hold down to d/a = 4 and at least one gate fails by d/a = 2.5, at both
  a ≥ 10 mm, so the thick-wire boundary is c1 · a with c1 ∈ [2.5, 5].
- **R (what sets A3-R's onset; diagnostic, not a gate).** Cell (1 mm, 0.05 m,
  7 MHz), d ∈ {1/16, 1/32, 1/64, 1/128} m, razor2p non-reciprocity m = 1..16
  under (i) the default, (ii) n_qp_path doubled over the derived value, (iii)
  the second edge each side of the node (0.1-0.5 m) refined 4x. Prediction:
  (iii) moves the onset down one rung; (ii) does not move it. If (ii) moves
  it, A3-R's onset is razor2p's path quadrature, not geometry, and is
  reported so.
- O as registered, at the boundaries the sweep and T give.

## Amendment 2 (after T and R were read; before any run below)

What was read. T (`out/t_*.log`): in units of a, A3-R holds to 2.25a at
a = 10 mm and at a = 20 mm with Δ = 0.05 (at a = 20 mm, Δ = 0.0125 its
ratios do not converge at any d, segments far shorter than a), and to
3a-4a at 4 mm; the literal A1 bs2 boundary scatters from ≤ 2.25a to 16a
with residuals hovering at the 1.1x bar (a = 20 mm reads 1.04-1.10x from
16a down to 2.25a; 4 mm at 21 MHz reads 1.11x at 8a, 1.00x at 5a and 149x
at 3.5a). R: doubling n_qp_path, or fixing it at 32 on every rung, gives
bit-identical non-reciprocity, so the path order does not reach this route
and (ii) measured nothing; refining the second edge 4x leaves the onset
where it was (8 -> 16 ratio 3.53 at 1/32 m, 2.78 at 1/64 m). Prediction
(iii) MISSED.

Registered now, before running them:

- **D0 (the absolute term).** A3-R at d = 0.02 m exactly (between the
  ladder's 1/32 and 1/64), every (a ≤ 4 mm, Δ) cell, both f (`d0.py`).
  Prediction: 8 -> 16 ratio ≥ 3.0 in at least 20 of the 24 cells.
- **O-pair.** The oracle on the gates' own geometry, which is physical at
  every a (a 32-radial field of 10-20 mm wires overlaps its neighbours over
  most of each above wire near the hub, so O as registered is not run past
  a = 1 mm): `two_node_deck`'s two rods + monopoles at (a, Δ), soil A, as a
  NEC-5 deck (one GW per edge, knot source on rod 1's top edge at 4.25 m),
  through the licensed NEC-5 (black box) and the drop-in's razor2p, bs2,
  sg (`oracle_pair.py`). a ∈ {0.25, 1, 4, 10, 20} mm, Δ ∈ {0.0125, 0.05},
  7 MHz; d ∈ {0.5, 1/16, 1/32, 0.02, 1/64, 1/128} and {8, 5, 4, 3, 2.5}·a,
  each kept only when d > 2.25a; plus 21 MHz at (1 mm, 0.05) and
  (10 mm, 0.05). Bar as O's: max(1.6e-4 razor2p / 0.7 % bs2 and sg,
  1.5 × the same engine's gap at 0.5 m).
- **O-radial.** O as registered for a ∈ {0.25, 1} mm, Δ ∈ {0.0125, 0.05},
  7 MHz, d ∈ {0.5, 1/16, 1/32, 0.02, 1/64, 1/128}, with hub_h = depth =
  0.2 m (#2209's hub; the buried piece then as long as the above one).
- Predictions: O-pair and O-radial hold for every engine at d ≥ max(0.02,
  4a); at d = 2.5a bs2 misses the bar at a ≥ 10 mm.
- **Post-hoc readings, labelled so.** Alongside the registered bars, the
  report gives A1 at 2x the reference residual and at #2209's absolute PB4
  (0.05 Ω), and the A3 gaps against their own 1 m value; these are
  readings after the data, not gates.

## Amendment 3 (after the first O-pair records were read; before any run below)

What was read (`out/op_*.log` at 7 MHz, before the tables): razor2p's gap to
the licensed NEC-5 (black box) on the two-rod deck grows as d/a falls, and
on ONE curve for a = 1, 4 and 10 mm (about 0.25-0.30 % at 8a, 0.6 % at 5a,
1.0 % at 4a, 3 % at 2.5a, against 0.18-0.19 % at 0.5 m); bs2's and sg's
gaps shrink as d falls, to 2.5a.

Registered now, before running them:

- **F (free-space twin; diagnostic, not a gate).** O-pair's deck with no
  ground card (free space: no interface, so no crossing node; the junction
  at z = 0 is an ordinary one), same (a, Δ = 0.05, 7 MHz, d), through the
  licensed NEC-5 and the three engines (`oracle_free.py`), a ∈ {1, 4, 10}
  mm. Prediction: razor2p's gap to NEC-5 follows the same d/a curve within
  1.5x, i.e. the d/a departure is the close-parallel-wire thin-wire regime,
  not the crossing serve.
- **O-pair, two more rungs** at d/a ∈ {12, 10} for a ∈ {4, 10, 20} mm,
  Δ = 0.05, 7 MHz, to bracket razor2p's boundary between 8a and 16a.

## Amendment 4 (after O-pair, O-radial, F and D0 were read; before the run below)

What was read: D0 holds at 0.02 m in 23 of 24 cells (2.99 at 1 mm / 0.1 m
/ 7 MHz), so A3-R's boundary is 0.02 m at both frequencies whatever a
(≤ 4 mm) and Δ. F: razor2p's departure from NEC-5 with d/a is there in
free space too (0.30 % at 8a, 0.99 % at 5a, a = 1 mm), so it is the close-
parallel-wire regime, not the crossing serve. O-pair: bs2 departs from
NEC-5 at d = 2 mm for a = 0.25 mm (8.7 %, 8a) while at a = 1 mm it holds
to 2.5 mm (2.5a): an absolute length again. The one mesh length this study
never varied is the FAR segment along the two wires' parallel run (0.5 m
on the monopoles, 0.5 m on the rods' lower edge).

Registered now, before running it:

- **H (diagnostic, not a gate).** Cell (a, Δ = 0.05, 7 MHz) with every edge
  except the two node edges refined by s ∈ {1, 2, 4} (`far.py`): A3-R
  (razor2p, m = 1..16) at d ∈ {1/16, 1/32, 0.02, 1/64, 1/128, 1/256} for
  a = 1 mm, and O-pair bs2 / razor2p / sg against NEC-5 at a = 0.25 mm,
  d ∈ {0.5, 0.004, 0.003, 0.002, 0.0015, 0.00125, 0.001}. Prediction: A3-R's
  boundary halves with each doubling of s (0.02 -> 0.01 -> 0.005 m within a
  rung), and bs2's O-pair breakdown moves down with s likewise. If so, the
  absolute 0.02 m is d / h_far ≈ 0.04 on this deck family, and is reported
  as the follow-up's rule, not shipped here.

## Results [2026-12-10, Rocketlake, src d945b384 + P1; records in `out/`]

Every rung below the production floor was refused unpatched (the
`unpatched` column of every log), so the patched path is the one measured.
The anchor cell (1 mm, 0.05 m, 7 MHz) reproduces #2209 to the digit: A1 bs2
2.0571e-4 Ω at 0.25 m, A3-R 3.73 / 3.95 / 3.95 / 3.96 there.

### The 32-cell sweep (`out/c_*`, `table.py out`): d* per gate, metres

`+` = held to the last rung run (d > 2a), so d* is an upper bound.

| a (mm) | Δ (m) | f | A1 bs2 | A1 sg | gap bs2 | gap sg | A3-R |
|---|---|---|---|---|---|---|---|
| 0.25 | 0.0125-0.1 | 7 | 1/128 | 1/4 (Δ .0125), ≤1/1024+ | 1/256 | ≤1/1024+ | 1/32 |
| 1 | 0.0125-0.1 | 7 | 1/128-1/64 | ≤1/256+ (1/128 at .0125) | ≤1/256+ | ≤1/256+ | 1/32 |
| 4 | 0.0125-0.1 | 7 | ≤1/64+ (1/32 at .05) | ≤1/64+ | ≤1/64+ | ≤1/64+ | ≤1/64+ (1/32 at .1) |
| 10 | 0.0125-0.1 | 7 | ≤1/32+ | ≤1/32+ | ≤1/32+ | ≤1/32+ | ≤1/32+ |
| 0.25 | 0.0125-0.1 | 21 | 1/64 | 1/8-1/64 | FAIL at 1 m | FAIL at 1 m | 1/64 |
| 1 | 0.0125-0.1 | 21 | 1/256-1/128 | 1/16-1/128 | FAIL at 1 m | FAIL at 1 m | 1/32 |
| 4 | 0.0125-0.1 | 21 | 1/16 (1/32 at .1) | ≤1/64+ | FAIL at 1 m | FAIL at 1 m | ≤1/64+ |
| 10 | 0.0125-0.1 | 21 | 1/16 (FAIL at 1 m at .1) | ≤1/32+ | FAIL at 1 m | FAIL at 1 m | ≤1/32+ |

Δ moves no boundary by more than one rung in any gate: **Prediction 2
MISSED** (A3-R does not bind on d/Δ; its d* is 1/32 m for every a ≤ 1 mm at
7 MHz whatever Δ). **Prediction 3 partly MISSED**: A1 bs2 at a ≤ 1 mm sits
at 1/128-1/64 m, not at a fixed d/a (31a at 0.25 mm, 8-16a at 1 mm).
Prediction 4 MISSED for sg at 0.25 mm (1/4 m at Δ = 0.0125, 7 MHz; 1/8 m at
21 MHz) — read: sg's residual moves 1.0-1.35x non-monotonically from 1 m
down, at 2.4e-5 Ω; the 1.1x bar is inside its noise there. Prediction 5 HIT
at 7 MHz; at 21 MHz both gap gates fail at 1 m in every cell (ratios
0.9-1.06), inapplicable. **Prediction 6 (λ) MISSED as registered**: A1 sg
and A1 bs2 (thick) move ≥ 2 rungs between 7 and 21 MHz, and the gap gates
cease to apply; the 1.1x A1 bars and the gap rate are calibrated at one
frequency, and at 21 MHz the 8 m reference residual is 10-1000x larger and
moves with d on the λ scale. The gates that are defined at both
frequencies — A3-R and D0 — do not move with λ (below).

### T — thick wires (`out/t_*`, `table.py out t`): d* in units of a

| a (mm) | Δ (m) | f | A1 bs2 | A1 sg | gaps | A3-R |
|---|---|---|---|---|---|---|
| 4 | 0.0125 / 0.05 | 7 | 3a / 8a | ≤2.25a+ | ≤2.25a+ | 3a / 4a |
| 10 | 0.0125 / 0.05 | 7 | ≤2.25a+ / 3.5a | ≤2.25a+ | ≤2.25a+ | ≤2.25a+ |
| 20 | 0.0125 / 0.05 | 7 | ≤2.25a+ / 5a | ≤2.25a+ | fail at 16a | no rate at any d / ≤2.25a+ |
| 4 | 0.0125 / 0.05 | 21 | 16a / 16a | ≤2.25a+ | fail at 16a | 3a / 4a |
| 10 | 0.0125 / 0.05 | 21 | 5a / 5a | ≤2.25a+ | fail at 16a | ≤2.25a+ |
| 20 | 0.0125 / 0.05 | 21 | 3a / ≤2.25a+ | ≤2.25a+ | fail at 16a | no rate / ≤2.25a+ |

A1 bs2, a = 4 mm, Δ = 0.05, 7 MHz, the clearest climb: 1.04x at 16a, 1.01x
at 8a, **1.11x at 6a, 1.31x at 5a (= 0.02 m, served by the metre floor),
1.91x at 4a, 3.28x at 3a, 10x at 2.5a, 2272x at 2.25a**. At 20 mm the
residual reads 1.04-1.10x from 16a to 2.25a (at the bar throughout); at
21 MHz the 4 mm row reads 1.11x at 8a, 1.00x at 5a, 149x at 3.5a, 1.35x at
3a — non-monotone. The T prediction (A1 bs2 and A3-R hold to 4a, fail by
2.5a, at a ≥ 10 mm) is HIT for A3-R and MISSED for A1 bs2 at 21 MHz.

### R — what sets A3-R's onset (diagnostic)

n_qp_path doubled, or fixed at 32: bit-identical non-reciprocity at every
rung and m, so the path order does not reach this route and (ii) measured
nothing. The second edge refined 4x: 8 -> 16 ratio 3.53 at 1/32 m and 2.78
at 1/64 m against 3.61 / 2.70: **prediction (iii) MISSED**, no move.

### D0 — A3-R at 0.02 m exactly (`out/d0_*`)

8 -> 16 ratio ≥ 3.0 in **23 of 24** cells (prediction ≥ 20: HIT): 3.04-3.12
at 7 MHz for a ≤ 1 mm (2.99 at 1 mm / 0.1 m), 3.65-3.79 at 4 mm, 3.15-3.32
at 21 MHz. With 1/64 m failing in every 7 MHz cell, A3-R's boundary is
0.02 m whatever a (≤ 4 mm), Δ or λ.

### H — the far mesh along the parallel run (`out/h_*`)

Every edge but the node edges refined by s: A3-R holds to 0.02 m (s = 1,
fails 1/64), to 1/64 m (s = 2, fails 1/128), to 1/128 m (s = 4, fails
1/256): **the boundary halves per doubling, prediction HIT**. bs2 against
NEC-5 at a = 0.25 mm: breaks at 2 mm (s = 1, 8.7 %), at 1.5 mm (s = 2,
2.1 %), holds to 1 mm (s = 4, 0.13 %): HIT. razor2p's gap at 8a is 1.9e-3 at
every s (the d/a regime below, mesh-free). So the 0.02 m is d / h_far ≈ 0.04
on this deck family (h_far = 0.5 m) — a mesh length, but the mesh along the
wires' parallel run, not the segment at the node.

### O-pair / O-radial / F (`out/op_*`, `out/or_*`, `out/of_*`, `otable.py`)

- razor2p vs licensed NEC-5 (black box) on the two rods: 0.18-0.19 % at
  0.5 m, then ONE d/a curve for a = 1, 4, 10, 20 mm: 0.24-0.30 % at 8a,
  0.58-0.65 % at 5a, 0.96-1.05 % at 4a, 1.9 % at 3a, 2.9 % at 2.5a (7 MHz;
  at 21 MHz 0.45 % at 8a). Against the 1.5x-anchor bar it misses from 6-8a.
- **F: the same rods in free space (no interface, no crossing node)**:
  razor2p 0.30 % at 8a, 0.99 % at 5a, 1.75 % at 4a, 5.5 % at 2.5a, at
  a = 1, 4, 10 mm — the departure is there without any crossing, larger.
  Prediction (same curve within 1.5x) missed on the factor (1.7x at 5a);
  the reading holds: it is the close-parallel-wire thin-wire regime, not the
  crossing serve.
- bs2 / sg vs NEC-5 over soil: hold to 2.5a at a ≥ 1 mm (gaps FALL as d
  does); bs2 at a = 0.25 mm breaks at 2 mm (8a), which H shows is the far
  mesh. At 21 MHz all three miss from 8a against a 0.5 m anchor whose gap
  is itself 10 %.
- O-radial (32 radials, a ≤ 1 mm): razor2p ≤ 1.3e-4 at every d to 1/128 m;
  bs2 flat at 0.9-1.06 %; sg drifts 0.73 % (0.5 m) -> 1.19 % (0.02 m) ->
  1.5 % (1/128 m), missing the 1.5x-anchor bar from 0.02-1/32 m — above the
  old floor as well as below it, a trend that #2209 also saw (0.47 -> 0.64 %
  from 0.25 to 0.02 m at refine 2). Reported, not acted on here.
- Prediction (all engines hold at d ≥ max(0.02, 4a)): MISSED for razor2p
  (the d/a regime, F) and for sg on the radial field; at d = 2.5a bs2 does
  NOT miss at a ≥ 10 mm (MISSED the other way).

### Decision

- **The issue's (a, Δ) form is falsified as registered.** Δ, the segment
  at the node, moves nothing. The metre term is a mesh length — d / h along
  the parallel run, ≈ 0.04 on this family (H) — and λ does not move it
  (D0). Replacing it by that ratio needs a definition of "the mesh along the
  parallel run" for general decks (radial fields diverge from their nodes)
  and its own gates there: a follow-up, so **0.02 m stays**.
- **A radius term is needed**: on thick wires the metre floor served decks
  whose two-node collapse misses #2209's bar (a = 4 mm, 5a: 1.31x), and at
  a ≥ 10 mm wires whose surfaces touch or overlap. Envelope over the 7 MHz
  thick cells: 8a (A1 bs2, 4 mm, 0.05 m); rounded up to **10a**, 1.67x above
  the first measured failure (6a). Floor: **max(0.02 m, 10a)**, a the
  largest radius at either node. It binds above a = 2 mm.
- razor2p's d/a departure from NEC-5 is not in the floor (F: it is not a
  crossing limit). The 10a term happens to cover it to 0.2-0.3 %.

## Amendment 5 (2026-12-19: the re-cut on main; a re-run, not registered in advance)

The rule was re-cut onto main `b6de0771` (0.108.0), 207 commits past the
study's `d945b384`, and the study's two sweeps were re-run on the re-cut
branch before the gates: the 32-cell sweep and the 12 thick-wire cells, same
harness, same bars (`rerun_v2.py`, `run_v2.sh`; records in `out-v2/`, both
tables side by side in `tables-v2.txt`). P1 there zeroes the radius term as
well as the metre term. Nothing in this amendment was predicted beforehand.

What moved a verdict is **bs2's two-node collapse (A1 bs2)**. sg's A1 is
bit-identical to `d945b384` in all 44 cells. razor2p moved at a >= 4 mm by
at most 1e-9 relative in Z at every m whose segments are not shorter than
the radius, so its rate gate and the soil gaps read the same verdicts in
every cell but one (below); where the segments ARE shorter than the radius
(a = 10 mm and 20 mm on 0.0125 m node segments at m = 8, 16) razor2p's Z
moved by up to 17 %. At a = 4 mm, 0.05 m node segments, 7 MHz, A1 bs2 over
its 8 m reference is now 1.04x at 16a, 1.00x at 8a, 0.99x at 6a and 0.98x
at 5a (on `d945b384`: 1.11x at 6a, 1.31x at 5a, 1.9x at 4a), and it holds
to the smallest rung run (2.25a). The 8 m reference itself
moved (1.865e-5 -> 1.823e-5) and now equals sg's. The likely cause is bs2's
graded rule for close off-edge pairs (momwire#2296, with #2367 / #2374),
which is this study's follow-up 3 ("bs2's free-space close-wire error at the
free-space quadrature"); it was not bisected.

T at 7 MHz, d* in units of a, `d945b384` -> today:

| a, node segment | A1 bs2 | razor2p rate |
|---|---|---|
| 4 mm, 0.0125 | 3a -> 2.25a+ | 3a -> 3a |
| 4 mm, 0.05 | **8a -> 2.25a+** | 4a -> 4a |
| 10 mm, 0.0125 | 2.25a+ -> 2.25a+ | 2.25a+ -> 16a (*) |
| 10 mm, 0.05 | 3.5a -> 2.25a+ | 2.25a+ -> 2.25a+ |
| 20 mm, 0.05 | 5a -> 5a | 2.25a+ -> 2.25a+ |

(*) razor2p at m = 16 only: on 0.0125 m node segments cut 16 times
(0.78 mm segments on a 10 mm wire, 0.08 radii long) its non-reciprocity
stops falling from m = 8 to 16 below 0.16 m (ratio 0.01-0.06, was 5.7-14);
m = 1, 2, 4, 8 are unchanged. A mesh that far inside the thin-wire limit is
not a crossing question; it is reported, not acted on.

So the 7 MHz envelope that set ten radii (8a, A1 bs2 at 4 mm) is gone on
main. What is left is 5a (A1 bs2 at 20 mm, 0.05 m) and razor2p's 4a at
4 mm, plus the geometry: the metre floor alone serves 10 mm wires whose
surfaces touch, and thicker ones that overlap. Ten radii is now 2x that
envelope rather than 1.25x the 8a. At 21 MHz A1 bs2 at 4 mm still reads 16a,
as on `d945b384` (follow-up 5: the bar is noise-sensitive there).

The metre term is unchanged: razor2p's rate gate reads 1/32 m in every thin
cell at 7 MHz, as before.

**Decision (Steve's, not taken here).** The re-cut keeps 10a as approved.
It is still a refusal-only change and still conservative; what changed is
that no gate measured on main fails between 5a and 10a. Lowering the radius
term to the new envelope (say 6a) is a one-constant edit in
`_below_interface.py` and `_crossing_node_floor.h`. The test that banked
the 1.31x collapse at 5a no longer holds on main and was dropped from the
re-cut.

**Census on main.** Every multi-node crossing check in every lane (test,
integration, slow, crossgate, nightly, memgate, both golden corpora, the
three standalone suites and both `exe_compare` runs), through
`census_hook.py`, `gates-v2.sh census`: 2,182 checks. No existing deck
changes verdict. The 18 checks that go from served to refused are all
invented decks in the re-cut's own tests (`census-v2.txt`), and none goes
the other way, so no served printout moves. The hook sees Python's check
only; the C++ fronts are held to the same verdict, pair and sentence by
`test_sinusoidal_front_core.py` and `test_razor_core_standalone.py`.

Dropped from the record on the re-cut: `out/census/` (92 raw census files,
327 KB, from `8ce3e69d`; `census-v2.txt` replaces them), the four
`*_driver.log` progress logs, and `out-v2/*.log` (they repeat `out-v2/*.json`).

### Addendum 2026-12-19: six radii, approved

Steve approved lowering the radius term from 10a to 6a, the 5a envelope
above rounded up. The re-cut first shipped `MIN_CROSSING_NODE_SEPARATION_RADII
= 10.0` (and the same in `_crossing_node_floor.h`); it is now 6.0. The two
terms now meet at a = 0.02 / 6 m (about 3.33 mm) instead of 2 mm, so every
wire thinner than that keeps the 0.02 m floor. 10 mm wires whose surfaces
touch (0.02 m, 2a) are still refused.

The census above was taken at 10a. No re-census is needed for 6a. The three
floors are pointwise ordered, 0.02 <= max(0.02, 6a) <= max(0.02, 10a), and a
deck is refused when some pair stands under its own floor. So every check
served at 10a (2,140) is served at 6a, and every check the metre term alone
refused (24) stays refused. Only the 18 invented decks in the re-cut's own
tests could move, and they were re-pinned to the 6a boundary. The numbers
above (`census-v2.txt`, the sweeps under `out-v2/`) are the 10a record and
are left as measured.
