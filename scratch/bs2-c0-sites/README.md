# Where else bs2 should drop C1, and `feed_break` across the corpora (2026-12-18)

A study. It changes no answers: the only files are the probes in this
directory. All decks are invented, except the corpus decks of Q5, which are
momwire's own fixtures. Licensed NEC-5 (`nec5-ripplefix`) and NEC-4.2
(`nec42`) ran on Haswell as black boxes, `OMP_NUM_THREADS=1`, one fresh
directory per deck. Only their decks and printouts were used.

momwire is at `14f6ef43` (origin/main), built with `make build` on
Rocketlake (avx2).

## Answers

1. **Lumped loads.** Yes, the same fault as the feed. A deck's `LD 0`, `LD 1`
   or `LD 4` reaches bs2 as a zero-volt point gap, a `feeds` entry the
   consumer closes by port algebra (`momwire.deck._solver`, "What stays
   out"). Inside one wire, the C1 spline holds dI/ds continuous across that
   gap: the jump is 2e-9, against 3e-4 (50 Ω) and 1.7e-3 (2 µH) once the
   gap is broken.
   - **No extension is needed on the deck path.** `feed_break` already
     breaks every load site, because it iterates over `self.feeds` and loads
     arrive there (verified: `_feed_refine_sites` halves the load's segment
     as well as the feed's).
   - **Size.** It is small for a resistive load: 7e-4 of Z at 12 segments,
     3e-5 at 768. For a reactive load or a trap it is as large as the feed's
     own fault, or larger: 1.7e-2 at 12 segments and 8e-4 at 768, mostly
     in X.
   - **The fault decays at order ~0.7** in every case.
2. **Transmission-line and network ports.** The same again. A `TL` or `NT`
   endpoint is a zero-volt point gap (`PortSite.network`), `feed_break`
   already breaks it, and the fault is the largest measured here: 3e-2 (TL)
   and 1e-1 (NT) of Z at 12 segments, 1.6e-3 and 5.5e-3 at 768.
3. **Radius steps and medium crossings are already C0 on every route.**
   bs2 takes one radius and one material per wire, and both deck front ends
   end a polyline at either change. A wire crossing the ground plane is cut
   there into two junctioned wires. A tapered NEC-4.2 `GH` becomes one
   one-segment wire per chord, which is C0 at every vertex. `GC`, and a `GW`
   that announces a taper, are refused. No spelling found puts a radius or
   medium change inside one bs2 wire.
4. **Bends need no break.** Imposing C1 across a bend changes Z by 2.6e-6 at
   3 segments a leg and by ≤1.5e-8 from 6 on, on both the 90° bent dipole
   and the 45° vee. The C0 junction's extra unknowns go unused: the solved
   slope jump across the corner is 1e-4 of the slope.
   - **The brief's premise holds only in part.** Two *wires* meeting at a
     bend are a C0 node. But the nec2/nec4 deck front end, transcribed from
     antennaknobs, chains every degree-2 node into one polyline. So two GW
     cards meeting at a bend are C1 there; only the NEC-5 seam keeps them
     C0. The measurement says this costs nothing.
5. **`feed_break` across the corpora.**
   - **NEC-5 corpus:** 0 of 60 bs2 cases move. The seam already cuts at
     every addressed node.
   - **Stable corpus:** 33 of 33 NEC-4.2-dialect bs2 decks move (40 input
     rows).
   - **Against an established limit:** 13 rows have one, and on moves
     toward it on all 13. The median error at the deck's own mesh falls
     from 4.5e-2 (off) to 3.8e-3 (on), by a factor of 1.4 to over 1000
     (median 6).
   - **The other 27 rows have no limit that any engine reaches.** Either
     every engine is still walking, licensed NEC-5 and NEC-4.2 included, or
     the ladder runs out of thin-wire validity before three rungs.
   - **On moves no established row away from its limit.** Three rows look
     as if it does (0235, p7, 0239). Each is explained under Q5, and none
     clears the limit's own uncertainty.

## The mechanism, in one table

Dropping C1 at a gap changes exactly one entry of the structure's
short-circuit admittance matrix: the **imaginary part of that gap's own
diagonal**. Breaking a gap is therefore a pure shunt capacitance across it,
and nothing else in the structure moves.

The table is the Q2 dipole, with ports feed, A and B. The entries are
(Y_C0 − Y_C1)/|Y_C0|:

| M = 768 | at the broken gap: Im Y_kk | Re Y_kk | every other entry |
|---|---|---|---|
| feed broken (hyb vs one_off) | +4.8e-4 | 2e-11 | ≤ 3e-11 |
| A and B broken (split vs hyb) | +1.5e-3 each | 2e-10 | ≤ 3e-10 |

At M = 48 the diagonal moves are 3.0e-3 and 9.7e-3, and every other entry
moves by ≤ 2e-7. The missing susceptance decays at order 0.67 (48 → 768).
The 33 moved corpus decks show the same shape: on a single-feed deck,
on − off changes G by 1e-6 to 6e-5 relative and B by 0.02 to 2 mS.

So the C1 spline's fault at any point gap is a missing share of the gap's
charge, which is a missing shunt capacitance across that gap. The share
shrinks as the mesh is refined, so C1 and C0 converge to the same limit,
and C0 gets there sooner. That is why the fault's size in Z depends on the
impedance the gap is in parallel with:

- small across a 50 Ω load;
- large across an inductive load, a trap, or a network port;
- at the feed, it appears in R because Z_in is in parallel with it.

## How "correct" is established

As instructed (12-18), the reference is no engine. It is:

- the extrapolated limit of mesh ladders (three-rung Richardson, observed
  order p reported);
- the agreement of independent C0 discretisations: bs2 split (or on), bs1,
  razor2p, sinusoidal, and bs2's own seam spelling in Q5;
- equivalent spellings: on is the split to 1e-10 at every rung here.

The limit is the median of the estimates that exist, and "±" is their
spread. Licensed NEC-5 and NEC-4.2 are tabulated as witnesses.

Where no limit exists, the tables say so:

- **X** at any gap-fed port. The gap capacitance walks in every engine.
- **R of a reactively loaded or networked antenna.** The load gap's walk
  sits in parallel with the load, so every engine walks at p ≈ 0.5.
- **R of an electrically short or very fat antenna** (Q5).
- **R of a buried gap-fed wire** (momwire#2418). There G is compared
  instead.

Two settings were matched to the deck routes:

- **Kernel.** The direct-API probes use `extended_kernel=True`, because
  both deck seams solve with it. The odd-count one-wire probe reproduces the
  NEC-4.2-dialect printout to its digits.
- **The NEC-5 seam's printed impedance is not 1/Y11.** It follows NEC-5's
  own input-current readout (momwire#2240): 63.515 − j64.555 against
  1/Y = 63.520 − j64.516 at 6 segments a half. The direct API's 1/Y is used
  for every momwire number below. That readout is why licensed NEC-5 is
  compared with razor2p here (they agree to 0.004 Ω), not with the seam.

## Q1: lumped loads inside one wire

**The case.** The invented dipole is 10 m long, 10 m up, at 14 MHz, with
a = 0.5 mm, fed at its centre. One load sits 5/3 m from one end: a series
50 Ω, a series 2 µH (j175.9 Ω), or a trap (1 µH parallel 57.44 pF, resonant
at 21 MHz; j158.3 Ω at 14). M is the wire's total segment count.

**Spellings.** Even M puts both ports on knots; odd M = 9·3^k puts both at
segment centres, every NEC-2/4 deck's spelling.

- `one_off`: bs2, one wire, both gaps in the C1 spline.
- `one_on`: `feed_break` on (C0 at both).
- `split`: three wires, node gaps at the feed and the load.
- `hyb`: cut at the feed (C0); the load is a C1 point gap. Its difference
  from `split` is the load's fault alone.
- `odd_off` / `odd_on` / `sin`: the odd ladder, bs2 and sinusoidal.

### The mechanism (`mechanism.py`, M = 48)

dI/ds either side of the gap, at ±1e-6 h:

| load | site | off: jump | on: jump |
|---|---|---|---|
| 50 Ω | load | 3e-10 | 2.8e-4 |
| 50 Ω | feed | 1.2e-9 | 1.1e-3 |
| 2 µH | load | 1.8e-9 | 1.7e-3 |
| 2 µH | feed | 1.2e-9 | 1.1e-3 |

### The fault at each site (`analyse.py q1 faults`)

The feed's fault alone is one_off − hyb (both C1 at the load). The load's
fault alone is hyb − split (both C0 at the feed). Relative to |Z_split| in
brackets.

| load | M | feed fault | load fault |
|---|---|---|---|
| shorted | 12 | +0.848−0.011j (9.4e-3) | −0.000−0.002j (2.0e-5) |
| shorted | 768 | +0.043−0.000j (4.8e-4) | (1e-10) |
| 50 Ω | 12 | +1.037+0.145j (1.0e-2) | −0.010+0.066j (6.6e-4) |
| 50 Ω | 48 | +0.336+0.049j (3.4e-3) | +0.004+0.021j (2.1e-4) |
| 50 Ω | 768 | +0.053+0.008j (5.3e-4) | +0.001+0.003j (3.3e-5) |
| 2 µH | 12 | +0.197+0.462j (7.2e-3) | −0.123−1.197j (1.7e-2) |
| 2 µH | 48 | +0.055+0.153j (2.3e-3) | −0.037−0.365j (5.3e-3) |
| 2 µH | 768 | +0.008+0.024j (3.7e-4) | −0.006−0.058j (8.4e-4) |
| trap | 12 | +0.276+0.434j (7.3e-3) | −0.097−0.946j (1.3e-2) |
| trap | 48 | +0.082+0.145j (2.4e-3) | −0.029−0.285j (4.1e-3) |
| trap | 768 | +0.013+0.023j (3.7e-4) | −0.005−0.045j (6.5e-4) |

A shorted extra gap costs nothing: a shunt across a short is no change.
one_on equals split to ≤ 1.8e-10 on every load and rung.

### R against the limit: the 50 Ω load

The R limit is 76.0227 ± 0.021. The estimates are split 76.0205 (p = 1.62),
bs1 76.0227 (1.03), razor2p 76.0260 (0.88), odd_on 76.0147 (1.28) and
sinusoidal 76.0439 (0.84). The X limit is not established (p 0.44–0.76).

| M | one_off | one_on = split | hyb | bs1 | razor2p | NEC-5 |
|---|---|---|---|---|---|---|
| 12 | 76.9805 | 75.9540 | 75.9440 | 74.9400 | 73.8252 | 73.8220 |
| 48 | 76.3372 | 75.9978 | 76.0016 | 75.9043 | 75.6282 | 75.6240 |
| 192 | 76.1380 | 76.0154 | 76.0168 | 75.9992 | 75.9203 | 75.9160 |
| 768 | 76.0733 | 76.0199 | 76.0206 | 76.0171 | 75.9950 | 75.9910 |

| M | odd_off | odd_on | sinusoidal | NEC-4.2 |
|---|---|---|---|---|
| 9 | 76.6832 | 75.9275 | 77.0616 | 77.0681 |
| 81 | 76.1453 | 75.9995 | 76.1806 | 76.1864 |
| 729 | 76.0562 | 76.0137 | 76.0653 | 76.1042 |

Error against the limit, at the finest two rungs:

| spelling | 2nd finest | finest | order |
|---|---|---|---|
| one_off | +9.8e-4 | +6.6e-4 | 0.56 |
| split / one_on | −5.1e-5 | −3.7e-5 | 0.48 |
| hyb | −3.9e-5 | −2.9e-5 | 0.46 |
| bs1 | −1.5e-4 | −7.5e-5 | 1.03 |
| razor2p | −7.1e-4 | −3.7e-4 | 0.96 |
| odd_off | +7.9e-4 | +4.4e-4 | 0.53 |
| odd_on | −1.6e-4 | −1.2e-4 | 0.25 |
| sinusoidal | +9.9e-4 | +5.6e-4 | 0.52 |
| NEC-5 (witness) | −7.6e-4 | −4.2e-4 | 0.86 |
| NEC-4.2 (witness) | +1.2e-3 | +1.1e-3 | 0.11 |

Across a 50 Ω load the load's C1 fault is inside the limit's own
uncertainty. hyb and split are both within 4e-5 of the limit at 768. The
feed's fault dominates, as before: one_off is 6.6e-4 high at 768.

The witnesses:

- **NEC-5** tracks razor2p to 0.004 Ω at every rung and converges at
  order 0.86.
- **NEC-4.2** stalls at +1.1e-3 between 243 and 729 segments. This is the
  fine-mesh drift its printouts show elsewhere.

### Reactive loads: no R limit

With the 2 µH or the trap, every R ladder walks at p ≈ 0.4–0.8, licensed
NEC-5 included. The load gap's own capacitance, which no gap-fed method
converges, sits in parallel with the load.

| load | R estimates (p) | spread |
|---|---|---|
| 2 µH | split 68.796 (0.44), bs1 68.787 (0.67), razor2p 68.786 (0.77), odd_on 68.794 (0.48), sinusoidal 68.804 (0.42) | ±0.011 |
| trap | split 68.172 (0.48), bs1 68.166 (0.70), razor2p 68.165 (0.78), odd_on 68.170 (0.52), sinusoidal 68.204 (0.20) | ±0.034 |

At 768 segments: one_off 68.7809, split 68.7786, hyb 68.7727, bs1 68.7680,
razor2p 68.7381 and NEC-5 68.7340 (2 µH). R cannot adjudicate the load's
fault here. What does show it is the admittance decomposition above: the
C1 load gap lacks a shunt capacitance that every C0 spelling has, and that
shrinks with refinement.

## Q2: TL and NT ports inside one wire

**The case.** The same dipole, with ports at 5/3 m and 25/3 m (segment
centres at odd M). Each network is one of:

- a 300 Ω line, 3 m long, between the two ports;
- an `NT` with Y11 = Y22 = −j4 mS and Y12 = +j2 mS.

**The algebra.** `common.port_z` closes the network on the short-circuit
admittance. It reproduces the deck route's number on both dialects, which
fixes the port orientation.

| network | M | feed fault (one_off − hyb) | port fault (hyb − split) |
|---|---|---|---|
| TL | 12 | +2.611−7.521j (3.0e-2) | −0.667−8.329j (3.1e-2) |
| TL | 192 | +0.295−0.832j (3.3e-3) | −0.080−0.978j (3.7e-3) |
| TL | 768 | +0.128−0.360j (1.4e-3) | −0.035−0.424j (1.6e-3) |
| NT | 12 | −7.608−11.243j (3.3e-2) | −5.390−41.507j (1.0e-1) |
| NT | 192 | −1.122−1.766j (5.0e-3) | −0.693−5.257j (1.3e-2) |
| NT | 768 | −0.498−0.787j (2.2e-3) | −0.306−2.313j (5.5e-3) |

Neither network gives R a limit. The estimates scatter at p = 0.1–0.7.
split and one_on drift down by ~0.008 Ω a halving even at 768 (TL R:
45.672 at 12, 45.619 at 768). bs1 and razor2p rise, then turn down. NEC-5
tracks razor2p (45.638 at 768). The port fault is the same shunt-capacitance
deficit, and both ports are already broken by `feed_break` on the deck path.
one_on equals split to 8e-11.

## Q3: radius steps, medium crossings, tapers

`topology.py` shows the solver each launcher route builds:

| deck | route | bs2 wires | C0 at the change? |
|---|---|---|---|
| two collinear GW, radii 1 and 2 mm | nec4 | 2, one junction | yes (a wire end) |
| the same | nec5 | 3 (also cut at the EX node) | yes |
| one GW crossing z = 0, GN 2 | nec4 | 2, junctioned in the plane | yes |
| NEC-4.2 `GH`, wire radius 1 → 2 mm | nec4 | 8 one-segment wires, 7 junctions | yes, at every vertex |
| `GH` of one radius | nec4 | 1 polyline (9 vertices) | C1 at the vertices (no step there) |
| `GC` continuation | nec2 / nec4 / nec5 | refused by name | — |
| `GW` with radius 0 (a taper) | nec4 | refused by name | — |

`BSplineSolver` takes one radius per wire, and wire loading per wire. A
partial-wire `LD 2/3/5` or `IS` is refused, and a change of material at a
degree-2 node ends the polyline (`_polylines`, step 3). So there is no
spelling, on any route or the direct API, that puts a radius or medium
change inside one bs2 wire.

## Q4: bends

**The case.** Invented shapes at 14 MHz, a = 0.5 mm, 10 m up: a 5 m centre
run with each end bent 90° down for 2.5 m (bent), or 45° down (vee). Each is
fed by a node gap at its centre, so the feed's own fault is the same in
every bs2 spelling. n is segments per 2.5 m piece.

- `junc`: four wires, a C0 junction at each bend.
- `poly`: two polylines, C1 across each bend. This is what the nec2/nec4
  front end builds from GW cards.

poly vs junc, |ΔZ|/|Z| at n = 3, 6, 12, 24, 48, 96 and 192:

| shape | poly vs junc |
|---|---|
| bent | 2.6e-6, 1.5e-8, 2.0e-9, 2.4e-10, 3.0e-11, 1.1e-11, 5.6e-11 |
| vee | 2.6e-6, 1.6e-9, 2.5e-10, 4.4e-11, 9.1e-12, 1.9e-11, 7.1e-11 |

At n = 12 the junction carries 4 more unknowns (54 against 50), and its
solved dI/ds either side of the corner differs by 1e-4 of the slope. The
solution does not use the freedom.

**vee.** The R limit is 54.428 ± 0.001 (bs1 54.4273, p = 1.47; razor2p
54.4291, p = 0.97).

| spelling | error at n = 48 | n = 96 | n = 192 | order |
|---|---|---|---|---|
| junc = poly | −4.3e-5 | −3.0e-5 | −4.2e-5 | — |
| bs1 | −1.8e-4 | −7.7e-5 | −3.8e-5 | 1.01 |
| razor2p | −8.4e-4 | −4.2e-4 | −2.1e-4 | 1.02 |
| sinusoidal | +1.2e-3 | +8.2e-4 | +5.7e-4 | 0.51 |
| NEC-5 (witness) | −8.9e-4 | −4.6e-4 | −2.6e-4 | 0.83 |
| NEC-4.2 (witness) | +1.3e-3 | +1.2e-3 | +1.0e-3 | 0.21 |

**bent** (Z ≈ 33.4 − j108, capacitive). No R ladder is in its asymptotic
regime: bs2 drifts down 0.002–0.003 Ω a halving, and bs1, razor2p and NEC-5
rise then turn down. So no limit is claimed. Spelling for spelling, poly and
junc agree to 1e-8 or better.

Bends need no break, and the C1 that the nec2/nec4 chaining imposes at a
GW-to-GW bend costs nothing measurable.

## Q5: `feed_break` across the corpora

**Census** (`corpus.py census`): every bs2 case of the NEC-5 golden corpus
and of the stable-path corpus, with `MOMWIRE_X_FEED_BREAK` unset and then 1.

- **NEC-5 dialect:** 60 cases, 0 move.
- **NEC-4.2 dialect:** 33 cases, 33 move.

Every moved printout is stamped `+feed_break uncertified on this platform`,
even on Rocketlake avx2. That is the drop-in route's reach rule, not a
fault.

**Ladder** (`corpus.py ladder`). Each moved deck is refined by 3, 9 and
(where it stays ≤ 3000 segments) 27, with every address moved to the middle
third of its segment, so no port moves.

- **Engines rendered:** bs2 off, bs2 on and sinusoidal at every rung, and
  licensed NEC-4.2 on the same decks.
- **NEC-5 twins:** each single-wire deck was rewritten in the NEC-5 dialect
  at 2, 4, 8 and 16 times its segments. A segment centre is a node there,
  so licensed NEC-5 and the momwire seam (the split spelling) see the same
  point.
- **This departs from the brief.** It asked for NEC-5 "at the same mesh":
  a NEC-5 node cannot sit on a segment centre, so 2× is the nearest mesh.
- **Which rungs count:** a rung enters the limit only while its shortest
  segment is ≥ 6 radii, so the halved segment stays ≥ 3.

The quantity is R. For the buried 0239 it is G, since gap-fed R has no
limit there (#2418). The last two columns are on − off as an admittance.

| deck | row | limit ± | off err | on err | NEC-4.2 err | on | ΔG/G | ΔB (mS) |
|---|---|---|---|---|---|---|---|---|
| 0233 0.5 m dipole, 13.9 MHz | 0 | 0.09283 ± 0.0004 | +1.5e-1 | +1.2e-2 | +2.0e-1 | toward | +4e-5 | +0.008 |
| m1 cardioid, current sources | 0 | 20.830 ± 0.005 | +6.0e-3 | −2.3e-3 | +9.7e-3 | toward | −7e-4 | +0.226 |
| m1 | 1 | 51.944 ± 0.024 | −5.6e-3 | −4.0e-3 | −6.4e-3 | toward | +2e-3 | +0.070 |
| m2 four-square, current sources | 0 | −1.525 ± 0.008 | −5.8e-2 | +3e-5 | −9.0e-2 | toward | +1e-1 | +1.152 |
| m2 | 1, 2 | 40.316 ± 0.047 | +9.6e-3 | −3.8e-3 | +1.5e-2 | toward | +3e-3 | +0.270 |
| p1 three-wire junction | 0 | 14.14 ± 0.10 | +2.6e-2 | −9.8e-3 | +6.4e-2 | toward | +2e-4 | +0.166 |
| p2 three frequencies | 2 | 95.70 ± 0.09 | −4.5e-2 | −1.8e-2 | −5.3e-2 | toward | +3e-5 | +0.167 |
| p3 RLC loads | 0 | 59.49 ± 0.12 | +2.3e-2 | −3.6e-3 | +3.7e-2 | toward | +9e-2 | +0.330 |
| p9 vertical over a buried wire | 0 | 30.77 ± 0.10 | +4.9e-1 | +1.4e-2 | +9.9e-1 | toward | −1e-3 | +0.037 |
| p16 / p31 vertical dipole, GN 3 | 0 | 21.781 ± 0.009 | +4.9e-2 | +2.8e-3 | +6.8e-2 | toward | −8e-7 | +0.023 |
| p29 the same, GN 1 | 0 | 19.936 ± 0.008 | +4.9e-2 | +2.8e-3 | +6.8e-2 | toward | +7e-7 | +0.023 |

That is 13 rows (m2 rows 1 and 2, and p16 and p31, are one line each). On
moves toward the limit on every one.

**No established limit (27 rows).**

- **The 0.5 m dipoles at 300 MHz:** 0223, 0224, 0225, 0227–0232, 0237,
  0238, p4, p5, p13, p15, p8 (2 rows) and p2 rows 0 and 1.
  - R still rises by ~0.4 Ω per tripling through 297 segments in every
    engine:
    bs2 off and on, sinusoidal, licensed NEC-4.2 (81.75, 82.99, 83.72,
    84.16), and licensed NEC-5's twin (81.13, 82.41, 83.12, 83.60 over
    22–176).
  - On sits highest at every rung (83.31, 83.77, 84.18, 84.56). Its whole
    effect is ΔB = +0.162 mS with ΔG/G = 2e-5.
  - Consistent with on converging sooner, but not adjudicable.
- **m2 row 3:** its estimates spread ±0.6.
- **rf8 crossing radials:** the shortest segment is 13 radii, so only the
  deck's own rung passes the 6-radii bar. Unfiltered, the 1/3/9 ladders
  extrapolate to 68.26 ± 0.22, against which on (−9.1e-2) is slightly
  nearer than off (−9.6e-2). Licensed NEC-4.2 walks the other way: 51.2,
  48.9, 46.3.
- **0234 and p6** (cardioid, L network): 1-segment phantom wires leave too
  few valid rungs. The drift is 1.3e-3.
- **p10 fat dipole:** segments of 1.5 radii. Every engine fails on
  refinement. Licensed NEC-4.2 reads 85.9+j3.0, then 20.6−j36.9 at 3×,
  then 0 at 9×.

**The three rows where on looks to move away.**

- **0235 four-square, TL.** The 1/3/9 ladders give 13.648 ± 0.004 (on
  13.652, p = 0.61; off 13.644, p = 0.33). That spread is above the bar
  (0.3 × |on − off| = 0.0035) and is not counted. At 27× (below the
  6-radii bar), off, on, sinusoidal and NEC-4.2 read 13.649, 13.656, 13.647
  and 13.644.
  - The ports are TL endpoints on segment 1 of grounded 6-segment
    verticals, so the halved segment touches the ground end.
  - This is the only deck where on − off is a NEGATIVE ΔB (−0.51 mS), with
    ΔG/G = −7e-3. Here the break acts on network ports whose far side is a
    line, not on a free feed.
  - Not #2418-type: the halved segment is 44 radii.
  - Verdict: unresolved, inside a 1e-3 band. A ladder that grades toward the
    grounded end would settle it.
- **p7, 20 m dipole over GN 2.** off is +4.8e-4 at 11 segments, on −1.6e-3.
  - At 27×, off, on and sinusoidal read 77.568, 77.553 and 77.566, so the
    limit is ~77.567. Only on's own extrapolation (77.571) passed the
    asymptotic test, which is why the row is not counted.
  - off is near at 11 segments by cancellation. Its C1-feed error is
    positive (+7.5e-3 on the 2407 doc's free-space dipole at 11 segments),
    and here it
    happens to offset the negative error that every C0 spelling shows. On
    converges monotonically from below.
  - On moves the deck's own answer 2e-3 away, an accident of off's two
    errors cancelling.
- **0239 dipole buried 1 m, GN 3: the known #2418 case.** In G, off is
  −5.3e-3 and on +4.7e-3 against 3.635 ± 0.075 mS (no limit at that
  spread).
  - On's ladder breaks down at 27×: 269.3+j34.9, 273.3+j11.6, 271.2−j25.9,
    207.3−j115.3. Its halved segment there is 1.7 radii in a slow medium.
  - off and sinusoidal converge in G.
  - This is the regime the feature's own summary says it does not help.

**How far on moves toward the limit.** On the 13 established rows the
median |error| at the deck's own mesh falls from 4.5e-2 (off) to 3.8e-3
(on). The ratio on/off runs from 0 (m2 row 0) to 0.71 (m1 row 1), median
0.16. Licensed NEC-4.2 at the same mesh sits on off's side, farther than
off on all 13 (median 6.4e-2). Licensed NEC-5 is close to razor2p wherever both were run (Q1,
Q2, Q4).

## Proposals (not built)

1. **Nothing to extend for loads and network ports on the deck route.**
   `feed_break` already breaks them, because they are `feeds`. Two things
   follow:
   - The registry summary ("C0 basis at the feed") undersells the feature:
     it breaks every point gap, loads and TL/NT endpoints included. The
     label and summary should say so before promotion.
   - The direct API has no separate load channel. A caller who adds a
     zero-volt feed for port algebra gets the same treatment.
2. **The executables builder** should carry the break to every zero-volt
   port, not only the excited one. Otherwise the exe and the Python routes
   differ by the load-port shunt (up to 1e-1 of Z on a coarse NT deck).
3. **The short-segment guard** (already proposed in
   `docs/2026-12-17-bs2-feed-break-2407.md`) is the one deck class here that
   on makes worse (0239 at 27×).
4. **A grounded-end port ladder** for 0235's shape (a port on segment 1 of
   a grounded vertical), graded toward the ground, to settle its 1e-3
   question.
5. **No break at bends.** The chaining's C1 at GW-to-GW bends is harmless.
   Radius and medium changes are already C0 everywhere.

## Reproduce

All probes run from this directory with momwire's venv.

    python ladder.py q1 out/q1.json      # Q1 Y matrices, 9 spellings
    python ladder.py q2 out/q2.json      # Q2
    python bends.py out/bends.json       # Q4
    python topology.py                   # Q3
    python mechanism.py                  # dI/ds at the gaps
    python decks.py DECKDIR              # Q1/Q2/Q4 witness decks
    ./run_oracle.sh DECKDIR OUTDIR       # on Haswell, licensed engines
    python corpus.py census out/census.json
    python corpus.py ladder out/census.json out/ladder.json out/ladder_decks
    python corpus.py nec5 out/census.json out/n5_decks
    python analyse.py out ORACLE q1|q2 [y|faults]
    python analyse_bends.py out ORACLE
    python analyse_corpus.py out ORACLE42 ORACLE5 out/n5_decks

`run_oracle.sh` runs each deck once, in a fresh directory, one thread:
`n5_*` decks on licensed NEC-5, `n42_*` on licensed NEC-4.2.
