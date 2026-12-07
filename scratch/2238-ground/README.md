# momwire#2238 step 3: the symmetry route over ground and buried

## 2026-12-07: Python drop-in, bs2 (and sinusoidal's mirror route)

Rocketlake (16 threads, 46 GB, runs pinned to 8), branch
`feat/sector-ground-2238s3` on `9f50b099`. Every deck is invented
(`decks.py`). Both switches (`_mirror_symmetry.MIRRORS`,
`_substructure.SUBSTRUCTURE`) stay "off" by default; every probe sets them
itself.

### What changed

`MIRROR_GROUNDS` and `SPLIT_GROUNDS` became the harmonic route's own list:
free, PEC, the reflection-coefficient ground and the Sommerfeld ground,
buried decks included (a buried deck's ground is "sommerfeld"). A ground
name outside the list (a solver family's terrain) is refused by name by both
readings; the mirror reading used to return None there and leave the
rotation reading's refusal, which did not name the ground.

Nothing else had to change. Why:

- **The ground's group.** A horizontal ground is carried onto itself by
  every rotation about a vertical axis (any axis, so the split's R may sit
  off the deck's centroid) and every reflection in a vertical plane. Those
  are the only elements `find_group` and the split's `_orbits_under` ever
  try. A deck whose only symmetry is a horizontal or tilted mirror has none
  of them and is refused (gate 2).
- **Per-orbit fill.** Both routes fill through
  `_compute_Z_operator(rows=..., compact=True)`, which over a ground already
  restricts every family to the requested rows: the direct and image
  windows, the Sommerfeld remainder's observer set, and on a buried deck
  both slices `t[R, :]`, `t[:, R]` of the cross family out of one table
  evaluation (#1029, #1109, #1131, #1132).
- **#2237's keyed cross family composes.** Under `pair_reuse` the route's
  restricted buried fill keys the cross family exactly as the dense fill
  does (same `distinct` / `evaluated` triple counts) and agrees with it.
- **The split's transpose read** (Z(R_t, T) = Z(T, R_t)^T) stands on the
  ground operator's reciprocity, which the fills keep to the bit: measured
  `transpose_spread` 1.3e-15 over ground, 5e-17 buried.

### Gate 1: against the dense solve (`probe_agree.py`)

`decks.measuring` at `fine = 0.5`, wavelength 50 m. Grounds: free (control),
PEC, reflection-coefficient ("image"), Sommerfeld with every wire in the air
("over"), Sommerfeld with the radials crossing into the soil ("buried").
Decks: the headed one (C2v), the feed line off one side and the far wire (G
trivial, split only). `mirror` is MIRRORS = "prefer", `split` is
SUBSTRUCTURE = "prefer". dZ = |dZ|/|Z| of compute_impedance, dI =
max|dI|/max|I|, dY and dX the same for compute_port_solution. The dense side
is rotational_symmetry=False with the route counters held across it.

| family | N | ground | variant | route | group | n | fill rows | dZ | dI | dY | dX |
|---|---|---|---|---|---|---|---|---|---|---|---|
| bs2 | 16 | free | head | mirror | C2v | 467 | 177 | 2.0e-13 | 1.1e-13 | 2.0e-13 | 1.1e-13 |
| bs2 | 16 | free | head | split | - | 467 | 107 | 1.9e-13 | 1.1e-13 | 1.9e-13 | 1.1e-13 |
| bs2 | 16 | pec | head | mirror | C2v | 467 | 177 | 2.1e-13 | 1.2e-13 | 2.1e-13 | 1.2e-13 |
| bs2 | 16 | pec | head | split | - | 467 | 107 | 2.2e-13 | 1.2e-13 | 2.2e-13 | 1.2e-13 |
| bs2 | 16 | pec | feed | split | - | 488 | 128 | 2.4e-13 | 1.3e-13 | 2.4e-13 | 1.3e-13 |
| bs2 | 16 | pec | far | split | - | 470 | 110 | 2.3e-13 | 1.3e-13 | 2.3e-13 | 1.3e-13 |
| bs2 | 16 | image | head | mirror | C2v | 467 | 177 | 2.1e-13 | 1.2e-13 | 2.1e-13 | 1.2e-13 |
| bs2 | 16 | image | head | split | - | 467 | 107 | 2.0e-13 | 1.1e-13 | 2.0e-13 | 1.1e-13 |
| bs2 | 16 | image | feed | split | - | 488 | 128 | 2.0e-13 | 1.1e-13 | 2.0e-13 | 1.1e-13 |
| bs2 | 16 | image | far | split | - | 470 | 110 | 2.2e-13 | 1.2e-13 | 2.2e-13 | 1.2e-13 |
| bs2 | 16 | over | head | mirror | C2v | 467 | 177 | 2.1e-13 | 1.2e-13 | 2.1e-13 | 1.2e-13 |
| bs2 | 16 | over | head | split | - | 467 | 107 | 2.0e-13 | 1.2e-13 | 2.0e-13 | 1.2e-13 |
| bs2 | 16 | over | feed | split | - | 488 | 128 | 2.1e-13 | 1.2e-13 | 2.1e-13 | 1.2e-13 |
| bs2 | 16 | over | far | split | - | 470 | 110 | 2.2e-13 | 1.2e-13 | 2.2e-13 | 1.2e-13 |
| bs2 | 16 | buried | head | mirror | C2v | 499 | 187 | 7.6e-12 | 3.5e-10 | 7.6e-12 | 3.5e-10 |
| bs2 | 16 | buried | head | split | - | 499 | 109 | 9.9e-13 | 5.6e-11 | 9.9e-13 | 5.6e-11 |
| bs2 | 16 | buried | feed | split | - | 520 | 130 | 1.4e-13 | 2.2e-11 | 1.4e-13 | 2.2e-11 |
| bs2 | 16 | buried | far | split | - | 502 | 112 | 5.8e-13 | 3.7e-11 | 5.8e-13 | 3.7e-11 |
| sin | 16 | image | head | mirror | C2v | 443 | 166 | 5.1e-13 | 2.0e-10 | 5.1e-13 | 2.0e-10 |
| sin | 16 | over | head | mirror | C2v | 443 | 166 | 3.4e-13 | 6.1e-11 | 3.4e-13 | 6.1e-11 |

N = 8 is in `agree.jsonl`. Worst over both N:

| | dZ | dI |
|---|---|---|
| bs2, every ground but buried | 2.4e-13 | 3.5e-13 |
| sinusoidal mirror route, image and over | 5.1e-13 | 2.0e-10 |
| bs2 buried, as shipped | 3.8e-11 | 5.9e-10 |
| bs2 buried, `MOMWIRE_CROSSING_FORCE_DENSE=1` (`agree_force_dense.jsonl`) | 4.1e-13 | 5.0e-13 |

All inside the sector route's bars (1e-9 Z, 1e-8 currents). At measuring
size (N = 32, fine = 1, `perf.jsonl`) the route's Z sits 2.6e-14 to 4.4e-14
from dense over Sommerfeld and 1.2e-12 to 1.2e-10 buried.

**The buried gap is the dense fill's, not the route's.**
`probe_equivariance.py` (`equivariance.txt`): over Sommerfeld the dense Z
commutes with every element of C2v to 2e-15 of max|Z|. Buried, the
above/below blocks break it at 1.05e-12 of max|Z| (9e-6 relative to the
entry), and merely listing the two head arms in the other order moves the
(buried radial, arm) blocks 9.3e-8. The crossing fill's far blocks go
through a 1e-7 ACA pass (`_crossing_fill._ACA_TOL`) whose pivots follow the
wire order. With the ACA off (`MOMWIRE_CROSSING_FORCE_DENSE=1`) the dense Z
commutes to 2e-16, relisting moves nothing, and the route meets dense at
4e-13. The mirror route reads the C2 image of the head through rows the
dense fill computed in another order, so it sees the floor most; the split
fills all of T's rows itself and sees less of it.

### Gate 2: adversarial (`probe_adversarial.py`, `adversarial.jsonl`)

N = 8, fine = 0.5, rotational_symmetry=True. `both` is both switches on
"fallback", what a user would get.

| ground | moved 1 mm | switch | outcome | vs dense of the moved deck | vs the symmetric Z | dense moved vs symmetric |
|---|---|---|---|---|---|---|
| over | radial 0 longer | mirror | served at Cs | 2.1e-13 | 1.9e-6 | 1.9e-6 |
| over | radial 0 longer | split | served, N = 2 | 2.1e-13 | 1.9e-6 | 1.9e-6 |
| over | radial 0 longer | both | served at Cs | 2.1e-13 | 1.9e-6 | 1.9e-6 |
| over | head arm off plane | mirror | refused | | | |
| over | head arm off plane | split | served, N = 8 (head in T) | 2.4e-13 | 2.9e-8 | 2.9e-8 |
| over | head arm off plane | both | served, N = 8 | 2.4e-13 | 2.9e-8 | 2.9e-8 |
| buried | radial 0 longer | mirror | served at Cs | 2.2e-14 | 3.9e-7 | 3.9e-7 |
| buried | radial 0 longer | split | served, N = 2 | 2.2e-11 | 3.9e-7 | 3.9e-7 |
| buried | radial 0 longer | both | served at Cs | 2.2e-14 | 3.9e-7 | 3.9e-7 |
| buried | head arm off plane | mirror | refused | | | |
| buried | head arm off plane | split | served, N = 8 | 5.0e-14 | 2.9e-8 | 2.9e-8 |
| buried | head arm off plane | both | served, N = 8 | 5.0e-14 | 2.9e-8 | 2.9e-8 |

No route ever returns the symmetric answer: whatever it serves is the moved
deck at its own smaller symmetry, 4 to 7 orders closer to that deck's dense
Z than to the symmetric one. A 1 mm move changes Z by only 3e-8 to 2e-6 on
these decks, so "differs from symmetric by more than 1e-6" is not a usable
bar here; the separation is.

Decks whose only symmetry is a mirror the ground does not share (three wires
from one node, symmetric in the horizontal plane through it; and the same
deck tilted 30 deg): refused with every switch, over Sommerfeld and in free
space ("no wire lies on a single vertical line", or the split's "R would
have fewer than 2 sectors"). The route never reads a non-vertical element.

### Gate 3: switches off are byte-identical (`probe_bytes.py`)

52 lines: the probe set above (every ground, three decks; refused with
rot=True, dense with rot=False) and the harmonic route's own radial screens
(buried, Sommerfeld, refl-coef, PEC, hat over radials; bs2 and sinusoidal).
sha256 of (z, coeffs) and (Y, X), or of the refusal text.

- `bytes_base_off.txt` (the `9f50b099` modules) and `bytes_branch_off.txt`:
  identical, all 52.
- `bytes_branch_fallback.txt`: every harmonic line identical to off; the only
  changes are the 18 probe-set rot=True refusals, which are now served.

### Gate 5: speed and memory (`probe_perf.py`, `run_perf.sh`, `perf.jsonl`)

Measuring size (fine = 1): radials 11 + 3 + 30 segments, 24-segment mast,
120-segment head; feed line 40 segments. Fresh process per solve, the modes
interleaved, three rounds, medians. Warm = a second solve of the same
solver; fill and factor from the fill report.

| ground | deck | N | mode | cold s | warm s | fill s | factor s | peak RSS MB | fill rows / n |
|---|---|---|---|---|---|---|---|---|---|
| over | head | 16 | dense | 0.29 | 0.20 | 0.19 | 0.010 | 256 | |
| over | head | 16 | mirror | 0.13 | 0.11 | 0.09 | 0.002 | 179 | 330 / 872 |
| over | head | 16 | split | 0.09 | 0.05 | 0.04 | 0.003 | 132 | 197 / 872 |
| over | head | 32 | dense | 0.69 | 0.60 | 0.56 | 0.030 | 443 | |
| over | head | 32 | mirror | 0.31 | 0.28 | 0.24 | 0.003 | 231 | 510 / 1592 |
| over | head | 32 | split | 0.15 | 0.10 | 0.08 | 0.006 | 173 | 197 / 1592 |
| over | feed | 32 | dense | 0.71 | 0.62 | 0.58 | 0.034 | 450 | |
| over | feed | 32 | split | 0.18 | 0.14 | 0.12 | 0.008 | 172 | 238 / 1633 |
| over | far | 32 | dense | 0.70 | 0.61 | 0.56 | 0.038 | 444 | |
| over | far | 32 | split | 0.15 | 0.11 | 0.09 | 0.007 | 175 | 200 / 1595 |
| buried | head | 16 | dense | 3.07 | 2.81 | 2.80 | 0.011 | 353 | |
| buried | head | 16 | mirror | 2.95 | 2.84 | 2.82 | 0.002 | 360 | 340 / 904 |
| buried | head | 16 | split | 2.81 | 2.69 | 2.68 | 0.004 | 369 | 199 / 904 |
| buried | head | 32 | dense | 7.23 | 6.89 | 6.83 | 0.052 | 504 | |
| buried | head | 32 | mirror | 7.05 | 6.79 | 6.76 | 0.004 | 474 | 528 / 1656 |
| buried | head | 32 | split | 6.63 | 6.37 | 6.35 | 0.007 | 474 | 199 / 1656 |
| buried | feed | 32 | dense | 10.37 | 10.06 | 9.99 | 0.056 | 741 | |
| buried | feed | 32 | split | 9.80 | 9.60 | 9.58 | 0.009 | 680 | 240 / 1697 |
| buried | far | 32 | dense | 8.98 | 8.57 | 8.51 | 0.053 | 675 | |
| buried | far | 32 | split | 8.44 | 8.12 | 8.11 | 0.007 | 710 | 202 / 1659 |

(N = 16 rows for feed and far are in `perf.jsonl`; same pattern.)

- **Over the ground the route pays as it does in free space.** At 32
  radials the split is 6x faster warm (0.10 against 0.60 s) and 2.6x
  smaller in peak RSS; the mirror route 2.1x and 1.9x.
- **Buried, it saves at most 7 %** (the mirror route at N = 16 is 1 %
  slower), and peak RSS moves by -9 % to +5 %. The fill is 99 % of the solve and almost
  all of it is the cross family's near-interface table design
  (`_near_interface.designed_tables`, `near_interface_six_columns`). Those
  tables are keyed on distinct (rho, z, z') triples, and the rows of one
  fundamental domain against every source meet every triple the whole
  matrix does: a cProfile of the dense, mirror and split solves at N = 16
  shows the same call counts there (2206 table calls, 1850 inserts, 219
  six-column kernels). The keying already exploits the full continuous
  rotation symmetry, so a deck group cannot reduce it further. The factor
  does drop 7 to 25x (0.052 to 0.004 s), and that is all there is to win.
  No C++ accelerator was added: the route's own Python (block assembly 8 ms,
  factors 3 to 13 ms) is not where the time goes.

**pair_reuse beside the route** (`run_reuse.sh`, `perf_reuse.jsonl`; over,
head, N = 32, all three with pair_reuse=True): dense 0.24 s warm, 287 MB;
split 0.11 s, 173 MB; mirror 0.28 s, 232 MB. Over an above-ground deck the
route's restricted fill declines the plan ("only part of the matrix was
filled, which reuse does not cover"), so the mirror route is SLOWER than
dense with reuse there, while the split still wins. Buried, the keyed cross
family runs on the route (gate in `tests/test_symmetry_ground_2238.py`).

### Not done, and why

- No C++ (see gate 5). No exe port (Steve, 12-05).
- The above-ground pair_reuse plan still declines a restricted fill. Making
  `plan.assemble` write a compact row set is C++ work in
  `_bspline_pair_reuse_core`; it would bring the mirror route under dense
  with reuse over ground. Not measured as a hotspot of the split.
- Sinusoidal's buried decks: its dense lane serves one crossing node per
  deck, so the measuring deck's 32 crossings are refused there with or
  without the route.
