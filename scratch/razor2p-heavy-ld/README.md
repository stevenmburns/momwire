# razor2p vs licensed NEC-5 on a heavy per-length load

Question: razor2p, the NEC-5 twin, reads 3744.3 Ohm of real part on a
`LD 3` of R' = 1e5 Ohm/m at 11 segments where licensed NEC-5 reads 3374.9
(11 %), while a copper `LD 5` matches to five figures. Convergence, or a
mismatch with its twin? (momwire#2416, PR #2420; the earlier bs2-vs-NEC-2
study is `scratch/2410-bs2-heavy-loads/`.)

Invented decks only: the two-wire deck of `tests/fixtures/ld_dialect_2416/`
(wire 1 a 0.5 m dipole, wire 2 a 0.52 m parasite 0.2 m beside it, radius
0.5 mm, 299.7925 MHz, free space, `GE 0,-1`, `EX 4` at the middle segment),
the load card on wire 1, n segments on each wire. Licensed NEC-5 is
`nec5-ripplefix` on Haswell (`run_nec5.sh`: each deck copied to `m.nec` in a
fresh directory, `OMP_NUM_THREADS=1`, under a shared timing lock), a black
box: decks in, printouts out, numbers only. momwire dev tree: sh-15 at
origin/main e2b8da4d (0.107.0), `make build`; no source file touched.

## Answer

1. **The gap is a function of x = R_seg / |Z_self(dl)| and of nothing else I
   varied**, the same measure that collapsed #2410's bs2 gap, and it
   vanishes with refinement only because x falls with n at fixed R'.
   razor2p over-reads NEC-5's real part, saturating near +22 % at x of 10
   and up (bs2 against NEC-2 saturates at 17 %). Unlike bs2, razor2p has no
   floor: up to x = 0.1 it is within about 0.2 % of NEC-5 at every n.
2. **razor2p's per-length load is tested on the razor-blade path, and that is
   the whole difference.** Replacing its two stencil numbers by the
   Galerkin overlap of the two tents reproduces licensed NEC-5 on all 80
   decks to 0.008 % (worst), 0.002 % (mean), the printout's own rounding. No
   other (A, B) does (scan below). It also reproduces an inductive and a mixed
   R + jwL load (0.005 % worst, against 10.4 % shipped).
3. **Mismatch worth fixing, by the twin's own standard; not a bug in the
   sense of a wrong discretisation.** The shipped weighting is a
   consistent second-order rule that converges to the same limit (gap
   falls about 3x per doubling of n), and its copper increment cannot tell the
   two apart (2 mOhm). But razor2p's job is to answer as NEC-5 does, the two
   differ by 10 % at 11 segments on the issue's deck, and one number fixes it.
   A fix moves razor2p answers on every loaded deck, so it is Steve's call;
   proposal below, nothing built.

## How a per-length R enters razor2p

`RazorSolver._loading_stencil` (`src/momwire/razor.py`, mirrored by
`Front::loading_stencil` in `_razor_front_core.cpp`):

    L[m, n] = integral over testing path P_m of Z_s(l) Lambda_n(l) dl,   Z = Z_free + L

Lambda_n is the tent (basis function) of knot n, P_m the razor path of row m,
the two half-segments adjacent to knot m. A pair (row wing, column wing)
contributes only on a segment both live on, of length h, with one of two
numbers: 3h/8 when the half-path and the tent's ramp rise at the same end,
h/8 when at opposite ends (`vals = where(same_end, 0.375, 0.125) * h`, times
sigma_row * sigma_col). On a uniform wire a row is (h/8, 3h/4, h/8) times R',
summing to R' h; per basis function: its two ramps, each integrated against
the knot-side half of the neighbouring paths, weight = Z_s of that segment.
The Galerkin overlap, the integral of Lambda_m Lambda_n over the segment, is
instead h/3 (same end) and h/6 (opposite): a row (h/6, 2h/3, h/6) R',
also summing to R' h. razor2p's own `wire_loss_power` already uses that
Gram (its comment: dissipated power is a physical integral), so the solver
today weights the impedance and the dissipated power by two different rules.

The two rows differ by (R' h / 24) (-1, 2, -1) = -(R' h^3 / 24) I'':
a second difference of the current, O(h^2) relative, which is why the gap
scales with R' h^2 (that is x, since |Z_self(dl)| grows as 1/h) and not with R'.

## Q1: sweep and collapse (razor2p against licensed NEC-5)

`probe1_ours.py` writes `decks/` (80 decks) and `ours.json`; `run_nec5.sh`
answers them on Haswell; `collect_nec5.py` builds `nec5.json`; `analyse.py`
prints `tables_part1.md` (the full 48-row sweep with bs2 beside it). The
sweep rows that matter, drive Z in Ohm and gap |dZ|/|Z|:

| n | R' (Ohm/m) | x | NEC-5 | razor2p | gap | gap in Re |
|---|---|---|---|---|---|---|
| 11 | 1e3 | 0.056 | 341.29-8.69j | 341.94-9.07j | 0.22 % | +0.19 % |
| 11 | 1e4 | 0.56 | 1011.1-878.8j | 1019.4-865.6j | 1.16 % | +0.82 % |
| 11 | 3e4 | 1.67 | 1616.4-1437.5j | 1673.0-1386.5j | 3.52 % | +3.50 % |
| 11 | 1e5 | 5.58 | 3374.9-2186.7j | 3744.3-1975.5j | 10.58 % | +10.95 % |
| 11 | 1e6 | 55.8 | 26381-2759.6j | 32218-2271.9j | 22.08 % | +22.13 % |
| 21 | 1e5 | 1.71 | 2637.1-2439.6j | 2743.4-2350.1j | 3.87 % | +4.03 % |
| 21 | 1e6 | 17.1 | 14330-4252.4j | 17172-3583.3j | 19.53 % | +19.83 % |
| 41 | 1e5 | 0.54 | 2272.3-2491.7j | 2301.4-2462.2j | 1.23 % | +1.28 % |
| 41 | 1e6 | 5.42 | 8729.3-5606.5j | 9779.5-5054.8j | 11.43 % | +12.03 % |
| 81 | 1e5 | 0.18 | 2041.6-2477.2j | 2049.6-2468.1j | 0.38 % | +0.39 % |
| 81 | 1e6 | 1.81 | 6305.9-6064.4j | 6614.2-5820.2j | 4.50 % | +4.89 % |

Copper-to-1e2 Ohm/m rows are at or under 0.1 % at every n (copper itself:
0.00 %). At fixed R' the gap does not collapse (R' 1e5: 10.6, 3.9, 1.2, 0.4 %
at n = 11, 21, 41, 81); at fixed x it does:

razor2p vs NEC-5, gap |dZ|/|Z|, R' chosen so x takes the row's value:

| x | n=11 | n=21 | n=41 | n=81 |
|---|---|---|---|---|
| 0.01 | 0.12 % | 0.06 % | 0.01 % | 0.01 % |
| 0.03 | 0.21 % | 0.04 % | 0.04 % | 0.05 % |
| 0.1 | 0.15 % | 0.17 % | 0.19 % | 0.19 % |
| 0.3 | 0.44 % | 0.64 % | 0.65 % | 0.66 % |
| 1 | 2.14 % | 2.25 % | 2.34 % | 2.44 % |
| 3 | 6.19 % | 6.66 % | 6.96 % | 7.31 % |
| 10 | 15.50 % | 16.15 % | 16.53 % | 16.95 % |
| 30 | 21.19 % | 21.38 % | 21.48 % | 21.58 % |

For comparison, #2410's bs2 against sinusoidal (NEC-2): 0.5-0.9 % at x =
0.003, 1.2-2.4 % at 0.03, 2.8-4.0 % at 0.1, 5.6-6.2 % at 0.3, 8-10 % at 1,
12-13 % at 3, 15-16 % at 10, 17 % at 30. The collapse is as good here (the
n-spread at one x is under 15 % of itself above x = 0.3, drifting up slowly
with n), the saturation is higher (22 % against 17 %) and the onset later
(razor2p is the twin on the bare dipole, bs2 is not). The sign: razor2p
over-reads Re by nearly the whole gap; the imaginary part under-reads.

**Does it vanish with refinement?** Yes, at fixed R' (`probe6_ladder.py`,
n to 321; the last two rows are past about 3 radii per segment, below the thin-wire
limit, and NEC-5 and ours part by 0.03-0.08 % there with either weighting):

| R' | n | NEC-5 | razor2p shipped | gap | Gram | gap |
|---|---|---|---|---|---|---|
| 1e5 | 11 | 3374.9-2186.7j | 3744.3-1975.5j | 10.581 % | 3374.9-2186.7j | 0.000 % |
| 1e5 | 21 | 2637.1-2439.6j | 2743.4-2350.1j | 3.868 % | 2637.0-2439.6j | 0.003 % |
| 1e5 | 41 | 2272.3-2491.7j | 2301.4-2462.2j | 1.229 % | 2272.3-2491.6j | 0.003 % |
| 1e5 | 81 | 2041.6-2477.2j | 2049.6-2468.1j | 0.377 % | 2041.6-2477.2j | 0.000 % |
| 1e5 | 161 | 1861.8-2441.0j | 1864.4-2438.2j | 0.124 % | 1862.1-2441.1j | 0.010 % |
| 1e5 | 321 | 1696.9-2391.4j | 1699.3-2391.1j | 0.082 % | 1698.7-2392.1j | 0.066 % |
| 1e4 | 11 | 1011.1-878.79j | 1019.4-865.58j | 1.165 % | 1011.1-878.77j | 0.001 % |
| 1e4 | 41 | 905.32-901.71j | 905.96-900.54j | 0.104 % | 905.30-901.69j | 0.002 % |
| 1e4 | 161 | 845.13-901.70j | 845.22-901.59j | 0.012 % | 845.18-901.69j | 0.004 % |

(The drive impedance itself keeps falling with n at fixed R', on NEC-5 too:
the #2410 finding that neither engine is converged on this deck. So the
shipped razor2p is not converging to something else; it is the same
sequence a factor of about 3 per doubling further from NEC-5's.)

## Q2: which weighting reproduces NEC-5 at 11 segments

All by `variants.py`, a scratch seam that replaces `_loading_stencil`'s two
numbers (A same end, B opposite end; shipped 3/8, 1/8) inside one process;
source untouched, Python route forced. `probe2_control.py` is its control:
unpatched (Python route), patch(3/8, 1/8) and, in `baseline.py`, the default
C++ route all give 3744.3-1975.5j (the fixture row), patch(0, 0) gives the unloaded dipole (79.596+63.765j).

One-parameter family A + B = 1/2 (a row sums to R' h), n = 11, R' >= 1e4
(5 decks), worst gap against NEC-5 (`probe3_fit.py`):

| B | A | worst gap |
|---|---|---|
| 0 (nodal lumped) | 0.5 | 72.15 % |
| 0.0750 | 0.425 | 44.21 % |
| 0.1250 (shipped) | 0.375 | 22.08 % |
| 1/6 (Galerkin overlap) | 1/3 | **0.01 %** |
| 0.2000 | 0.300 | 21.92 % |
| 0.2500 | 0.250 | 72.65 % |

Fine scan in both A and B (`probe4_gram.py`, worst gap, same 5 decks): the
minimum is at (1/3, 1/6) alone; (0.325, 0.16) gives 1.99 %, (0.34, 0.175)
1.39 %, every other cell above 2 %.

Named weightings over the whole 48-deck sweep: shipped worst 22.08 % (mean
2.41 %); nodal lumped worst 72.15 % (mean 8.51 %); **Galerkin overlap worst
0.0077 % (mean 0.0018 %)**. Over all 80 decks 0.0077 %; the 32 collapse decks
alone 0.0059 %. A lone wire (no parasite) at n = 11: NEC-5 3374.4-2186.9j,
Gram 3374.3-2186.9j.

R + jwL (`probe5_rl.py`, `LD 2`, decks in `decks_rl/`), shipped / Gram gap to NEC-5:

| deck | card | NEC-5 | shipped | Gram |
|---|---|---|---|---|
| ind_heavy_11 | R 0, L 2e-6 | 3654.8+5777.5j | 10.40 % | 0.003 % |
| ind_heavy_21 | same | 2813.5+5277.8j | 2.08 % | 0.003 % |
| rl_heavy_11 | R 3e4, L 1e-6 | 1653.6-1384.9j | 3.57 % | 0.005 % |
| rl_heavy_21 | same | 1476.5-1440.3j | 1.13 % | 0.005 % |
| cu_like_11 | R 1.438, L 7.63e-10 | 80.043+64.127j | 0.000 % | 0.003 % |
| l_only_small_11 | L 1e-8 | 80.152+69.061j | 0.016 % | 0.003 % |

Copper (`LD 5`, 5.8e7) is the control that cannot tell them apart: at n = 11
NEC-5 80.043+64.127j, shipped 80.044+64.127j, Gram 80.043+64.125j (imag 2 mOhm
lower; the module's own note measured the same 0.002 Ohm for a different
choice and called it below the printed resolution). That is why the copper
agreement said nothing about the heavy case: the two stencils differ by
R' h^3 I''/24, which at 2 Ohm/m is invisible and at 1e5 Ohm/m is 10 %.

## Q3 and the proposal (Steve's call; nothing built)

The shipped weighting is defensible on its own terms: it is the loaded
surface condition E_tan = Z_s I tested on the same razor path as the field
rows, exact for a constant current, symmetric, second-order. It converges to
the same limit as NEC-5's sequence. It is nevertheless a mismatch with the
twin: on loaded wires the twin's answers sit R' h^2-proportionally off, 10 %
at the issue's deck, up to 22 %, where NEC-5 and the Gram variant agree to
the printout's rounding on 80 decks and two load kinds.

Proposal, if you want it: for razor2p (the twin) only, change the two
numbers in `_loading_stencil` and its C++ twin `Front::loading_stencil`
from (3/8, 1/8) to (1/3, 1/6), keeping `razor` (the non-twin basis)
as it is, or both, your choice. What it moves, and what I did not test:

- every loaded razor2p answer: heavy `LD 2/3` by up to 22 %; `LD 5` copper
  by about 2 mOhm (0.003 %), so goldens carrying loading and the razor
  loading tests (`tests/test_razor_loading.py`, written against 3h/8, h/8)
  move or need new anchors;
- not tested here: junction tents (the sigma signs), grounded-end tents, the
  crossing and buried fills (which have their own loading code, not read
  here) against NEC-5, and
  anything but wire 1 loaded. A deck with a heavy load across a junction
  should be run against NEC-5 before the change is trusted;
- the lumped-load delta (one diagonal entry) is not a stencil entry and does
  not move;
- a change of answer on every loaded razor2p deck, wherever razor2p is a
  default, is Steve's decision.

I would not touch bs2 (neither engine's basis; #2410 is its own thing).

## Files

`common.py` (deck, drive-row reader, shell runner), `probe1_ours.py`,
`run_nec5.sh`, `collect_nec5.py`, `analyse.py`, `baseline.py` (control
against the fixture rows), `variants.py` + `probe2_control.py` (seam and
its control), `probe3_fit.py`, `probe4_gram.py`, `probe5_rl.py`,
`probe6_ladder.py`; raw answers `ours.json`, `nec5.json`, `*.log`,
`tables_part1.md`; decks `decks/`, `decks_rl/`, `decks_ladder/`; licensed
NEC-5 printouts `nec5_outs/`, `nec5_outs_rl/`, `nec5_outs_ladder/`.
Run order: probe1_ours.py, run_nec5.sh on Haswell, collect_nec5.py,
analyse.py, then probes 2-6.
