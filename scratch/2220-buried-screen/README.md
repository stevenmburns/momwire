# momwire#2220: bs2 17 % off NEC-4.2 on d2. The cause is the uncut feed, not the buried screen

Study only. No `src/` change. Plan and amendments: `PLAN.md`, committed before
the runs each one governs. Every table: `results.md` (`python table.py`).

- momwire: `b6de0771` (origin/main, 0.108.0), fresh clone on haswell
  `~/hw-2220`, `make build` with `MOMWIRE_REQUIRE_ACCEL=1`.
- NEC-4.2: `~/stevenmburns/bench-nec42/exe/nec42`, sha256 `02c6fc87…`. This
  is the binary behind the committed #1653 printout, and `d2_base` reproduces
  that printout's Z exactly. It was run as a black box: deck in, printout
  out, a fresh directory per deck.
- Seam check: `run_mw.py`'s bs2 and sinusoidal lanes equal the shipped
  `momwire-nec42-bs2` / `-sinusoidal` launchers' printouts on d2, digit for
  digit (`d2_base`, the `launch:` rows). The M7 class wrapper is transparent:
  with the feed moved to where it already was, Z is bit-identical. Its
  `solver_feeds` field confirms the move reached the solver. A first attempt
  to move the feed through the model did NOT: the nec2 seam re-centres a feed
  in its segment. That instrument caught it, and the attempt was discarded.

## What d2 is

d2 is a 10 m vertical whose bottom end is open at z = 1 m. `EX 0 1 1` feeds
segment 1, so the source sits at the centre of the bottom segment, 0.333 m
from the open end. The deck adds 8 detached radials at −0.15 m in 13 / 5 mS/m
soil, at 7 MHz. A feed half a segment from an open end has a tiny admittance:
|Y| ≈ 1.0e-4 S, against ≈ 1e-2 S at a resonant feed. So anything that moves
the feed's susceptance by ~1e-5 S moves Z by ~15 %.

## Per-hypothesis table (|ΔZ/Z| against NEC-4.2 on the same deck)

| measurement (one thing varied) | bs2 (slot) | sinusoidal | reading |
|---|---|---|---|
| M0 d2 as filed | 1.70e-1 | 1.69e-3 | reproduces the issue |
| M2 screen removed, soil kept | 1.70e-1 | 1.69e-3 | screen irrelevant |
| M2 screen kept, soil removed (free space) | 1.70e-1 | 3.0e-5 | half-space kernel irrelevant |
| M2 vertical alone, free space | **1.70e-1** | 1.68e-3 | **(b), (c) refuted** |
| M2 soil 2 / 0.1 mS/m | 1.70e-1 | 1.69e-3 | — |
| reduced kernel instead of EK (bs2_rk) | 1.70e-1 | — | kernel irrelevant |
| M3 feed moved to the centre segment | 1.36e-2 | 9.4e-5 | the issue's "other decks" band |
| M1 bs2 `feed_model="segment"` | 9.7e-2 | — | M1 not confirmed (registered bar ≤ 2e-2) |
| bs2 `feed_smoothing_factor=1` | 7.5e-2 | — | a source knob moves it, but does not close it |
| (a) ladder at fixed feed, ×3 / ×5 / ×9 / ×15 | 3.9e-2 / 2.6e-2 / 1.5e-2 / 9.5e-3 | ≤ 1.2e-3 | all lanes converge together |
| (d)/(e) M7 bs2 uncut point gap ON a knot, N = 30, vs the cut gap at the same point (B) | 16 % below the cut | — | **(e) confirmed** |

Not one number depends on the screen, the soil or the kernel. The fed wire
is in the air, and it is the same vertical in free space with nothing else
present.

## Which engine converges where (B = Im Y, 1e-4 S; feed fixed 0.333 m from the open end; d2 environment)

| N (vertical) | NEC-4.2 | sinusoidal | bs2 slot (uncut, mid-cell) | bs2 uncut, on knot (M7) | bs2 CUT node gap (NEC-5 seam) | razor2p (knot) |
|---|---|---|---|---|---|---|
| 15 | 1.039 | 1.037 | 1.251 | — | 1.519 (M8: 1 + 14 split) | 1.423 (M8) |
| 30 | — | — | — | 1.285 | 1.524 | 1.427 |
| 45 | 1.349 | 1.347 | 1.403 | — | — | — |
| 60 | — | — | — | 1.366 | 1.537 | 1.470 |
| 75 | 1.414 | 1.412 | 1.451 | — | — | — |
| 90 | — | — | — | 1.416 | 1.542 | 1.489 |
| 135 | 1.463 | 1.461 | 1.485 | — | — | — |
| 150 | — | — | — | 1.457 | 1.548 | 1.507 |
| 225 | 1.492 | 1.490 | 1.506 | — | — | — |

The vertical alone in free space, at N = 405: NEC-4.2 1.506, sinusoidal 1.503,
bs2 slot 1.514. Every lane sits within 1 % of the free-space d2 numbers above.

- **The converged answer.** B ≈ 1.55e-4 S, Z ≈ 25 − j6460 Ω, within about
  1 %. Every lane approaches it from below. bs2-cut moves least: 1.6 % from
  N = 30 to 150. The drift that remains is ~1e-6 S per e-fold of N, the size
  of ωε0·a times a few. That is the infinitesimal gap's own fringe capacitance,
  which no thin-wire engine converges in. So this feed has no answer sharper
  than ~1 %.
- **Distance from the converged Z at the user's mesh (×1):**
  - bs2 cut (M8): 1.9 %
  - razor2p: 8.8 %
  - **bs2 slot: 23.7 %**
  - **NEC-4.2: 49 %**
  - sinusoidal: 49 %

  At ×15: NEC-4.2 3.7 %, bs2 slot 2.8 %.
- **So by Steve's rule, NEC-4.2 is the least converged engine on d2**, and the
  17 % is mostly NEC-4.2's own ×1 error. bs2 is the second-worst lane: its
  uncut feed is ~24 % short, and that IS a bs2 defect, though one in a
  different place from where the issue looked.
- The NEC-5 seam on d2 as filed (`.nec5.nec`, a knot feed at 0.667 m): bs2 is
  26.674 − j3714.4 against NEC-5's 28.115 − j3938.1, 5.7 % apart. Laddered
  (M6, B in 1e-4 S), bs2-cut reads 2.692 → 2.715 → 2.722 → 2.729 at ×1/3/5/9;
  razor2p, NEC-5's twin, reads 2.539 → 2.637 → 2.664 → 2.687, rising onto
  bs2. Through the NEC-5 seam bs2 is the converged lane, and the 5.7 % is
  NEC-5's ×1 error. This answers the issue's "prior art" bullet: the seam
  matters, because it cuts.

## Root cause

On the NEC-4.2 slot (and the nec2 portal), bs2 places a **point delta gap
inside an uncut C1 spline** (`feed_model="point"`, at the segment centre,
mid-cell). A delta gap forces a jump in dI/ds, the gap's charge pair, and a
C1 spline cannot carry that jump. The charge gets smeared over the
neighbouring cells, and the error converges like ~h^0.5:

- uncut gap minus cut gap at one point, M7 free space, B in 1e-4 S:
  0.239 / 0.172 / 0.126 / 0.090 at h = 0.333 / 0.167 / 0.111 / 0.067 m.

Moving the gap onto a knot does not help while the spline stays uncut (M7:
16 % below the cut at N = 30). Cutting it does: the NEC-5 seam already makes
bs2 C0 at an addressed node (`_CUT_SPELLING`), and on the same mesh that lane
sits within 2 % of the converged answer. Even at ×1, with the cut spelled as
a 1 + 14 split, the lane is within 1.9 %.

The magnitude is particular to d2. A feed 0.333 m from an open end has an
admittance ~100× smaller than a resonant feed's, so the same smear that is
1.4 % at the vertical's centre (M3) is 17–24 % here.

- **Real defect or slow convergence?** Both, precisely:
  - It is a real bs2 defect: the uncut gap. It converges, but slowly
    (~h^0.5), and it is present on every NEC-4.2-slot and nec2-portal bs2
    deck. It is usually small because most feeds have a large admittance.
  - It is NOT a buried defect. The issue's reference is also unconverged:
    NEC-4.2 is 49 % off the converged Z at ×1.

## Relation to #2360 and #2218

- **#2360 has the same cause, and this study answers its question 2.**
  - #2360 found an uncut knot delta gap 16 % off at ×1 and ~3 % at ×9, while
    the cut spelling was stable.
  - Here: 16 % below the cut at N = 30 and ~6 % at ×5, on a wire in free
    space.
  - So the slow convergence is the uncut gap's, not the buried medium's.
    Burial may scale it, since a shorter wavelength in the soil makes the
    gap region electrically larger, but it is not the mechanism.
  - #2360's question 1, "which routes still feed a buried bs2 wire with the
    knot gap?", should therefore drop "buried": every centre-addressed route
    feeds bs2 uncut.
- **#2218 is probably unrelated.** Its symptom is first-order convergence
  with a gap that halves per doubling, on a shallow grazing radial, and the
  quadrature or image terms are its open question. The uncut gap here
  converges more slowly (~h^0.5) and needs no ground at all. Not tested here.

## Proposal (follow-up issue text)

> **bs2 on centre-addressed decks (NEC-4.2 slot, nec2 portal): cut the spline
> at the feed.** The NEC-5 seam makes a bs2 wire C0 at every addressed node
> (`_CUT_SPELLING`) and feeds a node gap. The NEC-4.2 slot and nec2 portal
> instead place `feed_model="point"` mid-cell in an uncut C1 spline.
> momwire#2220's study (`scratch/2220-buried-screen/`) measures the uncut gap
> converging like ~h^0.5. It is 16 % below the cut gap at the same point on a
> 30-segment free-space wire, and 24 % off the converged Z on d2 (a feed half
> a segment from an open end), where the cut spelling at the same ×1 mesh is
> 1.9 % off.
>
> Proposed: for bs2 on the nec2/nec4 dialects, insert a knot of multiplicity
> d at each centre-named feed (and load) arclength. That splits the fed
> segment into two half-segments meeting at a node gap, which is the
> `_CUT_SPELLING` treatment moved to the centre. The deck's segment count and
> printout addressing do not change; only bs2's internal knot vector gains
> the cut.
>
> Gates:
> - (1) d2 and the vertical alone within 3 % of the converged Z at ×1;
> - (2) no deck in the existing NEC-4.2 golden or EZNEC NEC-4.2 suites moves
>   by more than their current tolerance without an explanation. Expect small
>   moves on every fed deck: this changes the answer everywhere, by about the
>   size of M3's 1.4 % at a centre feed. That makes it a stable-path change,
>   so it is Steve's call whether to ship it opt-in first, as a momwire
>   feature, or as the default;
> - (3) #2360's deck A, cut vs uncut, re-measured.
>
> Note that after the fix bs2 will agree LESS with NEC-4.2 on d2 (~45 % at
> ×1), because NEC-4.2 is the unconverged one there. The NEC-4.2 comparison
> tables should say so, rather than read it as a regression.
>
> Advisory, until then: a feed within about one segment of an open wire end
> makes Z source-model-dominated in every engine. An advisory naming that
> shape, and recommending ×3 or more refinement, would cover NEC-4.2's own
> ×1 error as well as bs2's.

The issue's own advisory question ("should the slot name sinusoidal for this
class?") has the answer **no**. sinusoidal agrees with NEC-4.2 because the two
share the same unconverged segment-gap answer: sinusoidal is 49 % off the
converged Z at ×1, which is worse than bs2.

## Not done / caveats

- No licensed NEC-5 run. razor2p was used as NEC-5's twin; on d2 as filed it
  matches the committed NEC-5 printout to 3e-5.
- The cut lane comes from the NEC-5 seam, so it differs from the slot in its
  dialect front end as well as in the cut. The free-space vertical has no
  ground, no loads and the same EK, and the reduced-kernel run shows the
  kernel moves Z by 1e-4. Still, a same-front-end cut, the proposal itself,
  remains to be built and measured.
- `sinusoidal@` lanes in M7 were discarded. sinusoidal snaps a feed to a
  segment centre, so the moved feed is not at the knot.
- `runs/` (decks, printouts, JSON) is left uncommitted on haswell
  `~/hw-2220/scratch/2220-buried-screen/runs/`. `decks.py` regenerates every
  deck byte for byte, apart from one comment line in `m8free_split`, which was
  regenerated.

## Reproduce

```
python decks.py runs
./run_nec42.sh runs/d2_* runs/m2_* runs/m3_* runs/m4*        # NEC-4.2, black box
./run_launch.sh nec42 bs2 runs/d2_base; ./run_launch.sh nec42 sinusoidal runs/d2_base   # seam check
./run_all.sh                                                 # M2-M4 momwire lanes + NEC-5 knot lanes
for d in runs/m7*; do python run_mw.py $d bs2 0.3333333333333333 >> $d/mw.jsonl; done
for d in runs/m6_j* runs/m6_d2_nec5 runs/m8*; do ./run_launch.sh nec5 bs2 $d; ./run_launch.sh nec5 razor2p $d; done
python table.py > results.md
```
(`m6_d2_nec5` is the committed fixture `d2_elev_screen.nec5.nec` with its
NE/NH cards dropped and `XQ` added.)

## Addendum 2026-12-19: the proposed cut already ships, as `feed_break` (#2407)

The proposal above already exists. momwire's opt-in feature `feed_break`
(momwire#2407; `bspline.py` `_feed_break_knots`, `_halved_wire_geometry`)
solves a point feed at a segment centre as two half-segments with a C0 break
between them. This is the cut, made on the slot's own front end, which the
caveat above said had not been measured. It was run here two ways:

- the shipped slot: `MOMWIRE_X_FEED_BREAK=1 momwire-nec42-bs2`
  (`runs/*/launch_bs2fb/`);
- `run_mw.py ... bs2fb` (the roster entry plus `feed_break=True`).

The two agree digit for digit on every deck.

It engaged on every run:

- no `FeedBreakDeclined`, and no warning other than the buried-wire EK
  advisory that d2 always carries;
- `_feed_break_acts()` is True;
- the knot inserted at arclength 0.333333 m is visible in the solved mesh:
  17 / 47 / 137 knots on the vertical for 15 / 45 / 135 segments, one more
  than the plain mesh;
- the broken knot index is 1 / 2 / 5, as the `feed_break` field in
  `runs/m4*/fb.jsonl` records;
- the printout's line 2 reads `+feed_break uncertified on this platform` (the
  feature's reach does not cover haswell).

|ΔZ/Z| against the converged Z of the main study (bs2-cut through the NEC-5
seam at N = 150: d2 24.909 − j6461.9, free space 10.491 − j6502.4; about
±1 %, from the residual gap-capacitance drift):

| deck | mesh | NEC-4.2 | bs2 slot (uncut) | bs2 + feed_break | bs2 cut (NEC-5 seam) |
|---|---|---|---|---|---|
| d2 as filed | ×1 | 49.0 % | 23.7 % | **1.58 %** | 1.89 % (1 + 14 split), 1.57 % at N = 30 |
| d2 | ×3 | 14.8 % | 10.3 % | **0.47 %** | 0.39 % at N = 90 |
| d2 | ×9 | 5.8 % | 4.2 % | **0.30 %** | (reference lane) |
| vertical alone, free space | ×1 | 49.3 % | 23.9 % | **1.58 %** | — |
| vertical alone | ×3 | 14.9 % | 10.4 % | **0.47 %** | — |
| vertical alone | ×9 | 5.8 % | 4.2 % | **0.31 %** | — |

The bs2 + feed_break Z values are:

- d2: 25.450 − j6564.0 / 25.037 − j6492.3 / 24.752 − j6442.2
- free space: 10.721 − j6605.3 / 10.546 − j6533.0 / 10.425 − j6482.4

How to read the table:

- With `feed_break`, the slot's bs2 is within 1.6 % of the converged Z at the
  deck's own mesh, against 23.7 % without it, and it tracks the cut NEC-5-seam
  lane. The reference is itself a cut-bs2 lane. The independent check is that
  NEC-4.2 and razor2p rise onto the same value from below, and bs2 +
  feed_break moves less than 2 % across ×1–×9 while the uncut lane moves 20 %.
- Against NEC-4.2, `feed_break` makes the slot's agreement WORSE: 31.8 % at
  ×1, 5.8 % at ×9 (`results.md`). That is NEC-4.2's unconverged answer, as
  the main study found.

**d2 is evidence for promoting `feed_break`.** It is a NEC-4.2-slot deck, with
no buried fed wire, where the flag takes bs2 from 24 % to 1.6 % off the
converged answer at the user's mesh. The same holds on the vertical in free
space, so the evidence does not depend on burial. The proposal reduces to
promoting `feed_break`, which is Steve's call. It also needs the caution
already stated: the NEC-4.2 comparison tables will read worse on decks like
this one, because NEC-4.2 is the unconverged engine.
