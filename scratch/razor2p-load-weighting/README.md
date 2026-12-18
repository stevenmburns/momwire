# razor2p's per-length load weighting, every loading path, against licensed NEC-5

The fix of momwire#2416 (Steve, 2026-12-18: razor2p is NEC-5's twin in its
ANSWER AT EACH MESHING, not only in the limit). `scratch/razor2p-heavy-ld/`
found that razor2p weighted a distributed load by the razor-path integral of
the tent, (3h/8, h/8) per shared segment, and that the tents' Galerkin
overlap, (h/3, h/6), reproduces licensed NEC-5 on 80 decks. This directory
is the evidence for building it: the R' sweep before and after, and every
OTHER loading path razor2p has, checked against NEC-5 at the same mesh.

Invented decks only. Licensed NEC-5 is `nec5-ripplefix` on Haswell (sha256
4f27b568bb35890bbe08cf7c67ce0661e251353f0e596289e004ba8f567e255b), run by
`run_nec5.sh` (each deck copied to `m.nec` in a fresh directory,
`OMP_NUM_THREADS=1`, under a shared timing lock), a black box: decks in,
printouts out, numbers only. momwire: sh-15, origin/main 14f6ef43 (0.107.0)
for "before", the fix (`4c674537`) for "after", `make build`.

## Answer

1. **One stencil serves every loading path.** `RazorSolver._loading_stencil`
   (Python) and `Front::loading_stencil` (C++: the standalone executable, and
   the package's opt-in C++ route) are the only places the weights live. The
   junction tents, the grounded-end tent, the crossing tent and the buried
   fills all add the same stencil to their Z (`_load_in_place` for the three
   Python exits; `add_loading` / `ctx.add_at` in C++). No path has a
   weighting of its own, so changing the two numbers changes them all. The
   jacket's charge-side term (`_charge_stencil`) is centroid differencing of
   a piecewise-constant charge, which equals the Galerkin form already, and
   does not move.
2. **R' sweep (two-wire deck, n = 11..81, copper to 1e6 ohm/m):** worst gap
   to NEC-5 22.08 % before, 0.007 % after; copper 0.003 % both
   (`tables.md`).
3. **Junction (2- and 3-wire), buried rod, buried radials, crossing tent:**
   the new weights read NEC-5 (drive Z, or the loading increment on the soil
   decks, where the unloaded twin gap of 0.1-0.75 % cancels). Worst before /
   after: junction 3.58 % / 0.03 %, rod increment 9.74 % / 0.06 %, radials
   increment 4.88 % / 0.10 %, crossing increment 1.40 % / 0.02 %. The
   "mixed" control (Gram everywhere but the special tents) is worse than
   the Gram on every loaded junction and crossing deck, so the special tents
   need the Gram too, and get it.
4. **The grounded end is the exception, and it is not a weighting.** With
   the base segment unloaded (`gA`), the Gram reads NEC-5 to 0.000-0.003 %.
   With a load ON the base segment (`gB`, `gW`, `gnd_*`), no weighting does
   (2-27 % off), and the gap does not fall with the mesh. Licensed NEC-5's
   loaded monopole is not its own mirror dipole: `gM2` (the image dipole,
   two mirrored sources, `gM2_n_0` reading `gU_n_0` exactly) reads 2676.9 -
   j2552.0 at 11 segments where the monopole reads 2779.5 - j2567.6.
   razor2p's monopole IS the mirror dipole, to the printout, at 11 and 41
   segments: it keeps image theory there. An extra c*h on the grounded
   diagonal gets close at c = -1/4 (0.015-2.3 %) but nowhere reads NEC-5 to
   its rounding, so nothing was built; NEC-5's grounded-base convention is
   an open question (Steve's call), pinned by
   `tests/test_razor2p_load_weighting_2416.py`.
5. **A small junction residual remains.** The 3-wire tee at 1e5 ohm/m reads
   0.003 / 0.011 / 0.030 / 0.068 / 0.112 % off at 11 / 21 / 41 / 81 / 161
   segments (the 2-wire L: 0.003-0.034 %), against unloaded gaps of
   0.002-0.030 % that also grow with the mesh (h/a reaches 3 at 161). Ten
   times under the old weights' (0.30 % at 41); not explained here.
6. **Which weighting is closer to the converged answer (information only).**
   An Aitken limit from n = 21/41/81 of each weighting: the two limits agree
   to 0.16 % up to 3000 ohm/m and part by 1-5 % above (not in the asymptotic
   range: the study's ladder still falls at 321 segments). Up to 3000 ohm/m
   the two weightings are equally far from the limit (the old one closer by
   at most 0.2 points); from 1e4 ohm/m up the Gram is closer under either
   limit, by 0.7 to 76 points at 11 segments, 0.03 to 15 at 41.

## Files

- `paths_decks.py` writes `decks_paths/` (j2, j3, gnd, rod, rad, crs) and
  `decks_j81/`; `gnd_decks.py` writes `decks_gnd/`; `cu_decks.py` writes
  `decks_cu/` (the heavy-LD study's deck with `LD 5` copper).
- `outs_*/` are licensed NEC-5's printouts of each deck dir.
- `probe_ours.py <decks> <json>`: razor2p's drive Z through the NEC-5
  dialect's shell. `ours_before_*.json` were run on 14f6ef43,
  `ours_after_*.json` on the fix (the sweep decks are
  `../razor2p-heavy-ld/decks/`, NEC-5's answers its `nec5.json`, copied here
  as `nec5_sweep.json`).
- `seam.py`: the weights by an in-process seam, independent of the tree's;
  `scout3.py` (path / gram / mixed against NEC-5; `scout3_paths.json` and
  `.log` are its run on `decks_paths/` on 14f6ef43, whose unpatched stencil
  is the "before" of the path tables; `scout3_gnd.*` on `decks_gnd/`),
  `scout_gnd.py` (the grounded-diagonal hypotheses, `scout_gnd.log`).
- `evidence.py`, `paths_table.py`, `incr_table.py` write the tables in
  `tables.md`; `cmp.py` compares any json with an outs dir.
