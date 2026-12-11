# momwire#1251: razor2p sector routes on a hub listed from a radial

- `probe.py`: route vs dense on invented decks (buried-crossing and elevated
  radials, 4/16/32, with and without a two-arm head), mast listed first,
  middle and last, under rotational_symmetry and partial_rotational_symmetry.
  With `MAIN_SECTOR=<main's _razor_sector.py>` it also solves the mast-first
  decks through main's module and compares bits. Output: `probe.jsonl`
  (every case within 1.0e-10 on Z and coefficients; mast-first
  bit-identical to main, printout included).
- `timeit.py`, `quiet.sh`: copies of scratch/2323-razor-sym's harness.
  `r32.nec` / `r64.nec` are that study's decks; `r32L.nec` / `r64L.nec` the
  same with the mast's GW card moved last. `timing.jsonl`: 8 threads,
  median of 3, quiet box (load < 0.5 read inside `flock -x`):

  | deck | dense | route | speedup |
  |---|---|---|---|
  | r32L (mast last) | 0.299 s | 0.179 s | 1.67x |
  | r64L (mast last) | 1.423 s | 0.934 s | 1.52x |
  | r32 (mast first) | | 0.166 s | |
  | r64 (mast first) | | 0.748 s | |

- `fillprobe.py`: where the mast-last route's extra time goes. NOT a quiet
  measurement (load 5.6 at start), relative only: the route's fill holds the
  same 42 segments either way (the old reference wire is already sector
  0's), and the mast-last deck's DENSE fill is itself slower (1.36 s vs
  1.17 s), so the gap is the deck's own tent spelling, not the re-reference.
