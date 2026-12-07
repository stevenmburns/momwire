# B14: buried memory, momwire#1173 units U4 (#1130) and U5 (#1389)

Skylake (i7-6700K, 4c/8t, 46 GB), quiet (no Quartus; checked before and
during every timed run). Base: origin/main `144ceb31` (worktree `~/b14-base`
with its own `make build`). Head: this branch. 4 threads
(`OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=4`) for every measurement, 8 for the
byte gates. Decks are invented (`decks/`, and #2237's `exe_decks.py`).

Files: `peakmap.py` (process high-water attribution: every momwire call
bracketed by `VmHWM`; `--phase NAME` resets `VmHWM` at entry and reports the
phase's own peak; phase mode also resets `ru_maxrss`, so never read
`time -v` in it), `paired.sh` + `analyze.py` (base/head alternated, order
flipped each rep, `/usr/bin/time -v` max RSS), `cachecmp.sh` (column cache
0 vs 16 MiB), `pygate.sh` / `exegate_run.sh` / `nec42gate.sh` (byte gates),
`build_exes.sh` (the no-Python nec5-bs2 / nec42-bs2 exes, avx2 + sse2).

## 1. What sets the process peak (base)

| deck | n | peak set in | solve phase over entry |
|---|---|---|---|
| radial16 bs2 (692 seg) | 741 | `designed_tables` (near-interface memo), crossing fill | +6.0 MiB (Z 8.4 MiB) |
| radial36 bs2 (1,532 seg) | 1,641 | `_main_split`, crossing fill (+399 MB over fill entry) | +8.7 MiB (Z 41.1 MiB) |
| above16x330 bs2 (5,280 seg, Sommerfeld) | ~5,400 | `_accumulate_Z_image_chunked`, fill (762 MB) | +37.8 MB (Z ~466 MB) |
| above16x330 razor2p | ~5,560 | `lu_factor` (594 MB) | +39.2 MB (Z ~494 MB) |

**#1130 (dense path 2.0x Z) does not reproduce at this main**, buried or
above ground, bs2 or razor2p: the solve adds 0.08-0.8x Z over its entry,
never a second Z (`_fortran_in_place`, #1798; in-place getrf, #1184). On
buried decks the peak is the crossing fill, not the solve. The one N^2 term
left at the factor was scipy's `check_finite` bool (Z/16): U4 below.

## 2. Changes

- **U5 (#1389), `c9d0e958`.** `six_columns` runs the column cache's FIFO
  insert loop before the build (every miss a phantom of its planned bytes,
  survivors filled after), so the entries a call evicts are freed before
  their replacements are built. Before: old entries (<= budget) and fresh
  survivors (<= budget) were alive together.
- **U4 (#1130), `4d044cff`.** `_lapack.lu_factor` checks finiteness by
  slabs (2^20 elements) instead of `np.isfinite(Z).all()`.

Both are value-neutral: the cache's final state and counters are the same
queue walk, and the finiteness check computes only a verdict.

## 3. Byte gates (head vs base)

- Python (`exe_gate.py py`, printout + six arrays), 14 decks x avx2/sse2:
  **28/28 identical**, worst |dZin|/|Zin| 0.
- nec5-bs2 exe (`exe_gate.py run`), 14 decks x avx2/sse2: **28/28
  identical**, printout and arrays.
- nec42-bs2 exe, 14 decks x avx2/sse2: **28/28 identical** beyond the
  FILL/FACTOR/RUN TIME wall-clock lines.
- exe vs Python: printouts identical, arrays differ in the last bits on
  13/14 decks (worst 5.3e-14 avx2, 4.0e-14 sse2), **the same figures at base
  and head**: pre-existing, not this change.

## 4. Peak RSS and wall, paired (5 reps, medians; `results/paired.jsonl`)

RSS in MiB (`time -v` reports KiB); section 1's phase figures are MiB too.

| case | base MiB | head MiB | d MiB | base s | head s | head/base |
|---|---|---|---|---|---|---|
| py radial36 bs2 (1,532 seg) | 570.3 | 556.9 | -13.4 | 47.93 | 47.75 | 0.996 |
| py radial16 bs2 | 351.7 | 332.8 | -18.9 | 11.05 | 11.02 | 0.998 |
| py radial8 razor2p | 186.6 | 172.7 | -13.9 | 2.88 | 2.87 | 0.993 |
| py radial16 razor2p | 302.6 | 293.5 | -9.2 | 7.70 | 7.64 | 0.987 |
| py above16x330 razor2p | 593.9 | 588.5 | -5.4 | 9.51 | 9.59 | 1.011 |
| py above16x330 bs2 | 761.9 | 762.0 | 0.1 | 11.63 | 11.58 | 0.995 |
| exe nec5-bs2 radial36 | 362.7 | 359.5 | -3.2 | 20.45 | 20.48 | 1.001 |
| exe nec5-bs2 radial16 | 225.2 | 224.9 | -0.2 | 8.37 | 8.38 | 1.000 |
| py above16x560 razor2p (n ~ 9,000, 1 pair) | 1,701.4 | 1,656.1 | -45.3 | 31.27 | 31.23 | 0.999 |

Answers identical in every run of every case.

**What moved.**
- The column cache's cost (peak with 16 MiB minus peak with 0,
  `results/cachecmp_*.jsonl`): radial16 bs2 33.1 -> 14.2 MB, radial8 razor2p
  31.9 -> 15.1 MB, radial8 bs2 17.8 -> 17.6 MB (that deck never turned the
  cache over at its peak). From ~2x the budget to ~1x it.
- The factor (razor2p above16x330, `--phase`): `lu_factor_strict` +39.3 ->
  +32.4 MB over entry; `lu_factor` +26.2 -> +19.1 MB. getrf's own workspace
  now sets the factor's peak, so at n ~ 5,400 the process gain is 5 MB; the
  bool grows as n^2 and the gain with it (-45 MB at n ~ 9,000).
- The exe moves less (-3 MB): its peak is set elsewhere in the fill.

**Against the bound (512 MiB + 16 n^2 bytes):** radial36 bs2, n = 1,641,
Z 41.1 MiB, bound 553.1 MiB. Base: median 570.3, all 5 reps over (555-583).
Head: median 556.9, 3.8 MiB over, 2 of 5 reps under (544, 547; range
544-560). radial16 bs2 (bound 520.4 MiB) is well under either way. The rest of the buried peak is
the crossing fill's near-interface memo (`designed_tables` / `TripleTable`),
not the solve and not the column cache.

## 5. #1988

Superseded: #2149 (#2123, merged 2026-11-25) replaced the fixed 256 MB
plan + census budget with a per-engine allowance and a class cap, and its
record (`_razor_pair_reuse_core.h`) lists every #1971 benchmark deck as
served. Its acceptance ("served under the unchanged 256 MB budget") no longer
applies; the census tables are now counted, not bounded.

## 6. Suites (head, Skylake)

- Default lane, `pytest -n 8 tests/ -m "not slow and not memgate and not
  integration"`: 16,541 passed, 1,398 skipped, 4 xfailed; exit 0.
- `-m memgate`: 52 passed, 1 skipped (PyNEC not installed); exit 0.
- `tests/test_stable_path_tripwire.py`: 201 passed, 0 skipped; exit 0.
- `test_standalone_nopython.py`, nec5-bs2 exe (`MOMWIRE_STANDALONE_BASIS=bs2`):
  110 passed, 8 skipped (all razor2p-only); razor2p exe: 107 passed,
  11 skipped (all bs2-only).
- `test_standalone_nec42.py`, nec42-bs2 exe: 1,025 passed, 7 skipped (named
  "not served by this build" cases).
- `test_standalone_anchors_auto.py`, the four no-Python exes: 5 passed.

## 7. Review: two calls on one cache (bf247fb9)

c9d0e958 runs the insert loop before the build, so a call's phantoms sit in
the cache for the whole build, and a concurrent call on the same cache could
evict or sweep them. In the tree no cache is shared between concurrent calls:
each belongs to one fill (the Python `SheetPlan`'s, fresh per fill including
`for_another_fill`; a C++ `ni_eval::Memo`, a local or one `BlockEval`'s),
every caller drives it serially from one thread (no `six_columns` /
`designed_*` / `evaluate_fresh` call sits inside an OpenMP region; the
parallelism is inside `six_columns`), and the server solves one frame per
worker subprocess. But the binding releases the GIL and takes any cache:
`test_two_threads_sharing_one_cache_serve_exactly` failed 5/5 on c9d0e958
("a kept entry has no phantom to fill"). `six_columns` now holds a per-cache
call mutex from its lookups to its fill; the test passed 8/8.

Re-gated on bf247fb9 (exes rebuilt as `head2`): Python 28/28, nec5-bs2
28/28 and nec42-bs2 28/28 identical to base; default 16,542 passed / 1,398
skipped / 4 xfailed; memgate 52 / 1; tripwire 201 / 0; standalone 110/8,
107/11, 1,025/7, 5/0; all exit 0. Paired wall, head/base: radial8 razor2p
0.997, radial36 bs2 0.997 (3 reps), radial16 bs2 1.003 (7 reps; a 3-rep
run read 1.028). Box load 2.2-2.9 from another user during these (no
Quartus). `results/paired_lock*.jsonl`.
