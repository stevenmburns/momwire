# momwire#2256 lever 1: bs2's windowed assembly on the sse2 build

## What the audit's 16 % was

The audit profiled the `_sse2` executables. On that build
`assemble_Z_bspline_windowed_kernel<2>` never reached its lane kernel
(momwire#1290): the lanes were compiled only where `_lanes.h` had a vector
backend with exact fusion, so the baseline variant ran the per-entry
reference walk. The walk is one Z entry at a time: per (a, b) a serial
9-deep multiply-add chain for wA and 4 more for wPhi, each step reloading
its moments and polynomials, with the accumulators spilled
(`perf annotate`: the hot instructions are scalar `mulsd` / `addsd` on
`0x20(%rsp)`, spread evenly, no single stall). Memory and index arithmetic
were not the cost. The 3x3 window is not redundant work either: each
entry's products `poly(m,a,p) * poly(n,b,q)` are distinct, and any
factoring of the (p, q) sum (a row sum first, say) is a different summation
order, which the brief rules out.

The AVX2 build already runs the lanes; the issue's avx2 rows were measured
on them.

## The change

`_bspline_core.cpp` opts into the lane layer's unfused baseline backend
(`MW_LANES_BASELINE_UNFUSED`, the backend `_near_interface_core.cpp`
already uses): on a GCC/clang x86-64 build without FMA, the portable
backend at W = 4 with `fmadd` the unfused `a*b + c`. That is exactly what
`mw_fma::fma` is in that build, so the windowed lane kernel computes its
walk's operations in its walk's order, and `MW_WINDOWED_LANES_1290` turns on
for sse2. The off-edge lane kernels in the same TU stay on their walks under
that backend (their sse2 bits are not this change's). No other build
selects anything different: the opt-in requires `__GNUC__`, `__SSE2__` and
no `__FMA__`, so avx2, arm64 and MSVC compile what they did.

Turning the windowed lanes on also turns on, on sse2, everything gated by
`MW_WINDOWED_LANES_1290`: the weighted (ground image) twin, and the tiled
assembly from class values under `pair_reuse` (momwire#2166), which on sse2
used to gather the whole window and run the walk over it.

The lane-group width was tried at V = 2, 4, 8 vectors per quantity on the
sse2 build (only the grouping of entries moves, never an entry's
arithmetic): assembly samples 677 / 371 / 532 on `single-1in-f1`. V = 4,
the AVX2 value, is kept.

Python and C++ stay twins as in #2191 lever 1: the Python route calls the
same C++ assemblers, and the byte gates below cover it on both variants.

## Gates (Skylake, base origin/main ca6cbe3f, worktree `_base` with its own `make build`)

Decks: the 12 audit decks (`/tmp/audit3x`, invented), four invented ground
decks (the taper Yagi at 400 in over `GN 1` and over `GN 2 0 0 0 13 0.005`,
coarse and 1 in, 3 frequencies), and the 54 `tests/fixtures` decks of
`scripts/golden_printouts.py` `DECKS`: 70 decks.

| gate | sse2 | avx2 |
|---|---|---|
| Python route (`py_gate.py`: printout, every Z handed to the factor, run arrays) | 70/70 identical | 70/70 identical |
| bs2 executable (`exe_run.py`: printout, every `MW_EXE_ARRAYS` file) | 70/70 identical | 70/70 identical |
| bs2 executable, `MOMWIRE_X_PAIR_REUSE=1` (reuse moved the answer on 29 of the 70) | 70/70 identical | 70/70 identical |
| exe vs Python (`exe_gate.py cmp --skip-line2`), base and head | printouts 70/70 equal; arrays differ on 18, worst \|dZin\|/\|Zin\| 3.61e-13 | printouts 70/70 equal; arrays differ on 18, worst 2.9e-13 |

The Python gate first ran with `printout_compare`'s default basis, razor2p,
and passed while measuring nothing; `perf` on it showed `mw::razor::
assemble_t1` and no bs2 symbol. It now passes `basis="bs2"`, and `perf` on
the head sse2 Python route shows `assemble_Z_bspline_windowed_lanes<2, ...>`
(9 % of samples), the walk absent. Base runs with `windowed_lanes_1290`
False, head True (recorded per deck).

The exe-vs-Python report is identical line for line, base against head, on
both variants. Two fixture decks (`WA7ARK-OCF-LoadOnly`,
`WA7ARK-OCF-Load-Xfmr-TL`) are left out of the worst figure: their printouts
agree, but the arrays' Zin (v_applied[0] / i_source[0]) differs by 1.1 (sse2)
/ 1.9 (avx2) or is NaN, on base as on head -- what those arrays hold there,
not this change.

Unit gates on the sse2 variant (`MOMWIRE_FORCE_VARIANT=sse2`):
`test_windowed_lanes_1290.py`, `test_weighted_windowed_lanes.py`,
`test_bs2_fused_assembly_2166.py`, 65 passed. These compare lanes against
`reference=True` bit for bit, with a one-ulp negative control; on sse2 they
used to hold trivially (both spellings were the walk) and now compare two
loops.

## Timing (bs2 sse2 executable, 4 threads, reuse off, `MOMWIRE_TIMES=1`)

Paired and interleaved, 5 repeats, fill_ms median (`timing.sh`):

| deck | base | head | change |
|---|---|---|---|
| taper-1in-f15 | 7,449 | 6,961 | -6.5 % |
| single-1in-f15 | 6,412 | 5,975 | -6.8 % |
| taper-c-f15 | 551 | 549 | -0.4 % |

The coarse deck does not move: its moments fit the dense tensor, so it is
assembled by `assemble_Z_bspline_kernel`, which already had its own
(`ASM_LANES`) lanes on sse2.

With `MOMWIRE_X_PAIR_REUSE=1`, 3 repeats: taper-1in-f15 4,395 -> 3,221
(-27 %), taper-c-f15 670 -> 604 (-10 %): on sse2 the reuse fill now takes
the tiled route from class values.

`perf` (2 kHz, the executable's 4 threads), samples of the assembly symbol:

| deck | base (walk) | head (lanes) |
|---|---|---|
| single-1in-f1 | 736 | 371 |
| taper-1in-f1 | 703 | 447 |

## Seen in the profile, for other levers

- `libgomp` at 0x256c0 is 22 % of samples on `taper-c-f15` (coarse, 15
  frequencies) and 13-14 % on `taper-1in-f1`, base and head alike: workers
  spinning. The executable runs 4 threads whatever `OMP_NUM_THREADS` says
  (`times: threads=4` under `OMP_NUM_THREADS=1`), so the audit's "one
  thread" perf runs were four.
- `__sin_fma` + `__cos_fma` stay at ~25 % (lever 2), the moments kernel at
  ~24-28 %, kernel-mode time 7-9 % (lever 4).
- The off-edge lane kernels (`MW_OFFEDGE_LANES_1290`) are still walks on
  sse2. Whether the same unfused backend holds their bits is not checked
  here.

## Files

`build_exes.sh` (RelWithDebInfo bs2 executables), `py_gate.py` /
`py_gates.sh`, `exe_run.py` / `exe_gates.sh`, `cmp_gate.py`, `agree.sh`,
`timing.sh`. Results stayed on Skylake under `/tmp/audit3x/g2256`.
