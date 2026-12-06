# bs2 fill: barrier waiting, measured per region (momwire#2256, lever (a))

The fresh profile on the issue put 24.6 % of bs2's samples in libgomp's
`pause` loop on `single-1in-f1` (Skylake, 4 threads) and asked for the
fill's parallel loops to be balanced without moving a bit. This note
measures the wait region by region, says what was changed and why it is
order-safe, and records the gates.

## Result in one paragraph

On an unloaded machine the fill's barrier wait is small: about 3 % of the
fill's thread time at one frequency, 7 to 12 % at fifteen. Most of it was two
statically scheduled tile loops in the windowed assembly; one handout per
tile removes nearly all of that wait. That is worth 0.5 % of total time at
reuse off and 1.9 % with pair_reuse on (fill: 0.6 % and 2.6 %). The Skylake
24.6 % does not reproduce. On Haswell the same deck shows 2.6 % libgomp.
The Skylake run took 1.4 s, where Haswell takes 0.69 s, and Skylake was
running other builds. Under load, and with Skylake's slow `pause`, idle
gaps show up as on-CPU spin. A spin share counts idle time; it is not the
wall time lost to imbalance.

## Method

`balance/ompshim.c` is an LD_PRELOAD shim over libgomp's `GOMP_parallel*`
entry points (the exes link libgomp dynamically). It wraps each outlined
region body, and for every region records the master's wall time, each
thread's time in the body, and its time inside the in-region barriers
(`GOMP_barrier`, `GOMP_loop_end`). Per region it reports:

- busy = body - in-region barrier;
- lost = threads × wall - busy: fork/join, the end-of-region wait and the
  in-region barrier waits.

`balance/sym.py` symbolises the regions (`addr2line` on the RelWithDebInfo
exe) and sums several runs. `balance/shimrun.sh` runs a deck at 4 threads
on cores 0-3.

The shim's own cost is small: fill under the shim is within 1 % of fill
without it.

## Regions before the change

Haswell i7-4770K (4 cores / 8 threads), quiet, sse2 RelWithDebInfo exe at
a26ecbe9, `MOMWIRE_THREADS=4`, cores 0-3. Wall and lost in ms. Line numbers
are `_bspline_core.cpp` at a26ecbe9 unless marked.

| region | schedule | single-1in-f1 (3 runs) | single-1in-f15 | taper-1in-f15 | taper-1in-f15, pair_reuse |
|---|---|---|---|---|---|
| main pair kernel, 1998 | dynamic, 4 | 451 / 0.7 | 6747 / 9 | 6002 / 30 | 1852 / 81 |
| windowed lanes assembly, 3205 | static, collapse(2) | 100 / **60** | 1350 / **640** | 1457 / **496** | – |
| tiled window (pair_reuse), 3703 | static, collapse(2) | – | – | – | 1280 / **546** (all at the in-region barrier) |
| `place()` scatter, `_bspline_fill_core.cpp:236` | static | – | – | 894 / **396** | 99 / 23 |
| kernel set-up loops (tier table 1257, tier counts 1471, need_j 1486, points 1518 / 1532) | static | 5 / 4 | 60 / 60 | 100 / 250 | 115 / 320, over 8,070 calls |
| swept reg moments, 313 | static | 12 / 1.5 | 186 / 22 | 120 / 8 | 59 / 27 |
| **all regions** | | **580 / 68** | **8455 / 752** | **8692 / 1179** | **3639 / 1064** |
| fill_ms | | 584 | 8556 | 8988 | 4259 |

The pair kernel, the largest region by far, is already dynamic and loses
almost nothing. The waiting sits in the two assembly loops, in `place()`,
and in the fork/join of small set-up loops. In the pair_reuse fill those
set-up loops run thousands of times: `reuse_values` calls the kernel once
per group.

**Under uneven load the static loops are the ones that suffer.** On
`single-1in-f1`, two `yes` were pinned to the hyperthread siblings of cores
0 and 1:

- the assembly lost 190 of 625 thread-ms (30 %, up from 15 %);
- the swept reg moments lost 34 of 113 (30 %, up from 3 %);
- the dynamic pair kernel still lost 0.8.

Four unpinned `yes` (even load) left libgomp at 2.9 % of samples while the
fill doubled.

## What changed (one commit)

`_bspline_core.cpp`:

1. **Windowed lanes assembly** (`MW_WINDOWED_LANES_PAR_FOR`, GCC branch):
   `collapse(2) schedule(static)` → `collapse(2) schedule(dynamic, 1)`.
   - A tile is about 0.1 ms of work.
   - Tile costs differ: staged lanes at a wire's end, rows whose support
     leaves the window, and a tile count that is not a multiple of the
     threads (a 52-row window of the 1,441-segment Yagi is 1 × 91 tiles).
2. **Tiled window** (`assemble_Z_bspline_windowed_tiles_lanes`, the
   pair_reuse assembly): `MW_OMP_FOR_COLLAPSE2` → `omp for collapse(2)
   schedule(dynamic, 1)`.

**Why both are order-safe.**

- Every Z entry (m, n) belongs to exactly one tile. `mi` and `ni` are lists
  of distinct bases, and `row_of` is checked one-to-one by
  `checked_row_of_1132`.
- The entry is summed inside its tile in the fixed (a, b, p, q) order and
  added to Z once.
- In the tiled window, a tile's J comes from `source` for that tile only.
- Which thread runs a tile, and when, cannot move a bit.
- No reduction crosses threads; the tiled window's `mine` is a tile count.

The MSVC branch of (1) is left as it was. MSVC parallelises only the
row-tile loop, which is unmeasured there; see "Own levers".

**Tried and not kept:**

- **Swept reg moments, `schedule(dynamic, 16)`.** On pair_reuse's small
  windows wall time rose from 59 to 80 ms and lost time from 27 to 110: too
  few chunks per call. A block is about 2 µs, so a single-block handout is
  too fine. Static stays; it loses 3 % unloaded.
- **`place()`, dynamic 64 KiB chunks.** Lost time fell from 398 to 177, but
  busy time rose from 3,164 to 4,997 and wall time from 895 to 1,298 ms.
  Interleaving rows between threads makes page first-touch worse. Reverted;
  first-touch is lever (b).
- **Running the small set-up loops serially (an `if()` threshold).** Not
  built. Their summed busy time (131 ms with pair_reuse) exceeds their
  summed wall time (114 ms), so running them serially gains nothing. The
  saving would have to come from merging them into the kernel's main
  region.

## Regions after the change

Same tool, head (71f1884e).

Haswell, quiet:

| region | single-1in-f1 | taper-1in-f15 | taper-1in-f15, pair_reuse |
|---|---|---|---|
| windowed lanes assembly | 100 / 60 → **87 / 4.4** | 1457 / 496 → **1345 / 68** | – |
| tiled window | – | – | 1280 / 546 → no longer among the largest waits (fill 4259 → 4165 ms, one run) |
| `place()` | – | 894 / 396 (unchanged) | |

Rocketlake i7-11700K (8 cores / 16 threads), cores 0-3,
`OPENBLAS_CORETYPE=Haswell`. RelWithDebInfo sse2 exes built there from
a26ecbe9 and from the same commit applied on top (19f3f111, same tree as
71f1884e). Base → head:

| | single-1in-f1 (3 runs) | taper-1in-f15, pair_reuse (2 runs) |
|---|---|---|
| windowed lanes assembly, wall / lost | 41.6 / 19.6 → 40.4 / 2.5 | – |
| tiled window, wall / lost | – | 714 / 313 → 659 / 4.5 |
| all regions, lost thread-ms | 23.2 → 5.9 | 540 → 240 |
| fill_ms | 282-290 → 280-282 | 2207, 2210 → 2168, 2174 |

What is left with pair_reuse on is fork/join and set-up in the 8,070 small
kernel calls (about 200 thread-ms), and a serial stretch outside any region
(see "Own levers").

## Timing

Rocketlake, Release sse2 exes of both engines, base and head built there.
`timing.sh`: 7 repetitions, each running base then head back to back,
engine by engine, deck by deck. `MOMWIRE_THREADS=4`, `taskset -c 0-3` (four
physical cores; their siblings idle), `OPENBLAS_CORETYPE=Haswell`,
`MOMWIRE_TIMES=1`. Load before the runs: idle (`top`); the 1-minute average
of 3.5 was the builds finishing. The delta is head minus base, per pair:
median, with [min, max] and the count of pairs where head was faster.

| engine | deck | reuse | fill base → head (ms) | Δfill per pair | head faster | total base → head | Δtotal per pair |
|---|---|---|---|---|---|---|---|
| bs2 | single-1in-f15 | off | 4226 → 4202 | −24 (−0.6 %) [−46, −6] | 7/7 | 4964 → 4934 | −25 (−0.5 %) [−42, −2] |
| bs2 | taper-1in-f15 | off | 4268 → 4255 | −12 (−0.3 %) [−35, +5] | 5/7 | 5038 → 5024 | −8 (−0.2 %) [−47, +1] |
| bs2 | taper-1in-f15 | on | 2208 → 2152 | **−57 (−2.6 %) [−66, −22]** | 7/7 | 2980 → 2930 | −56 (−1.9 %) [−74, −2] |
| bs2 | single-c-f15 | off | 266 → 266 | −0 [−4, +1] | 4/7 | 474 → 473 | +2 [−20, +25] |
| razor2p | single-1in-f15 | off | 2003 → 2003 | +8 [−3, +26] | 1/7 | 2716 → 2716 | −10 [−14, +23] |
| razor2p | taper-1in-f15 | off | 2079 → 2074 | −6 [−17, +7] | 5/7 | 2787 → 2788 | −8 [−33, +24] |
| razor2p | taper-1in-f15 | on | 597 → 599 | +2 [−5, +16] | 2/7 | 1310 → 1308 | +3 [−25, +9] |
| razor2p | single-c-f15 | off | 136 → 136 | −0 [−1, +2] | 4/7 | 332 → 336 | +1 [−26, +14] |

razor2p is the control. It does not run the changed loops, and its deltas
straddle zero within ±0.4 %.

bs2 / razor2p, median totals, base → head:

| deck | reuse | base | head |
|---|---|---|---|
| single-1in-f15 | off | 1.83 | 1.82 |
| taper-1in-f15 | off | 1.81 | 1.80 |
| taper-1in-f15 | on | 2.27 | 2.24 |
| single-c-f15 | off | 1.43 | 1.41 |

The perf waiting share before and after could not be taken on Rocketlake:
`perf_event_paranoid` is 4 there. The shim's lost-thread figures above are
the direct measure.

## Byte identity

`balance/bgate.py` and `balance/gates.sh`. Base runs from a worktree at
a26ecbe9 (`make build` for the Python route, cmake for the exes); head runs
from the branch. Each side writes its own directory. Every record names
its build:

- exe path and sha256;
- for the Python route, `momwire.__file__`, the accelerator module's path
  and its sha256.

`cmp` fails when the two sides share a build.

- **Decks (24).** The 12 audit decks (single / split / taper, 1 in / coarse,
  1 / 15 frequencies). An invented Sommerfeld deck, `somm-invv.nec`
  (inverted V, GN 2). An invented buried-radial deck,
  `buried-radials.nec` (four radials 0.1 m down, GE −1, GN 2). The 10
  decks `scratch/2237-triple-memo/exe_decks.py` writes.
- **Thread counts.** All 24 decks at 4 threads. At 1, 2 and 8 threads, the
  21 without the three `*-1in-f15` decks; the 1-frequency decks carry the
  same geometry.
- **Configurations.** {exe, Python route} × {sse2, avx2} × {1, 2, 4, 8
  threads} × {reuse off, on} = 32. **All 32: 0 decks differ.** That covers
  the printout bytes and every array the run writes (y, coeffs, v_applied,
  v_gap, i_port, i_source). For the Python route it also covers every Z
  handed to the factorisation: 110 Z at 4 threads, 65 at the others.
- **Each side ran what it was asked.**
  - Exe thread counts are read from the exe's own `cxx: threads N` line,
    and reuse was confirmed by `plans built 1` on all 8 base/head exes,
    at every thread count, reuse 0 and 1. Later records carry the count
    used beside the count asked.
  - Line 2 of a reuse-on printout reads `+pair_reuse`.
  - In the Python route, Z differs between reuse off and on on all 24
    decks.
- **Exe against Python agreement**, worst |ΔZin|/|Zin| over the 24 decks at
  4 threads, base = head and identical per deck:

  | | reuse off | reuse on |
  |---|---|---|
  | sse2 | 4.98e-13 | 2.06e-13 |
  | avx2 | 1.48e-13 | 1.76e-13 |

## Own levers (not done here)

- **The pair_reuse fill's serial stretch.** About 620 ms of a 4,259 ms fill
  (Haswell) is outside any parallel region, and about 350 of 2,170 on
  Rocketlake. It is in `reuse_values`, which calls `offedge` once per group,
  serially, thousands of times, each with its own set-up and its own small
  parallel regions. The groups are independent, so running them across
  threads would not move a bit. This is now the largest idle-thread item
  with reuse on.
- **MSVC's windowed assembly** parallelises only the row-tile loop. A
  window usually has one row tile, so on Windows it may run on one thread.
  Unmeasured.
- **`place()` first touch** (about 400 thread-ms lost on the taper deck):
  lever (b).
- **Re-profile on Skylake only when the box is quiet.** The 24.6 % came
  from a loaded box.

## Files

- `balance/ompshim.c`, `balance/sym.py`, `balance/shimrun.sh`: the region
  shim, its symboliser and its runner.
- `balance/bgate.py`, `balance/gates.sh`: the byte gates.
- `balance/timing.sh`, `balance/tstat.py`: paired timing and its
  statistics.
