# bs2's first-touch page faults (momwire#2256, item 4)

Rocketlake (i7-11700K), 2026-12-06. Base `a26ecbe9` (origin/main, levers 1
and 2 merged), head `6e33aeb7` (two commits: `f4e7180a` the recycling host, `6e33aeb7`
the chunked fill's unzeroed handout). Decks: the invented audit Yagis of
#2256 (`taper-*`, `split-*`, `single-*`; `-c` 373 segments, `-1in` about 1,440;
`-f1` / `-f15` frequencies), copied from `skylake:/tmp/audit3x`.

## Where the kernel time went

`perf` cannot run on this box (`kernel.perf_event_paranoid = 4`, no sudo),
so neither `perf record -e page-faults` nor `perf stat` was available. The
faults were attributed with an instrumented COPY of the tree
(`first-touch/inst.py`): `getrusage(RUSAGE_SELF)` deltas (minor faults,
system and user CPU of the whole process, every thread) around each stage of
the bs2 executable's solve. Release sse2 exe, `MOMWIRE_THREADS=4`, while
another builder loaded the box (the shares are the point, not the walls):

`single-1in-f15` (the chunked route: 9 N^2 16 B = 298 MB > the 256 MB
tensor budget, so two chunks a frequency, 268 MB and 30 MB):

| scope | wall ms | sys ms | user ms | minor faults |
|---|---|---|---|---|
| whole fill (`bspline_solve_front` to the factor) | 5,686 | 2,754 | 19,263 | 10,887 |
| chunk kernel calls (`offedge`, the J chunk's first touch) | 4,067 | **2,708** | 13,512 | 9,464 |
| chunk assembly (`assemble_Z_bspline_windowed`) | 965 | 3 | 3,373 | 95 |
| Z's allocation (`std::vector`, zero-filled) | 61 | 30 | 31 | 240 |
| factor (`solve_ports`) | 1,045 | 10 | 4,026 | 2,765 |
| process (`/usr/bin/time`) | 6,780 | 2,770 | 23,330 | 17,669 |

`single-1in-f1`: chunk kernel calls 142 of the process's 150 ms of system
time. `single-c-f15` (the tensor route, a 20 MB J): 62 ms of system time in
`build_J_blocks` against 1.1 s of user time there, 0.07 s for the process.

So it is one allocation: the kernel's own output, the (3, 3, rows, N) moment
block of each chunk, which the default host (`_mw_nd.h`) takes afresh every
chunk of every frequency. It is above glibc's mmap ceiling, so each one is a
new mapping, and the kernel faults its pages in on the first write. Two
details make each fault expensive here:

- The default host asks for transparent huge pages (`madvise(MADV_HUGEPAGE)`
  from 4 MiB), so a fault zeroes 2 MiB: 9,464 faults for 15 x 298 MB.
- `defrag` is `madvise` on this box, so a huge-page fault may compact memory
  first. With 37 GB of page cache and 3.8 GB free, that is about 0.29 ms of
  system time per fault, 2.7 s over the 15 frequencies: 14 % of the fill's
  CPU, spread over the four threads (the kernel writes J in parallel).

The page faults are NOT in OpenBLAS or the factor (10 ms of system time
over 15 factorizations), and not in Z (30 ms). The tensor-route decks hardly
fault at all: their 20 MB J is below glibc's 32 MiB dynamic mmap ceiling, so
from the second frequency glibc serves it from its heap, already resident.

## The change

`RecyclingHost` (`src/momwire/_mw_nd_recycle.h`), an `mw::nd::Host` that
`BSplinePrintoutEngine::solve` installs when no host is installed (the
standalone executable). It keeps ONE released block, the largest above
32 MiB, and hands it to the next request above 4 MiB that fits:

- Frequency f + 1's 268 MB chunk gets frequency f's pages, already faulted
  in, and so does each frequency's 30 MB second chunk (it takes the kept
  block too, rather than glibc's heap). The poison gate below counts it: 29
  handouts on a 15-frequency 1-inch deck (14 x 2 + the first frequency's
  second chunk), 1 on a 1-frequency one.
- A request that does not fit drops the kept block BEFORE it allocates.
- Under a binding's host (numpy's, which Python must see and drop) nothing
  changes. No Python route reaches `BSplinePrintoutEngine` anyway: only the
  executable does.

**Zeroing.** A fresh mapping reads as zeros; a reused block would read the
previous array's values. By default the host zeroes a reused block (a
parallel memset) so it reads exactly what the fresh mapping read, whatever
the consumer does. That memset measured 2.2-2.8 % of the fill (paired, the
head with and without it, 5 runs, `single-1in-f15` -107 ms, `taper-1in-f15`
-89 ms), a third of the gain. So the second commit adds `nd::WrittenWhole`,
a thread-local scope inside which a reused block is handed out unzeroed,
and opens it around ONE call: `compute_Z_chunked`'s off-edge chunk. No
zero-fill is dropped anywhere (the base never zeroed these blocks: the
kernel only happened to get fresh pages). The coverage, path by path:

- **No split** (`single-*`, `split-*`): the block is the kernel's own
  output. Every entry `offedge_leaf` calls (plain, tiered, EK, EK tiered)
  is `seg_seg_full_moments_bspline_kernel_impl`, whose only host array is
  `J`, and it assigns all (d+1)^2 moments of every pair (i, j) exactly once
  with `=`: either `pair_walk`, or one lane group. The lane path's first
  pass visits every column group (ceil(N_j / LN) of them) of every row; a
  group either runs whole as `lane_group`, or each of its pairs is walked
  (odd tier) or listed (even tier); the listed pairs go out once each, LN
  at a time (`lane_group`, `lane_group_mixed`) and the rest walked. The
  reference path walks every (i, j). No `+=` touches `J` in the impl.
- **Split** (`taper-*`: radius runs, source-radius runs; any deck: the phase
  split): the block is `split_dst`'s, which is `Block(n, false)`, unfilled
  on every host already; #2260 argued its cover (the runs partition the
  rows / columns, the phase split visits all four ok/no products). Each
  leaf is a kernel output as above, scattered whole by `place`.
- Nothing else in the call allocates a host array (the `Segs`, `EK` and
  `Dst` maps are `std::vector`s). The pair-reuse plan path, `build_J_blocks`
  (the tensor route), the image, Sommerfeld and buried fills stay outside
  the scope and keep the zeroing.

The coverage is also gated: a COPY of the head with the unzeroed handout
filled with `0xFF` bytes instead (every double a NaN; `first-touch/
poison.py`), run over all 24 decks against the base. Any element read
before it is written would carry a NaN into Z and the printout.

The two thresholds were measured, not chosen (zeroing on, 15 frequencies,
4 threads, one run each, under the other builder's load):

| variant | single-c-f15 peak RSS | single-1in-f15 peak RSS | single-1in-f15 sys |
|---|---|---|---|
| base | 46.6 MB | 329.7 MB | 2.2-2.5 s |
| keep and take from 4 MiB | 50.7 MB (+9 %) | 329.5 MB | 0.17 s |
| keep and take above 32 MiB only | 46.8 MB | 360.7 MB (+9 %) | 0.44 s |
| keep above 32 MiB, take from 4 MiB (head) | 45.9 MB | 329.5 MB | 0.14 s |

Keeping a 20 MB block that glibc would have recycled takes its memory from
the heap's other users (the coarse deck's peak rose). Not letting the 30 MB
second chunk take the kept block put it on glibc's heap, resident beside the
kept one.

## Gates

Decks (24): the 12 audit decks; `ground-taper-c-f3` (the invented
Sommerfeld deck of #2260: `taper-c` 400 in over GN 2, 3 frequencies);
`buried-gp-f3` (invented here: a ground plane whose two radials end below
the interface, GN 2, 3 frequencies; `first-touch/buried-gp-f3.nec`); and
the 10 decks `scratch/2237-triple-memo/exe_decks.py` writes. Pair reuse
off and on (`MOMWIRE_X_PAIR_REUSE=1`, the gate's mode). Base and head
results in separate trees (`gate/base`, `gate/head`); each run recorded the
sha256 of the exe it ran, and the Python runs the `momwire` and
accelerator paths they imported (the base tree's `.so` for base, the clone's
for head).

| gate | configurations | result |
|---|---|---|
| bs2 exe, base vs head: the printout and its six arrays (y, coeffs, v_applied, v_gap, i_port, i_source), bytes | sse2, avx2 x `MOMWIRE_THREADS` 1, 4, 8 x reuse off, on: 12 x 24 = 288 runs | 0 differ, \|dZin\|/\|Zin\| 0 |
| Z, base vs head: an FNV-1a hash of each solve's Z where `bspline_solve_front` hands it to the factor (`first-touch/zpatch.py`, the same patch in a base and a head copy) | sse2, avx2 x reuse off, on, 4 threads: 4 x 112 solves | 448 / 448 identical |
| poison (unzeroed handouts filled with NaN), vs base | sse2, avx2 x reuse off, on, 4 threads, 24 decks | 0 differ; 90 poisoned handouts (12.7 GB) per variant with reuse off, 0 with reuse on |
| Python route (`printout_compare.python_printout`, printout + arrays), base vs head | sse2, avx2 accelerators x reuse off, on, 4 threads: 96 runs | 0 differ |
| exe vs Python | sse2, avx2 x off, on, 4 threads | worst \|dZin\|/\|Zin\| 4.98e-13 / 2.06e-13 (sse2 off / on), 1.48e-13 / 1.76e-13 (avx2): base and head the same, deck by deck, since both sides are bit-identical |
| threads | each side, 1 and 8 against 4 | printouts identical; the arrays vary in base already (up to 9.45e-13, after the fill), and identically in head |

Every exe and Z gate ran on both head commits (`f4e7180a` zeroing every
reuse, `6e33aeb7` with the unzeroed chunk); the table is `6e33aeb7`'s, and
`f4e7180a`'s rows read the same. The Z gate ran at 4 threads only; the
1/4/8-thread identity is the printouts'.

Full suites on `6e33aeb7`, Python 3.12, `-n 4`, `taskset -c 0-3`, each to
its own log, exit status read apart: default 16,203 passed, 1,391 skipped,
4 xfailed; `-m integration` 3,949 passed, 1 skipped, 2 xfailed; `-m slow`
980 passed, 44 skipped. All exit 0.

## Timing

Paired and interleaved (the order alternates each run), Release sse2 exes
built from source (OpenBLAS `~/danprof-ob`), `MOMWIRE_THREADS=4`,
`taskset -c 0-5`, `MOMWIRE_TIMES=1`, 5 runs, medians; faults and RSS from
`/usr/bin/time` (`perf stat` is unavailable here, see above). Box quiet.

| deck | reuse | fill ms base / head | paired Δ fill (min..max) | total ms base / head | sys s base / head | minor faults base / head | peak RSS MB base / head |
|---|---|---|---|---|---|---|---|
| single-1in-f15 | off | 4,174 / 3,802 (**-8.9 %**) | -369 (-385..-360) | 4,890 / 4,529 (-7.4 %) | 1.61 / 0.13 | 17,327 / 9,273 | 329.2 / 329.5 (+0.1 %) |
| taper-1in-f15 | off | 4,231 / 4,103 (-3.0 %) | -121 (-152..-106) | 4,983 / 4,866 (-2.3 %) | 1.19 / 0.70 | 18,501 / 16,308 | 345.6 / 349.8 (+1.2 %) |
| taper-1in-f15 | on | 2,184 / 2,188 (+0.2 %) | +5 (-3..+10) | 2,944 / 2,944 | 0.15 / 0.16 | 23,123 / 23,076 | 218.0 / 218.2 (+0.1 %) |
| single-c-f15 | off | 265.2 / 267.2 (+0.8 %) | +2.2 (+1.4..+2.4) | 426 / 433 | 0.04 / 0.04 | 7,631 / 7,592 | 45.6 / 46.3 (+1.5 %) |

A second set of 7 pairs on the coarse decks puts `single-c-f15` at +0.9 ms
(-11.8..+3.1), `taper-c-f15` -0.4 ms and `split-c-f15` -2.3 ms: noise. Their
peak RSS is +0.4 to +0.8 MB (+0.9 to +1.6 %) in both sets; nothing is kept
on those decks (no array above 32 MiB), so it is not a held block. The peak
rises by at most 1.6 % on any timing deck, within the 5 % bound.

With pair reuse on, the chunked fill takes the plan path, whose window is
never written whole (#2166): it has no array above 4 MiB to recycle, and
it was not faulting (0.15 s of system time).

The first commit alone (zeroing every reuse) measured -6.5 % fill on
`single-1in-f15` and -0.8 % on `taper-1in-f15` in the same harness; the
unzeroed chunk is the difference.

## What remains, and the levers it suggests

1. **The taper deck's leaf churn (about 0.7 s of system CPU on
   `taper-1in-f15`, 4 threads).** The split off-edge blocks of #2260 are
   evaluated as about 365 kernel calls a frequency on `taper-1in-f1`,
   each a fresh leaf tensor of up to 9 MB (17 of them above 4 MiB),
   scattered into the outer block and freed. They are below the kept-block
   threshold; glibc serves them from its heap but trims
   the heap's top back to the OS as they come and go, so they fault again.
   Measured: `GLIBC_TUNABLES=glibc.malloc.trim_threshold=2000000000:
   glibc.malloc.mmap_threshold=33554432` on the head exe takes the taper
   deck's system time from 0.70 s to 0.08 s, peak RSS unchanged
   (349.7 / 348.5 MB). Two fixes: the kernel writes through `Dst` itself
   (no leaf tensor; #2260's lever 1), or the executable sets those two
   mallopt values at start. The first removes the copies too; the second is
   a process-wide allocator policy and should be its own decision.
2. **The Python route faults the same way and is not touched.**
   `printout_compare.python_printout`, sse2, 4 threads, `single-1in-f15`:
   1.94 s of system CPU against 19.8 s of user CPU, 99,843 minor faults. Its
   chunk tensors are numpy arrays the kernel bindings allocate per call
   (`NumpyHost`), held and dropped by Python, so the executable's host does
   not reach them. A fix there is an `out=` on the kernel bindings and a
   buffer the solver holds across frequencies: its own lever.
3. **The NEC-4.2 bs2 slot** (`_bspline_nec4_run_core.cpp`, `Engine::solve`)
   calls the same `bspline_solve_front` per frequency and would take the
   same host in three lines. Not done here, so as not to move an executable
   this note does not gate.
4. **`build_J_blocks` (the tensor route, 485 < N <= 1,365 segments at d = 2,
   a 32-256 MB J) recycles, zeroed.** Its J is `Block(n)` (explicitly
   zeroed) or `Block(n, false)` filled by `offedge` and `place`, and its
   `offedge(s, s, ...)` branch is a kernel output; a `WrittenWhole` scope
   there would save that memset too, after the same path-by-path argument.
   No audit deck reaches it (373 and 1,440 segments).

## Reproducing

The scripts are in `first-touch/`, beside this note. Paths are Rocketlake's.
- `inst.py`: the getrusage scopes of the attribution. Apply it to a copy of
  the base tree (`a26ecbe9`; its chunk line moved in `6e33aeb7`), never to
  the tree itself.
- `poison.py` / `gatep.sh`: the poison gate (a copy of the head tree).
- `zpatch.py` / `zgate.sh`: the Z gate (an FNV-1a hash of each solve's Z,
  the same patch in a base and a head copy).
- `g.py` / `gate.sh` / `gate1.sh` / `cmpall.sh`: the exe and Python-route
  byte gates (they drive `scratch/2237-triple-memo/exe_gate.py` with the
  `MOMWIRE_X_PAIR_REUSE` switch as its mode).
- `timing.sh` / `tstat.py`: the paired timing.
- `buried-gp-f3.nec`: the invented buried deck.
