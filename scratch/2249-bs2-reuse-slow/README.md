# momwire#2249: bs2 `pair_reuse` slower on a small stepped-taper Yagi

Every deck here is invented (`make_decks.py`; `inv22.nec`, the small
decks and the 11-27 reuse bench's yagi10, longwire and vertical32 are kept
in `decks/`). Machine: Rocketlake,
Linux, 8 threads, idle except for the run (`uptime` recorded per gate).
Exes: the no-Python bs2 standalone, Release, built from this tree
(the `danprof-exebuild.sh` recipe), sse2 and avx2.

## 2026-12-05: profile

`inv2249.nec` is the issue's deck: 373 segments, 36 edges (35 wires, the
feed splits one), free space.

### Census (`census_cost.py`)

| | pairs | node pairs (kernel cost, q^2 a pair) |
|---|---|---|
| mesh | 139,129 | 2.883 M (every pair: 36 edges is past the 32-edge per-edge split, so the fill without reuse evaluates them all) |
| classes | 90,629 (87,822 shared, 2,807 near) | representatives 1.647 M |
| groups' rectangles (`rep_evals`) | 110,314 in 24 groups | 2.221 M |
| same-edge (apart) classes | 2,245 of 4,415 pairs | |

Compression is 1.54x, past the 4/3 class cap, so the plan is built. But the
rectangles evaluate 79 % of the pairs and 77 % of the kernel's node pairs:
the saved pairs are far pairs (order 4, 16 node pairs), and the near ones
(order 8, 64) are evaluated either way.

### Per-stage time of one step (`instr_patch.py` timers, `stages_exe.sh`)

ms per frequency, mean over 10 steps:

| sse2 exe | off | on |
|---|---|---|
| off-edge kernel | 14.0 (whole mesh) | 12.4 (groups) |
| same-edge | 1.2 (10 distinct edges, the rest copied) | 4.2 (classes, every edge) |
| assembly | 2.2 (tensor) | 6.2 (windowed from class values) |
| fill | 17.5 | 23.9 |

| avx2 exe | off | on |
|---|---|---|
| off-edge kernel | 9.5 | 9.3 |
| same-edge | 1.1 | 3.9 |
| assembly | 1.5 | 2.7 |
| fill | 12.2 | 17.1 |

The Python route (`stages_py.py`, avx2 .so) splits the same way: kernel
25.9 -> 35.2 ms (the group calls carry Python overhead too), same-edge
classes 4.5 ms, fill 28.7 -> 46.9 ms.

### Cause

Not the census (11 ms, once) and not the exact-kernel cache. The plan saves
1.6 ms of kernel a step on sse2 (0.2 on avx2) and costs
- 4.0 ms more assembly: the windowed assembler reading class values costs
  about 27 ns a pair more than the tensor assembler on sse2 (about 7 ns on
  avx2), on every pair of the mesh;
- 3.0 ms more same-edge work: the plan's same-edge routine runs per edge
  (about 120 us each), where the fill without it computes each distinct
  edge once and copies repeats (momwire#1772): 36 edges against 10.

The issue's hypothesis (reuse displacing a cheaper cached path) is half
right: the cheaper path is the fill's own copy of repeated same-edge
blocks, not the exact-kernel cross-radius cache.

## 2026-12-05: the remedy, a cost rule

`repay_reason` in `src/momwire/_bspline_pair_reuse_core.h`. The census
counts, in kernel node pairs, the whole mesh, its off-edge pairs and the
groups' rectangles at their ladder orders, and the edges (and distinct
edges). Per frequency:

    served   = R + 5.6 N^2 + 26,000 E
    declined = K + 26,000 E'

K the pairs the fill without the plan sends through the kernel (off-edge
pairs on the tensor route at 32 edges or fewer, every pair otherwise), E
the edges, E' the tensor route's distinct edges (E on the chunked route).
The constants are this study's sse2 measurements over the kernel's 4.85 ns
a node pair: 27 ns a copied pair, 125 us an edge. Free space only.

### Estimate against measurement (`estimate.py`, `time_exe.py`)

Fill per step, reuse on / off, 902b1035's exes:

| deck | N | route | estimate | sse2 | avx2 | rule |
|---|---|---|---|---|---|---|
| inv2249 | 373 | tensor | 1.25 | 1.36 | 1.40 | declines |
| inv422 | 424 | tensor | 1.30 | 1.39 | 1.37 | declines |
| inv22 (22 stepped elements) | 1,610 | chunked | 1.09 | 1.20 | 1.15 | declines |
| lpda15 | 315 | tensor | 0.76 | 0.77 | 0.82 | serves |
| yagi3 | 403 | tensor | 0.97 | 0.76 | 0.53 | serves |
| dip201 | 201 | tensor | 0.86 | 0.60 | 0.65 | serves |
| dipole_m1 (1 in mesh) | 793 | tensor | 0.79 | 0.42 | 0.16 | serves |
| inv2249_m1 (1 in mesh) | 1,436 | chunked | 0.67 | 0.73 | 0.58 | serves |
| yagi10 | 1,940 | chunked | 0.51 | 0.64 | 0.40 | serves |
| longwire | 1,504 | chunked | 0.33 | 0.39 | 0.20 | serves |
| vertical32 (Sommerfeld) | 1,321 | | not ruled (ground) | 0.45 | 0.35 | serves |

The estimate errs high on the decks whose same-edge work is long edges (the
dipoles), which only keeps them served. The chunked decks' measured ratios
include the census (5 steps).

## 2026-12-05: gates

- Reuse off: printouts byte-identical to 902b1035 on all nine decks of
  `printouts.sh`, Python, sse2 and avx2 exes (27 of 27).
- Reuse on, exe == Python: byte-identical on all nine, the sse2 exe against
  Python under `MOMWIRE_FORCE_VARIANT=sse2`, the avx2 exe against Python's
  avx2 (inv2249 at 201 steps).
- Reuse on, decks the rule serves: byte-identical to 902b1035's exes.
- 201-step inv2249, sse2 exe, interleaved, 3 repeats (load 1.62 at start):
  wall off 4.247 / 4.294 / 4.261, on 4.231 / 4.322 / 4.284 s (median +0.5 %,
  inside the spread; the 11 ms census is the difference). Before the rule:
  4.257 off, 5.495 on.
- The decks the rule serves time as before, reuse on, within 1-2 %, both
  ISAs (`time_exe.py`, base against new).

## Follow-ups

- The plan's same-edge routine could copy a repeated edge's values as the
  fill without it does (exact: an edge's block reads only its arcs and
  radius): about 3 ms a step on inv2249, and E in the rule would become the
  distinct edges.
- sse2's windowed assembly from class values costs 27 ns a pair against 7
  on avx2; a cheaper one would lower the rule's copy constant where it is set.

## Files

- `make_decks.py` the decks; `printouts.sh` the byte gates.
- `profile_py.py`, `stages_py.py` the Python route's profile;
  `instr_patch.py` and `stages_exe.sh` the exe's (timers on a local build,
  never committed).
- `census_cost.py` the census in node pairs; `kernel_split.py` the kernel's
  two call patterns apart; `fill_modes.py` Python's fill off / served /
  declined (the small-deck hook); `estimate.py` the rule's estimate;
  `time_exe.py` paired exe timing.
