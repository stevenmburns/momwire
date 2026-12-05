# momwire#2253: the column rule is not oversized; FreshHold over-holds shared keys

Rocketlake (i7-11700K, 8 cores / 16 threads). Base: origin/main a3877ee8,
`make build`. Decks are invented. Sections 1-3 are the diagnosis: the
issue's reading (one ~1.16 M-node rule per thread) did not hold, so the
change it asked for (streaming the column rule) would not move the peak.
On the private deck HeadMid at the high-water mark is 1.03 GB in ~146,000
live allocations of 3-18 kB (measured elsewhere, by the coordinator): many
held entries, not one long rule, which is section 3's mechanism. Section 4
is the fix.

Files: `repro.py` (the decks; `run` serves one through the bs2 NEC-5 drop-in
and prints the buried Z's sha1, Zin, fill time and peak RSS), `census.py`
(K for every column `near_interface_six_columns` is handed, plus the column
caches' counters), `hwm.py` (a memray capture's high-water mark by site,
through `memray.FileReader`), `shared_keys_probe.py` (one twin call whose
columns share cache keys), `deck_probe.py` (every cached twin call of any
deck, counted: `python deck_probe.py DECK.nec`). Gate scripts: `swap.sh`
(put base or head extensions in place), `zgate.sh` + `zcmp.py`,
`build_exes.sh` + `exegate.sh`, `timing.sh`, `cpu_timing.sh` +
`cpu_bench.py`; their outputs are under `results/` (the large per-run
arrays and probe lines are not committed).

## 1. K per column: at most 936 nodes

`census.py` counts K with a mirror of the C++ rule (`column_extents`,
`column_head_mid`, `sub_seed`, `column_tail`). The mirror equals
`len(_near_interface._column_rule(...))` on every column tried (6 of 6,
including rho = 300 m). Every call in the drop-in uses p = 0, ng = 24 and
lam_mult = 8 (`_COLUMN_P`, `_LAM_MULT`; the C++ callers' `COLUMN_P`,
`LAM_MULT` constants are the same).

| deck (all `GE -1`, 13 / 5 mS/m) | segments | columns | max K | median K |
|---|---|---|---|---|
| radial N 36, 7.1 MHz (the default) | 1,532 | 1,016,368 | 936 | 640 |
| radial N 36, 14.1 MHz | 1,532 | 890,354 | 880 | 616 |
| radial N 36, slope 1 % | 1,532 | 699,836 | 936 | 640 |
| radial N 18, 72 buried segments | 1,532 | 726,339 | 936 | 640 |
| radial N 36, buried radius 2 mm | 1,532 | 1,936,598 | 936 | 640 |
| comb N 48 (parallel wires on an exact pitch) | 1,508 | 1,211,238 | 936 | 640 |

Why K cannot reach ~1.2 M: the head is [0, a_head] seeded once per J0
oscillation (2 pi / rho), the mid [a_head, lam_top] exists only while
rho a_head < 1, and the tail is geometric (a doubling count). With
a_head <= 1.1 max(k_p, |k_m|) and lam_top <= 8 max(k_p, |k_m|),

    K ~ 24 (a_head rho / 2 pi + ~15)            rho a_head >= 1 (rays from the head)
    K ~ 24 (log2(lam_top / a_head) + ~16) + tail rho a_head < 1, mid <= ~1.2 oscillations
    tail = 16 x 2 x log2(60 scale / step)        a few hundred nodes

so the rule is longest at LARGE rho, not at small rho or at a shallow
crossing (s_min only lowers lam_top, through the far-pair kill cap), and
1.16 M nodes needs a_head rho ~ 3e5: rho of hundreds of km at this ground,
tens of km even over seawater. Swept rho 1e-5 .. 3,000 m, s_min 0 .. 100 m,
|k_m| up to 4.2: the largest K is 53,032 (rho = 3 km). **The rule length is
not the problem**, and every column on these decks fits one 4,096-node block,
so streaming the rule over blocks cannot lower the peak.

## 2. The decks peak at ~0.6 GB, and HeadMid is not what sets it

`/usr/bin/time -v`, `repro.py run` (radial N 36 unless noted):

| deck | threads | peak RSS | fill |
|---|---|---|---|
| radial N 36 | 1 | 583 MB | 85.7 s |
| radial N 36 | 4 | 588 MB | 32.5 s |
| radial N 36 | 8 | 601 MB | 24.6 s |
| radial 14.1 / 3.6 / 1.9 MHz | 8 | 615 / 597 / 595 MB | |
| radial N 18, 72 buried segs | 8 | 535 MB | |
| radial, coordinates to 4 digits | 8 | 702 MB | |
| radial, buried radius 2 mm | 8 | 635 MB | |
| hub: vertical on a crossing node, 116 radials at 3 % | 8 | 500 MB | |
| comb N 48 | 8 | 539 MB | |
| stub (momwire#2192's shape), 36 radials x 40 | 8 | 650 MB | |

Z's sha1 is the same at 1, 4 and 8 threads.

memray (`--native`, 8 threads, radial N 36), live at the high-water mark:
heap 448 MiB, of which the near-interface memo (`TripleTable::grow` /
`rehash`) 263 MiB, the buried Z 41 MiB, `_accumulate` 32 MiB, and
**`HeadMid` (`NoFillAlloc<double>`) 16.0 MiB in 2,046 allocations** -- the
column cache's own budget. The caches' `fresh_peak` (the most fresh
head + mid bytes one call held) is 32-96 MiB on every deck above.

## 3. What does put ~1 GB in HeadMid: a call whose columns share keys

`FreshHold` drops a fresh entry early only when the CERTAIN entries after it
(misses whose key no other miss of the call shares) outweigh the budget. A
miss whose key another miss shares is never certain, so in a call made mostly
of shared keys nothing is certain, nothing is dropped, and every fresh entry
is held until the insert loop. `shared_keys_probe.py`, one call of 20,000
one-member columns, K_head+mid ~ 400:

| rho values x repeats | threads | fresh_peak | dropped | peak RSS |
|---|---|---|---|---|
| 20,000 x 1 | 8 | 32.0 MiB | 19,391 | 118 MB |
| 10,000 x 2 | 1 / 4 / 8 | **958.4 MiB** | 0 | **1,047 MB** |
| 5,000 x 4 | 8 | 958.4 MiB | 0 | 1,047 MB |

Shared keys within one call come from labelled end spans (`_end_tables`'
`group_labels`: the columns are (label, rho), so a rho asked by two ends of a
span is two columns with one key). On the radial deck the largest cached
call is 9,337 columns, 912 sharing a key, which is why `fresh_peak` stays
under 100 MiB here. A deck whose end spans repeat most rho values would hold
the whole call. This is a hypothesis for the private deck, not a measurement
of it; note that it does NOT scale with threads, while the issue reports the
peak scaling with the thread count.

## 4. The fix: plan the insert loop, hold only its survivors

`ColumnCacheImpl::insert` reads keys and byte counts alone, and both are
known before any column is built: the key is (rho, a_head, lam_top), and the
entry's K_hm is `head_mid_nodes`, a count over the same seeded edges
`column_head_mid` builds from. `six_columns` now walks the insert loop once
up front (`ColumnCacheImpl::survivors`), and a miss keeps its fresh entry only
if the loop leaves it in the cache; the rest are dropped as each is built and
inserted as phantoms of the same bytes, as #2235 already did. A built entry
whose size is not its planned size refuses the call (never seen).

### Gates (head = this branch, base = a3877ee8)

**Z, Python route** (`zgate.sh`, `results/zgate_cmp.txt`): the buried Z's
sha1 and Zin equal base and head on all 28 deck x variant pairs: the four
reproducer decks (radial N 36, radial at 4 digits, comb N 48, hub N 116) and
the ten #2237 decks, avx2 and sse2 (`MOMWIRE_FORCE_VARIANT`), 8 threads.

**Cache counters** (`deck_probe.py`, base and head, every cached call): the
columns, keys, misses, hits, evictions, entries and bytes are equal call for
call on the radial N 36 reproducer (6,414 calls avx2 / 6,415 sse2) and #2237
radial 32 (4,498 / 4,500):

| deck, variant | misses | hits | evictions | fresh_peak base -> head | peak RSS base -> head |
|---|---|---|---|---|---|
| radial N 36, avx2 | 628,949 | 409 | 627,837 | 64.1 -> 16.0 MiB | 587 -> 563 MB |
| radial N 36, sse2 | 628,881 | 409 | 627,769 | 64.1 -> 16.0 MiB | 583 -> 551 MB |
| #2237 radial 32, avx2 | 522,563 | 204 | 521,548 | 48.1 -> 16.0 MiB | 520 -> 488 MB |
| #2237 radial 32, sse2 | 522,598 | 204 | 521,583 | 48.1 -> 16.0 MiB | 517 -> 481 MB |

(`dropped` moves by design, and on base it varied with the schedule, 498,207
to 498,210; head's is fixed by the plan. The avx2 / sse2 call counts differ
by one on both builds.)

**Executables** (`exegate.sh`, #2237's `exe_gate.py`, switch off, the ten
#2237 decks and the radial N 36 reproducer; built with CMake,
`MW_EXE_BASIS=bspline_nec5`, OpenBLAS from `standalone/build_openblas.sh`):
base and head are byte-identical, printout and all six arrays, 11 of 11 decks
on avx2 and on sse2. Against the Python route both builds read the same:
every printout SAME, arrays SAME on stub 8 / 16 and last-bit different on the
other nine (|dZin|/|Zin| <= 3.5e-16 avx2, <= 5.0e-16 sse2), with the same
figure per deck for base and head, so the change moves nothing there. (The
#2237 Haswell record had arrays SAME on all but radial 32. This box's
difference predates this change; not chased.)

**shared_keys_probe.py** (one call, 20,000 columns):

| columns | build | fresh_peak | dropped | peak RSS |
|---|---|---|---|---|
| 10,000 rho x 2, 1 / 8 threads | base | 958.4 MiB | 0 | 1,047 MB |
| | head | 16.0 MiB | 19,659 | 99 MB |
| 5,000 rho x 4, 8 threads | base | 958.4 MiB | 0 | 1,047 MB |
| | head | 16.0 MiB | 19,659 | 99 MB |
| 20,000 distinct, 8 threads | base | 32.0 MiB | 19,391 | 118 MB |
| | head | 16.0 MiB | 19,659 | 99 MB |

`tests/test_column_cache_fresh_hold_2235.py` gains the all-shared case: red
on base (fresh_peak 44.9 MB against a 1.7 MB bound), green on head.

**Timing.** The box was NOT quiet: another builder's executable gate ran
throughout (load 2.4-9.2). Wall-clock pairs at 8 threads
(`results/timing.jsonl`, 5 pairs) are noise (radial N 36 fill 28-46 s either
build, paired head/base 0.63-1.31). Process CPU time at one thread, base and
head alternated (`cpu_timing.sh`, 5 pairs), moves much less under contention:

| case | base CPU s | head CPU s | paired head/base, median |
|---|---|---|---|
| one twin call, 20,000 distinct-rho misses (the plan's worst case) | 1.283-1.339 | 1.259-1.268 | 0.985 |
| #2237 radial 16 through `serve` | 22.53-23.51 | 22.37-23.44 | 0.994 |

No regression; head is ~1 % cheaper (it keeps fewer entries alive). The
plan's own cost (one seeded-edge count and one queue step per miss) is inside
that.

**Suites** (head, Rocketlake, once): default `pytest -n 4` 16,158 passed /
1,391 skipped / 4 xfailed; `-m integration` 3,949 passed / 1 skipped /
2 xfailed; `-m slow` 980 passed / 44 skipped. All exit 0.
