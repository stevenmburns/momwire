# momwire#2253: the column rule is not oversized; the reproducer does not reproduce

Rocketlake (i7-11700K, 8 cores / 16 threads), idle apart from these runs.
Base: origin/main a3877ee8, `make build`. Decks are invented. No source
change was made: the issue's diagnosis did not hold, so the asked change
(streaming the column rule) would not move the peak. This README records why.

Files: `repro.py` (the decks; `run` serves one through the bs2 NEC-5 drop-in
and prints the buried Z's sha1, Zin, fill time and peak RSS), `census.py`
(K for every column `near_interface_six_columns` is handed, plus the column
caches' counters), `hwm.py` (a memray capture's high-water mark by site,
through `memray.FileReader`), `shared_keys_probe.py` (one twin call whose
columns share cache keys).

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
