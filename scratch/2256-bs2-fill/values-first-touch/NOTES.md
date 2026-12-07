# momwire#2256: reuse_values' class-value buffer, no zero-fill, no held copy

Commit aad7d081. Rocketlake, exe, bs2, pair reuse on, 4 threads.

## Coverage proof (why the zero-fill can go)

- Reading: `build_groups` lists every non-apart class exactly once
  (counting sort over the non-apart representatives; every row lands in
  exactly one group), and bs2's census always builds groups (`POLICY`,
  `REP_ROWS = 16`). `same_edge_windows` puts every apart position in exactly
  one window. Python's `_reuse_values` already allocates with `np.empty`.
- Census: `census_patch.py` fills the buffer with a NaN sentinel and counts
  survivors on return (aborts on any). Over the 24 gate decks: 31 calls on 17
  decks (4 on the image route), 0 unwritten (`census.txt`). The other 7 decks
  take no reuse plan.
- A byte gate cannot see an unwritten element here: a fresh mapping reads as
  zeros, which is what the old zero-fill wrote. The census is the check.

## Timing (`timing.sh`, `tstat.py`; per frequency, 5 paired reps, interleaved)

Invented decks in `decks/`: the 1,500-segment bent wire (557,914 classes,
80 MB of values) at six frequencies, in free space and over a perfect ground.

See `timing-summary.txt`. Lost thread-ms in `reuse_values`: 20 -> 3.6 (free
space), 88 -> 2.9 (ground). Fill: -3 to -4 ms/freq (free space), -19 to
-22 ms/freq (ground; the 80 MB copy into `held` is gone too). 5/5 pairs faster
in every cell.

## Peak RSS (/usr/bin/time -v, 3 runs each)

Free space unchanged (~209 MB). Ground 405-406 MB -> 320 MB: the held copy
had sat beside the direct fill's own buffer.
