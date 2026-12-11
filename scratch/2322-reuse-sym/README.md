# momwire#2322: the sector routes under pair_reuse take the crossing table

Invented decks: `r*.nec` are copies of `../2320-rows/` (r16, r32, r64, r16h,
r32h) and `tests/data/symmetry_cheb_2316` (r3, r6h); `g:N` in `timeit.py` is
`tests/test_symmetry_ground_2238.py`'s buried deck at N radials, a deck whose
dense fill under `pair_reuse` keys the buried cross family. Rocketlake avx2.

- `probe.py DECK...`: per config (default, reuse, rot, partial, reuse+rot,
  reuse+partial; `_sector_route_slower` bypassed, written before it was
  removed) the crossing routes, the sector map, both declines, and port Z;
  max |dZ|/|Z| of reuse+sym against reuse alone and the route alone.
  `probe_small.jsonl`, `probe_big.jsonl`.
- `repro.py DECK...`: each config solved twice, bit for bit (it is).
  `repro.jsonl`.
- `offset.py DECK...`: reuse+rot with the same-edge offset moments off
  against rot alone: bit for bit, so those moments are the whole of
  pair_reuse's reach into the route's fill. `offset.jsonl`.
- `timeit.py DECK CFG REPS`, `quiet.sh OUT DECK...`: wall time at 8
  threads, median of 5, each deck's configs under the exclusive
  `~/timing.lock` and started at a 1-min load below 0.5.
  `t1.*`: before the decline was removed (the `_force` rows bypass it;
  its first deck's non-forced rows ran forced too, a harness bug fixed
  after it). `t2.*`: the change as committed, no bypass.
- `gprobe.jsonl`: a first look at the g decks, one rep on a loaded box;
  its times are noise (superseded by t1/t2), its routes and keying stand.

pair_reuse alone against pair_reuse + rot / + partial (t2, s):

| deck | reuse | +rot | +partial |
|---|---|---|---|
| r16 | 0.254 | 0.138 | 0.142 |
| r32 | 0.747 | 0.274 | 0.323 |
| r64 | 2.544 | 0.823 | 0.981 |
| r32h | 0.792 | 0.655 | 0.644 |
| r16h | 0.281 | 0.236 | 0.223 |
| r3 | 0.051 | 0.044 | 0.045 |
| r6h | 0.097 | 0.089 | 0.094 |
| g:8 | 0.091 | dense | 0.068 |
| g:16 | 0.179 | dense | 0.101 |
| g:32 | 0.413 | dense | 0.160 |

"dense": `rotational_symmetry` declines the g decks on their geometry (the
head is not N copies of a sector), so that row is the dense solve.
