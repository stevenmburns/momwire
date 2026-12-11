# momwire#2320: the crossing table serves a sector route's rows

Invented decks: `r*.nec` from `../2318-rest/gen.py N head|nohead`, `o16.nec`
from `gen2.py` (one wire radius, the one-radius serve). Rocketlake avx2.

- `zfill.py DECK`: sha256 of the square Z (the square serve's bytes), and the
  route's compact Z against the dense rows. `v2/zfill.jsonl`.
- `xref.py DECK rot|partial`, `xref_hub.py N rot`: inside the route's fill,
  each restricted serve against the square serve on the same Z rows.
  `v2/xref.jsonl`.
- `zdrift.py DECK...`: port Z under the route against the default solve.
  `v2/zdrift.jsonl`.
- `timeit.py DECK CFG REPS`, `quiet.sh`: wall time at 8 threads, started at a
  1-min load below 0.5. `v2/timing.jsonl`, `v2/timing.log`.
- `base/`, `v1/`: zfill / xref before the change and after the first cut.
