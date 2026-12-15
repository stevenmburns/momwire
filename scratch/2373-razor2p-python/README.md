# momwire#2373: razor2p's Python route, 0.105.0 vs 0.106.0

**Finding: no regression between the tags.** The 5-13 % in the issue is a
fixed ~0.13 s per process on Rocketlake, and it comes from comparing a PyPI
wheel (0.105.0) with an in-place source build (the 0.106.0 candidate), not
from any change between 197d420b and 9abd36e0.

## The cause

- `make build` leaves the accelerator unstripped: ~255 MB of debug info
  (`-g`, setup.py). The released wheels are `strip --strip-debug`'d to
  ~16.5 MB.
- On a ground deck the Sommerfeld disk cache fingerprints the code once per
  process (`_somm_disk_cache._compute_code_fingerprint`), which hashes the
  accelerator binary (`_binary_digest`). The digest is memoised in a
  sidecar in the cache dir, keyed on path, size and mtime.
- The issue's harness gives every answer a fresh, empty
  `MOMWIRE_SOMM_CACHE_DIR`, so every answer hashed the whole binary:
  ~0.13 s for 255 MB on Rocketlake, ~0.56 s on Haswell, and ~0.01-0.05 s for
  the wheel.

That cost is the same at every thread count and on every deck, which is
why the issue's deltas were a constant +0.13 s (from +3 % on long decks to
+100 % on the 0.14 s ones). The exe never runs this Python, so it showed
flat. The `razor_cxx` route showed flat too; this study did not time it. bs2
pays the same cost in a source build. Its fill savings at 0.106.0 hid it.

Two things that look like suspects are not:

- #2306 moved the `scipy.linalg` import earlier (into `_take_pool_start`).
  0.105.0's razor2p imports it anyway, in `_lapack.lu_factor_strict`, so
  the cost was only moved.
- #2354's `_near_plane_factor` runs only on detached decks.

## Paired timing

Rocketlake, AVX2, under `flock -x ~/timing.lock`, load < 0.5 before every
answer. 5 reps, interleaved, median solve seconds (`render` wall, import
excluded):

- `W105` / `W106`: the PyPI wheels.
- `S105` / `S106`: in-place `make build`s of 197d420b (v0.105.0 less its
  version bump) and 9abd36e0 (v0.106.0).
- `w`: the same answer with only the digest sidecar seeded into its fresh
  cache dir.

`rl2373.sh` ran it and `ana2373.py` summarised it; the raw rows are in
`pub_*.txt`.

```
deck basis T |    W105    W106    S105    S106   S105w   S106w
buried_hub32_crossing razor2p T=1 | 0.340  0.338  0.468  0.467  0.329  0.329
buried_hub32_crossing razor2p T=8 | 0.171  0.169  0.303  0.302  0.165  0.161
fx_ab_hub16           razor2p T=1 | 0.193  0.192  0.324  0.329  0.186  0.189
fx_ab_hub16           razor2p T=8 | 0.129  0.128  0.258  0.265  0.121  0.119
fx_slant_base_source  razor2p T=1 | 0.172  0.177  0.301  0.314  0.163  0.167
fx_slant_base_source  razor2p T=8 | 0.135  0.140  0.267  0.273  0.128  0.130
hub8                  razor2p T=1 | 0.284  0.285  0.425  0.424  0.285  0.281
hub8                  razor2p T=8 | 0.151  0.149  0.282  0.282  0.143  0.139
r32                   razor2p T=1 | 1.257  1.251  1.355  1.343  1.215  1.237
r32                   razor2p T=8 | 0.353  0.355  0.483  0.481  0.343  0.338
hub8                  bs2     T=8 | 0.261  0.259  0.394  0.396  0.256  0.257
r32                   bs2     T=8 | 0.939  0.931  1.080  1.064  0.935  0.923
```

- Like against like, 0.105.0 and 0.106.0 agree within ~3 %: wheel vs
  wheel, source vs source, and seeded vs seeded.
- Wheel vs source is the whole gap, +0.13 s, and seeding the digest
  closes it.

The decks are `tests/data/symmetry_rows_2320/r32.nec`,
`tests/data/crossing_cheb_1173/hub8.nec` and
`scratch/2366-buried-orders/decks/{buried_hub32_crossing,fx_ab_hub16,fx_slant_base_source}.nec`.

## Byte identity

`t2373.py` hashes each printout with its timing, date and version lines
dropped. Every razor2p deck gives one hash across all six builds and all
reps, so 0.105.0 and 0.106.0, wheel and source, are byte-identical. bs2
gives one hash per version, and its answers move between the versions by
design (#2296, #2367).
