# momwire#2237 step 6: the cross family's keyed triple memo (`cross_triple_reuse`)

**Since 2026-12-05 there is no `cross_triple_reuse` switch: the keyed cross
family is part of `pair_reuse`** (Steve: "Fold cross triple into pair
reuse"). The sections below keep the names they were written with; the last
one records the fold and its gates.

The build the step-6a census recommended (its record is on the unpushed study
branch `study/cross-census-2237`, `scratch/2237-cross-census/`). Under the
opt-in switch `cross_triple_reuse` (reach 1, python, bs2 only),
`_crossing_fill._main_split` asks every node-pair triple `(rho_eff, z, z')`
by its class representative: the first triple of the fill whose key, the
triple rounded on bs2's pair_reuse quantum (2^-40 of its largest magnitude),
it shares (`_TripleKeys`). Python only: the executables do not run the switch.

Machine: Rocketlake (16 cores), `OMP_NUM_THREADS=4`, idle apart from these
runs (`results/timing_ctx.txt`: load 1.5 before, 2.6 after the timing set;
the only other resident process is an idle server). Base: origin/main
beff99bf, run from a worktree with the same compiled extensions (the change
is Python only). Decks are invented (`run.py`): the #2234 sloped-radial
field written at full precision (`radial N`, coordinates by `repr`) and at 6
decimals (`_d6`), its asymmetric control (`asym`, radial i scaled by
1 + 0.01 i), the same field with a C2v zig-zag head (`flat`), the two-radius
form (`r0.002`: buried legs at 2 mm, air legs at 1 mm), and momwire#2192's
shape (`stub`: a vertical through a short stub into the soil, N thinner
buried radials bonded at its foot), which takes `_below_block_per_radius`.

Files: `run.py` (one deck, prints JSON, saves the buried fill's Z),
`matrix.sh` + `decks.txt` (the run matrix; modes below), `compare.py` and
`decompose.py` (the tables here), `results/*.jsonl` (every run's JSON; the
Z `.npy` files are not committed).

Modes: `default`; `nosheet` (`MOMWIRE_NEAR_INTERFACE_SHEET=0`, the split
route with every row exact); `dense` (`MOMWIRE_CROSSING_FORCE_DENSE=1`, the
whole-axis fill, no ACA); `on`; `on_nosheet`; `on_route0` (on, no sheets,
and the far blocks' dense-or-ACA route decided on EXACT rho, a measure-only
knob, so the key's own drift is apart from the route flips).

## Gate 1: switch off is byte-identical

Z of the buried fill, sha1 and `np.array_equal`, head with the switch off
against base: SAME on all 10 decks (radial 8/16/32, radial 16 d6, radial
8/16 r0.002, asym 16, flat 16, stub 8/16).

## Gate 2: drift

max|dZ|/max|Z| and |dZin|/|Zin|:

| deck | key only (on_route0 ~ nosheet) | route flips | on ~ nosheet | off split ~ dense | on ~ dense | **on ~ default** |
|---|---|---|---|---|---|---|
| radial 8 | 2.8e-16 / 3.8e-14 | 6.7e-13 / 1.6e-11 | 6.7e-13 / 1.6e-11 | 6.7e-13 / 1.3e-11 | 2.6e-13 / 5.2e-12 | 6.7e-13 / 1.6e-11 |
| radial 16 | 1.7e-15 / 9.8e-15 | 1.1e-12 / 1.4e-11 | 1.1e-12 / 1.4e-11 | 1.1e-12 / 2.6e-11 | 1.1e-12 / 1.2e-11 | 1.1e-12 / 1.4e-11 |
| radial 32 | 2.7e-16 / 2.8e-15 | 6.9e-12 / 6.9e-11 | 6.9e-12 / 6.9e-11 | - | - | 6.9e-12 / 7.0e-11 |
| radial 8 r0.002 | 5.6e-16 / 2.1e-14 | 1.3e-12 / 7.0e-12 | 1.3e-12 / 7.0e-12 | 5.3e-12 / 7.9e-12 | 5.3e-12 / 1.2e-12 | 1.3e-12 / 7.0e-12 |
| radial 16 r0.002 | 3.3e-15 / 8.1e-15 | 2.2e-12 / 1.4e-11 | 2.2e-12 / 1.4e-11 | 2.2e-12 / 2.5e-11 | 2.1e-12 / 1.1e-11 | 2.2e-12 / 1.4e-11 |
| flat 16 (C2v) | 1.6e-12 / 3.5e-11 | 3.2e-12 / 6.0e-11 | 3.2e-12 / 8.5e-11 | 3.2e-12 / 7.1e-11 | 6.2e-13 / 1.9e-11 | 3.2e-12 / 8.5e-11 |
| stub 8 (#2192) | 6.4e-19 / 9.4e-17 | 0 | 6.4e-19 / 9.4e-17 | 5.3e-17 / 6.3e-17 | 5.3e-17 / 1.6e-16 | 6.4e-19 / 9.4e-17 |
| stub 16 (#2192) | 2.6e-18 / 3.7e-16 | 0 | 2.6e-18 / 3.7e-16 | 5.2e-17 / 6.7e-16 | 5.3e-17 / 7.4e-16 | 2.6e-18 / 3.7e-16 |
| asym 16 | declined: 0 | 0 | 0 | 1.4e-11 / 3.1e-10 | = off | 0 |
| radial 16 d6 | declined: 0 | 0 | 0 | 1.7e-12 / 2.8e-11 | = off | 0 |

- **The key alone** is far inside the census's risk-1 figures on the radial
  fields (<= 3.3e-15 of max|Z|, Zin <= 3.8e-14), because a member takes its
  representative's EXACT value, where the census evaluated every row at a
  lattice point. On the C2v head it is the census's own 1.6e-12 / 3.5e-11.
- **Almost all of the drift is risk 5**: deciding the far blocks' route on
  keyed rho moves blocks from ACA to dense (radial 32: 184 ACA blocks to 84;
  radial 16: 35 to 20; flat 16: 42 to 27), at ACA's tolerance. Flag on is
  CLOSER to the all-dense fill than flag off on every deck that has a dense
  reference (radial 16: 1.2e-11 against 2.6e-11 in Zin; flat 16: 1.9e-11
  against 7.1e-11), as #1639's ACA-to-dense moves were.
- Declared `drift` 3e-10 (on against off, Zin): the worst 8.5e-11 (flat 16)
  with ~3.5x margin.

## Gate 3: the asymmetric control merges nothing

Keyed regardless (the build before the decline,
`results/head_nodecline.jsonl`): asym 16 2,078,108 classes, **0 merged**,
the same 43/901 ACA/dense blocks, and Z equal to the switch-off fill without
sheets to the last bit (max|dZ| 0). With the decline as shipped it never keys (sample 30,240 rows,
30,240 classes) and is byte-identical to off.

The decline (`_keyed_pays`): the classes of the direct batch's first 600 k
near pairs against their distinct exact triples, keyed at <= 0.8. Measured:
radial 8 / 16 / 32 0.50 / 0.25 / 0.17, flat 16 0.28, radial 16 d6 1.00,
asym 16 1.00. Keyed with nothing to merge, asym 16 ran 31.3 -> 36.5 s and
+250 MB (no sheets, a class map as large as the memo).

## Gate 4: instrumentation

`_crossing_fill._ROUTES`: `keyed_main_splits`, `keyed_declined`,
`far_aca_blocks`, `far_dense_blocks`. `_TRIPLE_KEY_STATS`: asked, distinct
(per call, summed), classes, merged, evaluated (the memo's misses),
peak_classes, sample rows / classes. Radial 32, on: 7,741,796 asked,
3,978,676 distinct per call, **168,242 classes, 168,242 evaluated** (the
census: 168,306), 2,721,891 merged. Radial 16: 94,221 classes (census
94,227). Tests: `tests/test_cross_triple_reuse_2237.py`.

## Gate 6: timing (paired, interleaved, 2 repeats)

`results/timing.jsonl`, the buried fill's wall (`compute_Z_operator_buried`):

| N | off | on | x | peak RSS off -> on |
|---|---|---|---|---|
| 16 | 7.86 / 7.84 s | 3.09 / 3.08 s | 2.55 | 375 / 359 -> 319 / 317 MB |
| 32 | 25.06 / 25.13 s | 8.28 / 8.20 s | 3.04 | 516 / 516 -> 397 / 395 MB |

The census projected ~6.6 s and ~16 s on Haswell against its 20.7 / 55.8 s
step-1 fill, i.e. 3.1x and 3.5x. Here: 2.55x and 3.04x. The gap is the ends
(still exact, the census snapped them too) and the keying itself (cProfile at
32: the representatives' lookup ~1.0 s, the rounding 0.13 s, the two
dedups ~0.6 s, against 3.35 s of evaluation in the column twin).

**Sheets (risk 4): skipped for a keyed fill.** Measured, the same build:

| N | keyed, no sheets | keyed, plan kept (`_KEYED_SHEETS`) |
|---|---|---|
| 16 | 3.05 s | 3.92 s (11,387 sheet rows) |
| 32 | 8.24 s | 17.53 s (119,834 sheet rows) |

Contrary to the census, the representatives DO land on the plan's sheets
(their heights are exact; the census's snapped heights missed them), but the
plan and the sheet builds cost far more than the rows they serve. On this
machine the sheets do not pay even flag off (radial 32: 25.2 s default
against 19.5 s with `MOMWIRE_NEAR_INTERFACE_SHEET=0`).

## Memory

The class map is the memo's hash kernel at two values a class: 146 B a class
measured (168,242 classes at 32 radials, ~24 MB; 94,221 at 16, ~14 MB), and
the memo beside it holds representatives only. Per node pair of the cross
family (9.8 M at 32 radials) that is 2.5 B; per Z entry (2.13 M) 11 B. The
fill's peak RSS falls 120 MB at 32 radials.

## 2026-12-04: step 6b (keyed ends) measured and declined; the `_row_weights` memo instead

### Step 0: the end tables are 10 % of the switched-on fill, so keying them was not built

Before step 6b (the cross family's END tables keyed under the same switch)
was built, the switched-on fill was split by stage. The numbers are wall
times from wrappers, with no profiler running. Rocketlake, `OMP_NUM_THREADS=4`,
on the step-6 head 5583a58f:

| | 16 on | 32 on | 32 off |
|---|---|---|---|
| buried fill | 3.07 s | 8.30 s | 25.16 s |
| `_main_split` | 2.31 | 5.81 | 22.37 |
| ends + corner | 0.38 | 1.03 | 1.34 |
| end tables (`radius_tables`, exact) | 0.32 | **0.84** | 1.14 |
| `_sandwich_dense` | 0.56 | 1.22 | |
| of which `_row_weights` | 0.43 | 0.95 | |
| `_TripleKeys.representatives` | 0.12 | 0.57 | |
| `_unique_tri` + `_unique_rows` | 0.14 | 0.54 | |

The end triples under the step-6 key were 18,956 distinct to 4,392 classes
at 16 radials and 49,142 to 10,134 at 32. None of those classes is already
in the main split's class map. At 32 radials the end tables cost 0.84 s in
total, which is 10 % of the fill. Even if they cost nothing the fill would
be 10 % faster. A realistic best case (the 4.85x fewer evaluations) saves
about 0.65 s, or 8 %. That is below the 15 % bar the step was set, so step
6b was not built.

`_row_weights` turned out to be the better target. At 32 radials it is
asked 4,300 times for 686 distinct answers.

### The `_row_weights` memo (default on, exact)

`_row_weights(ax, ii, rows)` reads `ax["t"]`, `ax["w"]`, `ax["F_csr"]`
and `ax["Fd_csr"]`, plus the two caller arrays `ii` and `rows`.

- **Where the memo lives.** It is stored on the axis dict
  (`ax["_row_weights_memo"]`), the same way `_fdw_csr` is cached there. It
  therefore lives exactly as long as the axis: one cross block of one fill.
- **The key.** The axis is keyed by identity, which is exact here because
  the memo is the axis's own. `axis_data` sets those four entries once, and
  nothing reassigns them or writes into them. `ii` and `rows` are keyed by
  content: dtype, shape and bytes.
- **What a hit returns.** It returns the very CSRs the miss built, with
  read-only buffers, so a caller that writes into one raises an error.
- **Instrumentation and control.** `_ROW_WEIGHTS_STATS` counts hits and
  misses. `_ROW_WEIGHTS_MEMO = False` is the test-only negative control.

The callers are `_sandwich_dense` (reached from `_direct_group` in
`_main_split`, and from `_main_sandwich` on the whole-axis and two-radius
routes) and `_main_split`'s far ACA blocks. Per engine:

- bs2, bs1 and sg reach `_row_weights` through `cross_complete_block_split`
  and `cross_complete_blocks_two_radius`.
- razor2p reaches it through its `support=` blocks.
- SinusoidalSolver's crossing route (the point observer) never calls it.
  This was confirmed with a counter on the #1223 rod and lean decks, which
  are bit-identical with the memo on and off.

**Gate 1: bytes.** The buried fill's Z was compared, head against base
5583a58f, by sha1, `np.array_equal`, raw bytes and Zin. All 20 runs (the 10
decks of `decks.txt`, each with the switch off and on) are SAME.

The solved currents and Zin were also hashed, head against base, on radial
8, radial 8 r0.002 (two radii) and stub 8 for bs2, bs1, sg and razor2p, for
bs2 with `MOMWIRE_CROSSING_FORCE_DENSE=1` (`_main_sandwich`), and for bs2
with the switch on. All 18 runs are SAME. Memo counters on radial 8, bs2:
478 asks, 330 hits.

**Gate 2: tests.** `tests/test_row_weights_memo_2237.py`:

- The fill hits the memo, and the memo-off control counts nothing. With the
  callers pointed at `_row_weights_built`, the count test fails (checked).
- Z is the memo-off Z to the bit, with the switch off and on.
- A hit is the miss's answer, keyed by content, with read-only buffers.

**Gate 3: timing.** Paired and interleaved, 2 repeats, buried-fill wall
time, base 5583a58f against head. Peak RSS is the process's.

| N | switch | base | memo | x | peak RSS base -> memo |
|---|---|---|---|---|---|
| 16 | off | 7.88 / 7.96 s | 7.53 / 7.52 s | 1.05 | 372 / 364 -> 372 / 375 MB |
| 16 | on | 3.11 / 3.10 s | 2.72 / 2.72 s | 1.14 | 310 / 305 -> 306 / 310 MB |
| 32 | off | 25.10 / 25.15 s | 24.44 / 24.33 s | 1.03 | 505 / 504 -> 508 / 507 MB |
| 32 | on | 8.29 / 8.30 s | 7.41 / 7.43 s | 1.12 | 389 / 385 -> 402 / 398 MB |

The memo saves about 0.35 s (16 radials) to 0.75-0.87 s (32 radials) in
both modes. The step-0 estimate was 0.8 s at 32. The memo holds every
distinct answer for the life of its axis, which costs at most 13 MB of peak
at 32 radials, switch on.

Files: `step0_split.py` (the stage split above), `cmp.py` (gate 1 over two
`matrix.sh`-shaped result dirs), `engines.py` / `engines.sh` (the engine
byte gate), `sin_gate.py` (SinusoidalSolver, memo on against off),
`timing.sh` (gate 3); results in `results/row-weights/`.

## 2026-12-05: the keyed triples in one C++ pass (`TripleKeyMap`)

Rocketlake, `OMP_NUM_THREADS=4`. The base is 45cfbe28 (the `_row_weights`
memo, rebased on main 8484d13f), run from a worktree that uses the head's
compiled extensions. The new kernel is a TU of its own, and the base code
never calls it.

### Measured first

Each keyed `_tables` call does five things in turn:

1. it dedups the asked triples (`_unique_rows`);
2. it keys and looks up the distinct ones (`representatives`);
3. it unpacks the representatives it found;
4. it counts the merged rows;
5. it dedups the representatives again (`_unique_tri`) before the memo.

At 32 radials with the switch on, steps 2 to 5 (`representatives` plus the
second dedup) took 0.65 s and `_unique_rows` took 0.25 s, so 0.91 s of a
7.5 s fill. This was measured by wrapping the functions in `k1.py`, with no
profiler running.

A numpy rewrite could not have reached the 0.5 s bar: the row max, the
rounding, the unpack and the merged count together come to about 0.45 s.

The first C++ build replaced steps 2 to 5 (`assign`). It cost 0.22 s and
saved only 0.43 s, which is under the bar. Folding the exact dedup into the
same pass (`assign_asked`) brought the total to 0.44 s, still without a
gain, because both hashes miss cache. Adding the factorize kernel's
technique fixed that: hash a block of 32 points ahead and prefetch their
table slots, in both tables. The fused pass now costs 0.28 s where the
numpy route cost 0.91 s.

### What it is

`_accel_triple_keys.cpp`, class `TripleKeyMap`, used by `_TripleKeys` when
the accelerator has it. It reproduces the numpy route to the bit:

- **The key** is `_key_round`'s own spelling: `frexp`, `ldexp`,
  `floor(|y| + 0.5)`, `copysign`, then `+ 0.0`. The GCC/clang builds use
  `-ffp-contract=off`, and this TU switches MSVC's `/fp:fast` off.
- **A found representative** comes back exactly as the numpy map packs it
  into complex (`rho + 1j*z`, `z'`) and unpacks it. That round trip is not
  the identity: a z of `-0.0` reads back `+0.0`, and an infinite z turns
  rho into NaN. A representative made in the current call comes back raw.
- **Equality** follows numpy's `!=`. `-0.0` is folded onto `0.0`. A NaN key
  is a class of its own and is never stored, and a NaN representative is a
  group of its own.
- **Memory:** the class map is about 72 B a class, against about 146 B
  before.

### Gates

- **Hard gate, all 10 decks of `decks.txt`** (`keygate.sh`, `kgcmp.py`).
  All are SAME for the switched-on head against both the numpy route
  (`_TRIPLE_KEYS_ACCEL=0`) and base 45cfbe28. The comparison covers:
  - the buried-fill Z (sha1);
  - Zin;
  - every `_TRIPLE_KEY_STATS` counter;
  - a hash chain of every representative block handed to `designed_rows`,
    call by call, which fixes the representatives and their first-seen
    order.

  With the switch off, the head's Z is identical to base on all 10 decks.
  Asymmetric 16 and radial 16 d6 still decline.
- **Twin tests** (`tests/test_cross_triple_reuse_2237.py`):
  - `assign` against the numpy route, call by call: representatives,
    groups, inverse and counters, as raw bytes, with merge on and off. The
    inputs are adversarial rows: twins a few ulps apart, repeats across
    calls, signed zeros, NaN and infinite rows, an all-zero row, and
    magnitudes 1e-6 to 1e5.
  - `assign_asked` against `_unique_rows`, then `classify`, then
    `rinv[inverse]`.
  - The keyed fill through a spy: it counts `TripleKeyMap` calls equal to
    the keyed calls, and checks Z and the counters equal to the numpy
    route's.
- **The sse2 build:** the twin tests pass with
  `MOMWIRE_FORCE_VARIANT=sse2`, and a probe test in that run printed the
  loaded module as `_accelerators_sse2`.
- **Timing** (`timing2.sh`, `results/target2/timing2.jsonl`). Paired and
  interleaved, 2 repeats, buried-fill wall time, base 45cfbe28 against the
  head:

| N | switch | base | head | x | peak RSS base -> head |
|---|---|---|---|---|---|
| 16 | off | 7.54 / 7.49 s | 7.54 / 7.48 s | 1.00 | 375 / 374 -> 373 / 349 MB |
| 16 | on | 2.72 / 2.74 s | 2.60 / 2.58 s | 1.05 | 310 / 310 -> 314 / 314 MB |
| 32 | off | 24.33 / 24.62 s | 24.41 / 24.26 s | 1.01 | 504 / 534 -> 509 / 508 MB |
| 32 | on | 7.42 / 7.47 s | 6.82 / 6.81 s | 1.09 | 391 / 388 -> 399 / 387 MB |

At 32 radials the switched-on fill drops by 0.63 s. With the switch off
the fill does not change.

Files: `k1.py` (the measurement split), `keygate.py`, `keygate.sh`,
`kgcmp.py` and `timing2.sh`; results in `results/target2/`.

## 2026-12-05: the switch in the bs2 executables (the C++ crossing serve)

Haswell (4 cores, 8 threads), idle apart from these runs. Base: main
902b1035. Head: this branch, built with `make build` (the extension) and
CMake (the executables, `-DMW_EXE_NO_PYTHON=ON -DMW_EXE_BASIS=bspline_nec5`,
avx2 and sse2, OpenBLAS from `standalone/build_openblas.sh` at the wheels'
commits). Decks: the 10 of `decks.txt`, written as `.nec` files by
`exe_decks.py`.

### What the executable's fill was, and what changed

The executables' bs2 buried fill (`_bspline_crossing_core.cpp` over
`_crossing_split_inline.h` / `_crossing_shared_inline.h`) was already
`_main_split`'s twin, structure for structure: the same cluster trees and
admissibility partition, near pairs on the dense axes and far ones on the
coarse axes, `dense_beats_aca` term for term, the sheet plan from the direct
specs, the direct groups under the 600 k pair budget through one exact-triple
memo, ACA per kernel with its samples through the same memo, and its Z was
Python's to the bit. The differences were only the keyed ones: no
`_keyed_pays`, no keyed rho count, no class map, and the sheets always
planned. (It also never restricts what the last group retains, `keep=`:
that changes memory, never a hit, so never a bit.) So the port is the keyed
step alone:

- `TripleKeyMap` moved, unchanged, into `_triple_keys_core.h`, which the
  binding (`_accel_triple_keys.cpp`) and the crossing serve both include;
- `split_specs` asks a `keyed` hook with the near specs before it routes a
  far block (`keyed_pays`: the first 600 k pairs, classes <= 0.8 of their
  distinct exact triples, through a fresh map's `assign_asked`);
- `dense_beats_aca(key_bits)` counts rho rounded by `key_round_one`;
- under a keyed `main_split`, `BlockEval::keys` makes `tables` /
  `table_index` (the direct groups, the ACA samples) ask
  `assign_asked`, then `designed_index` over the representatives' distinct
  rows, as `_tables_keyed` asks `designed_rows`; the ends ask exactly;
- the keyed fill takes the empty sheet plan.

The switch reaches the fill through `ni_eval::Features::cross_triple_reuse`.
Its reach stays 1, so it has no EXE_FEATURES row: a SHIPPED executable
refuses it ("cross_triple_reuse is not certified for this executable; it
runs only in the Python route", exit 2, checked). A CERTIFICATION build
(`-DMW_EXE_CERTIFY=cross_triple_reuse`, momwire#1911's EXE_CERTIFYING) runs
it and stamps line 2 as the drop-in does past its reach:
`momwire 0.101.1 bs2 avx2 +cross_triple_reuse uncertified on this platform`.
Python's `_served` notes only `pair_reuse` and `rotational_symmetry`, so
neither route prints a served note for this switch.

### Gate 1: switch off, the executables are main's to the byte

`exe_gate.py` (`results/exe/cmp_*.txt`): printout bytes and every run array
(`y`, `coeffs`, `v_applied`, `v_gap`, `i_port`, `i_source`, MW_EXE_ARRAYS).
Base avx2 against head certification avx2, against head shipped avx2, and
base sse2 against head certification sse2: all 10 decks SAME, 0 differ.

### Gate 2: switch on, the executable is Python's

The repo's exe-vs-Python bar for the bs2 executables on Linux is bytes
(`scripts/core_split/exe_compare.py`: every printout equal byte for byte, and
the C++ route's arrays equal the fallback's). Against
`printout_compare.python_printout` (what `momwire-nec5-bs2` writes), the
switch on in both:

| deck | printout | arrays | abs(dZin)/abs(Zin) exe vs Python, avx2 / sse2 | on vs off (exe), avx2 / sse2 |
|---|---|---|---|---|
| radial 8 | SAME | SAME | 0 / 0 | 1.57e-11 / 1.56e-11 |
| radial 16 | SAME | SAME | 0 / 0 | 1.35e-11 / 1.35e-11 |
| radial 32 | SAME | last bits | 4.3e-16 / 1.8e-16 | 6.95e-11 / 6.95e-11 |
| radial 16 d6 | SAME | SAME | 0 / 0 | 0 (declined) |
| radial 8 r0.002 | SAME | SAME | 0 / 0 | 6.96e-12 / 6.91e-12 |
| radial 16 r0.002 | SAME | SAME | 0 / 0 | 1.44e-11 / 1.44e-11 |
| asym 16 | SAME | SAME | 0 / 0 | 0 (declined) |
| flat 16 | SAME | SAME | 0 / 0 | 8.53e-11 / 6.14e-11 |
| stub 8 | SAME | SAME | 0 / 0 | 3.1e-17 / 2.2e-16 |
| stub 16 | SAME | SAME | 0 / 0 | 3.3e-16 / 1.9e-16 |

Every printout is Python's to the byte, line 2 included. radial 32's last
bits are NOT this change: switch OFF, main's executable differs from Python
the same way (arrays 1.5e-16 avx2, 3.3e-16 sse2, printout SAME;
`cmp_base-avx2_off__python_off.txt`), and through the in-process stages hook
its off buried Z differs from Python's in 1,827 of 2.13 M entries at
2.2e-18 of max|Z|, with every route counter equal. It is a pre-existing C++
vs Python difference at 184 ACA blocks; the on-against-off drift is the
README's Python figure on every deck (radial 32 7.0e-11, flat 16 8.5e-11).

asym 16 and radial 16 d6 decline in both routes: their switched-on
executable output is the switched-off one's bytes but line 2.

In process (`tests/test_cross_triple_reuse_cxx_2237.py`, the buried stages
hook): the C++ buried Z is Python's switched-on Z to the bit on 8 radials
(one radius and two) and the 8-radial stub, and every counter Python keeps
(`_ROUTES`' keyed / declined / far ACA / far dense, `_TRIPLE_KEY_STATS`'
calls, asked, distinct, classes, merged, evaluated, sample rows and classes)
is the C++ fill's. Radial 32 on: 168,242 classes and 2,721,891 merged in
both, the figures of Gate 4 above.

### Gate 3: timing (the executables, certification build)

`exe_timing.sh`, `results/exe/timing.jsonl`: radial 16 and 32, off and on
interleaved, 2 repeats, MOMWIRE_TIMES's fill stage and the process wall, the
executable's default 4 threads, the Sommerfeld store off.

| N | build | fill off | fill on | x | wall off -> on |
|---|---|---|---|---|---|
| 16 | avx2 | 13.14 / 13.29 s | 4.43 / 4.43 s | 3.0 | 13.2 / 13.4 -> 4.5 / 4.5 s |
| 16 | sse2 | 14.26 / 14.26 s | 4.92 / 4.90 s | 2.9 | 14.4 / 14.4 -> 5.0 / 5.0 s |
| 32 | avx2 | 26.28 / 26.28 s | 10.75 / 10.73 s | 2.45 | 26.6 / 26.6 -> 11.1 / 11.0 s |
| 32 | sse2 | 29.02 / 29.07 s | 12.04 / 12.04 s | 2.4 | 29.4 / 29.4 -> 12.4 / 12.4 s |

The sse2 build is the one an sse2-only PC picks. Peak RSS was not measured here.

Files: `exe_decks.py`, `exe_gate.py`, `exe_timing.sh`; results in
`results/exe/` (comparisons, the shipped build's refusal, timing).

## 2026-12-05: risk 7, a coarse key for 7-figure decks: step 0 says no

Steve asked for the keyed cross triples to work on decks whose coordinates
EZNEC printed, at least optionally. EZNEC writes GW coordinates to about 7
significant figures (%G: `10.48226`, `.0127`), so a rotated radial is
congruent only to about 5e-7 relative a coordinate, and the 2^-40 key merges
nothing (such a fill declines). The plan was a separate opt-in switch,
`cross_triple_coarse`, keying the same fill at coarser bits. Its acceptance
condition: the coarse key's drift against the switch-off fill of the SAME deck
at least 3x below the deck's own print rounding (Zin of the printed deck
against the full-precision deck, both off) and below `LAST_DIGITS_DRIFT`
(1e-6), at bits that still recover most of the full-precision class count.

**No bits value meets it, so the switch was not built.**

Rocketlake, `OMP_NUM_THREADS=4`, main 902b1035. `run.py --digits g7` is the
EZNEC printer (7 significant figures, %G, trailing zeros and a leading zero
dropped); `--digits 6` six decimals; `17` full precision. `S7_BITS`
(measure-only, in `run.py`) keys the exact switch's fill at 2^-S7_BITS: the
key, the decline's sample and the far blocks' keyed rho all move together,
as the coarse switch would have. Every figure is |dZin|/|Zin| against the
switch-off fill (sheets as default) of the same deck; "classes" is against the
full-precision deck's at 2^-40 (16 radials 94,221, 32 radials 168,242:
fills 2.59 s and 6.88 s against 7.54 s and 24.24 s off). Buried-fill wall
time in seconds. Full table: `results/risk7/step0_table.md`.

| deck | print rounding | off | 2^-24 | 2^-22 | 2^-20 | 2^-18 | 2^-16 |
|---|---|---|---|---|---|---|---|
| g7 radial 8 | 6.9e-8 | 2.57 s | | 1.22x, 1.36 s, 7.7e-9 | 1.06x, 1.24 s, 1.1e-8 | 1.01x, 1.27 s, 1.1e-8 | 1.00x, 1.19 s, 1.2e-8 |
| g7 radial 16 | 6.9e-8 | 8.40 s | 2.96x, 5.69 s, 8.0e-10 | 2.19x, 4.60 s, 4.6e-9 | 1.38x, 3.56 s, **3.2e-8** | 1.09x, 2.91 s, **4.6e-8** | 1.02x, 2.80 s, **4.9e-8** |
| g7 radial 16 r0.002 | 6.6e-8 | 15.62 s | | 2.18x, 8.14 s, 4.4e-9 | 1.38x, 6.04 s, **3.3e-8** | 1.09x, 4.92 s, **4.9e-8** | 1.02x, 4.67 s, **5.0e-8** |
| g7 radial 32 | 3.3e-8 | 23.40 s | 4.08x, 17.17 s, 1.5e-9 | 2.42x, 12.67 s, **6.0e-8** | 1.39x, 11.85 s, **3.9e-8** | 1.10x, 8.00 s, **5.4e-8** | 1.02x, 7.46 s, **6.4e-8** |
| d6 radial 16 | 1.9e-8 | 7.00 s | declines | 1.45x, 3.69 s, **1.2e-7** | 1.11x, 3.15 s, **1.3e-7** | 1.03x, 2.97 s, **1.5e-8** | 1.00x, 2.77 s, **1.8e-8** |
| d6 radial 32 | 3.0e-9 | 22.61 s | declines | 1.53x, 10.15 s, **1.4e-8** | 1.14x, 8.61 s, **9.0e-9** | 1.03x, 8.13 s, **7.5e-7** | 1.00x, 7.68 s, **9.2e-9** |

Bold: not 3x below the deck's print rounding. The only bits under the bar on
every 7-figure deck is 2^-24, where the classes are 3.0x (16 radials) and
4.1x (32) the full-precision count and the fill gains 1.5x and 1.4x, against
2.9x and 3.5x on a full-precision deck. On 6-decimal decks no bits is under
it: 2^-24 declines (sample fractions 0.83 and 0.80), and every coarser key
drifts above the print rounding, up to 7.5e-7 (32 radials at 2^-18), within
a factor of 1.3 of `LAST_DIGITS_DRIFT`.

Why, from the split (`step7_0dec.sh`, `results/risk7/decompose_table.md`:
no sheets, the far blocks routed on exact rho against on keyed rho):

- **The key alone moves Zin by about the print rounding.** A member takes
  its representative's exact values, and the twins of a printed deck differ
  by the print rounding, so each merge substitutes a geometry perturbed by
  that much: 3.2e-8 (16 radials, 2^-20) and 5.1e-8 (32) on g7 with the route
  held exact. That is the same order as the print rounding by construction,
  never 3x below it, whatever the bits.
- **The keyed-rho route adds erratic jumps.** A partly merged fill feeds far
  blocks samples from mixed geometries: g7 32 at 2^-22 goes from 6.3e-9 (key
  alone) to 6.0e-8, with max|dZ| 2.8e-9 of max|Z| on entries ~1e-9 of it;
  d6 16 at 2^-20 from 1.4e-8 to 1.3e-7. So the drift is not monotone in the
  bits.
- **Coarse keys merge genuinely distinct triples.** On full-precision decks
  2^-20 and finer keep the exact key's classes (to 0.12 %) and Zin (within
  1.1e-12), but 2^-18 moves 32 radials 9.6e-9 (the exact key: 7.0e-11), and on
  d6 32 radials the key alone at 2^-18 moves Zin 7.4e-7.

The decline at the coarse bits still declines the asymmetric control: asym
16 samples 0.99-1.00 at every bits, g7 and full precision, byte-identical to
off.

Not built, and why it is a decision rather than a tuning: any key that merges
a printed deck's twins substitutes one radial's geometry for another's, which
is the print rounding itself. A route that meets "well below the print
rounding" has to remove the rounding before the fill, not merge across it:
for example a pre-pass that recognises wires congruent under a rotation to
within the print tolerance and snaps them to exact copies, after which the
2^-40 key merges as on a full-precision deck. That changes the answer by the
print rounding (to the design the user meant), which is Steve's call.

Files: `run.py` (`--digits g7`, `S7_BITS`), `step7_0.sh` + `step7_0.plan`
and `step7_0cmp.py` (the table), `step7_0dec.sh` + `step7_0dec.plan` and
`step7_0deccmp.py` (the split); results in `results/risk7/` (the Z `.npy`
files are not committed).

## 2026-12-05: step 8, snap rotated copies (`snap_congruent`)

Steve chose option 1 of the risk-7 report: make a printed deck's rotated
copies exact before the fill, opt-in. The keyed fill is untouched; the snap
is a geometry pre-pass, `src/momwire/_snap_congruent.py`, run in
BSplineSolver's constructor right after the polylines are read and before
the ground contact, the junctions or any fill reads a coordinate.

**The switch.** `snap_congruent` (`MOMWIRE_X_SNAP_CONGRUENT`, the keyword
`snap_congruent`): reach 1, python, bs2 only, not offered, not default,
drift 3e-10. It is independent of `cross_triple_reuse`: snap alone only
changes the geometry; with both on, the keyed fill sees exact copies and
merges as on a full-precision deck.

**What it snaps.** About each vertical axis (a vertical line a wire of the
deck stands on), the other wires are grouped by profile (vertex count, and
per vertex the distance from the axis and the height, within the bar). A
group that a rotation by 2*pi/N maps onto itself within the bar
(`_rotational_symmetry._try_partition`, the sector route's matcher) is
snapped: each orbit's profile is the MEAN of its N members rotated back,
then made mirror-symmetric where one vertical plane maps the orbit onto
itself (the radials of a field each lie in one), and the N copies are that
profile turned by exactly 2*pi*s/N (exact at multiples of pi/2). Orbits that
share a wire end off the axis take one mirror plane, so the end stays one
point. The rotations are applied element by element, so two wires that share
an end compute the same bits for it.

**What it leaves alone, byte for byte:** a group no rotation maps within the
bar (one radial 10x the bar out leaves its whole group as written), the axis
wires, an orbit already exact to 1e-9 of the extent (a deck written at full
precision, or the C2 head printed exactly, next to radials that do snap),
and a deck with no vertical wire. An axis is also left as written, and
counted (`SNAP_STATS["refused"]`), when the snap would move a vertex past
the bar, change which wire ends momwire's junction rule (1e-9 m) joins, or
move a vertex across the ground contact band. A feed is a wire index and a
position along it, so it rides with its wire.

**The bar: 2e-6 of the deck's extent** (its largest coordinate magnitude, as
the sector route reads it). A coordinate printed to 7 significant figures is
off by at most 5e-7 of its own magnitude, so by at most 5e-7 of the extent;
x and y together by 7.1e-7; two copies' rotated vertices by at most 1.41e-6
of the extent. 2e-6 holds that worst case with 1.4x margin; the sector
route's 1e-6 does not. Six decimals are off by 5e-7 m a coordinate, inside
2e-6 of any extent past 0.71 m. Measured moves: 2.4e-6 to 4.4e-6 m on the
7-figure decks (12 m extent, bar 2.4e-5 m), 4.7e-7 to 7.3e-7 m at 6
decimals. The asymmetric control's 1 % is 5,000x the bar.

**Visibility.** `SNAP_STATS` (decks read and snapped, orbits read about a
snapped axis, wires moved, axes refused, largest vertex move) and the
solver's `snapped_congruent` (a `Snap`: polylines, wires moved, orbits,
largest move, refusal). Line 2 of a printout names the switch when it is on
(the registry's stamp), but there is no served note: `_served.NOTED` holds
two names because the NEC-4.2 and NEC-2D headers have exactly two blank lines
for notes (`tests/test_served_notes_2186.py`), so a third note is a header
format decision, not this change's.

### Measurements

Rocketlake, `OMP_NUM_THREADS=4`; `step8.sh` + `step8.plan`, `step8cmp.py`,
results in `results/step8/` (Z `.npy` not committed). `run.py --phase P`
turns the radial field by P degrees: at phase 0 radial 0 prints exactly
(`6 0`, `12 0`) and the copies' rounding is mirror-symmetric, which flatters
two of the alternatives below, so the gates also run at 7 degrees.

**Gate 2, snapped decks with `cross_triple_reuse` on** (classes and fill
against the full-precision deck at the same phase; |dZin|/|Zin|):

| deck | moved | classes (d17) | fill s unsnapped -> snapped (d17) | snap's dZin | vs d17: unsnapped / snapped | print rounding |
|---|---|---|---|---|---|---|
| g7 radial 8 | 16 | 55,430 (57,160) 0.970 | 2.57 -> 1.22 (1.10) 1.11 | 1.3e-13 | 6.862e-8 / 6.862e-8 | 6.9e-8 |
| d6 radial 8 | 16 | 55,431 0.970 | 2.03 -> 1.23 1.12 | 2.1e-11 | 6.864e-8 / 6.862e-8 | 6.9e-8 |
| g7 radial 16 | 32 | 94,231 (94,221) 1.000 | 8.35 -> 2.84 (2.59) 1.10 | 1.3e-11 | 6.901e-8 / 6.902e-8 | 6.9e-8 |
| d6 radial 16 | 32 | 94,227 1.000 | 6.58 -> 2.84 1.10 | 1.8e-11 | 1.855e-8 / 1.857e-8 | 1.9e-8 |
| g7 radial 32 | 64 | 168,256 (168,242) 1.000 | 23.41 -> 7.21 (6.85) 1.05 | 6.5e-11 | 3.326e-8 / 3.321e-8 | 3.3e-8 |
| d6 radial 32 | 64 | 168,257 1.000 | 20.77 -> 7.18 1.05 | 5.1e-11 | 3.003e-9 / 2.967e-9 | 3.0e-9 |
| g7 radial 16 r0.002 | 32 | 187,235 (187,222) 1.000 | 15.67 -> 4.68 (4.36) 1.07 | 1.5e-11 | 6.621e-8 / 6.622e-8 | 6.6e-8 |
| d6 radial 16 r0.002 | 32 | 187,253 1.000 | 12.24 -> 4.71 1.08 | 1.2e-11 | 1.814e-8 / 1.815e-8 | 1.8e-8 |
| g7 radial 8 r0.002 | 16 | 109,102 (112,286) 0.972 | 4.75 -> 2.13 (1.90) 1.12 | 1.2e-11 | 7.035e-8 / 7.034e-8 | 7.0e-8 |
| d6 radial 8 r0.002 | 16 | 109,004 0.971 | 3.77 -> 2.12 1.12 | 2.5e-11 | 7.036e-8 / 7.034e-8 | 7.0e-8 |
| g7 radial 16, 7 deg | 32 | 94,219 (94,226) 1.000 | 10.07 -> 2.80 (2.68) 1.05 | 9.0e-12 | 1.858e-8 / 1.858e-8 | 1.9e-8 |
| d6 radial 16, 7 deg | 32 | 94,236 1.000 | 9.91 -> 2.81 1.05 | 9.4e-12 | 1.391e-8 / 1.390e-8 | 1.4e-8 |
| g7 radial 32, 7 deg | 64 | 168,312 (168,327) 1.000 | 30.38 -> 7.09 (6.96) 1.02 | 4.6e-11 | 1.420e-8 / 1.417e-8 | 1.4e-8 |
| d6 radial 32, 7 deg | 64 | 168,309 1.000 | 30.27 -> 7.12 1.02 | 4.5e-11 | 6.838e-9 / 6.804e-9 | 6.8e-9 |
| g7 radial 16 r0.002, 7 deg | 32 | 187,010 (187,025) 1.000 | 18.87 -> 4.63 (4.49) 1.03 | 9.9e-12 | 2.005e-8 / 2.005e-8 | 2.0e-8 |

- **Classes** are the full-precision deck's to 0.02 % at 16 and 32 radials,
  and 3 % FEWER at 8 (not investigated; a guess is the exact quarter turns,
  whose twins the full-precision deck's cos/sin rounding can split). The
  keyed fill is 1.02-1.12x the full-precision deck's time, and 1.7-4.3x
  faster than the unsnapped deck, which declines (2.9-4.3x at 16 and 32
  radials).
- **The snap moves Zin by at most 6.5e-11**, 3 to 4 decades under the print
  rounding. That is the mean's doing: a rotationally symmetric structure's
  Zin reads its N copies, to first order, only through their mean, so
  replacing each copy by the mean changes Zin at second order in the move.
  It follows that the snap does not bring Zin nearer the full-precision
  deck's either: the snapped deck sits at the unsnapped deck's distance
  from it, the print rounding, to within 3.6e-11. **Against the brief's
  "at least as close" that is a tie, not a pass:** snapped is closer on 8
  decks, equal to four digits on 3, and FARTHER on 4, by at most 2e-11
  (radial 16 at 6 decimals: 1.855e-8 against 1.857e-8). A snap cannot move Zin toward the
  design by more than its own second-order drift; a real improvement would
  need the true coordinates, which the deck does not carry.
- **The choices, measured** (both switches on, `noang` / `ref` / `nomirror`):
  - Angles each member's own (`_SNAP_ANGLES=0`) instead of exactly 2*pi*s/N:
    at 16 and 32 radials the snap refuses itself (a radial's two legs read
    different angles, so their shared end would part), the deck runs as
    written and nothing merges; at 8 radials it snaps and merges 57,156
    classes against 55,430. Exact angles are needed.
  - Sector 0's profile (`_SNAP_PROFILE=reference`) instead of the mean: at
    phase 0 it looks best (Zin within 1e-11 of the full-precision deck),
    but only because radial 0 prints exactly there. Turned 7 deg it moves
    Zin 1.15e-7 (16 radials) and 7.0e-8 (32) from the full-precision deck,
    5-6x the print rounding, because one copy's rounding is copied into all
    N coherently.
  - No mirror step (`_SNAP_MIRROR=0`): equal at phase 0, but turned 7 deg
    158,257 classes against 94,226 (16 radials) and 303,678 against 168,327
    (32), the fill 4.1 and 10.0 s: the mean leans each radial off its
    vertical plane by ~1e-7 rad, so mirror-image pairs, which the key merges
    on a full-precision deck, stay apart.

**Gate 1, off.** With the snap off (variable unset), the buried fill's Z
(sha1 of dtype, shape and bytes) and Zin are the same as main 902b1035's on
all 10 `decks.txt` decks, default and with `cross_triple_reuse` on: 20/20,
`snap` counters all 0 (`shacmp.py`).

**Gate 3, controls** (Z sha against the switch-off fill):

| deck | snap | snap + reuse |
|---|---|---|
| asym 16 (g7, d17) | 0 wires, Z identical | 0 wires, declines, Z identical |
| one radial 10x the bar out (`offby`, g7, d17) | 0 wires, Z identical | 0 wires; g7 declines, Z identical |
| flat 16 d17 (C2 head, radials exact) | 0 wires, Z identical | 0 wires |
| flat 16 g7 | 32 wires (the radials; the head stays as written), Zin 3.8e-11 | 192,082 classes (d17 192,146) |
| flat 16 g7, 7 deg | 32 wires, Zin 3.4e-12 | 268,196 classes (d17 268,205) |
| stub 8 / 16 g7 (#2192's shape) | 8 / 16 wires, Zin 1.1e-12 / 1.2e-12 | 12,384 classes (d17 12,384) |

**Gate 4, timing** (`step8_timing.plan`: paired, interleaved, 2 repeats, g7,
the buried fill's wall; load 5.5 before the set from killed runs settling,
3.0 after):

| N | off | reuse only | snap only | snap + reuse | peak RSS off / reuse / snap / both |
|---|---|---|---|---|---|
| 16 | 8.44 / 8.37 s | 8.43 / 8.39 s | 8.79 / 8.78 s | 2.82 / 2.83 s | 397 / 389-400 / 372 / 317 MB |
| 32 | 23.35 / 23.41 s | 23.34 / 23.26 s | 28.58 / 28.43 s | 7.26 / 7.22 s | 530-543 / 523-550 / 524-542 / 385-398 MB |

Reuse alone declines the printed deck (= off). Snap alone is SLOWER, +4 %
and +22 %: the exact copies make the sheet planner plan plane sheets
(32 radials: 20 planes, 1,764 sheets built against 26), which on this
machine cost more than they serve; the full-precision deck does the same
(its off fill builds 1,118). That is the planner's behaviour on any exactly
symmetric deck, not the snap's cost; the keyed fill skips the sheets. The
snap itself takes 3.6 ms (16 radials) and 7.8 ms (32).

**Gate 5, tests:** `tests/test_snap_congruent_2237.py` (12): the binding and
registry row; a 7-figure field snapped to exact rotations with the crossing
ends shared to the bit and the junction partition unchanged; the turned
field made mirror-symmetric (and not, with the mirror step off); asymmetric,
one-radial-off and full-precision fields byte for byte unmoved; the exact C2
head unmoved beside radials that snap; a snap that would part a junction
refused and counted; through the drop-in, off runs no snap, on the counters
say it ran and the keyed classes halve, and turned the classes are the
full-precision deck's within 1 %; the asymmetric deck snapped is its Z to the
bit. With `snap` stubbed to the identity, the four count-based tests fail
(checked).

**Gate 6, suites** (Rocketlake, `-n 4`, the feature commit): default
16,168 passed, 1,391 skipped, 4 xfailed (main's 16,156 plus the 12 new);
`-m integration` 3,949 passed, 1 skipped, 2 xfailed; `-m slow` 975 passed,
44 skipped; ruff 0.16.5 `check` and `format --check` clean. The first default
run failed three tests, all the registry's own bookkeeping: the support
matrix wants a feature's `paths` tracked by git (they were, once committed),
and the old-basis-name census counts the new row's `solvers=("bspline",)`,
so its allowance for `_features.py` (the solver family `bspline`) went from
21 to 22.

**The executables.** They read the deck themselves and never run this
Python, so the nec5-bs2 and nec42-bs2 exes need their own copy of the
pre-pass, on their wire list before geometry, for the C++ keyed fill to
merge printed decks: the vertical-seed axes, the profile grouping, the
rotation match (the sector route's `_try_partition`, a k-d tree or an
O(n^2) scan), the mean and mirror step with the same element-by-element
turns, and the junction-rule and ground-contact checks. Bit-equal to Python
needs the same cos/sin (glibc on Linux; MSVC's differ, so Windows would hold
a tolerance, as momwire's win32 gates do). Until then the switch is reach 1.

Files: `src/momwire/_snap_congruent.py`; `bspline.py` (the keyword and the
call); `_features.py` (the row); `tests/test_snap_congruent_2237.py`;
`run.py` (`--phase`, the `offby` deck, `S8_KNOBS`, the snap counters);
`step8.sh`, `step8.plan`, `step8_timing.plan`, `step8cmp.py`, `shacmp.py`.

## 2026-12-05: folded into `pair_reuse`

Steve: "Fold cross triple into pair reuse". The keyed cross family is now
part of `pair_reuse`; there is no separate switch.

### What changed

- **One switch.** `pair_reuse` on (the keyword, `MOMWIRE_X_PAIR_REUSE=1`, or
  a `CM momwire: pair_reuse` card) keys the buried cross family in Python and
  in the nec5-bs2 and nec42-bs2 executables. The `cross_triple_reuse` row,
  keyword, contextvar (`_near_interface._CROSS_TRIPLE_REUSE`), lever and
  certification branch (CMake `MW_EXE_CERTIFY=cross_triple_reuse`) are gone.
  Python: `BSplineSolver._crossing_context` hands the fill
  `CrossingContext.cross_keyed = self._reuse_on` (razor2p's context leaves it
  False). C++: `main_split` reads `ni_eval::active_features().pair_reuse`.
- **TEST-ONLY escapes**: `_crossing_fill._KEYED_CROSS` and its C++ twin
  `bspline::set_keyed_cross` (the extension's `bspline_keyed_cross`) run
  `pair_reuse` with the family exact.
- **The removed variable.** `MOMWIRE_X_CROSS_TRIPLE_REUSE` joins
  `_features.REMOVED_ENV`, as 0.100.0's per-family spellings did; the table
  now names each variable's release (0.102.0 here, the next minor; it never
  shipped in a release) and the executables' copy has three columns. Set,
  it is ignored, with "MOMWIRE_X_CROSS_TRIPLE_REUSE was removed in 0.102.0
  and is ignored; use MOMWIRE_X_PAIR_REUSE" (a FutureWarning in Python, one
  stderr line from an executable).
  *Addendum 2026-12-06:* Steve chose "never released" over a deprecation
  release, since no release had the switch. A table row whose release is ""
  prints "MOMWIRE_X_CROSS_TRIPLE_REUSE was never released and is ignored;
  use MOMWIRE_X_PAIR_REUSE" instead (`_features.removed_env_note`, and the
  executables' second sentence).
- **Served note and fill report.** A buried fill that keyed reports
  `pair_reuse` served with one family, `cross` (distinct exact triples
  asked, evaluated, reused), and the note reads
  ` momwire: pair_reuse used (buried cross family keyed)` in its one line.
  Every main sandwich declining reads `not used - the buried cross family
  repeats too little to key`; no crossing main sandwich, the old `the buried
  fill does not read the hint`. Same bytes from the executables
  (`_served_note.h` now carries a detail), and MW_EXE_TIMES prints
  `cxx: cross family keyed K, declined D`.
- **Drift.** pair_reuse's bspline family stays at 2e-9; on against off, the
  keyed family included, the ten decks measure at most 8.5e-11 (below).

### Gates (Haswell i7-4770K, 2026-12-05)

Base: main a3877ee8 (worktree `~/mw-fold-base`, its own `make build`, run
through `PYTHONPATH`). Head: this branch. Executables: shipped nec5-bs2
builds (no certification flag), avx2 and sse2, `~/ob-2237cpp`'s OpenBLAS.
`fold_gates.sh` runs `exe_gate.py` (now `GATE_ENV`, default
MOMWIRE_X_PAIR_REUSE, and Python's keyed counters); comparisons in
`results/fold/`. Buried decks: `decks.txt`'s ten (`exe_decks.py`). Free-space
decks: the existing reuse test decks (tests/test_standalone_nopython.py's
`_BS2_REUSE_DECKS` and `_BS2_IMAGE_DECK` over PEC and Sommerfeld, and
tests/test_served_notes_2186.py's `pair(2)`), seven.

After the rebase onto main ca6cbe3f (momwire#2251, `snap_congruent`:
Python only, off by default), the head Python route was re-run on radial 8,
radial 8 r0.002, asym 16 and stub 8, pair_reuse on and off: printouts and
arrays byte-identical to the pre-rebase head's. No C++ changed in that range.

| gate | result |
|---|---|
| pair_reuse off, buried, exe base vs head, avx2 / sse2 | 10/10 printouts and arrays byte-identical |
| pair_reuse off, buried, Python base vs head, avx2 / sse2 | 10/10 byte-identical |
| pair_reuse off, free-space, exe and Python base vs head, avx2 / sse2 | 7/7 byte-identical each |
| pair_reuse on, free-space, exe and Python base vs head, avx2 / sse2 | 7/7 byte-identical each |
| pair_reuse on, buried, shipped exe vs Python (head), avx2 / sse2 | 10/10 printouts byte-identical, line 2 and the note included; arrays identical but radial 32's last bits (4.3e-16 avx2 / 2.1e-17 sse2), which main's off route shows too (1.5e-16 / 3.3e-16) |

The keyed path RAN: per deck, the executable's MW_EXE_TIMES count and
Python's `_ROUTES` agree, keyed / declined: radial 8, 16, 32 and flat 16
1 / 0; the two-radius decks 2 / 0; the stubs 2 / 1 (keyed: their note reads
used); asym 16 and radial 16 d6 0 / 1, so both decline in both routes and
print `not used - the buried cross family repeats too little to key`.

Drift, Python pair_reuse on vs off (avx2; sse2 the same to two digits):
flat 16 8.53e-11, radial 32 6.95e-11, radial 8 1.57e-11, radial 16 r0.002
1.44e-11, radial 16 1.35e-11, radial 8 r0.002 6.97e-12, stubs 3.8e-14, and
2.8e-15 on the two declining decks (the same-edge Toeplitz form alone).
Every printout but flat 16's is off's from line 4 on; flat 16 moves one
current's last digit, as the certification gate measured.

### Timing: pair_reuse on, main vs this branch, shipped sse2 nec5-bs2

`fold_timing.sh`: paired, interleaved (base first on odd repeats, head first
on even), 3 repeats, the executable's default 4 threads, the Sommerfeld
store off, MOMWIRE_TIMES's fill line and the wall time. Load 0.09 before,
3.8 after (the runs' own).

| deck | fill main | fill head | x | wall main -> head |
|---|---|---|---|---|
| radial 16 | 14.33 / 14.31 / 14.31 s | 4.89 / 4.90 / 4.92 s | 2.92 | 14.4 -> 5.0 s |
| radial 32 | 29.09 / 29.12 / 29.10 s | 12.03 / 12.05 / 12.15 s | 2.41 | 29.5 -> 12.4 s |

### CI: where the keyed family is certified

`tests/fixtures/bs2_buried_cross_reuse_2237/radial8_pair_reuse.nec`: an
invented vertical over 8 radials sloping into the soil (204 segments, full
precision), carrying `CM momwire: pair_reuse`. Every fixture gate that walks
tests/fixtures answers it with pair_reuse on, executable against launcher:
standalone.yml's Linux bs2 (avx2 and sse2) and razor2p jobs, linux-nec42-bs
(nec42-bs2 avx2 and sse2), windows-nopython (MSVC, avx2 and sse2, held to
PRINTOUT_RTOL_WIN32), windows-single (MinGW single file, not on PRs),
macos-nopython (PRINTOUT_RTOL_MACOS), windows-static.yml's gates, and the
arm64 dispatch. `tests/test_standalone_nopython.py::
test_bs2_pair_reuse_keys_the_buried_cross_family` (the bs2 contract tests:
Linux avx2, Windows MSVC and MinGW, macOS, windows-static) asserts the keyed
count, the note, and that MOMWIRE_X_PAIR_REUSE=0 beats the card. The Skylake
nightly's corpus lists the directory (exe == Python, nec5-bs2 and
nec42-bs2). On Haswell, one thread, the Python launcher answers it in about
8 s.
