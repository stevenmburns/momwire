# momwire#2237 step 6: the cross family's keyed triple memo (`cross_triple_reuse`)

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
