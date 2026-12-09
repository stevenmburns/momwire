# momwire#2298: B1 (`crossing_above_rule`) on by default for bs2

Rocketlake, 2026-12-08, branch `feat/2298-bs2-b1-default` (from 17a1592c).
The NEC-5 drop-in's Python route (`_shell.render`), 4 threads, Sommerfeld
store fresh per deck. Every deck here is invented (`decks/` are copies of
the xtab-2290 radial-field decks; `tdecks/` are test_crossing_above_rule_1860's
inline decks); the rest are `tests/fixtures`.

`probe.py DECK MODE` prints one JSON line: `1/Y[0,0]` from
`BSplineSolver.compute_port_solution` at full precision, and which route
filled the above block (`b1`, `lazy` = the q = 6 route, `b1_grid_none` =
B1 declined by its grid rule). Modes: `off` (MOMWIRE_X_CROSSING_ABOVE_RULE=0),
`on` (=1), `ref` (=1 with `bspline._REMAINDER_GRADED_C` x4), `default`
(unset); `--force` lifts B1's two declines (no 64-segment floor, the whole
grid) for a reference on a deck that declined.

| file | what |
|---|---|
| `runs/classes.jsonl` | rf16 / rf32 / rf64 / rf32x2 / sr32: off, on, ref |
| `runs/fix_b1.jsonl` | the fixtures B1 served before the change: off, on, ref |
| `runs/census_on.jsonl` | every `GE -1` fixture with B1 on: the route taken |
| `runs/forced.jsonl` | the decks B1 declined (or that do not cross): off, on/ref forced |
| `runs/census_default.jsonl` | every deck at the new default (after the change) |
| `runs/scripts_decks.jsonl` | `scripts/core_split` buried decks: off and default |

`analyze.py` tabulates a run file; `compare_default.py` holds the default
census against the off and on runs bit for bit (Y).

Result: on the radial fields B1 is within 4.5e-8 of its c x4 reference where
q = 6 is 4.8e-3 to 2.0e-2 away; the two crossing fixtures B1 used to decline
(graded pairs) are the worst q = 6 cases (8 radials 5.2e-2, WA7ARK EFHW
8.2e-5); every deck with no crossing, and every crossing deck under 64 above
segments, prints off's Y bit for bit at the new default.

## Cost

nec5-bs2-standalone (no Python, avx2) built from this branch, before =
MOMWIRE_X_CROSSING_ABOVE_RULE=0 (the q = 6 route, bit for bit), after = the
default; MOMWIRE_SOMM_CACHE=0 (cold grid every run), each run started at
load1 < 1 on a shared box, medians of 3 (`cost.sh`, `cost2.sh`, `one.sh`,
`med.py`; `runs/cost_rf.log`, `runs/cost_declined.log`).

| deck | T | before s | after s | RSS MB before / after |
|---|---|---|---|---|
| rf32 | 1 | 57.50 | 57.91 | 376 / 369 |
| rf32 | 8 | 12.85 | 10.94 | 430 / 431 |
| rf64 | 1 | 153.72 | 152.33 | 1046 / 1046 |
| rf64 | 8 | 37.77 | 32.49 | 1122 / 1123 |
| WA7ARK EFHW | 1 | 0.66 | 0.65 | 54 / 55 |
| 8 radials (reuse fixture) | 1 | 1.78 | 2.01 | 70 / 70 |
| efhw_lo | 1 | 0.81 | 1.33 | 27 / 30 |

The T = 8 rows ran while the other builders raised the load mid-run (load1
at the end of a run up to 17): read them as "no slower", not as a gain.
efhw_lo and the 8-radial fixture pay for the whole grid view (their B1
pairs go on graded panels, so no census); on efhw_lo that buys nothing
(q = 6 was already 4.6e-9 off), on the 8 radials it buys 5e-2.
