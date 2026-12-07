# momwire#2159 (B20): pricing bs2's Sommerfeld remainder plan

Every deck here is invented (`rem_study.py`'s builders; `make_decks.py`
writes the gate and timing decks to `decks/`). Machine: Rocketlake, Linux,
8 threads unless stated, idle except for the run. Base d02e3e38.

The height-sum key itself (#2063 step 2b: horizontal Gram words, A_z, B_z and
the height sum S, reciprocity one code bit) landed in 2d3166a7 on 11-27, and
the cross-engine xfail in `test_bs2_ground_reuse_report_2159.py` came out with
step 2a (cb34454a, #2171). What this study adds is the cost rule the brief
asked for, as #2254 / #2272 price the other plans.

## 1. The remainder's cost rule (`rem_study.py`, `fit.py`, `lsq.py`)

The remainder kernel with its class map on, against the map forced off, per
deck: the outermost remainder fill call, fresh solver each run, interleaved,
medians of 5. `MOMWIRE_FORCE_VARIANT=sse2`, base order q = 3 (the cheapest
kernel against a copy, so the worst case for the plan).

One thread:

| deck | n | U / classes | on / off |
|---|---|---|---|
| dipole201 | 201 | 10.9 | 0.261 |
| radial8 | 141 | 3.33 | 0.457 |
| radial16 | 537 | 10.1 | 0.242 |
| row4 | 84 | 5.34 | 0.332 |
| marg121 | 205 | 1.40 | 0.813 |
| marg301 | 549 | 1.38 | 0.834 |
| margA | 427 | 1.41 | 0.819 |
| margB | 447 | 1.45 | 0.805 |
| margC | 589 | 1.45 | 0.803 |
| margD | 571 | 1.42 | 0.819 |
| margE | 405 | 1.47 | 0.789 |
| mixed8 | 279 | (cap declines) | 1.003 |

In the walk's unordered segment pairs U (declined = U), the least-squares fit
is served = 0.93 C + W + 0.09 n^2 (C shared classes, W = (singles + n) / 2 the
unordered pairs the walk still forms), within 0.5 % on the seven marginal
decks. At 8 threads: 0.69 C + W + 0.16 n^2. Inside the 4/3 cap, C + singles
<= 0.75 U, so served <= 0.88 U (8 threads 0.85 U): every plan the cap passes
repays its fill. The cap IS the rule; a per-frequency rule beside it would
never fire.

## 2. The census a capped deck pays (`rem_study.py census`, `plan_check.py`)

| deck | n | census | first solve |
|---|---|---|---|
| mixed8 | 279 | 1.9 ms | 38 ms |
| marg201 | 387 | 3.3 ms | 53 ms |
| slopes12 | 753 | 12.7 ms | 212 ms |
| slopes20 | 1241 | 44.8 ms | 519 ms |

Once per geometry, and wasted: these decks decline. The remedy is #2272's
sample: `pair_reuse::sample` with the census's own key, the classes bounded
from below (own pairs and the shared classes' 1 / q, each two sigma low),
the plan declined in the cap's own sentence where the floor passes the cap.

`plan_check.py`, plan build alone (cache cleared), sample (cost rule on)
against census (off), sse2, medians of 5; every decision the same:

| deck | n | with the draw | census | outcome |
|---|---|---|---|---|
| dipole701 | 701 | 7.47 ms | 6.41 ms | served |
| dipole1501 | 1501 | 30.7 ms | 27.6 ms | served |
| slopes12 | 753 | 0.79 ms | 11.7 ms | declined, no census |
| slopes20 | 1241 | 1.15 ms | 47.4 ms | declined, no census |
| slopes40 | 2461 | 2.30 ms | 218.8 ms | declined, no census |
| mixed8 | 279 | (no draw) | 1.48 ms | declined by the census |

The first version drew a fixed 40,000 and sorted the draws by their 9-word
keys single-threaded: 6-7 ms, about 5 % of the fill on a served 700-segment
deck. The shared sample now hashes each key in its parallel loop and sorts
(hash, draw) pairs (the same collision count: the sinusoidal sampled-decline
sentences on four LPDAs, `sampled_words.py`, are unchanged), and the
remainder draws 16 sqrt(n^2), about 256 expected collisions on a deck that
repeats only by reciprocity.

## 3. Gates (head 6bb12304 against base d02e3e38)

- **Python route** (`py_gate.py`, `py_compare.py`): Z and Zin, 25 decks (the
  six invented of `make_decks.py` but sloped20, and 19 above-ground GN 2
  fixtures that parse as NEC-4/5; four more refuse on this route). Head is
  base to the byte with reuse off and with reuse on, on every deck. Reuse on
  against off (both trees alike): worst max|dZ| / max|Z| 1.6e-14 and worst
  |dZin| / |Zin| 1.7e-11 (dipole701), against the bs2 family's declared drift
  2e-9. The fixtures are under 200 segments, so reuse declines on them.
- **Executables** (`exe_bytes.py`): momwire-nec5-bs2 and momwire-nec42-bs2,
  avx2 and sse2, 29 decks (the 23 fixtures, four of which the Python route refuses, and the six invented), reuse on and off:
  232 of 232 printouts identical, base exe against head exe, with only the
  FILL / FACTOR / RUN TIME lines masked.
- **exe == Python** (`scripts/core_split/exe_compare.py --standalone --basis
  bs2`, one thread): the same 29 decks, avx2 and sse2, reuse on and off: 29
  by `cxx:serial` and 0 mismatches each time, against the launcher and
  in-process Python. The head sse2 exe prints `reuse plans built 2, declined
  1` on sloped12 (the remainder's sample decline) and `declined 0` on
  dipole701 and radial16.
- **Timing** (`paired.py`, momwire-nec5-bs2, 8 threads, reuse on, a fresh
  process per run so each builds its plans, 15 paired rounds alternating
  order, medians; `uptime` under 1 before each run):

  | deck | n | sse2 fill | avx2 fill | sse2 total | avx2 total |
  |---|---|---|---|---|---|
  | radial16 | 697 | 61.39 -> 62.41 ms | 53.91 -> 54.34 ms | 76.67 -> 80.02 | 73.96 -> 73.08 |
  | dipole701 | 701 | 53.42 -> 54.38 ms | 46.62 -> 47.27 ms | 66.67 -> 72.46 | 61.74 -> 63.84 |
  | sloped12 | 753 | 235.40 -> 221.34 ms | 203.98 -> 189.43 ms | 252.51 -> 238.09 | 223.93 -> 207.63 |
  | sloped20 | 1241 | 565.11 -> 505.75 ms | 483.79 -> 428.21 ms | 596.21 -> 537.75 | 519.87 -> 462.98 |

  A/A (base against a copy of base, sse2, 21 rounds): fill 0.998 / 1.000,
  total 1.015 / 1.019; base against head again: fill 1.018 / 1.015, total
  1.020 / 0.990. So a served deck past the sample's floor pays the draw,
  about 1 ms of fill on its first frequency (the plan is cached for the rest
  of a sweep), and the totals' moves are inside their noise; a capped deck
  saves its census, 6-7 % (753 segments) to 11-12 % (1,241) of the fill.
