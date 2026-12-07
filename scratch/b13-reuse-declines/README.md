# momwire#2047 / #2061 / #2144: pair_reuse declines by cost (sinusoidal, razor2p)

Machine: Rocketlake, Linux, 8 threads (`OMP_NUM_THREADS=8`), load under 1
at the start of each timing. Every deck committed or generated here is
invented (`make_decks.py`). Two private benchmark decks were timed and are
not here: a 1,353-segment log-periodic Yagi (EK, 65 frequencies) and a
4,392-segment whip (13 frequencies).

## Scripts

- `stages_sin.py`, `stages_razor.py`: per-fill wall and its stages (census,
  class values, near pairs, reduce) in one process.
- `planstats.py`, `predict.py`: a deck's direct-plan counts and the
  sinusoidal rule's estimate with the rule lifted.
- `probe_razor.py`, `time_razor_rule.py`: razor2p's verdict on turned LPDAs
  against the measured warm fill.
- `paired.py`: paired, interleaved whole runs, medians.
- `pcmp.sh`, `pcmp2.sh`: printout comparisons with the timing lines masked
  (`pcmp2.sh` also drops blank lines, CR and the version string, for the
  executable against the launcher).

## Constants (Python route, warm fills, ms a frequency)

Sinusoidal, the fill without the plan is the fused band (momwire#2069):

| deck | P | off | classes C | class eval | near rect R / blocks B | near | reduce |
|---|---|---|---|---|---|---|---|
| log-periodic Yagi (EK) | 1.83 M | 28.2 | 0.903 M | 24.8-28.3 | 29.7 k / 87 | 3.2 | 3.8-5.0 |
| whip (reduced) | 19.3 M | 230 | 0.916 M | 26-27 | 1.12 M / 277 | 16-20 | 54-60 |
| LPDA 30x31 (invented) | 0.865 M | 12.4 | 0.420 M | 9.8-10.9 | 49.6 k / 59 | 2.5 | 2.2-3.3 |
| Yagi 10x41 (invented) | 0.168 M | 2.4 | 468 | 0.1 | 9.1 k / 26 | 1.1 | 0.3-0.6 |

So a class costs 1.7-2.5 pairs (2.0), a gathered pair 0.15-0.25 (0.2), a
near block about 40 us (2,900 pairs) and a rectangle pair 5.5 ns (0.4).

razor2p: off minus served plus the class values over P gives the pair the
plan saves net of the gather (17-22 ns); the class values fit 25 ns a
rectangle pair and 25 us a group (whip 1.86 M / 443, LPDA 0.468 M / 61,
Yagi 10.1 k / 27): 1.25 pairs a rectangle pair, 1,250 a group.

## Results

Rule estimates (served / declined): log-periodic Yagi 1.33 (its sample
declines it first, "at least 1.05x"), whip 0.36, LPDA 30x31 1.39, Yagi
10x41 0.68; razor2p whip 0.15, LPDA 30x31 0.76, LPDA 30x21 1.15, the turned
LPDA `tlp8` 1.03.

Whole runs, `paired.py`, 5 rounds, medians in seconds (main = 3aadd6d4):

| deck, route | main on | branch on | branch off | main off |
|---|---|---|---|---|
| log-periodic Yagi, nec2c Python | 6.182 | 5.488 (declined, sampled) | 5.564 | 5.472 |
| log-periodic Yagi, NEC-4.2 exe | 4.346 | 4.462 (declined) | 4.537 | 5.793 |
| log-periodic Yagi, nec2c exe | 4.312 | 4.556 (declined) | 4.551 | 5.733 |
| whip, nec2c Python (sinusoidal) | 10.564 | 10.595 | 11.856 | |
| whip, razor2p Python | 30.420 | 30.422 | 34.972 | |
| whip, razor2p exe | 24.790 | 24.827 | 28.854 | |
| tlp8 x13, razor2p Python | 0.881 | 0.930 (declined) | 0.866 | |
| tlp8 x13, razor2p exe | 0.456 | 0.418 (declined) | 0.362 | |
| LPDA 30x21 x13, razor2p Python | 0.644 | 0.637 (declined) | 0.615 | |
| LPDA 30x21 x13, razor2p exe | 0.239 | 0.206 (declined) | 0.186 | |

The census on the log-periodic Yagi: 159 ms in Python (8.7 % of the 65
frequencies' fill without reuse), about 140 ms in the C++ fill; the sample
that now declines it, 5 ms.
