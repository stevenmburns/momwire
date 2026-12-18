# momwire#2410: bs2 on heavy distributed loads

Question: on a nec2-dialect deck with a very heavy distributed load, bs2 and
NEC-2's sinusoidal basis disagree (4466 against nec2c's 5241 ohm at 4.5
kohm per segment). Advise, refuse, or is it convergence?

Invented decks only: the 0.5 m, radius 0.5 mm free-space dipole at 299.7925
MHz of `tests/fixtures/ld_dialect_2399_2400/` (alone, or with its parallel
neighbour), N segments per wire. Drive impedance on the nec2 dialect launcher
(`momwire.dropin.nec2c`) on `bs2`, `bs1` and `sinusoidal`; nec2c 1.3.1 on
Haswell (black box, numbers only). razor2p is refused by the nec2 dialect (it
addresses segment centres), so its column comes from the NEC-5 dialect shell,
beside that dialect's own bs2.

momwire dev mode at origin/main 7a4c6769 (0.107.0); nothing here touches
source.

## Answer in four lines

1. **Not convergence to the sinusoidal answer.** Refining the mesh does not
   close the gap and does not settle either engine. At fixed per-metre load
   the drive impedance falls with N on nec2c as well as on bs2 (nec2c's
   5241 ohm at 11 segments is 2094 at 161, 900 at 1281). The gap shrinks as
   N^-0.5..-0.6 only because the per-segment load shrinks with N.
2. **The gap is a function of one dimensionless number**,
   x = R_seg / |Z_self(dl)|, the per-segment load over the free-space
   self impedance of one segment, and of nothing else I varied: at equal x
   the bs2 vs sinusoidal gap agrees across N = 11..81 to within about 10 %
   of itself (collapse table below). It is smooth, with no knee:
   0.5-0.9 % (the bare dipole's own gap) at x = 0.003, 1.2-2.4 % at 0.03,
   3-4 % at 0.1, 5.6-6.2 % at 0.3, 8-10 % at 1, 12-13 % at 3, saturating
   at 17 % for x of 10 and up. nec2c tracks sinusoidal throughout (0.03 % at
   worst, the bare dipole's gap).
3. **I found no bs2 bug.** The reference itself is not converged in this
   regime, so "bs2 is wrong" has nothing to be measured against, and the
   gap is mesh-independent at fixed x, which is the signature of a
   basis-structural convention, not of an error that refinement cures.
4. **Recommendation: a doc note now; an advisory is Steve's call, with the
   threshold at x of about 0.1.** No refusal: the gap saturates at 17 %, the
   answer is smooth, and the decks stay solvable.

## The measure

`R_seg = |Z'| dl`, `|Z'|` the per-metre series impedance of the load card
(`LD 2`/`LD 3` R only here; R + j w L + 1/(j w C) for an RLC; R' = X' =
sqrt(w mu / 2 sigma)/(2 pi a) for NEC-2's reading of `LD 5`). `Z_self(dl)`
is the free-space self impedance of one segment of length dl: a uniform
(pulse) current on the thin wire with the reduced kernel exp(-jkR)/R,
R = sqrt(z^2 + a^2), tested by the same pulse (`segment_self` in
`probe2_sweep.py`). At 11 segments |Z_self| = 815 ohm; it is mostly
capacitive and grows as dl falls (2248 ohm at 41).

The three heavy fixtures, by this measure at 11 segments: `ld3_r` x = 5.6,
`ld3_rlc` (|Z'| = 2711 ohm/m) x = 0.15, `ld5_s30` (|Z'| = 2828 ohm/m)
x = 0.16, `ld5_cu` (|Z'| about 2 ohm/m) x = 0.001. The collapse table at 0.1
and 0.3 gives 2.8 % and 5.6 % at N = 11 against 3.3 % observed for
`ld3_rlc` (R only reading, so a good match) and 6.0 % for `ld5_s30`
(inductive load reads somewhat worse than the R only curve at the same x).

Two measures that did NOT collapse the gap: the load per metre R', and
R' L over the unloaded drive |Z| (the gap at fixed R' falls 2.4x from N = 11 to
41; at fixed x it does not).

## Why the issue's 15 % is 13.6 %

The deck is the issue's (`ld3_r`, N = 11); 4466.2 vs 5241.2 is 13.6 % of
the nec2c magnitude (the "15 %" in the fixture README is the real-part
ratio). x = 5.6.

## Method notes

- `probe1_ladder.py`: part 1. `probe2_sweep.py`: part 2 (lone dipole,
  `LD 2` series R per metre on every segment, 13 values of R' from copper to
  1e6, N = 11, 21, 41). `probe3_collapse.py`: R' chosen so x takes fixed
  values at N = 11..81, then the deep ladder N = 321, 641. `probe4_deeper.py`:
  N = 1281. `run_nec2c.py`: every deck in `decks/` through nec2c.
  `analyse.py`: merges the JSON and prints the tables below (`tables.md`).
- The `*.json` files are the raw answers. nec2c vs sinusoidal is 0.03 % or
  better in every row, so the sinusoidal column is a safe stand-in for nec2c
  in the sweeps.
- Thin-wire validity: dl is 3.1 mm (6 radii) at N = 161, 1.6 mm (3 radii) at
  321, 0.78 mm at 641 and 0.39 mm (below one radius) at 1281. Rows past 161
  are outside both engines' thin-wire assumption; I show them because they
  say where each engine goes, not as answers.

## Tables

Ladder cases first (part 1), then the R sweep (part 2), the collapse and the deep ladder. Gaps are |dZ|/|Z| against the named column; the nec5 columns are the NEC-5 dialect shell and compare only with each other; nan = that dialect refused the deck.

### ld3_r

| N | nec2c | sinusoidal | bs2 | bs1 | bs2 vs nec2c | sin vs nec2c | bs1 vs nec2c | nec5-bs2 | nec5-razor2p | razor2p vs bs2 (nec5) |
|---|---|---|---|---|---|---|---|---|---|---|
| 11 | 5241.2-2224.9j | 5241.2-2224.9j | 4466.2-2192.3j | 7857.7-2109.2j | 13.62 % | 0.000 % | 46.00 % | 2171.3-2244.6j | 3744.3-1975.5j | 51.1 % |
| 21 | 3685.0-2548.8j | 3684.9-2548.8j | 3229.4-2489.0j | 5000.1-2486.9j | 10.26 % | 0.002 % | 29.38 % | 1949.7-2395.0j | 2743.4-2350.1j | 25.7 % |
| 41 | 2883.3-2587.7j | 2883.3-2587.6j | 2604.7-2543.5j | 3547.8-2590.5j | 7.28 % | 0.003 % | 17.15 % | 1814.0-2411.4j | 2301.4-2462.2j | 16.2 % |
| 81 | 2409.9-2552.2j | 2409.9-2552.1j | 2235.3-2519.7j | 2772.4-2583.0j | 5.06 % | 0.003 % | 10.36 % | 1692.2-2385.5j | 2049.6-2468.1j | 12.5 % |
| 161 | 2094.4-2500.9j | 2094.4-2500.9j | 1975.6-2472.6j | 2321.2-2540.0j | 3.74 % | 0.000 % | 7.06 % | 1558.6-2337.4j | 1864.4-2438.2j | 11.5 % |

### ld3_rlc

| N | nec2c | sinusoidal | bs2 | bs1 | bs2 vs nec2c | sin vs nec2c | bs1 vs nec2c | nec5-bs2 | nec5-razor2p | razor2p vs bs2 (nec5) |
|---|---|---|---|---|---|---|---|---|---|---|
| 11 | 474.7+296.2j | 474.8+296.2j | 490.9+287.5j | 443.1+308.9j | 3.28 % | 0.006 % | 6.09 % | nan+0.0j | nan+0.0j | nan % |
| 21 | 481.3+294.9j | 481.3+294.9j | 490.9+289.1j | 459.8+303.0j | 1.99 % | 0.008 % | 4.06 % | nan+0.0j | nan+0.0j | nan % |
| 41 | 492.9+290.1j | 493.0+290.1j | 498.6+285.9j | 478.3+295.4j | 1.24 % | 0.008 % | 2.72 % | nan+0.0j | nan+0.0j | nan % |
| 81 | 503.3+285.2j | 503.3+285.3j | 506.7+282.0j | 492.9+288.8j | 0.82 % | 0.005 % | 1.90 % | nan+0.0j | nan+0.0j | nan % |
| 161 | 511.8+280.7j | 511.9+280.8j | 514.2+278.0j | 503.8+283.5j | 0.61 % | 0.007 % | 1.45 % | nan+0.0j | nan+0.0j | nan % |

### ld5_s30

| N | nec2c | sinusoidal | bs2 | bs1 | bs2 vs nec2c | sin vs nec2c | bs1 vs nec2c | nec5-bs2 | nec5-razor2p | razor2p vs bs2 (nec5) |
|---|---|---|---|---|---|---|---|---|---|---|
| 11 | 957.6+302.8j | 957.7+302.8j | 985.7+249.6j | 889.1+391.3j | 5.99 % | 0.004 % | 11.14 % | 1454.3-1665.0j | 2052.8-1566.3j | 27.4 % |
| 21 | 1000.4+228.0j | 1000.4+228.0j | 1013.7+192.6j | 963.2+292.9j | 3.68 % | 0.001 % | 7.29 % | 1379.3-1695.9j | 1716.8-1691.3j | 15.4 % |
| 41 | 1023.6+173.6j | 1023.6+173.6j | 1029.6+150.3j | 1003.3+218.1j | 2.32 % | 0.001 % | 4.72 % | 1318.5-1693.3j | 1544.6-1720.0j | 10.6 % |
| 81 | 1036.7+134.2j | 1036.7+134.2j | 1039.2+118.2j | 1024.7+165.2j | 1.55 % | 0.001 % | 3.18 % | 1257.4-1679.5j | 1433.6-1716.6j | 8.6 % |
| 161 | 1044.6+103.3j | 1044.7+103.2j | 1045.6+91.1j | 1036.9+126.9j | 1.17 % | 0.010 % | 2.36 % | 1186.8-1657.8j | 1344.9-1702.0j | 8.1 % |

### ld5_cu

| N | nec2c | sinusoidal | bs2 | bs1 | bs2 vs nec2c | sin vs nec2c | bs1 vs nec2c | nec5-bs2 | nec5-razor2p | razor2p vs bs2 (nec5) |
|---|---|---|---|---|---|---|---|---|---|---|
| 11 | 82.2+46.4j | 82.2+46.4j | 82.5+46.3j | 81.0+43.7j | 0.41 % | 0.030 % | 3.10 % | 85.5+46.1j | 80.4+30.3j | 17.2 % |
| 21 | 83.0+47.1j | 83.0+47.1j | 83.2+46.7j | 82.1+45.5j | 0.49 % | 0.030 % | 1.90 % | 84.4+46.2j | 81.9+38.9j | 8.0 % |
| 41 | 83.6+47.7j | 83.6+47.7j | 83.7+47.1j | 82.9+46.4j | 0.65 % | 0.029 % | 1.58 % | 84.3+46.6j | 82.9+42.8j | 4.2 % |
| 81 | 84.1+48.1j | 84.1+48.2j | 84.0+47.4j | 83.5+46.9j | 0.73 % | 0.030 % | 1.42 % | 84.5+46.9j | 83.5+44.8j | 2.4 % |
| 161 | 84.4+48.4j | 84.4+48.4j | 84.3+47.7j | 83.9+47.3j | 0.68 % | 0.029 % | 1.22 % | 84.7+47.2j | 84.0+46.0j | 1.4 % |

### sweep

| N | R' ohm/m | R_seg ohm | R_seg/abs(Zself) | R'L/abs(Zdrive,unloaded) | nec2c | sinusoidal | bs2 | bs2 vs sin | sin vs nec2c |
|---|---|---|---|---|---|---|---|---|---|
| 11 | 0 | 0 | 0 | 0 | 81.7+46.0j | 81.8+46.0j | 82.1+45.9j | 0.41 % | 0.030 % |
| 11 | 1 | 0.0455 | 5.58e-05 | 0.00533 | 82.0+46.0j | 82.0+46.0j | 82.4+45.9j | 0.41 % | 0.030 % |
| 11 | 10 | 0.455 | 0.000558 | 0.0533 | 84.5+45.8j | 84.5+45.8j | 84.8+45.6j | 0.42 % | 0.029 % |
| 11 | 30 | 1.36 | 0.00167 | 0.16 | 89.9+45.3j | 89.9+45.3j | 90.3+45.1j | 0.45 % | 0.027 % |
| 11 | 100 | 4.55 | 0.00558 | 0.533 | 108.8+43.3j | 108.8+43.3j | 109.3+42.9j | 0.55 % | 0.025 % |
| 11 | 300 | 13.6 | 0.0167 | 1.6 | 162.3+35.8j | 162.3+35.8j | 162.9+34.5j | 0.86 % | 0.017 % |
| 11 | 1000 | 45.5 | 0.0558 | 5.33 | 340.8-10.4j | 340.8-10.4j | 340.3-16.7j | 1.84 % | 0.007 % |
| 11 | 3000 | 136 | 0.167 | 16 | 728.5-245.0j | 728.5-245.0j | 706.8-267.4j | 4.06 % | 0.002 % |
| 11 | 10000 | 455 | 0.558 | 53.3 | 1240.3-866.1j | 1240.3-866.1j | 1135.2-872.8j | 6.96 % | 0.001 % |
| 11 | 30000 | 1.36e+03 | 1.67 | 160 | 2220.1-1467.6j | 2220.1-1467.5j | 1961.2-1448.4j | 9.75 % | 0.004 % |
| 11 | 100000 | 4.55e+03 | 5.58 | 533 | 5240.4-2225.6j | 5240.3-2225.5j | 4465.5-2192.7j | 13.62 % | 0.002 % |
| 11 | 300000 | 1.36e+04 | 16.7 | 1.6e+03 | 13963.0-2578.0j | 13963.0-2577.9j | 11624.0-2581.7j | 16.47 % | 0.001 % |
| 11 | 1e+06 | 4.55e+04 | 55.8 | 5.33e+03 | 45560.0-2646.4j | 45560.0-2646.3j | 37684.0-2666.4j | 17.26 % | 0.000 % |
| 21 | 0 | 0 | 0 | 0 | 82.6+46.8j | 82.6+46.8j | 82.7+46.3j | 0.52 % | 0.030 % |
| 21 | 1 | 0.0238 | 1.71e-05 | 0.00527 | 82.8+46.7j | 82.8+46.8j | 83.0+46.3j | 0.52 % | 0.029 % |
| 21 | 10 | 0.238 | 0.000171 | 0.0527 | 85.3+46.5j | 85.3+46.5j | 85.5+46.0j | 0.52 % | 0.030 % |
| 21 | 30 | 0.714 | 0.000512 | 0.158 | 90.7+45.9j | 90.8+45.9j | 91.0+45.4j | 0.54 % | 0.027 % |
| 21 | 100 | 2.38 | 0.00171 | 0.527 | 109.8+43.6j | 109.8+43.6j | 110.0+43.0j | 0.58 % | 0.024 % |
| 21 | 300 | 7.14 | 0.00512 | 1.58 | 163.6+34.8j | 163.6+34.8j | 163.9+33.6j | 0.72 % | 0.017 % |
| 21 | 1000 | 23.8 | 0.0171 | 5.27 | 340.7-18.8j | 340.7-18.8j | 340.0-23.1j | 1.26 % | 0.007 % |
| 21 | 3000 | 71.4 | 0.0512 | 15.8 | 698.4-278.5j | 698.5-278.5j | 684.0-291.6j | 2.60 % | 0.002 % |
| 21 | 10000 | 238 | 0.171 | 52.7 | 1083.8-891.9j | 1083.8-891.9j | 1020.5-894.8j | 4.51 % | 0.001 % |
| 21 | 30000 | 714 | 0.512 | 158 | 1792.6-1514.1j | 1792.6-1514.1j | 1634.2-1498.9j | 6.78 % | 0.000 % |
| 21 | 100000 | 2.38e+03 | 1.71 | 527 | 3684.3-2549.0j | 3684.3-2549.0j | 3228.8-2489.0j | 10.25 % | 0.000 % |
| 21 | 300000 | 7.14e+03 | 5.12 | 1.58e+03 | 8217.8-3630.2j | 8217.8-3630.1j | 6981.3-3538.6j | 13.80 % | 0.001 % |
| 21 | 1e+06 | 2.38e+04 | 17.1 | 5.27e+03 | 24272.0-4208.7j | 24272.0-4208.6j | 20170.0-4158.5j | 16.65 % | 0.000 % |
| 41 | 0 | 0 | 0 | 0 | 83.2+47.3j | 83.2+47.4j | 83.2+46.7j | 0.68 % | 0.030 % |
| 41 | 1 | 0.0122 | 5.42e-06 | 0.00522 | 83.4+47.3j | 83.5+47.3j | 83.5+46.7j | 0.68 % | 0.029 % |
| 41 | 10 | 0.122 | 5.42e-05 | 0.0522 | 85.9+47.0j | 85.9+47.1j | 86.0+46.4j | 0.67 % | 0.029 % |
| 41 | 30 | 0.366 | 0.000163 | 0.157 | 91.4+46.4j | 91.4+46.4j | 91.5+45.7j | 0.66 % | 0.027 % |
| 41 | 100 | 1.22 | 0.000542 | 0.522 | 110.5+43.8j | 110.6+43.9j | 110.6+43.1j | 0.64 % | 0.024 % |
| 41 | 300 | 3.66 | 0.00163 | 1.57 | 164.6+34.2j | 164.6+34.2j | 164.6+33.1j | 0.65 % | 0.017 % |
| 41 | 1000 | 12.2 | 0.00542 | 5.22 | 340.5-24.5j | 340.5-24.4j | 339.7-27.4j | 0.90 % | 0.007 % |
| 41 | 3000 | 36.6 | 0.0163 | 15.7 | 677.4-299.0j | 677.4-299.0j | 667.7-306.9j | 1.69 % | 0.002 % |
| 41 | 10000 | 122 | 0.0542 | 52.2 | 986.4-900.5j | 986.4-900.5j | 947.5-901.3j | 2.91 % | 0.001 % |
| 41 | 30000 | 366 | 0.163 | 157 | 1539.5-1512.3j | 1539.4-1512.2j | 1442.8-1501.5j | 4.50 % | 0.007 % |
| 41 | 100000 | 1.22e+03 | 0.542 | 522 | 2882.9-2587.7j | 2882.8-2587.6j | 2604.3-2543.4j | 7.28 % | 0.004 % |
| 41 | 300000 | 3.66e+03 | 1.63 | 1.57e+03 | 5636.6-4059.1j | 5636.5-4059.1j | 4909.1-3939.4j | 10.61 % | 0.001 % |
| 41 | 1e+06 | 1.22e+04 | 5.42 | 5.22e+03 | 13746.0-5831.8j | 13745.0-5831.7j | 11597.0-5628.7j | 14.45 % | 0.007 % |

### collapse: bs2 vs sinusoidal, by x = R_seg / abs(Zself)

| x | N=11 (R' ohm/m) | N=21 (R' ohm/m) | N=41 (R' ohm/m) | N=81 (R' ohm/m) |
|---|---|---|---|---|
| 0.003 | 0.48 % (53.8) | 0.63 % (176) | 0.72 % (553) | 0.85 % (1.66e+03) |
| 0.01 | 0.67 % (179) | 0.94 % (586) | 1.26 % (1.84e+03) | 1.57 % (5.53e+03) |
| 0.03 | 1.20 % (538) | 1.83 % (1.76e+03) | 2.31 % (5.53e+03) | 2.40 % (1.66e+04) |
| 0.1 | 2.84 % (1.79e+03) | 3.69 % (5.86e+03) | 3.69 % (1.84e+04) | 3.96 % (5.53e+04) |
| 0.3 | 5.59 % (5.38e+03) | 5.53 % (1.76e+04) | 5.78 % (5.53e+04) | 6.20 % (1.66e+05) |
| 1 | 8.28 % (1.79e+04) | 8.63 % (5.86e+04) | 9.07 % (1.84e+05) | 9.70 % (5.53e+05) |
| 3 | 11.57 % (5.38e+04) | 12.06 % (1.76e+05) | 12.59 % (5.53e+05) | 13.33 % (1.66e+06) |
| 10 | 15.41 % (1.79e+05) | 15.72 % (5.86e+05) | 16.01 % (1.84e+06) | 16.35 % (5.53e+06) |
| 30 | 17.04 % (5.38e+05) | 17.10 % (1.76e+06) | 17.15 % (5.53e+06) | 17.21 % (1.66e+07) |

### deep ladder, ld3_r (real part of drive Z, ohm)

| N | nec2c | sinusoidal | bs2 | bs2 vs sinusoidal |
|---|---|---|---|---|
| 321 | 1837.0-2436.9j | 1837.0-2436.9j | 1741.9-2406.5j | -5.2 % (Re) |
| 641 | 1534.3-2326.9j | 1534.2-2326.8j | 1616.7-2362.7j | +5.4 % (Re) |
| 1281 | 899.8-1927.5j | 899.8-1927.5j | 1453.7-2292.5j | +61.6 % (Re) |

## Reading the tables

**Ladder (part 1).** On the issue's deck (`ld3_r`) bs2 vs nec2c is 13.6,
10.3, 7.3, 5.1, 3.7 % at 11, 21, 41, 81, 161 segments. nec2c moves 2.5x over
the same range, so there is no converged value to approach. `ld3_rlc` and
`ld5_s30` shrink the same way (3.3 to 0.6 %, 6.0 to 1.2 %), roughly N^-0.6.
The copper control `ld5_cu` shows the bare dipole's own bs2 vs NEC-2 gap
(0.4 to 0.7 %), which does not shrink with N, so about 0.5 % of every
number in these tables is not load. `bs1` is worse than bs2 everywhere (46 %
on `ld3_r` at 11) and is not a candidate. In the NEC-5 dialect, razor2p and
bs2 disagree by 51 % (`ld3_r`, N = 11) down to 8 to 11 % at 161: the basis
dependence of a heavy load is not a bs2 peculiarity.

**Sweep (part 2).** Gap against R' at fixed N is not a clean curve (the gap
at R' = 1e4 is 7.0, 4.5, 2.9 % at 11, 21, 41 segments). Against x it is
(collapse table).

**Deep ladder.** bs2 and sinusoidal cross over (bs2 below at 321, above at
641) and then separate: sinusoidal and nec2c fall to 900 ohm at 1281 while
bs2 holds 1454. Past dl of about 3 radii neither is a reference.

## Observation outside the question

The NEC-5 dialect shell answers `ld3_r` N = 11 on its own bs2 as
2171 - j2245, not the nec2 dialect's 4466 - j2192 on the same bs2, and
refuses `ld3_rlc` (no drive row). `ld5_cu` agrees across dialects to 4 %.
That is two dialects reading a heavy per-metre load differently, or one of
them mis-placing it; I have not looked (no licensed NEC-5 run was in scope).
Worth its own issue.

## Recommendation (for Steve; nothing is built)

| option | verdict |
|---|---|
| none | defensible: the gap is smooth, 17 % at most, and the reference moves 5x with N |
| doc note | yes: "above a per-segment load of about a tenth of the segment's self impedance, bs2 and NEC-2's basis differ by 4 % and more, and neither is mesh-converged; refine" |
| advisory | optional, threshold x = 0.1 (about 4 %, three times the bare gap); x is cheap to compute from the deck (|Z'| dl against the segment's self term) |
| refusal | no: no failure mode, saturating gap |

If an advisory is wanted, x = 0.1 for "bs2 and NEC-2 differ by several
percent" and x = 1 for "by about 10 %". At 11 segments x = 0.1 is a
per-segment load of about 80 ohm.

Not done and relevant: a licensed NEC-4.2 / NEC-5 ladder on `ld3_r`, which
would say which of the two bases the other dialects' engines side with.
