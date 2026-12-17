momwire#2399 and momwire#2400 - the nec2 dialect's LD 3 and LD 5 against
nec2c.

Invented decks, not user models: the 11-segment free-space dipole of
tests/fixtures/ld_stacking_1814/ (0.5 m, radius 0.5 mm, 299.7925 MHz) alone
or with that directory's second wire beside it, and one 5 m dipole of 21
segments at 28 MHz.

The N2_ printouts are nec2c 1.3.1's (/usr/bin/nec2c on Haswell, sha256
16d9dc32d8c2428f44122a69c34db9112eb9e5a84a3aac658515916220caa907), run as
`nec2c -i m.nec -o m.out`, each deck copied, blank lines stripped, into a
fresh directory. Run 2026-12-17, black box, numbers only.

LD 3 (momwire#2399), the two-wire deck, the load on wire 1:

  deck         card                          nec2c drive Z     ours, sinusoidal
  ld3_r        LD 3,1,0,0,1.e5,0.,0.         5241.2 - j2224.9  5241.2 - j2224.9
  ld2_r        LD 2,1,0,0,1.e5,0.,0.         5241.2 - j2224.9  5241.2 - j2224.9
  ld3_rlc      LD 3,1,0,0,2.e3,1.e-6,1.e-11  474.73 + j296.22  474.76 + j296.23
  ld3_rlc_21   the same, 21 segments         481.26 + j294.91  481.30 + j294.93

On the bs2 basis (the nec2 launcher's default) ld3_r and ld2_r both answer
4466.2 - j2192.3, the issue's number, and ld3_rlc 490.88 + j287.48. So the
dialect's LD 3 reading is nec2c's; the 15 % on ld3_r is bs2 against NEC-2's
basis on a load of 1e5 ohm/m (4545 ohm a segment), and an LD 2 of the same
R' shows it identically. Refining the mesh moves nec2c and bs2 together
without closing it (nec2c 5241 / 3685 / 2883 / 2410 / 2094 at 11 / 21 / 41
/ 81 / 161 segments, bs2 4466 / 3229 / 2605 / 2235 / 1976; the sinusoidal
basis here matches nec2c to its printed digits at every one).

tests/test_ld3_nec2c_2399.py holds them.

LD 5 (momwire#2400), the lone dipole unless noted:

  deck        card                              nec2c drive Z      ours before        ours now
                                                                   (sinusoidal)       (sinusoidal)
  ld5_s1e4    LD 5,0,0,0,1.e4,0.                114.87 + j72.899   124.60 + j65.331   114.88 + j72.926
  ld5_s30     LD 5,0,0,0,30.,0.                 957.65 + j302.79   2784.0 - j1688.2   957.69 + j302.79
  ld5_cu      LD 5,0,0,0,5.8e7,0.               82.173 + j46.359   82.181 + j46.386   82.180 + j46.386
  ld5_ld2     LD 5 1e4 and LD 2 50 ohm/m        128.70 + j71.146   138.31 + j63.463   128.71 + j71.174
  ld5_5m      5 m, 21 seg, 28 MHz, LD 5 1e5     78.834 - j34.276   80.998 - j34.641   78.839 - j34.242
  ld2eq       the LD 2 below                    114.87 + j72.899                      114.88 + j72.926

On bs2 (the default) ld5_s1e4 went from 125.49 + j64.855 to 115.79 +
j72.646, ld5_ld2 from 139.28 + j62.768 to 129.71 + j70.688, ld5_5m from
80.905 - j34.451 to 78.750 - j34.045.

How nec2c reads LD 5: for each conductivity, the LD 2 (R', L') that makes
nec2c's drive row equal the LD 5 one was found by Newton's method on the
printed impedance, from 30 to 5.8e7 S/m (a/delta from 0.09 to 166) at two
frequencies and two radii. R' and X' = w L' came out equal every time, at
(1 + j) sqrt(w mu / (2 sigma)) / (2 pi a), the strong-skin-effect surface
impedance, at every skin depth; the exact internal impedance would be
42 kohm/m of DC resistance at 30 S/m on this wire, against 2.0 kohm/m.
Which mu: three candidates (4 pi 1e-7; 120 pi / 299792458; 120 pi /
2.998e8) were each written as that LD 2 on four geometries at 30, 300, 1e4
and 1e5 S/m; only 120 pi / 2.998e8 reproduced all 16 LD 5 drive rows to
every printed digit (4 pi 1e-7: 0 of 16; 120 pi / 299792458: 7). ld2eq is
one of them, R' = 109.54314127 ohm/m, L' = 5.8154665028e-8 H/m.

The two printouts' remaining 0.03 % on the sinusoidal basis is the bare
dipole's own gap: ld5_cu, where both readings agree, shows the same.

tests/test_ld5_nec2c_skin_2400.py holds them.
