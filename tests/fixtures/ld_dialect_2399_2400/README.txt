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
