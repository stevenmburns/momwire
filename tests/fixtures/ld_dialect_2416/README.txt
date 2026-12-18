momwire#2416 - the nec5 dialect's LD 3 (and LD 2) per-length resistance
against licensed NEC-5.

Invented decks, not user models: the two-wire deck of
tests/fixtures/ld_dialect_2399_2400/ (wire 1 a 0.5 m dipole, wire 2 a 0.52 m
parasite 0.2 m beside it, radius 0.5 mm, 299.7925 MHz, free space) spelled as
a NEC-5 deck (GE 0,-1; current source EX 4 at the middle segment of wire 1),
with the load on wire 1 and the segment count n of each wire 11, 21 or 41.
The two cards are "LD 3,1,0,0,1.e5,0.,0." (ld3_r) and "LD 2,1,0,0,1.e5,0.,0."
(ld2_r), 4545 ohm a segment at n = 11; ld5_cu is "LD 5,1,0,0,5.8e7,0." as
the copper control; ld3_rlc_11 is "LD 3,1,0,0,2.e3,1.e-6,1.e-11".

The N5_ printouts are licensed NEC-5's: nec5-ripplefix on Haswell
(sha256 4f27b568bb35890bbe08cf7c67ce0661e251353f0e596289e004ba8f567e255b),
run as `nec5-ripplefix m.nec m.out` with OMP_NUM_THREADS=1, each deck copied
to m.nec in a fresh directory. Run 2026-12-17, black box, numbers only.

Drive impedance (ohms), real part first:

  deck        licensed NEC-5      ours, razor2p       ours, bs2
  ld3_r_11    3374.9 - j2186.7    3744.3 - j1975.5    2171.3 - j2244.6
  ld3_r_21    2637.1 - j2439.6    2743.4 - j2350.1    1949.7 - j2395.0
  ld3_r_41    2272.3 - j2491.7    2301.4 - j2462.2    1814.0 - j2411.4
  ld2_r_n     the same as ld3_r_n, at every n, on all three
  ld5_cu_11   80.043 + j64.127    80.044 + j64.127    88.254 + j79.074
  ld5_cu_21   83.181 + j71.687
  ld5_cu_41   84.840 + j75.185
  ld3_rlc_11  498.42 + j256.45    refused by name     refused by name

For comparison, nec2c (ld_dialect_2399_2400) answers the same load at n = 11
with 5241.2 - j2224.9, and our bs2 under the nec2 dialect with
4466.2 - j2192.3. A lone wire 1 (no parasite) under licensed NEC-5 reads
3374.4 - j2186.9 with either card, so the parasite is not the cause. A load
on tag 2 leaves the drive row at the unloaded dipole's.

So: the nec5 dialect reads LD 3 the way licensed NEC-5 does (the same
per-length R as the series card, the same wire, the same copper control to
five figures on razor2p, its twin). The two engines' answers on a load of
1e5 ohm/m differ by their basis and converge together as segments are
added; bs2, which is neither's basis, is further from NEC-5 than razor2p is.

tests/test_ld3_nec5_2416.py holds them.

Later (momwire#2416 fix, 2026-12-18): razor2p's per-length load now takes the
tents' Galerkin overlap, and its column above reads the licensed one to five
figures at every n (tests/fixtures/razor2p_load_weighting_2416/).
