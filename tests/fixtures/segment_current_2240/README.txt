momwire#2240 and #2241 - where a segment's current is read, and a beverage
station deck's phantom wire.

Invented decks, 14.2 MHz, free space:
  dip       a 21-segment dipole, 10.2 m, radius 1 mm, fed at segment 11
  pair_1    the dipole and a 10.0 m twin 2 m away, the first fed
  pair_2    the same pair, the second fed (its segment 11 is global 32)
  pair_12   the same pair, both fed at 1 V
And at 3.5 MHz over Sommerfeld ground (eps_r 13, sigma 0.005), GE -1:
  bev_phantom       two 1.5 m buried rods (radius 6 mm), a 150 m wire 2 m up
                    (1 mm) with 470 ohm at the far riser, fed through 10 m of
                    50 ohm TL from a phantom wire 30 km up pinned by LD 4 1e10
                    on both segments, radius 3 mm (neither side's)
  bev_phantom_same  the same with the phantom at the wire's 1 mm

N2_ printouts are nec2c 1.3.1's (/usr/bin/nec2c, sha256 16d9dc32d8c2428f...).
N42_ are licensed NEC-4.2's (bench-nec42/exe/nec42 on Haswell, sha256
02c6fc87c8cb75cb...). N5_ are licensed NEC-5's (nec5-ripplefix on Haswell,
sha256 4f27b568bb35890b..., our Linux build of the licensed source). Each
deck was copied, blank lines stripped, into a fresh directory per run,
OMP_NUM_THREADS=1: nec2c -i X.nec -o X.out; nec42 model.nec model.out;
NEC-5 on stdin "model.nec / model.out". Run 2026-12-17, black box, numbers
only.

What they show (dip):
  nec2c    AIP current 1.3943E-02 + j1.3020E-03; currents row 11 the same;
           row 1 1.2468E-03, row 10 1.3797E-02 + j1.1544E-03
  NEC-4.2  AIP 1.39430E-02 + j1.30249E-03; row 11 the same; row 1 1.2468E-03
  NEC-5    AIP 1.3717E-02 + j2.6435E-03; row 11 1.37175E-02 + j2.54409E-03,
           NOT the AIP current: NEC-5's own convention, which momwire's NEC-5
           slot already follows (untouched by #2240)
So nec2c and NEC-4.2 print each segment's current at its centre, where a
gap feed sits, and the fed row is the input current.

pair_1 / pair_2 / pair_12: on all three references the current printed on
the UNDRIVEN port's segment is the cross admittance, as superposition reads
it: pair_12's input current at a port = that port's own AIP current
(pair_1 or pair_2) + the other run's currents row there. nec2c: 1.2001E-02
+ j1.7660E-02 + (-9.4920E-04 - j1.7938E-02) = 1.1052E-02 - j2.78E-04, the
pair_12 row 1.1052E-02 - j2.7798E-04.

bev_phantom against bev_phantom_same (licensed NEC-4.2): the same input
row, 3.15582E-03 + j1.79653E-02 A (9.48518 - j53.9967 ohm), to every printed
digit. The phantom's radius moves nothing.

tests/test_segment_current_2240.py holds them.
