momwire#1457 - GE 0 (and GE -1) with a wire end standing on a ground.

Invented decks: a 10 m vertical, 11 segments of 1 mm radius, its foot at
z = 0 and fed there, at 7 MHz; over GN 1 (pec), over a 13 / 0.005 Sommerfeld
ground written GN 2 (som), over the same ground as GN 0 (gn0), and in
free space (free), under GE 0 (ge0), GE 1
(ge1) and GE -1 (gem1).

N2_ printouts are nec2c 1.3.1's, N42_ licensed NEC-4.2's (release build
nec42-release, sha256 5fc0d508e4cd0926...), N5_ licensed NEC-5's
(nec5-ripplefix on Haswell, sha256 4f27b568bb35890b..., our Linux build of
the licensed source; the same answers from nec5t there, while the laptop
build ~/bin/nec5-licensed aborts on the GE 0 and GE -1 decks over GN 1).
Each deck was copied, blank lines stripped, into a fresh directory per run,
OMP_NUM_THREADS=1. Run 2026-12-17, black box, numbers only.

  ground  engine    GE 0              GE -1             GE 1
  GN 1    nec2c     47.902 - j6779.0  47.902 - j6779.0  32.364 - j32.501
          NEC-4.2   47.901 - j6779.1  47.901 - j6779.1  32.364 - j32.502
          NEC-5     25.362 - j2877.9  25.362 - j2877.9  32.621 - j35.990
  GN 2    nec2c     115.87 - j6835.3  115.87 - j6835.3  119.90 - j112.32
          NEC-4.2   115.75 - j6835.2  115.75 - j6835.2  43.263 - j27.735
          NEC-5     47.123 - j2893.7  47.123 - j2893.7  44.637 - j34.249
  GN 0    nec2c     126.20 - j7053.0  126.20 - j7053.0  153.08 - j424.69
          NEC-4.2   126.20 - j7053.1  126.20 - j7053.1  26.405 - j30.143
          NEC-5     47.123 - j2893.7  47.123 - j2893.7  44.637 - j34.249

Every engine reads GE 0 over a ground as GE -1: the end in the plane is left
unconnected. Only GE 1 connects it. tests/test_ge_contact_1457.py holds them.
