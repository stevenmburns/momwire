momwire#2239 - the speed of light a TL card is phased at.

Invented decks: an 11-segment half-wave dipole fed at 299.8 MHz through a
50 ohm TL (end-2 shunt 0.02 S) into the middle of a short 3-segment wire 5 m
away. tl_long's line is 1000.125 m, tl_mid's 100.125 m. At c = 299.8 the
wavelength is exactly 1 m and both lines are 0.125 wavelength past whole, so
the two decks print the same drive row; at the SI c (299.792458) they are
0.15 and 0.1275 wavelength past whole and print differently.

N2_ printouts are nec2c 1.3.1's, N42_ licensed NEC-4.2's (release build
nec42-release, sha256 5fc0d508e4cd0926...), N5_ licensed NEC-5's
(nec5-ripplefix on Haswell, sha256 4f27b568bb35890b..., our Linux build of
the licensed source). Each deck was copied, blank lines stripped, into a
fresh directory per run, OMP_NUM_THREADS=1. Run 2026-12-17, black box,
numbers only.

  nec2c      32.448 + j5.6970 for both lines
  NEC-4.2    32.448 + j5.6969 for both lines
  NEC-5      31.110 + j4.0630 for both lines

All three phase a TL card at 299.8. tests/test_tl_phase_2239.py holds them.
