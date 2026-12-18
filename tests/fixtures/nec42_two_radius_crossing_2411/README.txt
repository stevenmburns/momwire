momwire#2411 - the NEC-4.2 slot on a crossing node that joins two wire radii
(a buried rod of one radius meeting an above-ground wire of another at z = 0).

Invented decks, 3.5 MHz, Sommerfeld ground (GN 2, eps_r 13, sigma 0.005 S/m),
GE -1. Each is a 1.5 m vertical rod below the interface, joined at z = 0 to a
1 mm wire: one 0.25 m fed segment, then 9.75 m in 39 segments.

  v5_r6p0_m6    rod radius 6 mm, rod in 6 segments   (two-radius node)
  v5_r6p0_m24   rod radius 6 mm, rod in 24 segments  (two-radius node)
  v4_uni_m6     rod radius 1 mm, rod in 6 segments   (uniform-radius control)

N42_ printouts are licensed NEC-4.2's (bench-nec42/exe/nec42 on Haswell,
sha256 02c6fc87c8cb75cbfc7444809d7e0656fcbeaf5b83689efb9e919956739647cd).
N5_ printouts are licensed NEC-5's (nec5-ripplefix on Haswell, sha256
4f27b568bb35890bbe08cf7c67ce0661e251353f0e596289e004ba8f567e255b, our Linux
build of the licensed source). Each deck was copied, blank lines stripped, into
a fresh directory per run, OMP_NUM_THREADS=1, under flock -s ~/timing.lock:
  NEC-4.2: nec42 model.nec model.out
  NEC-5:   printf 'model.nec\nmodel.out\n' | nec5-ripplefix
Run 2026-12-17 (03:08-03:17 UTC on 12-18), black box, numbers only.

ANTENNA INPUT PARAMETERS (ohms), with momwire nec42-bs2 at origin/main 8ce19f7e:

  deck          licensed NEC-4.2      licensed NEC-5        nec42-bs2
  v5_r6p0_m6    130.745 - j585.349    101.38 - j581.70      100.385 - j574.050
  v5_r6p0_m24   -39.777 - j489.365    100.74 - j581.45      100.234 - j573.945
  v4_uni_m6     131.332 - j586.655    131.45 - j593.35      130.880 - j585.671

What they show: on the two-radius node, licensed NEC-4.2's answer does not
settle with the rod's mesh. It moves 34 % between 6 and 24 rod segments and its
input resistance goes negative. Licensed NEC-5 and nec42-bs2 move by under 1
ohm. With one radius on both sides of the node the slot agrees with NEC-4.2 to
0.2 %. Steve's decision (2026-12-17): a documented gap; nec42-bs2 keeps its
converged answer on a two-radius crossing node.

The full bisection behind these three decks is
docs/2026-12-17-nec42-two-radius-crossing-2411.md.
tests/test_nec42_two_radius_crossing_2411.py holds them.
