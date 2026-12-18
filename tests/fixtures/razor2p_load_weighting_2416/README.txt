momwire#2416 - razor2p's per-length load weighting, held against licensed
NEC-5 at the same segmentation (Steve, 2026-12-18: the twin answers as NEC-5
does at each mesh, not only in the limit).

Invented decks, written for this issue; no user's deck. 299.7925 MHz,
radius 0.5 mm, a current source EX 4, n segments per wire, n = 11 and 41:

  dip_ld3_heavy_n      a 0.5 m dipole (free space, GE 0,-1), fed at its
                       middle segment, "LD 3,1,0,0,1.e6,0.,0." (1e6 ohm/m)
  dip_ld5_cu_n         the same dipole, "LD 5,1,0,0,5.8e7,0." (copper):
                       the control the two weightings cannot tell apart
  tee_ld3_heavy_n      a three-wire junction (a 0.5 m dipole of two wires
                       and a 0.2 m stub up from its centre), every wire
                       "LD 3,k,0,0,1.e5,0.,0.", fed at segment n-1 of wire 1,
                       beside the junction, so the junction tents carry the
                       drive current
  gndup_ld3_heavy_n    a 0.25 m vertical on perfect ground (GN 1, GE 1),
                       split at its first knot into a one-segment base wire
                       (tag 1, unloaded) and the rest (tag 2, n-1 segments,
                       1e5 ohm/m), fed at tag 2's first segment, beside the
                       grounded tent
  gnd_ld3_heavy_n      the same vertical as one wire, ALL of it loaded
                       (1e5 ohm/m), fed at segment 2
  gndmirror_ld3_heavy_n  the image of gnd_ld3_heavy_n: a 0.5 m dipole of 2n
                       segments, all loaded, in free space, fed by two
                       mirrored sources (segments n+2 and n-2)
  rod_ld3_heavy_n      14 MHz over soil 13 / 0.005 S/m (GN 2, GE -1): a 5 m
                       vertical (n segments, 3 mm) on a 1 m rod into the
                       soil (n/5 segments), meeting at the interface, the
                       ROD loaded "LD 3,2,0,0,30000.0,0.,0.", fed at segment
                       2 of the vertical; n = 20 and 40
  rod_unloaded_n       the same rod deck with no load card

The N5_*.out printouts are licensed NEC-5's: nec5-ripplefix on Haswell
(sha256 4f27b568bb35890bbe08cf7c67ce0661e251353f0e596289e004ba8f567e255b),
run as `nec5-ripplefix m.nec m.out` with OMP_NUM_THREADS=1, each deck copied
to m.nec in a fresh directory. Run 2026-12-18, black box, numbers only.

Drive impedance (ohms), and razor2p's in the nec5 dialect with the old
weights (3h/8, h/8) and the new (h/3, h/6), relative gap to NEC-5:

  deck                 licensed NEC-5      old weights            new weights
  dip_ld3_heavy_11     26381 - j2759.8     32218 - j2272.3 22.1 %  26381 - j2759.7 0.000 %
  dip_ld3_heavy_41     8729.3 - j5606.5    9779.5 - j5054.8 11.4 % 8729.2 - j5606.4 0.001 %
  dip_ld5_cu_11        80.375 + j30.263    80.376 + j30.263 0.001 % 80.374 + j30.262 0.002 %
  dip_ld5_cu_41        82.879 + j42.773    82.878 + j42.771 0.002 % 82.878 + j42.771 0.002 %
  tee_ld3_heavy_11     2795.6 - j2375.9    2869.9 - j2281.4 3.28 % 2795.6 - j2375.8 0.003 %
  tee_ld3_heavy_41     2006.5 - j2007.8    2010.5 - j2000.4 0.30 % 2005.8 - j2007.3 0.030 %
  gndup_ld3_heavy_11   3163.7 - j1961.1    3191.0 - j1874.0 2.45 % 3163.6 - j1961.1 0.003 %
  gndup_ld3_heavy_41   1718.2 - j1382.3    1721.2 - j1377.7 0.25 % 1718.2 - j1382.2 0.005 %
  gnd_ld3_heavy_11     2779.5 - j2567.6    2783.3 - j2448.4 3.15 % 2676.9 - j2552.0 2.74 %
  gnd_ld3_heavy_41     2070.1 - j1531.5    2170.7 - j1598.0 4.68 % 2168.7 - j1604.2 4.76 %
  gndmirror_ld3_heavy_11  2676.9 - j2552.0 (both sources)
  gndmirror_ld3_heavy_41  2168.7 - j1604.3 (both sources)
  rod_ld3_heavy_20     793.88 - j1192.7     loading increment (loaded minus
  rod_ld3_heavy_40     983.61 - j874.90     unloaded) off NEC-5's by 9.56 % and
  rod_unloaded_20      85.242 - j58.295     9.74 % on the old weights, 0.057 %
  rod_unloaded_40      84.131 - j55.312     and 0.017 % on the new

So:
- On the dipole, the junction and the grounded wire with its base segment
  unloaded, the new weights read NEC-5's printout to its rounding; the old
  weights miss by 0.25 % to 22 %. The copper rows cannot tell them apart.
- The buried rod (the crossing node's tent loaded on its lower wing, the
  rest of the rod all-below) is the C++ front's stencil (the executable's);
  its increment reads NEC-5's, the soil twin gap cancelling in it.
- The three-wire junction keeps a residual at 41 segments (0.030 %; 0.068 %
  at 81, where the unloaded deck is 0.009 % off), ten times under the old
  weights'. It is not yet explained; keeping the old weights on the junction
  tents alone makes it worse, not better (the "mixed" control in
  scratch/razor2p-load-weighting/), so the junction tents take the Gram too.
- A load ON the grounded base segment is a different matter, and neither
  weighting reads it: licensed NEC-5's monopole is not its own mirror
  dipole there (2779.5 - j2567.6 against 2676.9 - j2552.0 at 11 segments).
  razor2p's monopole IS that mirror dipole, to the printout, at both
  counts: it keeps image theory, and NEC-5's grounded-base convention is
  left as an open question (Steve's call), pinned here so that a change on
  either side is seen.
- Since momwire#2440 (Steve, 2026-12-18: razor2p follows NEC-5 on
  answers) razor2p's grounded row takes half its load over PEC, and the
  two gnd_ld3_heavy rows read NEC-5's monopole: 2779.4 - j2567.6 (0.003 %)
  and 2070.1 - j1531.5 (0.000 %). The table above is the #2416 record.

tests/test_razor2p_load_weighting_2416.py holds them.
