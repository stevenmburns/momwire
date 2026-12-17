momwire#1891 - the fourth field of an LD card (an end code) outside {0, 1, 2}
on the NEC-5 dialect.

Invented decks, not EZNEC sessions: a 0.5 m dipole of 11 segments at
299.7925 MHz, current source EX 4 at node 6, and one 50 ohm load whose
address the deck varies. A 50 ohm load moves the drive impedance by a
different amount at every node, so the drive row says which node the
load landed on.

The N5_ printouts are licensed NEC-5's: nec5-ripplefix on Haswell
(sha256 4f27b568bb35890bbe08cf7c67ce0661e251353f0e596289e004ba8f567e255b),
run as `nec5-ripplefix m.nec m.out` with OMP_NUM_THREADS=1, each deck in a
fresh directory. Run 2026-12-17, black box, numbers only.

Drive impedance (ohms) by card:

  LD 4,1,5,0    131.04 + j22.644   node 5 (EZNEC's spelling)
  LD 4,1,5,1    123.70 + j19.645   node 4 (end 1 of segment 5)
  LD 4,1,5,2    131.04 + j22.644   node 5 (end 2 of segment 5)
  LD 4,1,5,3    131.04 + j22.644   as end 2
  LD 4,1,5,7    131.04 + j22.644   as end 2
  LD 4,1,5,-1   131.04 + j22.644   as end 2
  LD 4,1,3,1     96.831 + j24.596  node 2
  LD 4,1,3,2    111.03 + j20.840   node 3
  LD 4,1,-3,1    96.831 + j24.596  node 2: the sign is ignored
  LD 4,1,-3,2   111.03 + j20.840   node 3: the sign is ignored
  LD 0,1,5,2,50.,1.e-8,0.   134.94 + j42.053
  LD 0,1,5,7,50.,1.e-8,0.   134.94 + j42.053   LD 0 reads the field the same way
  LD 4,1,0,3    no drive row: NEC-5 stops on a zero segment number

Every loading-table row prints FROM = THRU = |field 3| (`1 5 5`, `1 3 3`
for -3). Each row is one load, never a range.

So: a nonzero end code of 1 is end 1 of segment |LDTAGF|; every other
nonzero value is end 2; the segment field's sign is ignored once the end
code is nonzero. Probed beside these (not kept): end codes 4, 5, 6, 9, 11,
12, 20, -2 and -5 on segment 5 all answer as end 2, as do segments 1, 10,
-1 and -11 with end codes 2, 3 and -1. A segment past the wire's end
(LD 4,1,12,2) runs as no load at all, which this dialect refuses. An EX card
with 3 in the same field stops NEC-5, so EX keeps the strict reading.

tests/test_ld_end_code_1891.py holds them.
