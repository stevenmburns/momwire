momwire#2426 - the geometry-section TL card: NEC-5's connection tolerance.

Invented decks, not user decks: two collinear 5 m wires along x of radius 1 mm
at 14.2 MHz in free space, wire 1 from x = 0 to 5 and wire 2 from x = 5.02 to
10 (five segments each), fed at segment 3 of wire 1 (EX 0 1 3 0 1 0), a 0.02 m
gap between the two ends.  TNODE is a fraction of the segment length at a
node (1 m here, so 0.02 relative to wire 1's end segment).

  N5_gap            no card                      12.615 - j951.94  (unconnected)
  N5_tl001          TL 0 0 0.001 before the GWs  12.615 - j951.94  (unconnected)
  N5_tl1            TL 0 0 0.1 before the GWs    90.384 - j80.207  (connected)
  N5_tl1_between    TL 0 0 0.1 between the GWs   90.384 - j80.207  (connected)
  N5_closed         no card, gap closed (x = 5)  90.373 - j80.247

N5_ files are licensed NEC-5's printouts (nec5-ripplefix on Haswell, sha256
4f27b568bb35890bbe08cf7c67ce0661e251353f0e596289e004ba8f567e255b, our Linux
build of the licensed source).  Each deck was copied to model.nec in a fresh
directory and run black box with OMP_NUM_THREADS=1, under flock -s
~/timing.lock, with its program-input lines on stdin:
    printf 'model.nec\nmodel.out\n' | nec5-ripplefix
Run 2026-12-18; numbers only.

N42_ files are licensed NEC-4.2's (bench-nec42/exe/nec42 on Haswell, run as
`nec42 model.nec model.out`) on the same decks.  N42_gap is the control: it
solves.  N42_tl1 and N42_tl1_between stop at the TL card with
"DATAGN: STRUCTURE GEOMETRY DATA ERROR" and print no impedance: NEC-4.2 has no
tolerance card, and a TL before GE is a geometry-card error there.

More decks, same method (2026-12-18).  The wire 2 start is 5.00005 (a 5e-5 m
gap, inside the default 1e-4 and outside 1e-5) in the near_ decks, which show
how NEC-5 reads a TNODE that is missing, zero or negative:
  N5_near_default  no card                  joined (90.373 - j80.247)
  N5_near_zero     TL 0 0 0                 joined: zero is the DEFAULT, not exact
  N5_near_neg      TL 0 0 -0.1              joined: the default
  N5_near_short    TL 0 0 (no third field)  joined: the default
  N5_near_tiny     TL 0 0 1e-5              not joined (12.650 - j951.82)
  N5_big           the closed deck, TL 0 0 2  NEC-5 stops: "Edge length on element
                                            1 is zero after applying tolerance"
Where a too-large TNODE stops depends on the geometry: on the closed deck 1
solves and 2 stops; on the gapped deck 0.9 solves and 0.99 stops (element 7).
The reader refuses TNODE past 1 and accepts the rest.
Also: TL 1 0 0.1 and TL 0 3 0.1 are accepted as TL 0 0 0.1; of two cards the
later wins; a TL after GE is the transmission-line card, as ever.  The reader
refuses a non-finite TNODE by name.
