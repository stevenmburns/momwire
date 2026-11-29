momwire#2192 - a crossing node whose one buried member is a stub, with
thinner buried radials bonded to the stub's far end.

Invented decks (scratch/2192-below-member/decks.py, written for this issue;
no user's deck): a 5 m vertical (wire 1, 40 segments, 6 mm) standing on the
crossing node at z = 0, a one-segment stub (wire 2, 6 mm) from the node down
to a hub at -0.15 m, and eight 4 m radials (wires 3-10, 16 segments each,
one wire per tag) leaving the hub horizontally. 14 MHz, soil 13 / 0.005
(GN 2), GE -1, a knot source at end 2 of the vertical's segment 4 (0.5 m up).

  stem                radial radius
  stub_radials_r4     1.5 mm      (the stub / radial ratio 4)
  stub_radials_r8     0.75 mm     (ratio 8)
  stub_radials_ctrl   6 mm x (1 - 1e-9): the CONTROL - every card at and
                      above the node identical to the two above, and the
                      radials a hair off the stub's radius so that momwire
                      takes the same two-radius spelling on it

The .out files are our licensed NEC-5 (nec5cl, Linux, sha256 2068ae67...)
printouts of exactly those decks, run 2026-11-29 on xps13, quoted as numbers
only, never as internals. ANTENNA INPUT PARAMETERS:

  deck                NEC-5 impedance (ohms)
  stub_radials_r4     55.817 + 7.2360j
  stub_radials_r8     58.948 + 7.5764j
  stub_radials_ctrl   49.005 + 5.4795j

GE -1, not GE 1: NEC-5's flag 1 is documented as not for wires below the
surface, and on this shape it does not conserve current at the joins.

What they are for (tests/test_crossing_below_member_2192.py): the impedance
on every crossing family within the crossing decks' 1 % bar, and the
radial-radius RESPONSE (each spread deck minus the control), in which the
node convention's own gap cancels. scratch/2192-below-member/ has the
ladders: the differential on a_below, and the agreement table over depths,
soils and radius ratios.
