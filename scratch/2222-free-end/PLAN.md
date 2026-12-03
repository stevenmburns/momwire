# momwire#2222: a buried wire's free end in the ground plane (GE -1)

Written 2026-12-02, before the post-change runs. Invented decks only
(`decks.py`): A is the issue's deck; B is poor soil (eps 5, sigma 0.001) at
14.2 MHz with a 0.5 m deep L; C is rich soil (eps 30, sigma 0.03) at 3.6 MHz
with two 0.2 m risers, i.e. two free ends in the plane. Each deck at
z_end = -1 mm, -0.1 mm, 0, +0.1 mm, +1 mm.

## Order of work, stated plainly

The licensed NEC-5 column (`nec5_table.txt`) was run BEFORE this file was
written, to see whether the reference is continuous through z = 0 on the two
new decks as it is on deck A in the issue. It is (5 printed figures, all
three decks). The predictions below are for OUR answers, none of which had
been run on the change when this was written.

One pre-change probe was run (laptop, momwire 93673c88, deck A, `sens.py`):
the free end at -1 mm, -0.1 mm, -10 um, -1 um and -0.4 um (just clear of the
touch tolerance, 3e-7 m on the 0.3 m riser). Both bases converge smoothly as
the depth goes to zero: razor2p 221.72336 + j52.18895 at -0.4 um and
-1 um alike; bs2 218.19914 + j43.62208. That is what the design rests on.

## Design

A free end in the plane on a wire otherwise below it is read as ending in
the soil by moving that ONE end to `ground_z - 10 * tol`, where `tol` is the
wire's own `_ground_spec.ground_touch_tol` (1e-6 of its polyline length). So
the depth is 1e-5 of the wire's length: 3 um on deck A's riser.

- Detection tolerance: `tol`, the solver's own touch tolerance. An end
  outside it is already served at its real depth; an end inside it is the
  one every solver refuses today. So the change touches exactly the refused
  band and nothing else.
- Depth 10 * tol: clear of that band by an order of magnitude, so every
  downstream "touches the plane" test (all of them use `tol`) reads the end
  as below, and still 1e-5 of the wire's length, where the probe above puts
  the answer at the depth -> 0 limit to better than 1e-6 relative.
- "Free" means no point of any other wire within 100 * tol of the end: a
  junction or crossing there is left alone (its own rules and refusals
  apply).
- A free end in the plane on a wire ABOVE the plane is the ground-contact
  case: untouched.
- Where: once, in each solver's constructor (`bs2` family, razor, sinusoidal
  family, pulse), on the polylines it was given, so the native API and every
  Python door (NEC-5 seam, NEC-4.2 slot, nec2c portal) see the same thing;
  and in the C++ front halves that replay those constructors.

## Predictions

P1 continuity (ours). For each deck and each of bs2, razor2p:
  Z(0) differs from Z(-0.1 mm) by < 0.01 % of |Z| and from Z(-1 mm) by
  < 0.05 %, and lies between Z(-0.1 mm) and the depth -> 0 limit (it IS that
  limit to < 1e-6 relative). Versus the ABOVE side (+0.1, +1 mm, the crossing
  split): razor2p within 0.02 %. bs2's above side I expect to be OFF its
  below side: the pre-change probe on deck A already shows bs2 at +0.1 mm and
  +1 mm (227.10 + j79.19) far from its own -0.1 mm (218.20 + j43.62), which
  is a property of the crossing split with a sub-mm above stub on bs2, not of
  this change. So for bs2, "Z(0) within the spread of +-0.1 mm, +-1 mm" holds
  trivially and is not evidence; the evidence is agreement with the below
  side.

P2 black box. razor2p at z = 0 within 0.05 % of the licensed NEC-5 on all
  three decks (it is within 0.02 % on deck A at +-1 mm per the issue). bs2:
  its offset from NEC-5 at z = 0 equals its offset at -1 mm to within 0.05 %
  of |Z| (the change adds nothing to bs2's basis difference).

P3 C++ == Python: bit-identical Z where both serve (NEC-5 seam bs2 vs razor
  front parity tests and the exe parity tests), because the C++ front halves
  apply the same arithmetic in the same order.

P4 reverted: the new tests fail on the reverted solver/front change (the
  in-plane end refuses again).

## Addendum (written before deck D's runs on our side)

Deck C on razor2p is refused at -1 mm, -0.1 mm and 0 alike, by name: its two
risers, 16 m apart, end so near the surface that their below/below pair
elevation is under razor's grazing floor (0.0167 deg). That refusal predates
this change (it fires at -1 mm), so deck D is deck C with ONE riser, for
razor2p. NEC-5 on D (run first, as for A-C) prints 57.727 + j34.458 at every
z_end. Prediction for ours on D, same as P1/P2: razor2p within 0.05 % of
NEC-5 at z = 0 and Z(0) within 1e-4 of Z(-0.1 mm); bs2's offset from NEC-5
at 0 equal to its offset at -1 mm to 0.05 % of |Z|.

## Results (Haswell, branch head 13e623a7, `gates.py continuity` -> `continuity.txt`)

What the first run found, before the predictions could be scored: the NEC-5
seam's bs2 answer at z = 0 jumped to its crossing-deck value (227.10 +
j79.19 on deck A, against 218.20 + j43.62 at -1 um). The seam counted every
plane node a buried span ends on as a crossing node, so a free end switched
the deck to the crossing's delta-gap feed spelling. Fixed in the seam (a node
only one span end reaches is no crossing), Python and C++. The numbers below
are after that fix. The kinds probe (`kinds.py` -> `kinds.txt`) then found a
source AT the free end served by razor2p as the node below and by SG as
1e33 ohm; it is now refused as a free end, as it is 0.1 mm deeper.

| deck | basis | Z(0) | vs Z(-0.1 mm) | vs Z(-1 mm) | NEC-5 at 0 | ours vs NEC-5 at 0 | at -1 mm |
|---|---|---|---|---|---|---|---|
| A | razor2p | 221.7234 + j52.1890 | 3.9e-06 | 4.1e-05 | 221.69 + j52.199 | 1.53e-04 | 1.39e-04 |
| A | bs2 | 218.1991 + j43.6221 | 4.4e-07 | 1.1e-05 | 221.69 + j52.199 | 4.07e-02 | 4.07e-02 |
| B | razor2p | 207.5498 + j188.0431 | 2.8e-05 | 3.0e-04 | 207.60 + j188.02 | 1.97e-04 | 1.87e-04 |
| B | bs2 | 220.9116 + j188.5354 | 9.0e-06 | 1.3e-04 | 207.60 + j188.02 | 4.76e-02 | 4.77e-02 |
| C | razor2p | refused (grazing floor) at -1, -0.1 mm and 0 alike | | | 57.728 + j34.457 | | |
| C | bs2 | 56.5558 + j31.5102 | 2.5e-10 | 1.8e-08 | 57.728 + j34.457 | 4.72e-02 | 4.72e-02 |
| D | razor2p | 57.7292 + j34.4335 | 7.0e-09 | 7.2e-08 | 57.727 + j34.458 | 3.66e-04 | 3.66e-04 |
| D | bs2 | 56.5552 + j31.5105 | 1.7e-10 | 1.3e-08 | 57.727 + j34.458 | 4.72e-02 | 4.72e-02 |

(relative differences, |dZ|/|Z|)

P1: held. razor2p's Z(0) lies inside the +-0.1 mm, +-1 mm spread on A, B and
D. bs2's Z(0) agrees with its below side to < 1.3e-4 everywhere, and as
predicted is NOT inside the spread on A and B: bs2's above side (+0.1, +1 mm,
the crossing split, delta-gap spelling) sits 4-18 % away from its own below
side (deck A 227.10 + j79.19, deck B 192.25 + j197.87, decks C/D 59.96 +
j46.20). That is bs2's buried-to-crossing transition, present before this
change at +-0.1 mm, and not something this change can move.

P2: held. razor2p within 0.04 % of NEC-5 at z = 0 on A, B, D; bs2's offset
from NEC-5 at 0 equals its offset at -1 mm to the printed digits.

P3, P4: see the tests (`tests/test_free_end_in_plane_2222.py`) and the
reverted-tree check in the PR notes.

## P4, the reverted tree (Haswell `~/b2222-rev`: head 13e623a7 with the three source commits reverted, rebuilt with `MOMWIRE_REQUIRE_ACCEL=1`)

The new and changed tests against it: 26 failed, 25 passed. Every door test
fails with the old behaviour (`ValueError: wire 1 ends in the ground plane
with no crossing junction there`, the portal's "write GE 1", the NEC-4.2
slot's NEC ERROR, the razor front raising instead of declining, the
sinusoidal front dump `empty`, the C++ nec2 reader's DeckError); the helper's
own tests fail on the missing function. The 25 that pass are the 2057
wording tests (the two-buried-wires deck is refused either way) and the
unchanged rest of the sinusoidal front's hand-written decks. During
development, with only the solver change in, `test_the_nec5_seam_serves_it_
continuously[bs2]` failed on exactly the delta-gap switch the seam fix
removes (227.10 + j79.19 against 218.20 + j43.62).
