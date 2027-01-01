# momwire#2407: `feed_break` and a port's neighbours

2027-01-01, from a24db1b2. Invented antennas only. `feed_break` stays opt-in.

## The defect

A port within one segment of another on its wire was not broken. So a second
port on the next segment took the break from the first, a 0 V source (nothing,
electrically) included. A 10 m dipole of 0.5 mm wire at 28.2 MHz, 21 segments,
centre fed: 4842 - 341j alone, 4430 + 1390j with a 0 V card on the next
segment. The refined mesh (x27) reads 4850 - 299j unbroken, 4813 - 515j broken.

The rule was there for an LD over a range of segments, which a deck reader
expands into one lumped load per segment (../2407-sites/PLAN.md, section 4:
no gain, more unknowns). Conditioning was never the reason, and is not a
problem: below.

## The rule

**A port is broken whatever its neighbours are, except a member of a spread
load: a port that is only a load (no source, no TL / NT end) with an EQUAL
load within one segment of it on its wire.**

The break is there because a gap's voltage jump makes the charge jump. That is
a property of the gap, not of what is next to it. Equal loads side by side are
NEC's spelling of an impedance along the wire, where no charge jumps; that is
a property of the loads. The deck front ends say which ports are loads
(`feed_loads`); a caller of `BSplineSolver` that does not gets every port
broken.

No rule that reads positions alone can do both jobs. If a lone port is broken
and adding a port never removes a break, every port is broken, a load range
with the rest. So the choice is `all`, or a rule told what a port is.

Sibling and image breaks (`_congruent_elements`) follow: a port near the
corresponding site no longer stops one. Only a wire fed off any knot or centre
still does.

## Candidates

`rules.py` (the rules), `study.py` (the ladders), `table.py` -> `table.txt`
(every case). |dZ|/|Z| in % at x1 against the x27 mesh (x9 over and in soil),
unbroken reference / broken reference; the ports stay in place as the mesh
refines, so from x3 every rule gives the reference's breaks.

| full-wave dipole | shipped | chain of 3+ smooth | all | taken | by voltage |
|---|---|---|---|---|---|
| 0 V next | 36 / 40 | 0.9 / 3.6 | 0.9 / 3.6 | 0.9 / 3.6 | 0.9 / 3.7 |
| 1000 + 2000j next | 17 / 19 | 0.9 / 1.0 | 0.9 / 1.0 | 0.9 / 1.0 | 7.6 / 7.3 |
| both driven | 14 / 16 | 0.2 / 1.6 | 0.2 / 1.6 | 0.2 / 1.6 | 0.2 / 1.6 |
| 0 V both sides | 36 / 40 | 36 / 40 | 0.9 / 3.6 | 0.9 / 3.6 | 0.9 / 3.7 |
| feed beside 3 loads | 35 / 39 | 35 / 39 | 0.9 / 3.3 | 0.8 / 3.3 | 0.8 / 3.3 |
| feed in 21 loads | 32 / 36 | 32 / 36 | 0.9 / 2.8 | 0.7 / 3.0 | 0.7 / 3.0 |
| 10 loads, feed away | 0.6 / 0.6 | 0.6 / 0.6 | 0.6 / 0.6 | 0.6 / 0.6 | 0.6 / 0.6 |

Over soil, buried, at an open end, across and beside a bend, and at a
three-wire joint the 0 V neighbour does the same: shipped equals off (4 to
47 %), the taken rule equals the lone port.

- **chain of 3+ smooth** moves the defect to the third port.
- **by voltage** leaves a high-impedance load smooth, and makes the
  short-circuit Y depend on its own drive.
- **all** is as accurate, and the largest condition number is 6e3 against
  2.6e3 shipped. It costs three times the unknowns on a loaded run
  (`cost.txt`: 2001 loaded segments, 6003 unknowns, about 6 times the time
  and 3 times the memory).

The two differ on a high-impedance run, where the deck itself has two
readings: loads at those places, or one load per segment of whatever mesh
(`spread`, NEC's range). A 3000j coil over three segments reads 2970 + 1658j
in place and 2006 + 1839j spread; broken is 2 % from the first, smooth 3 %
from the second. A range means the second, so it stays smooth, as on main.
Two UNEQUAL loads side by side are two parts, and are broken (half-wave, 3000j
beside 20 ohm: 5.5 % shipped, 0.2 %).

## What a 0 V port still moves

Its own break enlarges the basis: 2.1e-4 of Z from the next segment, 1.3e-5
from two away, on the dipole above; 1e-5 on a half-wave one. Kept on adjacent
segments as the mesh refines it stays about 1.4e-4. It is not zero because the
0 V port is itself broken, and it must be: a load is a 0 V port. A 0 V source
ON a segment of a spread load breaks that segment.

## Corpora

`corpus.py` (every `.nec` / `.deck` under tests/ and its printout, in each
dialect), `compare.py`; lists in `moves.txt`.

- **Off: no bit differs**, in the printouts or in the solver's B, Z and
  coefficients: 120 NEC-2, 502 NEC-4.2 and 427 NEC-5 decks with a bs2 solve.
- **On: 11 of the 490 broken NEC-4.2 decks change**, all with a port beside
  another; 8 print another impedance. No NEC-2 deck changes, and the NEC-5
  dialect never breaks.

The movers against a refined mesh (`movers.py`), error of the x1 answer in %,
broken reference / unbroken reference:

| deck | move | main | here | refined to |
|---|---|---|---|---|
| N2_ and N42_mixed_three | 11.8 | 16.9 / 11.0 | 3.5 / 1.9 | x9 |
| p8_two_runs | 1.7 | 2.4 / 2.0 | 1.9 / 2.0 | x9 |
| p89_pt_minus1_between_runs | 0.7 | 1.1 / 1.0 | 1.0 / 1.1 | x9 |
| Cardioidmodnec2, Cardioidmodnec4 | 0.6 | 0.9 / 0.9 | 1.1 / 1.2 | x9 |
| WA7ARK-OCF-Load-Xfmr-TL | 0.2 | 0.3 / 0.2 | 0.1 / 0.4 | x3 |
| fat_collinear_pair | 0.1 | 4.2 / 1.3 | 4.1 / 1.4 | x5 |

Only the first is decided. The others move by less than the two references
differ, or than the x1 mesh is off by; the two Cardioids are 0.2 % worse, the
low-impedance cost the break has on a lone port too. The refined references
still drift (mixed_three: 310 broken, 338 unbroken at x9).
