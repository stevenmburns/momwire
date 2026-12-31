"""Rung-1 physics: a parsed ``nec5`` deck, solved, as a :class:`RunData`.

U2 read the deck, U3 laid out the bytes; this is the middle — the unit that
turns ``(favored tag, node)`` addressing, a ground card and a request into a
momwire solve and reads the answer back into the numbers the printout wants.
It computes physics and formats nothing, exactly as :mod:`._printout`
formats and computes nothing.

Rungs 1 through 4 of the scored ladder (antennaknobs
``docs/status/2026-08-20-eznec-nec5-scored-matrix.md``) are what is served,
and with rung 3 the GROUND is finished: all four cards the dialect writes —
``GN -1`` free space, ``GN 1`` perfect ground, ``GN 0`` / ``GN 2`` Sommerfeld
finite ground and the bare ``GD`` MININEC-type ground — plus ``EX 0``/``EX 4``
sources at a node, ``LD 4`` fixed impedances, node-addressed ``TL`` and ``NT``
networks — separately and, since #504 U3, together in one ``NETWORK DATA``
table — and the ``RP 0`` / ``XQ`` / ``PQ 0`` requests.  Rung 4 is the PHASED
drive: several ``EX 4`` cards at once, which is how this dialect spells an
array, and since momwire#511 that drive may reach the structure THROUGH a
network — a four-square is four set currents, and whether a ``TL`` hangs off
it is the deck's business rather than the drive's.
momwire#516 added the NEAR field, ``NE`` and ``NH``, over the two grounds that
could carry one then — free space and ``GN 1`` — and momwire#545 finishes it:
all four ground cards carry a near field, the two finite ones through the
point evaluator :mod:`momwire._field_point` ("One near field, four grounds and
one point", below).  What is left refuses the OBSERVATION POINT rather than the
ground: the field at a contact-fed wire's base over a finite ground is singular
and no sampling of it converges.  Everything still above the rungs — that one
point, a mixed table whose deck INTERLEAVES the two card kinds, the
multi-source shapes nothing has printed — refuses BY NAME through
:func:`refusal`, because a seam that answers a question it has no gate for is
worse than one that says so.

momwire#553 lands the BURIED wire, and with it a serve matrix rather than a
rung: a wire strictly below a ``GN 0`` / ``GN 2`` interface is solved through
the per-segment medium and the two buried Sommerfeld families, and **such a
deck's IMPEDANCE, its CURRENTS, its CHARGES and its PATTERN are all served**.
The pattern is momwire#570's: :func:`momwire._far_readout.transmitted_moments`
carries a below-interface element to the far zone through the transmitted
Fresnel factors instead of through an image, in the one readout both seams
call, so ``RP 0`` on a buried deck is the same arithmetic as ``RP 0`` on any
other.  Its NEAR field is momwire#1653's (#524 phase 3): each (source side,
observer side) regime composes its own terms in :mod:`momwire._near_buried`,
and a point IN the soil is served on every Sommerfeld deck, buried wire or
not.
A wire CROSSING the interface is served two ways: as the crossing junction
written out (a buried card ending at z = 0 and a card rising from that node,
momwire#667), and since momwire#1281 as ONE card spanning the plane, which
:func:`_plane_crossings` splits at the exact point its line meets z = 0 into
that same junction ("One card through the plane", below).  Two GEOMETRIES
around it refuse, and neither says "buried wires are not served": a buried
wire (or the buried part of a crossing one) over ``GN 1`` or a bare ``GD``,
neither of which has a lower medium to bury it in; and a buried wire on a
deck that also stands a wire END in the plane — the combination momwire#553
measured itself out of.

One card through the plane
--------------------------
A ``GW`` with ends strictly on both sides of a finite ground is cut where its
line meets z = 0, which for a straight card is a fact of the deck rather than
a choice of momwire's.  Every deck node keeps its point, so every address
(``Nec5Node``, the signed spelling) names what it named before.  Two cases:

* z = 0 falls ON node ``k`` (within ``_ground_spec.ground_touch_tol``, the
  solver's own "in the plane"): the card becomes two pieces meeting at that
  node, which is now the crossing node.  Nothing else moves.
* z = 0 falls INSIDE segment ``s``: that segment becomes two, one in each
  medium, so ``N`` segments solve as ``N + 1``.  A piece is a uniform run, so
  each half of the cut segment is a piece of its own, junctioned to the run
  on its side at the segment's old end node — exactly the four-card deck a
  user would write by hand, and solved as that deck to the last bit.

NEC-5 keeps the straddling segment WHOLE (measured 2026-10-01, momwire#1281:
21 segments, z = 0 inside the first, 72.373 + j4.336 against 71.296 + j0.044
for the deck hand-split at z = 0).  This seam does not copy that: a segment
with current in both media is not a discretisation of the crossing junction.
The difference is a discretisation choice and vanishes when a segment
boundary lands on z = 0.  The printout keeps the deck's numbering — element
``s`` prints the mean of its two end-node currents and its charge at its old
centre, read on whichever half holds that centre — and says the wire was
split, in the STRUCTURE SPECIFICATION block.

Courtesy stance, the arc's throughout: every NEC-5 fact below was measured
off captured decks and captured printouts under ``tests/fixtures/eznec/``,
and is cited by capture id.  No NEC-5 source, algorithm or internal
structure is described or relied on.

The basis, and why it is the one
--------------------------------
``BSplineSolver`` at the repo's own default configuration — ``degree=2``,
``feed_model="point"``, no enrichment — which is what
``momwire.deck.build_solver``'s ``"bs2"`` entry constructs and what the
portal solves every NEC-2 deck with, plus the EXTENDED KERNEL (momwire#1326):
NEC-5's own kernel behaves as EK-on and this dialect has no card to say
otherwise, so every basis here takes it unless it or the deck cannot, and
then solves reduced with an ``ExtendedKernelDefault`` advisory.  A deck with
buried wires keeps it above ground on ``bs2`` (momwire#1170 stage 0), on
``razor2p`` (momwire#1614) and on ``sg`` (momwire#1626): the
buried wires solve reduced, and the same advisory says which.

The family used to be no choice at all, and that claim was wrong.  NEC-5
addresses NODES and ``node_gaps`` (momwire#305, the apex-feed arc) is the only
port momwire has AT a node — but a node where a through-current path runs is
also a knot, and a delta gap on that knot is the same series EMF (below, "Two
spellings of a series EMF").  Only a K >= 3 apex genuinely needs the node
port.  So :func:`build_mesh` takes the solver class and spells the drive for
it (momwire#603 U1), and ``RazorSolver`` reaches this seam.  That unit then
gave razor the node port itself, off the through-current unknown its junction
tents already carried, so ``node_gaps`` is True on that row too and the K >= 3
apex is served rather than refused.

Three drive spellings, and the address picks between them
---------------------------------------------------------
* a node where two or more wire ends meet — including the two halves of a
  wire this module CUT because a card addressed a node inside it — is a
  junction, and the source is a series EMF named through the favored wire's
  end (0013's ``EX 4,5,-1``, the five-wire apex; 0010's ``EX 4,1,6``, six
  segments into an eleven-segment dipole);
* a wire end standing IN the ground plane is momwire's ground-contact feed
  — a delta gap at arclength 0 on the grounded piece, the idiom
  ``tests/test_contact_nec5_lane.py`` already gates against this engine's
  own base-fed monopole numbers (0019/0043/0044's ``EX 4,1,-1``);
* a FREE wire end is refused.  There is no through-current path at a lone
  conductor end for a series EMF to sit in, momwire says so at the
  constructor, and no captured deck asks for one.

The first two meet at a CROSSING junction: a node IN the plane that a buried
wire ENDS on, shared with ONE wire rising from it.  It is a junction and not
a grounded node (momwire#1282, :func:`_crossing_site`), and a source there is
the junction's through-current: named through either member, the two
addresses are one port, as NEC-5's own prints of Dan AC6LA's deck say
(``1,-1`` and ``6,-1``, 70.787 − j0.696 Ω both).  razor drives it as a delta
gap on its one tent across the node; the B-spline and sinusoidal-Galerkin
families as a node gap with the junction's continuity imposed
(:func:`_crossing_spelling`).  Under ONE rising wire with several buried
wires ending on the node (radials starting at a vertical's base) the source
is served too, as the node port on the named wire on every knot basis
(momwire#1569); a node with more than one rising wire refuses by name, and so
does the point-matched sinusoidal family, which places no gap on a node at
all.  Every OTHER node in the plane where wires
meet is #151's grounded junction and still refuses.

The address picks the spelling one card at a time, and neither #504 U4 nor
momwire#511 changes that: a phased deck is several cards each picking its own,
and 0031's four are four ground-contact feeds because all four verticals stand
in the plane.  What the phased deck DOES change is the drive: with one source
the card is a scale on a unit probe, with four it is a simultaneous boundary
condition on four coupled ports and the volts that deliver them come out of a
4x4 solve (:func:`_multi_drive_state`).  Put a network under it and the 4x4 is
still a 4x4 — what moves is where its entries come from, because what an
``EX 4`` fixes is the SOURCE current and a driven connection point's source
current is not its structure current.  Two cards on ONE port would be a
boundary condition written twice; both ways to write that — the same address
twice, and the two sides of one cut — refuse by name.

A fourth drive, written in a dialect that has no card for it
------------------------------------------------------------
Those three are the spellings a card ADDRESS picks between, and there is one
more that no address can reach.  NEC-2 has no current-source ``EX`` card, so
EZNEC saving a current-driven model to that dialect spells one as a GYRATOR:
a wire parked ~100 lambda from the antenna whose segments are used as circuit
NODES, an ``EX 0`` on one of them, and an ``NT`` with ``Y11 = Y22 = 0`` and
``Y12 = Y21 = jB`` tying it to the node it really drives.  The deck names the
construction itself — ``CM ! NT #1-2 are EZNEC current sources``.

Read literally the CIRCUIT is right, and this module solves it as written:
the phantom wire is in the geometry, its ``EX 0`` is a source and the ``NT``
is a network card, all three exactly as the deck says.  What is NOT right is
WHERE the driving point reports.  A gyrator inverts impedance, so a source
read where it SITS answers the reciprocal of the antenna's: Dan AC6LA's
Cardioid, one antenna EZNEC wrote to three dialects, read 0.021006 +
0.011503j at the phantom where the native ``EX 4`` twin reads 36.6235 -
20.0547j at the real wire.  momwire#1134 moves the ROW and nothing else
(:func:`_gyrator_drives`, :func:`_gyrator_row`) — the forced current is
``-Y12·V``, restored from the card rather than read back, and the voltage is
the real site's own, which :class:`_PortState` already carried because that
node is a network connection point.

Detection is narrow on purpose: the same parked wire legitimately spells a
source behind a TRANSFORMER or a transmission LINE, and there the source-side
impedance is what the operator asked for.  All 17 ``NT`` cards in the
committed corpus carry a nonzero diagonal, so none of them is a gyrator and
no captured printout moves.

Two spellings of a series EMF, and the BASIS picks between them
---------------------------------------------------------------
The first of those three is one source with two discretizations, and which
one a deck gets is the only thing the solver class decides here.  A basis
carrying ``node_gaps`` gets the node port, and the wire is CUT wherever a
card addressed a node inside it so that port has the two wire ends it needs.
A basis without them gets a ``feeds`` delta gap on the knot itself — the
wire's own interior knot, uncut, or the junction's through-current unknown
where K = 2 ends meet — and no cut anywhere.

Neither is the true one.  They differ by whether the expansion is clamped on
each side of the node or runs continuously through it: 2.03 % on a 5 m dipole
at 30 MHz under degree-2 B-splines, the same class as the basis envelope this
seam already reports against the licensed engine.  What is NOT a matter of
taste is that the cut costs something — a node one element from a wire's end
leaves a one-segment polyline, which no basis wanted.  (It is no longer a
REFUSAL: ``RazorSolver`` serves a one-segment wire junctioned at either end
since momwire#608.  The cut still buys nothing there, and the uncut wire is
still the better-conditioned spelling.)

The bspline half of that is the KNOT FEED, and it is worth naming because
momwire#703 filed against this seam on the belief that it was not: the cut,
the 2-member junction the cut manufactures, the empty ``feeds`` and the
``node_gaps`` series EMF across the join ARE momwire#449's split-fed
spelling, card for card, and have been the bspline drive here since
momwire#603 U1.  What #703 proposed instead — splitting at the fed SEGMENT's
centre rather than at the ADDRESSED NODE — is a half-element mis-location,
worth 13.65 Ω on the insulated-base class (|Z| ~ 980) and 0.24 Ω on a
resonant one.  The measurements that put the engine's own drive at the node,
and the ladder showing the 15 Ω that issue reported to be mostly the engine's
own x1 discretization error, are written up with the gates in
``tests/test_eznec_reactive_drive_agreement.py``.

Measured over the committed captures: razor-nec5 served 11 under the cut,
47 once U1 stopped cutting for it, 54 since momwire#608 stopped refusing a
one-segment ``GW`` that is junctioned, and 59 since momwire#624 lifted the
ground-contact refusal.  It serves 77 today, and that last rung is the corpus
growing under it (62 decks to 80) rather than the solver climbing.

72 of those 77 carry a printout to compare against, and the input impedance
sits a median 0.004 % from the licensed engine's own — unchanged across the
growth, and 63 of the 70 outside ``test_eznec_serve.GRAZING_IDS`` are inside
0.05 %.  The worst is 2.15 %, and the tail is not scattered: 0021, 0047,
0048, 0110 and 0111 are the five ground-CONTACT decks momwire#624 let razor
serve at all, four of them landing on the same 2.148 %.  Serving a deck that
used to be refused is what moved this number, which is the trade #624 made
with its eyes open (see ``razor.py``, "the refusal was not protecting a
defect the term would repair").

``GRAZING_IDS`` is 0033 and 0034, the elevated radial systems every basis got
wrong at h/lambda = 1.09e-4 (momwire#510).  They read 176 %/208 % when that
issue was open; momwire#510 and momwire#631 landed, and they are 1.5 % and
0.8 % now.

**That number is REPRODUCTION and not accuracy, and nothing here should be
read as saying otherwise.**  ``RazorSolver``'s own docstring is the contract:
it is "deliberately a *twin*, not an improvement — the scheme's
discretization error is NEC-5's".  Agreeing with the licensed engine to four
figures means it inherits that engine's answer INCLUDING its error, and the
engine's known weakness is exactly the regime these captures live in: the
razor-blade testing rule walks its impedance slowly, O(1/N) (momwire#890,
antennaknobs#896), and the corpus meshes at 20–42 segments per wavelength.
So on a six-segment radial the B-spline row's 20 % DIFFERENCE from the engine
is a difference and not an error, and it may well be the closer of the two to
the converged answer.  What the agreement does prove is that THIS SEAM's
translation is right — the drive spelling, the arclength, the sign, the port
— because none of those can be wrong by 0.004 %.  The remaining 8 are two
named things and no drive spelling: 5 ground contact over a finite ground,
and 3 that bspline refuses too.

Two conventions, and the one matrix between them
------------------------------------------------
A card's ``(favored tag, node)`` names a port in the DECK's convention: the
current it reports is the one flowing along the favored wire in that wire's
own end-1 → end-2 direction, and the voltage goes with it (0017 prints the
two sides of one junction with IDENTICAL currents, which is what fixes this
reading).  momwire's node-gap port reports the current flowing FROM the node
INTO the named wire — the same number up to the ``sigma`` of the wire end
that named it.  So the two conventions differ by one signed matrix ``T``
(:func:`_transform`), and every number in this module lives on the deck's
side of it: the loads, the network cards, the port tables, the power budget.
``T`` is applied twice, at the two places the solver is touched, and nowhere
else.

That matters because a network is the first thing at this seam that can SEE
the sign.  With one source a global flip is gauge — it cancels between the
voltage and the current and the printed impedance never moves — but a
network relates two ports to each other, and a relative sign between them is
a different circuit.  The W7EL triple is the gate: config C's two
admittances sit on OPPOSITE sides of the wire-2/wire-3 junction and combine
in SERIES (195.34 − j57.458), where A's and B's sit on one side and combine
in parallel (114.47 + j21.096).  A seam that loses the relative sign, or
that folds the two addresses into one node, answers A's number for C.

One cut, two addresses
----------------------
Which leads to the other half of the same fact.  ``2,3`` and ``3,-1`` name
the two sides of ONE cut through a two-wire node, so the antenna presents
ONE port to both of them: their currents are equal and their EMFs add.
momwire says as much at its constructor — one series gap per two-wire
junction — and this module does not ask it for a second one.  It declares
the cut once and gives the far side the SAME solver column with the opposite
sign (:func:`_assign_columns`), which is the rank-1 two-port those two
addresses really are.

At a junction of three or more wires two addresses are two genuinely
different cuts, and each gets its own port (momwire#1300).  Licensed NEC-5,
run as a black box on a half-wave dipole with a stub off its centre, puts an
object in the branch of the wire its card NAMES: 50 ohm on the stub moves
the source's impedance by -2.0 - j0.8 ohm, the same 50 ohm on the far dipole
arm by 45.7 - j31.8, and on the source's own wire by exactly +50.  Which is
:func:`_site_for`'s attribution already — a node gap between the named
member and every other — so the second address is simply a second node gap,
on its own member and with its own sign; razor reproduces NEC-5's
impedances on those decks to 0.01 ohm with three objects at one node
(``tests/test_junction_multi_gap_1300.py``).

One finite ground, two ways to spell its loss
---------------------------------------------
``GN 0``'s sixth field is a conductivity when it is positive and Im(εc)
itself when it is NEGATIVE — the same convention the dialect's ``GD`` record
already flags, measured here on ``GN 0`` against the linux oracle
(2026-08-20).  ``GN 0,0,0,0,13.,-12.84,…`` and ``GN 0,0,0,0,13.,.005,…``
print the same ``CONDUCTIVITY= 5.000E-03`` cell, the same
``1.30000E+01-1.28400E+01``, and the same 47.789 − j0.78525 Ω: the engine
back-derives the conductivity from the imaginary part and runs the identical
medium.  So this module folds the negative spelling into its equivalent
σ at :func:`_medium` and nothing downstream — not the solve, not the far
field, not the printout — has to know which spelling arrived.

The two constants in that fold are BOTH measured, not assumed.  The printed
``COMPLEX DIELECTRIC CONSTANT`` is ``εr − j·σ·λ·59.96``: at 7 MHz and
σ = 0.005 the captures print ``1.30000E+01-1.28400E+01`` and 0048's 7.02 MHz
twin prints ``-1.28034E+01``, which pins the product σ·λ·59.96 to six digits
(the oracle sweep 1/3/7/14.25/299.8 MHz gives 59.9600 ± 0.0002; NEC-2's own
59.958 would print ``1.79754E+04`` at 1 MHz where the engine prints
``1.79760E+04``).  momwire's own solve folds ε̃ from σ with the SI ε₀ instead,
which differs by 5e-5 of the imaginary part — two orders below the frequency
slack ``SPEED_OF_LIGHT_MHZ_M`` already carries and many below this seam's
basis offset.  The printed cell is the ENGINE's, because the byte-gate
compares it; the solved medium is momwire's, because that is what solved it.

One medium, two things to do with it
------------------------------------
``GN 0`` and the bare ``GD`` carry the SAME two media fields, print the SAME
three cells from them under the SAME banner — and are two different grounds.
``GN 0`` solves in the medium.  ``GD``, EZNEC's "Real / MININEC type", solves
over a PERFECT image and spends the medium entirely on the far field: PEC
currents plus a second-medium pattern under an ordinary ``RP 0``, on
contacting and elevated geometry alike (scored matrix, probe family 1).

The consequence is an identity, and it is the sharpest fact this rung has:
``Z`` under ``GD`` IS ``Z`` under ``GN 1``.  Measured on the engine — the
contact vertical answers 35.571 − j1.4223 both ways (0043/0044 against
0015/0020/0045) and an elevated half-wave 89.933 + j52.053 both ways — and
reproduced here mechanically rather than approximately: :func:`_solver_for`
hands ``GD`` the same single ``ground_z=0.0`` kwarg it hands ``GN 1``, so the
two runs are the same constructor call and every solved number in them is
bit-identical.  ``tests/test_eznec_serve.py`` gates that on both geometry
classes at ``==``, and gates the other side of it too: the same deck under
``GN 0`` answers 47.789 − j0.78525, which is 34 % away in R.  Aliasing ``GD``
onto ``GN 0`` is the trap this rung exists to not fall into, and the identity
is what makes falling in visible.

What the medium then DOES is the pattern, and the two modes part company
there by a level rather than by a shape: 0045 and 0047 are one wire over one
medium at one frequency, and their printed cuts sit 1.28-1.29 dB apart at
every one of the 178 non-null rows — the MININEC mode hotter, because a PEC
structure keeps the current a lossy ground would have loaded, and the pattern
is normalized by an input power that moved with it.  The seam reproduces that
DIFFERENCE to 0.02 dB across the cut, which is the gate an aliased ``GD``
could not pass at all: it would print 0.00.

The far field itself is a Fresnel-weighted image and this module says so in
the portal's own vocabulary (:func:`_far_ground`).  No Sommerfeld integral
answers anything under ``GD`` — the captures show it in the one printed cell
that is not the banner, ``FILL= 0.000 SEC.`` against 0047's ``0.094``, and in
what 0045 does NOT print: the ``Sommerfeld integral tables written in
previous run`` postamble that all four ``GN 0`` captures carry.  The engine
announces ``Will compute Sommerfeld-ground tables`` from a stale cache check
and then computes none, because this mode never wanted any.

One near field, four grounds and one point
------------------------------------------
``NE`` and ``NH`` are served over all four ground cards.  The matrix was
measured (momwire#516's capture family 0107-0115, manifest
``near_field_family``; momwire#545's routing) rather than assumed, and every
served cell carries its own envelope, worst PRINTED cell of the whole table
against the capture's, magnitude relative to that cell and phase in degrees:

  ground     card    capture   worst |cell|   worst phase   composition
  ``GN -1``  ``NE``  0115         1.9482 %      0.30 deg    direct
  ``GN 1``   ``NE``  0109         5.4488 %      1.50 deg    direct + image
  ``GD``     ``NE``  0108         5.4526 %      1.23 deg    direct + C2·img + rem
  ``GN 0``   ``NE``  0110         5.3076 %      1.26 deg    direct + C2·img + rem
  ``GN 0``   ``NH``  0111         6.6992 %      0.33 deg    the same, curled
  ``GN 0``   ``NE``  0113         1.8123 %      0.30 deg    direct + C2·img + rem

Four spellings of one line.  ``direct`` is ``_element_fields`` — the portal's
mixed-potential readout, one owner per readout; ``img`` is the geometric
mirror of it; ``rem`` is :mod:`momwire._field_point`, which is the matrix
fill's own azimuth combination of the four Sommerfeld interpolation surfaces
kept as a VECTOR so that an observer can be a point in space rather than a
wire element.  ``C2 = (ε̃−1)/(ε̃+1)``, and the whole thing is NEC's own
decomposition of the half-space Green's function (theory manual eqs 136-147)
read out at a point.  All six numbers sit in the family the impedance
envelopes do, which is what says the near field is the same solve read out at
a different place rather than a second one.

The load-bearing finding is which MEDIUM each ground reads out in, and it is
the same one momwire#516 measured — now the ROUTE rather than the evidence for
a refusal.  The engine's near field over a bare ``GD`` is its ``GN 0`` near
field: 0108 and 0110 are one grid over one medium with only the ground
mnemonic changed and their tables agree to 4.4 % worst-cell, INCLUDING the
``EY`` column that a vertical monopole's symmetry forbids — 1.7359E-02 against
1.7342E-02, the same Sommerfeld interpolation dust in both, in a column a PEC
image makes exactly zero.  So the MININEC-type ground reflects off its medium
in the far field and SOLVES its near field in it, and the far-field rung's
``GD``/``GN 1`` identity says nothing about this table.
:func:`momwire._near_readout.near_ground` is that sentence in code: ``GN 0``'s
ε̃ comes off its own Sommerfeld solve and ``GD``'s is folded from the deck's
medium (which :func:`_near_field` hands it), because its solver never saw one.
The seam reproduces the captures' own cross-agreement with its own numbers —
1.54 % of table scale between the served 0108 and the served 0110, well inside
the 4.4 % the two engine tables sit apart at.

What is NOT served is one CELL, and it is a point rather than a ground.  0022,
0107 and 0112 all ask for the field at exactly (0, 0, 0) — the base of a
contact-fed monopole standing on a finite ground — and the composition there
is SINGULAR: the image cancels the base node's continuity charge only by
``1 − C2 = 2/(1 + ε̃)``, so a finite residual charge sits exactly at the
observer.  The subdiv ladder there does not converge, it grows: 36.6 / 141 /
298 / 588 / 978 / 1230 V/m at subdiv 1 / 4 / 8 / 16 / 32 / 64, while the engine
prints 8.2521E+02 ∠162.15° for 0112 and 6.6673E+02 for 0107 — numbers that sit
BETWEEN our subdiv-16 and subdiv-32 rungs, which is the sharpest way to say
neither party has converged.  Printing a rung would publish an artefact of
``_NEAR_FIELD_SUBDIV``; printing the engine's would tune a sampling constant
against an oracle.  So :func:`_near_field_refusal` names the POINT — the card,
the coordinate, the wire whose base it is — and says the near field is served
at every point off the contact.  The ladders are gated in
``tests/test_field_point.py`` as gates that FAIL IF FIXED: a ladder that
converged would mean the composition changed and this sentence needs
re-measuring.

Over a PERFECT ground the same point is ordinary, which is why the refusal is
finite-ground-only: ``C2 = 1`` there, the image cancels the contact charge
EXACTLY, and there is no residual to diverge on.

The nec2 half of this tree serves the same composition over its own
Sommerfeld ground (``GN 2``) since momwire#1336 made it one function
(:mod:`momwire._near_readout`, momwire#550), with the same two cells refused;
its reflection-coefficient ``GN 0`` still refuses by name, unmeasured.

The budget's own arithmetic
---------------------------
``INPUT POWER`` is the SUM of the ``ANTENNA INPUT PARAMETERS`` rows, one row
per ``EX`` card, each row's own ``½·Re(V·I*)``.  With one source that is a
sentence about nothing; with four it is the rung's sharpest arithmetic, and
0031 is why.  Its tag-1 vertical prints ``-1.7790E+00`` OHMS and
``-1.7790E+00`` WATTS — a negative driving-point resistance, because at that
phasing the element takes more power out of the array through the mutual
coupling than its own generator puts in — and the printed ``INPUT POWER =
1.2831E+02`` is the other three rows with that one SUBTRACTED.  Nothing in
this module clamps, flags or apologises for a negative row: it rides through
the sum, through ``EFFICIENCY``, and through the pattern's normalization
untouched, because that is what the capture shows the engine doing.

``RADIATED POWER`` is not ``INPUT − losses`` here.  Measured on all six
network captures, NEC-5 prints ``INPUT + Σ(network connection point powers)
− WIRE LOSS`` and ``NETWORK LOSS = −Σ``: on 0012 that is 114.47 − 36.714 =
77.756 against a printed 7.7758E+01, and on 0027 — whose source stands ON a
connection point, so the source's own watts are counted a second time
through it — it is 23.422 + 23.422 = 46.844 against a printed 4.6844E+01,
with ``EFFICIENCY = 200.00 PERCENT`` and no ``NETWORK LOSS`` line at all.
The line prints when that number is POSITIVE, which is 4 of 6 captures.  The
double count is the engine's; reproducing it is this seam's job, and the two
200 % budgets are the evidence it is real rather than a slip.

A source HELD at a network end changes the sum (momwire#2274).  Licensed
NEC-5, black box, on invented decks (``scratch/2274-power-budget/``): an
``EX 0`` whose address is a network connection point is not counted as
feeding the structure, and neither is an ``EX 4`` whose nearest ``EX 0``
card above it is such a source.  Every other source is.  NEC-5 then prints
``NETWORK LOSS = Σ(held sources' row watts) − Σ(connection point powers)``
and ``RADIATED POWER = INPUT − NETWORK LOSS − WIRE LOSS`` as before.  With
nothing held that is the ``−Σ`` above, byte for byte.  The held sum can
leave the structure side with less than the losses, and NEC-5 then prints a
NEGATIVE radiated power and efficiency: on
``tests/fixtures/nec5_network_sources_2099/probe_loaded_tl_end`` a 1e-10 V
probe at a ``TL`` end, carded above an off-network ``EX 4``, holds that
``EX 4``'s 19.005 W out of the structure, so the budget reads
``-4.8650E+00`` radiated against 4.8650 W of load.  The pattern
is normalized by INPUT power and is untouched by any of it (0012's peak row
gives 4π|rE|²/2η at 0.50 dB = 114.36 W, which is the input power and not the
radiated one).

What this module does NOT reproduce
-----------------------------------
The solved numbers.  momwire's B-spline formulation and NEC-5's are two
different discretizations of the same physics and they sit Ω apart at these
mesh densities — measured on the rung-1 captures and pinned, capture by
capture, in ``tests/test_eznec_serve.py``.  The gate on this unit is
therefore the printout's STRUCTURE (every heading, count, echo, row count
and null-row convention byte-identical) plus an envelope on the physics, in
the shape ``docs/design/solver-architecture.md`` calls the golden-lane rule.
"""

from __future__ import annotations

import cmath
import math
import warnings
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from collections.abc import Mapping

import numpy as np

from ...bspline import BSplineSolver
from ...deck._cards import tokenize
from ... import _below_interface, _ground_spec, _medium_spec
from ..._surface_height import StandOffFloorError
from ... import _cmul, _lapack, _point_gap, _thread_policy, _times
from ...deck._nec5 import (
    Nec5Conductivity,
    Nec5Deck,
    Nec5DistributedRLC,
    Nec5FarFieldRequest,
    Nec5FreeSpace,
    Nec5Ground,
    Nec5Load,
    Nec5MininecGround,
    Nec5NearFieldRequest,
    Nec5Network,
    Nec5Node,
    Nec5PerfectGround,
    Nec5SommerfeldGround,
    Nec5Source,
    Nec5TransmissionLine,
    Nec5Wire,
)

# The network solve is momwire's and it has ONE owner too.  What six real
# fields on a `TL` or an `NT` MEAN — the crossed-line polarity flag hiding in
# the sign of Z0, the end shunts, the forced Y21 = Y12 — is card semantics,
# written down once in `deck._networks` for the nec2 dialect and read from
# there here (design doc `networks-move-into-the-engine.md`: *parse
# per-reader, semantics once*).  This module resolves the ADDRESSING, which is
# the dialect's own, and hands the semantics a record with its fields already
# in NEC's order.
from ...deck._networks import flat_network, reduced_ports
from ...deck._solver import _NATIVE_LOADING, basis_entry, construct_solver
from ...deck.model import NetworkCard
from ...networks import NetworkReducer
from ..._load_power import lumped_load_power

# The far-field readout has ONE owner, and since momwire#719 U1 it is a
# neutral module: element currents to E(THETA)/E(PHI), the gain columns and
# the polarisation ellipse, tested against a nec2c oracle and hundreds of
# fixtures — no longer the portal's alone to keep right, and no longer a
# cross-seam import. (The ranked extraction backlog, momwire#429, is the
# audit that named this reach as debt; U1 is where it was paid off.)
from ..._far_readout import (
    Ground,
    _FIELD_FLOOR2,
    _gain_db_grid,
    _libm,
    _phase_deg_grid,
    _polarisation_grid,
    average_gain,
    pattern_fields,
)

# The near field has ONE owner too (momwire#1336): the element sum, the
# image, the finite-ground composition and the grid walk are every seam's,
# so a deck asks the same question of the same arithmetic on either door.
from ..._near_readout import (
    NEAR_FIELD_SUBDIV as _NEAR_FIELD_SUBDIV,
    grid_points,
    near_field_at,
    near_ground,
    near_point_refusal,
)
from ..._near_buried import element_counts

from ._printout import (
    ENVIRONMENT_FINITE_GROUND,
    ENVIRONMENT_FREE_SPACE,
    ENVIRONMENT_PERFECT_GROUND,
    ChargeRow,
    GroundMedium,
    LineRow,
    LoadRow,
    NearFieldBlock,
    NearFieldRow,
    NetworkRow,
    PatternBlock,
    PatternRow,
    PortRow,
    PowerBudget,
    RunData,
    RunPhases,
    WireCurrentRow,
    execution_groups,
    post_ge_cards,
)
from ..._vec3 import norm3

# The printed-dust floor for THIS seam, and its own number — the portal's
# ``_PRINTED_DUST_FLOOR2`` is not imported on purpose (momwire#578). That
# constant's 1e-20 was derived ~9 orders under the weakest legitimate reading
# in the NEC-2 near-field table's units, and this printout is not in those
# units: 0015's moving dust reads 9.6e-11 V/m, whose square clears 1e-20 by
# 8%. Importing it would be exactly the retune-across-bases the portal's own
# note warns off ("a bar in a basis where that reasoning does not apply").
#
# Derived here instead, by measurement over all 80 capture decks rendered at
# OMP_NUM_THREADS 1 and 8 (62 decks when first derived; re-derived at 80 and
# both readings held):
#
#   the largest E-field magnitude that MOVES between the two   1.65e-09 V/m
#   the weakest legitimate reading in the captured printouts   ~1e-05 V/m
#
# and between those two the corpus is EMPTY — no capture prints a pattern
# E-field anywhere in (1e-9, 1e-5), a four-decade void. The bar sits in the
# middle of it on a log scale: 1e-7 V/m is 60x above everything measured to
# move and 100x below the weakest reading anyone could want. Squared, because
# the test is on |E|^2 and avoids a sqrt per cell.
#
# Like the portal's, this is a deliberate departure: under the bar the value
# is zeroed before its magnitude AND phase columns print, where the reference
# engine prints its own rounding dust raw. The digits being dropped are the
# angle of zero, and two printouts of one deck are asserted byte-identical.
_PRINTED_DUST_FLOOR2 = 1.0e-14

# The bar under which this printout's ``{axial:11.5f}`` axial-ratio column
# rounds to zero, so the SENSE column beside it must read LINEAR.
_AXIAL_PRINTS_ZERO = 5.0e-6

# The presence floor for the budget's ``NETWORK LOSS`` line — the one line in
# the printout whose PRESENCE a solved number decides (momwire#677). NEC-5
# prints it when ``-Σ(connection point powers)`` is positive; on a deck whose
# only network is one lossless ``TL`` between undriven points (0116/0117, the
# four-squares) that sum is exactly zero and the sign being tested is round-off
# — the engine's own crumb reads +2.1316E-13 against an INPUT POWER of
# 1.1538E+02 (eight ulps). This seam's crumb for the same decks measured
# −3.6e-14 here, +2.1316E-14 cold on GitHub runners, and non-positive on the
# same runners out of a RESIDENT process (twenty of twenty momwire#677 dump
# pairs, five runs: the whole divergence was this line, present cold, absent
# warm). The sign of a zero is not a number, so the print decision cannot
# stand on it: below this bar (relative to INPUT POWER, same spelling as the
# structure gate's mask) the line is deterministically omitted.
#
# The bar's void, measured by the serve gate when it derived the same number:
# the dust is ~1.8e-15 of input power, the smallest REAL network loss in the
# corpus is 0012's 36.714 W on 114.47 W (32 %) — six orders above the dust,
# fifteen below the smallest reading that means anything. The captures that DO
# print their own dust line (0116/0117) are normalized by the serve gate,
# which drops sub-bar lines from both sides before comparing.
_NETWORK_LOSS_DUST = 1e-9

__all__ = [
    "BASIS",
    "EPSC_CONDUCTIVITY_FACTOR",
    "SPEED_OF_LIGHT_MHZ_M",
    "refusal",
    "serve",
]


# NEC's own metre-megahertz product, MEASURED off the printed WAVELENGTH
# cell rather than assumed: 0019 prints ``WAVELENGTH= 4.2829E+01 METERS`` at
# 7 MHz (299.8/7 = 42.8286; the SI c gives 42.8275 and would print
# 4.2827E+01), and 0010's normalized segment length 4.54534E-02 is
# (0.5/11)/(299.8/299.7925) to every printed digit.  Used for the printed
# wavelength, for the wavelength-normalized geometry columns of the current
# and charge tables, and for the solve itself — 2.5e-5 of relative frequency,
# far below this seam's basis offset, and one constant is easier to defend
# than two.
SPEED_OF_LIGHT_MHZ_M = 299.8

# The engine's own conductivity-to-permittivity constant, MEASURED off the
# printed `COMPLEX DIELECTRIC CONSTANT` cell (module docstring, "One finite
# ground"): eps_c = eps_r - j*sigma*wavelength*59.96.  Written in the same
# wavelength-and-a-constant shape NEC-2 writes it in rather than as
# sigma/(omega*eps0), because that is the shape the measurement recovers —
# the product is constant to six digits across a 1 MHz to 299.8 MHz sweep,
# with the wavelength taken at SPEED_OF_LIGHT_MHZ_M.
EPSC_CONDUCTIVITY_FACTOR = 59.96

# The DEFAULT basis, spelled as `momwire.deck.build_solver` spells it, and
# since momwire#603 U3 a default rather than the only one: `serve(deck,
# basis=...)` takes any name in `momwire.deck._solver.BASES` the deck's own
# geometry can be hosted by.  This one stays the default because every
# committed printout in `tests/fixtures/eznec/printouts` is byte-gated
# against it — a silent change here would move every number in every one of
# them and break nothing else.  No degree sits beside it any more: the roster
# entry carries that (`BASES["bs1"]`), and `BSplineSolver`'s own
# default is the 2 this seam wants.
BASIS = "bs2"

# The families that keep the CUT spelling of a series EMF, and the whole of
# why: their committed printouts are byte-gated against it.  Moving them
# would move 122 files by about 2 % (:func:`build_mesh`, "Two ways to spell
# one series EMF") — a decision about republished numbers, not about physics,
# and not this seam's to take quietly.  `HMatrixSolver` and
# `ArrayBlockSolver` are B-spline SUBCLASSES sharing that fill, so one
# `issubclass` names all three and a fourth cannot be forgotten.
#
# Everything else gets the delta gap, which is the better spelling wherever
# nothing is pinned to the other: it cuts no wire, invents no one-segment
# polyline, and needs a node port only at a K >= 3 apex.
_CUT_SPELLING = (BSplineSolver,)

# Node fusion grid, metres — `momwire.deck._polylines._NODE_EPS`, the same
# tolerance the nec2 front end decides "these two wires touch" with.  By the
# time a deck exists its coincident ends are already exactly equal (EZNEC
# writes the same decimal string twice); the grid absorbs the last few ulps.
_NODE_EPS = 1e-6

# EZNEC's load-current probe, in volts: it writes ``EX 0,tag,node,0,1.E-10,0.``
# beside every lumped load and says so in a ``CM`` line of its own ("1.E-10 volt
# sources for recording currents at load locations").  The floor is a decade
# above the written value rather than equal to it because the number a deck
# carries is a WRITER's constant, not a wire's: nothing says EZNEC will not
# write 1e-11 next, and every real drive this dialect has ever written is nine
# or more decades above the line either way (the smallest drive FIELD in the 80
# captures is 1.414214).
_PROBE_VOLTS = 1e-9


# --------------------------------------------------------------------------
# refusals — everything above rung 1, by name
# --------------------------------------------------------------------------
#
# Each message names its CARD and says what it would take to serve it, because
# the only channel this engine has is the printout and the only reader is a
# person looking at EZNEC's viewer.  U1's catch-all stub stays behind them all
# for the genuinely unforeseen.

_REFUSE_MIXED_ORDER = (
    "this deck writes an NT card before a TL card; a mixed NETWORK DATA table "
    "is served in the order every captured mixed deck writes it - every TL "
    "card, then every NT card, one sub-table each - and no captured printout "
    "says which sub-table an interleaved deck heads with, or which order its "
    "STRUCTURE EXCITATION DATA connection points print in"
)
_REFUSE_ZERO_LENGTH_LINE = (
    "a TL card between {first} and {second} writes no length and the two "
    "nodes are the same point, so there is no distance for NEC's "
    "zero-length rule to resolve it to"
)
_REFUSE_MIXED_DRIVE_KINDS = (
    "this deck carries {count} EX cards writing BOTH kinds - {voltages} EX 0 "
    "(a set voltage) and {currents} EX 4 (a set current) - and the EX 0 at "
    "{at} {why}; a mixed drive is served only where every EX 0 is one of "
    "EZNEC's 1e-10 V load probes at a load's own node (momwire#1110), because "
    "a probe that small moves nothing the printout can show, and a GENUINE "
    "mixed drive - a real generator voltage beside a set current - has no "
    "printed row anywhere to be gated against"
)
_REFUSE_UNPINNED_PHANTOM = (
    "{card} ends at {at} on GW {tag}, EZNEC's parked circuit wire, and no LD "
    "card pins that node; a deck EZNEC writes for an engine run pins a parked "
    "node only one network card reaches (LD 4 ... 1.E+10 for an open), so "
    "this one was edited by hand or saved as .nec. Unpinned, the answer "
    "depends on reading the parked wire as a wire (NEC-5 solves it as a few "
    "millimetres of metal, about 1 % on momwire#1314's open-stub deck) or as a "
    "circuit node (what EZNEC means) - add the LD 4 pin EZNEC writes"
)
_REFUSE_DUPLICATE_EX = (
    "two EX cards address {at} and at least one of them is an EX 4 (a set "
    "current); one node is one port, so the second card is a second generator "
    "in series across the same gap - set VOLTAGES there are served, driving the "
    "gap with their sum, but NEC-5 itself refuses a voltage and a current "
    "source on one segment, and this seam will not decide how two set currents "
    "share one path"
)
_REFUSE_TWO_DRIVES_ONE_PORT = (
    "{first} and {second} are the two sides of ONE cut and an EX card drives "
    "each; the antenna presents a single port to both, and set voltages there "
    "are served as generators in series across it, as NEC-5 answers them - "
    "but {why}"
)
_TWO_DRIVES_WITH_A_CURRENT = (
    "an EX 4 among them makes the set currents one boundary condition written "
    "twice, and this seam will not decide which of them wins (NEC-5 prints NaN "
    "for two EX 4 there)"
)
_TWO_DRIVES_AT_A_NETWORK = (
    "{at} is also an end of {card}, so it is a network CONNECTION POINT, and "
    "no printout says how a series pair across one cut meets a network there"
)
# The near-field refusal names the POINT.  Every ground carries a near field
# since momwire#545; what does not is one CELL of one grid — an observation
# point sitting exactly on a wire's ground contact over a finite ground, where
# the composed field is singular and its own subdiv ladder diverges (module
# docstring, "One near field, four grounds and one point").  The ladder's two
# ENDS are quoted so the operator can see the divergence rather than take it on
# trust; the whole ladder is measured on 0112 and gated, rung by rung, in
# `tests/test_field_point.py`.
_REFUSE_NEAR_FIELD_CONTACT = (
    "{card} asks for the field at ({x:g}, {y:g}, {z:g}) metres, which is where "
    "wire {tag} stands on this deck's finite ground - and the field AT a "
    "contact-fed wire's base over a finite ground is singular. The image "
    "cancels the base node's charge only by 2/(1+epsilon), so a finite "
    "residual charge sits exactly at the observation point and the composed "
    "field there grows without bound as the solved current is resampled - 36.6 "
    "V/m at one sample per element, 1230 V/m at sixty-four. The engine's own "
    "printed cell is its discretization's regularization of that same "
    "singularity and sits INSIDE that ladder rather than at the end of it, so "
    "this seam will not print a number that is an artifact of a sampling "
    "constant. The same deck's FAR field, its currents, its charges and its "
    "impedance are all served, and the near "
    "field is served at every point off the contact - move the {card} card's "
    "observation point off wire {tag}'s base"
)
# momwire#1257, narrowed by momwire#1653: a near-field point BELOW a bare
# ``GD``. Over the Sommerfeld ground (``GN 0``/``GN 2``) a point in the soil
# is served by the transmitted readout (`_near_buried`), since its currents
# were solved over that same half-space. A ``GD`` deck's currents were solved
# over a PERFECT image (the MININEC-type ground), and the field in the soil
# below a perfect conductor is zero: no measurement says which of the two
# readings the dialect means there, so the point refuses by name.
_REFUSE_NEAR_FIELD_BELOW = (
    "{card} asks for the field at ({x:g}, {y:g}, {z:g}) metres, which is below "
    "this deck's GD ground. A GD deck's currents are solved over a perfect "
    "image of the structure, which puts no field in the soil at all, while "
    "its near field is read in the medium; this engine has no measured "
    "reading of a point in the soil under that ground, so it will not print "
    "one. Every point at or above z = 0 is served, and so is a point in the "
    "soil under a Sommerfeld ground (GN 0 or GN 2) - on a spherical (NE 1) "
    "grid, keep theta (from the zenith) between -90 and 90 degrees"
)
# The buried rung LANDED with momwire#553: a wire strictly below a ``GN 0`` /
# ``GN 2`` interface is served, through the per-segment medium and the two
# buried Sommerfeld families.  What is left of the old sentence names a
# DIFFERENT missing thing each time rather than repeating "buried wires are
# not served":
#
#   * a buried wire over ``GN 1`` or a bare ``GD`` — no lower medium exists
#     under either card, so there is nothing to bury the wire in.  The buried
#     PART of a card crossing z = 0 is such a wire.
#
# The one OUTPUT a buried deck could not answer, its NEAR field, is served
# since momwire#1653 (#524 phase 3).
#
# A card crossing the interface mid-span used to be a third: refused because
# where it pierces the plane looked like momwire's guess.  For a straight card
# it is not a guess, and momwire#1281 splits it there (`_plane_crossings`).
#
# Impedance, currents, charges and the PATTERN serve; momwire#570 moved the
# last of those from the column on the right to the column on the left, by
# giving the shared readout the transmitted far-zone factors a below-interface
# element radiates through.  That sentence is the serve matrix and it is
# repeated in the module docstring.
# momwire#1282: a series source ON a crossing junction's node is served for
# the two-member junction (one wire rising, one buried wire ending on it),
# where the node is one through-current path and the address names it through
# either member. momwire#1569: and under ONE rising wire with several buried
# wires ending on the node (radials starting at a vertical's base), as the
# source on the rising wire at the node -- the source a deck writes one
# segment up converges onto it under refinement, on bspline and razor alike
# (scratch/1569-crossing-gap/README.md). More than one rising wire refuses.
_REFUSE_CROSSING_FAN = (
    "{at} puts a series source on a crossing junction in the ground plane "
    "where {count} wires meet ({above} above the ground, {below} buried). A "
    "source on a crossing node is served under ONE wire rising from it "
    "(momwire#1282, momwire#1569); with {above} rising wires it would sit "
    "between the named wire and the others together, which has no measured "
    "spelling at a crossing node. Join the rising wires above the ground, or "
    "put the source on the rising wire one segment up"
)
# The point-matched sinusoidal family places a gap at a segment centre and
# never on a node (its `knot_feeds` refusal), and the crossing node is where
# its crossing fill joins the two media - a source there is momwire#1282's open
# half for this family, which needs a design of its own before code.
_REFUSE_CROSSING_SOURCE_NO_KNOT = (
    "{at} puts a series source on a crossing junction in the ground plane (a "
    "buried wire ending at z = 0 where a wire rises from it), and basis "
    "{basis!r} does not serve a source there, by design (momwire#1282): the "
    "point-matched sinusoidal basis places a gap only at a segment centre, "
    "never on a node, and the only segment-centre spelling of this source is "
    "a segment straddling the interface, which is not a well-posed feed - "
    "NEC-4.2, whose sources are segment-centred too, refuses it or solves it "
    "wrong. The knot bases serve it - bspline, bs1, razor2p and "
    "sg"
)
_REFUSE_BURIED_NO_MEDIUM = (
    "wire {tag} runs below the ground plane (min z = {zmin:g} m) under a "
    "{card} card, which has no lower medium to put it in: {why}. A buried "
    "wire is served under GN 0 / GN 2, where the half-space below the "
    "interface is a real medium with a wavenumber of its own - write the "
    "finite-ground card, raise the wire to the surface, or model in free "
    "space (GN -1)"
)
_WHY_NO_MEDIUM = {
    "GN 1": (
        "the field inside a perfect conductor is identically zero, so a wire "
        "there is not buried, it is shorted out"
    ),
    "GD": (
        "the MININEC-type ground solves its currents over a PERFECT image and "
        "spends its medium entirely on the far field, so below the plane "
        "there is a perfect conductor here too"
    ),
}
# NOTE: `test_the_card_semantics_are_the_engine_s_and_not_a_second_copy` keeps
# circuit math out of this seam by BANNING THREE TOKENS from this file — the
# matrix-swap word, "Y21 = Y12", and any shunt-branch construction. The refusal
# below describes a GROUND CARD's two fields being written in the wrong order,
# which has nothing to do with that guard but trips it on the token alone. Say
# "in the wrong order" here; the guard is right and the wording is what gives
# (momwire#929). This comment is deliberately written without the token too,
# for the same reason.
_REFUSE_BURIED_WITH_CONTACT = (
    "wire {cw} stands an END in the ground plane and wire {bw} is buried "
    "below it, and that COMBINATION is not served though each half is. "
    "momwire continues a contact wire's current into the ground as a scaled "
    "IMAGE, which works only because nothing is ever inside the ground to "
    "look at it - and a buried wire is exactly that. What a buried wire "
    "should see is the contact current spreading in the lower medium - a "
    "real soil current this deck has no conductor for. momwire#524 phase 2 "
    "measured every consistent spelling of the missing physics against "
    "engine prints for these decks, and those prints have since been "
    "withdrawn as a reference (momwire#929): they were captured with the "
    "ground card's two fields written in the wrong order (antennaknobs#1025), and this deck "
    "class has no documented spelling at all - the flag that serves buried "
    "wires leaves a conductor ENDING on the interface without a basis "
    "function there, and the flag that bonds such an end is documented as "
    "not usable when wires are buried. The ~3 ohm / ~6 ohm residual and the "
    "point-electrode reading drawn from it were therefore measured against "
    "a combination the engine does not document. The refusal stands on "
    "momwire's own physics and is unchanged: this deck has no conductor for "
    "the spreading current, so no honest serve of the class exists in "
    "either convention. Respell the radial - or the whole screen "
    "of them - to RISE to the surface and join the monopole at z = 0 "
    "(momwire's native API serves that crossing junction for one above "
    "wire over N below wires, buried-hub spelling included), raise the "
    "above-ground wire clear of z = 0 (an elevated feed over a buried "
    "counterpoise is served), or model the buried structure alone"
)
# momwire#2210: GE -1 is the card a structure with buried wires is written
# with.  GE 0 and GE 1 declare a structure on or above the ground, and a
# buried deck under either was once served with GE -1's meaning.
_REFUSE_GE_BURIED = (
    "wire {tag} runs below the ground plane (min z = {zmin:g} m) on a deck "
    "whose GE card says GE {ge}; GE {ge} declares a structure on or above "
    "the ground, and a structure with buried wires is written with GE -1 - "
    "write GE -1, or raise the wire to the surface"
)
# momwire#1457: under GE 0 or GE -1 the licensed NEC-5 leaves a wire end
# standing in the plane UNCONNECTED to the ground, where GE 1 connects it.
# Measured 2026-12-17 (black box, nec5-ripplefix and nec5t on Haswell; the
# laptop's ~/bin/nec5-licensed build aborts on this deck) on an invented 10 m
# vertical at 7 MHz with its foot at z = 0: over GN 1 it prints 25.362 -
# j2877.9 under GE 0 and GE -1 alike against 32.621 - j35.990 under GE 1, and
# over a 13 / 0.005 Sommerfeld ground 47.123 - j2893.7 against 44.637 -
# j34.249.  This engine connected the end whatever the flag said, the GE 1
# answer, and does not serve the open end touching its image, so it refuses.
_REFUSE_GE_CONTACT = (
    "wire {tag} stands an END in the ground plane on a deck whose GE card "
    "says GE {ge}; NEC-5 leaves that end unconnected to the ground under "
    "GE {ge} (momwire#1457), and this engine serves the connected (GE 1) "
    "contact only - write GE 1, or lift the wire clear of the plane"
)
_REFUSE_IN_PLANE_WIRE = (
    "wire {tag} lies in the ground plane (both ends at z = 0) - a horizontal "
    "wire IN a conducting interface is degenerate - raise it above the "
    "plane, or stand a wire END on the plane instead (ground contact is "
    "served)"
)
_REFUSE_NO_EX = "this deck carries no EX card - nothing drives the structure"
_REFUSE_NO_FR = "this deck carries no FR card - there is no frequency to solve at"
_REFUSE_NO_REQUEST = (
    "this deck asks for nothing: it carries neither an RP nor an XQ card, so "
    "there is no run to report"
)
_REFUSE_RP_RANGE = (
    "RP 0 with a negative range field is not served at this seam: the range "
    "form (RFLD > 0, momwire#1230) is served, and what the engine does with a "
    "negative distance has never been observed"
)


# momwire#1237: a MULTI-RUN deck, one ``XQ`` block per run. SimNEC measures an
# N-port by driving each port in turn at 1 V with the others held at 1e-10 V,
# one block per port, and every block after the first writes only its new
# EX cards (and RP / NE / NH) before its XQ. The licensed engine REPLACES the
# source set at each block (measured: every run's input table carries the
# block's own sources, never an accumulation) and reuses everything else.
# Those are the only cards a later block may carry here.
_RUN_CARDS = frozenset({"EX", "RP", "NE", "NH", "PQ", "XQ"})
# A later run may also carry PT, the current table's print control (4nec2
# writes PT -1 in every run, momwire#1696).  The licensed NEC-5 holds it from
# run to run like a source: PT -1 drops the Wire Currents table in its own run
# and every run after it until a PT 0.  The first run's PT stays among the
# common cards where it always was; a later one rides after them, and the last
# PT in a deck wins.
_LATER_RUN_CARDS = _RUN_CARDS | {"PT"}
_REFUSE_RUN_CHANGES = (
    "XQ block {run} carries {card}: a multi-run deck is served when its later "
    "runs change only their sources and requests (EX, RP, NE, NH, PQ, PT), which is "
    "what SimNEC writes. Every run reuses the first block's structure, ground, "
    "loads and frequency, so a block that changes one of those is refused "
    "rather than silently ignored"
)


def split_runs(text: str) -> list[str] | None:
    """The single-run decks of a multi-run deck, one per ``XQ`` block, or
    ``None`` when the deck has at most one ``XQ`` (every EZNEC deck), which
    keeps the one-run path exactly as it was.

    Each run's text is the deck through ``GE``, the first block's cards other
    than the per-run ones (ground, loads, lines, frequency), then that
    block's own EX / RP / NE / NH / PQ cards, its ``XQ`` and ``EN``. Raises
    :class:`ServeRefusal` when a later block changes anything else.
    """
    lines = text.splitlines()
    ge = next((i for i, ln in enumerate(lines) if ln[:2].upper() == "GE"), None)
    if ge is None:
        return None
    blocks: list[list[str]] = [[]]
    for ln in lines[ge + 1 :]:
        card = ln[:2].upper()
        if not ln.strip() or card == "EN":
            continue
        blocks[-1].append(ln)
        if card == "XQ":
            blocks.append([])
    blocks = [b for b in blocks if b]
    if sum(1 for b in blocks if b[-1][:2].upper() == "XQ") <= 1:
        return None
    for run, block in enumerate(blocks[1:], start=2):
        for ln in block:
            card = ln[:2].upper()
            if card not in _LATER_RUN_CARDS:
                raise ServeRefusal(_REFUSE_RUN_CHANGES.format(run=run, card=card))
    common = [ln for ln in blocks[0] if ln[:2].upper() not in _RUN_CARDS]
    head = lines[: ge + 1]
    out = []
    pt: list[str] = []
    for r, block in enumerate(blocks):
        if r:
            pt = [ln for ln in block if ln[:2].upper() == "PT"][-1:] or pt
        own = [ln for ln in block if ln[:2].upper() in _RUN_CARDS - {"XQ"}]
        xq = [ln for ln in block if ln[:2].upper() == "XQ"] or ["XQ 0"]
        out.append("\n".join([*head, *common, *pt, *own, xq[0], "EN"]) + "\n")
    return out


@dataclass(frozen=True)
class SequenceGroup:
    """One run of a sequence deck (:func:`split_sequence`): the single-run
    deck that answers it, the post-``GE`` cards it echoes, whether it starts
    a new frequency loop (``full``: the first run, or one carrying an
    ``FR``) and whether it writes its own sources."""

    text: str
    cards: tuple[int, ...]
    full: bool
    sources: bool


_SEQUENCE_CARDS = _RUN_CARDS | {"FR"}
_LATER_SEQUENCE_CARDS = _SEQUENCE_CARDS | {"PT"}
_REQUEST_CARDS = frozenset({"RP", "NE", "NH", "XQ"})
_REFUSE_SEQUENCE_CHANGES = (
    "run {run} carries {card}: a deck whose later runs change their "
    "frequency, sources and requests (FR, EX, RP, NE, NH, PQ, PT) is served, each "
    "run at the FR in force, as the licensed NEC-5 reads it; every run reuses "
    "the first run's structure, ground and loads, so a run that changes one "
    "of those is refused rather than silently ignored"
)


def split_sequence(text: str) -> tuple[list[SequenceGroup], list[int]] | None:
    """A deck read as the licensed NEC-5 reads it, a program top to bottom
    (momwire 0.79.2): its runs (:func:`_printout.execution_groups`) and the
    cards echoed after the last, when the deck needs that reading -- a later
    run carries an ``FR``, or the first run steps the frequency and another
    run follows it. ``None`` otherwise, which keeps every other deck on the
    path it always took.

    Each run's deck is the deck through ``GE``, the first run's structural
    cards (ground, loads, lines), the ``FR`` in force, the sources in force
    (the latest run that wrote ``EX``) and the run's own requests. A later
    run that changes anything else refuses by name."""
    cards = post_ge_cards(text)
    groups, tail = execution_groups(cards)
    if len(groups) < 2:
        return None
    first_steps = any(
        cards[k].mnemonic == "FR" and cards[k].i(1) > 1 for k in groups[0]
    )
    later_fr = any(cards[k].mnemonic == "FR" for g in groups[1:] for k in g)
    # a run of requests alone (an RP, NE or NH on the standing solution,
    # momwire#1579), which no XQ-block reading prints in its place: NEC-5
    # (x13) echoes the cards after it and prints its table after the run
    # before it, one XQ or several (Steve, 10-19: NEC-5's order, Dan's
    # lastConstructedNEC shape included)
    requests_alone = any(
        all(cards[k].mnemonic in _REQUEST_CARDS for k in g) for g in groups[1:]
    )
    if not (first_steps or later_fr or requests_alone):
        return None
    for run, group in enumerate(groups[1:], start=2):
        for k in group:
            if cards[k].mnemonic not in _LATER_SEQUENCE_CARDS:
                raise ServeRefusal(
                    _REFUSE_SEQUENCE_CHANGES.format(run=run, card=cards[k].mnemonic)
                )
    lines = text.splitlines()
    ge = next(i for i, ln in enumerate(lines) if ln[:2].upper() == "GE")
    head = lines[: ge + 1]
    common = [
        cards[k].raw for k in groups[0] if cards[k].mnemonic not in _SEQUENCE_CARDS
    ]
    out: list[SequenceGroup] = []
    fr: str | None = None
    sources: list[str] = []
    pt: list[str] = []
    for r, group in enumerate(groups):
        own = [cards[k] for k in group]
        frs = [c.raw for c in own if c.mnemonic == "FR"]
        if frs:
            fr = frs[-1]
        exs = [c.raw for c in own if c.mnemonic == "EX"]
        if exs:
            sources = exs
        if r:
            pt = [c.raw for c in own if c.mnemonic == "PT"][-1:] or pt
        requests = [c.raw for c in own if c.mnemonic in ("RP", "NE", "NH", "PQ")]
        body = [
            *head,
            *common,
            *pt,
            *([fr] if fr is not None else []),
            *sources,
            *requests,
        ]
        out.append(
            SequenceGroup(
                text="\n".join([*body, "XQ", "EN"]) + "\n",
                cards=tuple(group),
                full=r == 0 or bool(frs),
                sources=bool(exs),
            )
        )
    return out, tail


def refusal(deck: Nec5Deck) -> str | None:
    """The reason this deck is out of scope, or ``None`` when it is not.

    Order is deliberate — grounds first, then the cards, then the drive, then
    the request — so a deck that is out of scope in several ways names the
    reason a reader would fix first.  It is the ladder's own shape, and every
    rung that lands moves decks DOWN it rather than changing it: 0022 named its
    ``GN 0``, then its ``NE`` once the ground rung landed, then the PAIR once
    momwire#516 measured which grounds could carry a near field, and since
    momwire#545 names neither — the card is served, the ground under it is
    served, and what is left is the single OBSERVATION POINT its ``NE`` asks
    about, which is the base of its own monopole; the three mixed-card decks
    (0000, 0023, 0025) named their ground, then their TL-and-NT table, and now
    name nothing at all; and 0031 named its ground, then its four ``EX`` cards,
    and now names nothing either.

    That last move is the shape of a refusal shrinking rather than lifting.
    momwire#545's evaluator gives every one of the four ground cards a near
    field, so the near-field rung's sentence stopped being about a CAPABILITY
    and became about a CELL: 0110 and 0022 are the same deck and the same
    ground, and only the grid separates them (0110's five-by-five grid stands
    off the wire and is served; 0022's single point is the contact node and is
    not).  A refusal that names a point rather than a ground is one no rung can
    land on — nothing converges there, on either side of the seam.

    There is no ground refusal left to put first, no mixed-table refusal and,
    since #504 U4, no plain multi-source one — and since momwire#511 no
    multi-source-through-a-network one either.  All four ground cards this
    dialect writes are served, a table carrying both card kinds is served, and a
    deck driven by several ``EX 4`` cards at once is served as the constrained
    drive it is, whether or not the drive reaches the structure through a
    ``TL``/``NT``.  Since momwire#1110 a MIXED drive is served too, in the one
    shape EZNEC writes: its 1e-10 V load probes beside the ``EX 4``.  What is
    left on those rungs is one ORDER and four shapes nothing has printed a
    trustworthy row for.  The order: every captured deck writes all of its
    ``TL`` cards before any of its ``NT`` cards, both readings of the sub-table
    rule agree while that holds, and a deck that interleaves them separates the
    two readings with nothing to pick between them.  The shapes are
    :func:`_drive_refusal`'s.  So "grounds first" survives as the rule a fifth
    ground card would land under rather than as a description of a line that is
    still there.

    momwire#553's rung is the same shape again, and it is recorded here the
    way #545's was.  The BURIED wire moves down the ladder rather than off
    it: before it, ``GW 2,10,0.,0.,-0.15,…`` named its own geometry and
    stopped; after it the same card is served, and what a buried deck can
    still name is either a GEOMETRY around it (a wire crossing the interface,
    a buried wire over a card with no lower medium, a buried wire sharing a
    deck with a ground contact) or an OUTPUT it cannot answer — which was a
    PAIR, near field and far field.  momwire#570 gave the shared far-zone
    readout the transmitted factors, so ``RP`` came off this list, and
    momwire#1653 the near field (#524 phase 3), so the serve matrix of a
    buried deck is whole: impedance, currents, charges, pattern and near
    field.  The geometry rung goes on being checked before the request rung,
    so a deck that is out of scope both ways still names the geometry a
    reader would fix first.
    """
    if deck.transmission_lines and deck.networks and _interleaves_networks(deck):
        return _REFUSE_MIXED_ORDER
    if not deck.sources:
        return _REFUSE_NO_EX
    drive = _drive_refusal(deck)
    if drive is not None:
        return drive
    if deck.frequency_mhz is None or deck.frequency_mhz <= 0.0:
        return _REFUSE_NO_FR
    geometry = _geometry_refusal(deck)
    if geometry is not None:
        return geometry
    for request in deck.requests:
        if isinstance(request, Nec5NearFieldRequest):
            # A buried deck's near field is served since momwire#1653: the
            # serve matrix is whole, and only the CELLS below stay refused.
            near = _near_field_refusal(deck, request)
            if near is not None:
                return near
        if isinstance(request, Nec5FarFieldRequest):
            if request.range_m < 0.0:
                return _REFUSE_RP_RANGE
    if not deck.requests:
        return _REFUSE_NO_REQUEST
    return None


@dataclass(frozen=True)
class _PlaneCrossing:
    """Where one ``GW`` meets z = 0 strictly between its two ends (momwire#1281).

    :attr:`point` is where the card's LINE meets the plane, with z written as
    0.0 rather than as the interpolation's last-ulp residue, so that both
    halves end exactly in the plane.  :attr:`node` is the deck node standing
    there when one does — within the card's own
    ``_ground_spec.ground_touch_tol``, the tolerance the solver reads "in the
    plane" with — and ``None`` otherwise, in which case :attr:`segment` is the
    0-based element the plane cuts.  Never both: a node within the tolerance
    is the crossing, and the segments either side of it stay whole.
    """

    tag: int
    point: tuple[float, float, float]
    node: int | None
    segment: int | None


def _has_interface(deck: Nec5Deck) -> bool:
    """Whether the deck's ground card puts a plane at z = 0.  Free space is
    exempt from every geometry rule here: z < 0 is legal geometry with no
    interface under it."""
    return deck.ground is not None and not isinstance(deck.ground, Nec5FreeSpace)


def _plane_crossings(deck: Nec5Deck) -> dict[int, _PlaneCrossing]:
    """Every card whose ends lie STRICTLY on opposite sides of the plane, by
    tag (the dialect refuses a repeated tag at the parse, so a tag names one
    card).  A card touching the plane at an end is not one of them, and
    neither is any card over free space.

    A ``GW`` is straight, so it meets the plane at most once and the point is
    the deck's own statement.  The split is made here and not in the solver
    because only here do the deck's ADDRESSES survive it: the solver keys
    feeds, loads and results on its caller's wire indices, and refuses a
    polyline through the plane rather than renumber them
    (``_medium_spec.CROSSING_REFUSAL``).
    """
    crossings: dict[int, _PlaneCrossing] = {}
    if not _has_interface(deck):
        return crossings
    ends, tol = _card_ends(deck)
    if not len(tol):
        return crossings
    za, zb = ends[:, 0, 2], ends[:, 1, 2]
    across = ((za < -tol) & (zb > tol)) | ((za > tol) & (zb < -tol))
    # A bent wire (GA, GH: momwire#1669) is never split at the plane: one that
    # reaches below it is refused by name in `_geometry_refusal`.
    across &= np.array([not w.path for w in deck.wires], dtype=bool)
    # momwire#1420: the per-card test above is one array expression; only a
    # card that does cross (rare: a radial field crossing the plane has one
    # per radial, an elevated antenna none) walks its nodes in Python.
    for i in np.flatnonzero(across).tolist():
        crossings_add(crossings, deck.wires[i], float(tol[i]))
    return crossings


def _card_ends(deck: Nec5Deck) -> tuple[np.ndarray, np.ndarray]:
    """Every ``GW``'s two ends as one ``(n, 2, 3)`` array, end 1 first, and
    each card's own ``_ground_spec.ground_touch_tol`` — the same value, bit
    for bit, as asking the card's two-point polyline one at a time
    (``_ground_spec.segment_touch_tols``).  Rebuilt on every call rather than
    cached: it is one array build, and a long-lived server sees many decks
    (momwire#1420)."""
    wires = deck.wires
    if not wires:
        return np.zeros((0, 2, 3)), np.zeros(0)
    ends = np.array([(w.end1, w.end2) for w in wires], dtype=float)
    return ends, _ground_spec.segment_touch_tols(ends[:, 0], ends[:, 1])


def crossings_add(
    crossings: dict[int, _PlaneCrossing], wire: Nec5Wire, tol: float
) -> None:
    """Record where ``wire`` — already known to cross the plane, judged on
    its own tolerance ``tol`` — meets it."""
    a = np.asarray(wire.end1, dtype=float)
    b = np.asarray(wire.end2, dtype=float)
    za, zb = float(a[2]), float(b[2])
    z = [p[2] for p in node_points(wire)]
    node = next((k for k, zk in enumerate(z) if abs(zk) <= tol), None)
    if node is not None:
        x, y = node_points(wire)[node][:2]
        segment = None
    else:
        t = za / (za - zb)
        x, y = (a + (b - a) * t)[:2]
        segment = next(
            k for k in range(wire.segment_count) if (z[k] < 0.0) != (z[k + 1] < 0.0)
        )
    crossings[wire.tag] = _PlaneCrossing(
        tag=wire.tag, point=(float(x), float(y), 0.0), node=node, segment=segment
    )


def _spans(deck: Nec5Deck) -> list[tuple[int, np.ndarray]]:
    """``(tag, two-point polyline)`` per straight conductor the SOLVE sees:
    each card, except that a card crossing the plane is its below half and
    its above half meeting at the crossing (momwire#1281).

    Every geometry rule below reads these rather than the cards, so a card
    split at z = 0 is judged exactly as the two cards a user would have
    written in its place — the spelling momwire#667 already serves.
    """
    tags, ends, _tol = _span_table(deck)
    return [(tag, ends[i]) for i, tag in enumerate(tags)]


def _span_table(deck: Nec5Deck) -> tuple[list[int], np.ndarray, np.ndarray]:
    """:func:`_spans` as arrays: the spans' tags in order, their ends as one
    ``(m, 2, 3)`` array, and each span's ``ground_touch_tol``.  The geometry
    rules below read this so that each asks its question of every span in
    one array expression and walks only the spans that answer it
    (momwire#1420).  Values are those :func:`_spans` hands out, bit for
    bit: a half's ends are the card's end and the crossing point, exactly as
    ``np.array([pl[0], x])`` spells them."""
    crossings = _plane_crossings(deck)
    bent = any(wire.path for wire in deck.wires)
    if not crossings and not bent:
        ends, tol = _card_ends(deck)
        return [wire.tag for wire in deck.wires], ends, tol
    tags: list[int] = []
    rows: list[tuple] = []
    for wire in deck.wires:
        if wire.path:
            # A bent wire's spans are its elements (momwire#1669): each is the
            # straight conductor every rule here is written for.
            tags += [wire.tag] * wire.segment_count
            rows += list(zip(wire.path[:-1], wire.path[1:], strict=True))
            continue
        crossing = crossings.get(wire.tag)
        if crossing is None:
            tags.append(wire.tag)
            rows.append((wire.end1, wire.end2))
            continue
        tags += [wire.tag, wire.tag]
        rows += [(wire.end1, crossing.point), (crossing.point, wire.end2)]
    ends = np.array(rows, dtype=float)
    return tags, ends, _ground_spec.segment_touch_tols(ends[:, 0], ends[:, 1])


def _crossing_nodes(deck: Nec5Deck) -> set[tuple[int, int, int]]:
    """The plane nodes a buried wire ENDS on — the below members of the
    crossing junctions this seam serves since momwire#667, including the
    point a card crossing the plane is split at (momwire#1281). Pure geometry
    on the solver's own per-wire tolerance; the serve-time check reads the
    real junction table and has the last word.

    A node only that one span end reaches is no junction at all: it is a
    buried wire's FREE end in the plane, which the solver reads as ending in
    the soil (momwire#2222, `_medium_spec.soil_free_ends`), so it is left
    out. Counted as a crossing it would switch the whole deck to the
    crossing's delta-gap spelling, a different discretisation of the feed
    than the same deck gets a hair deeper."""
    nodes: set[tuple[int, int, int]] = set()
    if not _has_interface(deck):
        return nodes
    _tags, ends, tol = _span_table(deck)
    below = np.minimum(ends[:, 0, 2], ends[:, 1, 2]) < -tol
    for i in np.flatnonzero(below).tolist():
        for end in ends[i]:
            if abs(float(end[2])) <= tol[i]:
                nodes.add(_node_key(tuple(end)))
    if nodes:
        reached: dict[tuple[int, int, int], int] = {}
        for end in ends.reshape(-1, 3):
            key = _node_key(tuple(end))
            if key in nodes:
                reached[key] = reached.get(key, 0) + 1
        nodes = {key for key in nodes if reached[key] >= 2}
    return nodes


def _has_buried_wire(deck: Nec5Deck) -> bool:
    """Whether any wire reaches STRICTLY below the plane, on the solver's own
    per-wire tolerance. Read by the near-field refusal, which is about the
    deck rather than about a card.

    A crossing junction's below member ENDS in the plane and is buried all
    the same: its elements radiate from inside the lower medium, which is
    what the near-field readout cannot compose.  Asked as "wholly below" this
    let a crossing deck through to that readout, the two-card spelling
    (momwire#667) and, once a single card was split into it, the one-card
    spelling too (momwire#1281)."""
    if not _has_interface(deck):
        return False
    _tags, ends, tol = _span_table(deck)
    return bool(np.any(np.minimum(ends[:, 0, 2], ends[:, 1, 2]) < -tol))


_REFUSE_BENT_BELOW = (
    "wire {tag} is a GA arc or GH helix that reaches below the ground plane; "
    "this engine serves a buried wire, and a wire crossing the plane, as "
    "straight GW cards, so write that part of it as GW cards (momwire#1669)"
)


# momwire#2099 (RD_gw_zero_length, RD_gw_zero_radius): a wire the mesh cannot
# be built on. NEC-5 stops on both; here each used to reach the solver and
# print as an INTERNAL ERROR frame naming the interpreter's ValueError. Over
# any ground or none, so they are asked before the ground rungs.
_ZERO_LENGTH_EDGE = 1e-15  # the solver's own floor (`BSplineSolver._build_geometry`)
_REFUSE_ZERO_LENGTH_WIRE = (
    "wire {tag} has zero length: its two ends are the same point, so there "
    "is no conductor to mesh - give the GW card two different end points, or "
    "delete the wire"
)
_REFUSE_ZERO_RADIUS_WIRE = (
    "wire {tag} has no radius to speak of: a wire's radius (GW field 8) must "
    "be greater than zero, and this deck writes {radius}"
)


def _wire_shape_refusal(deck: Nec5Deck) -> str | None:
    """The sentence for the first wire whose radius is not above zero or
    whose ends coincide, or ``None``. The radius is asked first, then the
    length; a bent wire (GA / GH) is asked edge by edge, as the solver walks
    it."""
    for wire in deck.wires:
        if not wire.radius > 0.0:
            return _REFUSE_ZERO_RADIUS_WIRE.format(
                tag=wire.tag, radius="0" if wire.radius == 0.0 else f"{wire.radius:g}"
            )
        points = wire.path if wire.path else (wire.end1, wire.end2)
        for a, b in zip(points, points[1:]):
            if (
                math.sqrt(sum((q - p) * (q - p) for p, q in zip(a, b)))
                < _ZERO_LENGTH_EDGE
            ):
                return _REFUSE_ZERO_LENGTH_WIRE.format(tag=wire.tag)
    return None


def _geometry_refusal(deck: Nec5Deck) -> str | None:
    """``None`` when every wire can stand over this deck's ground, the
    sentence when one cannot.

    Since momwire#553 a wire STRICTLY below a ``GN 0`` / ``GN 2`` interface
    is served — the solver labels it with the lower medium and fills its
    pairs through the two buried Sommerfeld families — so what this function
    refuses is no longer "below the plane". It is narrower, and each sentence
    names what is actually missing rather than restating the geometry:

    * a buried wire under ``GN 1`` or a bare ``GD``, neither of which has a
      lower medium at all — momwire solves both over a PERFECT image, so
      below the plane is a perfect conductor and there is nothing to bury a
      wire in;
    * an in-plane wire, degenerate over any conducting ground, unchanged;
    * a buried wire on a deck that also stands a wire END in the plane.

    Every rule reads :func:`_spans`, so a card crossing the plane is judged
    as its two halves: its below half ENDS in the plane, which is the
    crossing junction's below member (momwire#667) and passes here over a
    Sommerfeld ground, and is a buried wire with no medium under ``GN 1`` /
    ``GD``.  Until momwire#1281 such a card refused here by name.

    Free space is exempt on all of them: z < 0 is legal geometry with no
    interface under it. The tolerance is the solver's own
    (`_ground_spec.ground_touch_tol`, 1e-6 of each wire's length) so the seam
    refuses exactly what the solver would refuse — never more, never less,
    and in particular the seam and the solver agree wire for wire about which
    side of the line "an end in the plane" falls on.
    """
    shape = _wire_shape_refusal(deck)
    if shape is not None:
        return shape
    if not _has_interface(deck):
        return None
    for wire in deck.wires:
        if wire.path:
            path = np.array(wire.path, dtype=float)
            if float(path[:, 2].min()) < -_ground_spec.ground_touch_tol(path):
                return _REFUSE_BENT_BELOW.format(tag=wire.tag)
    sommerfeld = isinstance(deck.ground, Nec5SommerfeldGround)
    card = "GD" if isinstance(deck.ground, Nec5MininecGround) else "GN 1"
    tags, ends, tol = _span_table(deck)
    z0, z1 = ends[:, 0, 2], ends[:, 1, 2]
    zmin = np.minimum(z0, z1)
    zmax = np.maximum(z0, z1)
    # momwire#1420: the spans are judged in one array expression each, and
    # the FIRST span that refuses names the sentence, as the per-span walk
    # this replaced did. A span reaching below is buried (a refusal unless
    # the ground is Sommerfeld) and is never also judged in-plane.
    below = zmin < -tol
    if sommerfeld and deck.ge_flag != -1 and np.any(below):
        i = int(np.argmax(below))
        return _REFUSE_GE_BURIED.format(
            tag=tags[i], zmin=float(zmin[i]), ge=deck.ge_flag
        )
    in_plane = ~below & (np.abs(z0) <= tol) & (np.abs(z1) <= tol)
    refusing = in_plane if sommerfeld else below | in_plane
    if np.any(refusing):
        i = int(np.argmax(refusing))
        if below[i]:
            return _REFUSE_BURIED_NO_MEDIUM.format(
                tag=tags[i], zmin=float(zmin[i]), card=card, why=_WHY_NO_MEDIUM[card]
            )
        return _REFUSE_IN_PLANE_WIRE.format(tag=tags[i])
    buried = [tags[i] for i in np.flatnonzero(zmax < -tol).tolist()]
    if buried:
        # A contact end that a buried wire also ENDS on is a crossing
        # junction, not a contact (momwire#667): exempt those nodes here on
        # geometry alone; the serve-time check reads the real junction table
        # through `grounded_crossing_exemption` and has the last word.
        crossing_nodes = _crossing_nodes(deck)
        contacts = []
        # the above wires; spelled `not <=` as the walk spelled its skip
        for i in np.flatnonzero(~(zmax <= tol)).tolist():
            pl = ends[i]
            for end_index in _ground_spec.contact_ends([pl], 0.0):
                end = pl[0] if end_index[1] == "start" else pl[1]
                if _node_key(tuple(end)) not in crossing_nodes:
                    contacts.append(tags[i])
                    break
        if contacts:
            return _REFUSE_BURIED_WITH_CONTACT.format(cw=contacts[0], bw=buried[0])
    if deck.ge_flag in (0, -1):
        # momwire#1457: an end in the plane that no buried wire continues is
        # a contact only under GE 1 (`_REFUSE_GE_CONTACT`).
        crossing_nodes = _crossing_nodes(deck)
        for i in np.flatnonzero(~below).tolist():
            pl = ends[i]
            for end_index in _ground_spec.contact_ends([pl], 0.0):
                end = pl[0] if end_index[1] == "start" else pl[1]
                if _node_key(tuple(end)) not in crossing_nodes:
                    return _REFUSE_GE_CONTACT.format(tag=tags[i], ge=deck.ge_flag)
    return None


def _near_field_card(request: Nec5NearFieldRequest) -> str:
    """``NE``/``NH`` spelled the way a refusal names it."""
    return (
        "NH (near magnetic field)" if request.magnetic else "NE (near electric field)"
    )


def _grid_points(request: Nec5NearFieldRequest) -> np.ndarray:
    """An ``NE``/``NH`` card's observation points, in the printout's own order.

    ``NE 0,NX,NY,NZ,X1,Y1,Z1,DX,DY,DZ`` walks X fastest, then Y, then Z.  No
    capture separates the Y nesting from the Z one — every captured grid is
    ``NY = 1`` — so it was measured on the linux oracle (2026-08-21) at
    ``NX = 2, NY = 3, NZ = 2``, and it is the same nesting the nec2 portal
    measured off nec2c.  The points are in METRES and unnormalized.

    One walk, two consumers: :func:`_near_field` prints these rows and
    :func:`_near_field_refusal` asks whether any of them lands on a ground
    contact.  A refusal that walked its own grid could refuse a point the
    table never prints, or miss one it does.

    ``NE 1`` (momwire#1257) walks ``(R, θ, φ)`` in the same nesting — R
    fastest, then θ, then φ, measured on the linux oracle at ``NR = 2,
    Nθ = 3, Nφ = 2`` — and each sample is placed at its Cartesian point,
    which is all either consumer ever sees: the table prints X, Y, Z for a
    spherical grid too.  θ is from the zenith and φ from +x (see
    :class:`~momwire.deck._nec5.Nec5NearFieldRequest`).  An angle on a
    multiple of 90° places its zero EXACTLY, so a horizon sample sits at
    z = 0 and prints ``0.0000E+00``; the licensed engine prints ~1e-13 of R
    there instead.  The walk itself is
    :func:`momwire._near_readout.grid_points`, every seam's since the NEC-4.2
    slot learned ``NE 1`` too (momwire#1352).
    """
    return grid_points(
        request.coordinates, request.counts, request.origin, request.step
    )


def _near_field_refusal(deck: Nec5Deck, request: Nec5NearFieldRequest) -> str | None:
    """``None`` when every requested point can be answered, the sentence when
    one of them cannot.

    All four ground cards carry a near field since momwire#545, so what is
    refused here is not a ground but a CELL: an observation point sitting on
    the ground CONTACT of a wire, over a finite ground.  The composition there
    is singular — the image cancels the base node's continuity charge only by
    ``1 − C₂ = 2/(1 + ε̃)``, so a finite residual charge sits exactly at the
    observer — and its subdiv ladder diverges rather than converging (36.6 →
    1230 V/m over subdiv 1 → 64, gated in ``tests/test_field_point.py``).  The
    engine's own printed cell sits BETWEEN two of those rungs, which is what
    says it is its discretization's regularization of the same singularity and
    not a converged answer either.  Printing a rung would publish an artefact
    of :data:`_NEAR_FIELD_SUBDIV`; printing the engine's would tune a sampling
    constant against an oracle.  Both are forbidden, so the point refuses.

    Exactly that and no more.  A point ON a wire away from the ground is not
    refused (no capture asks, and the mixed-potential readout's own
    regularization owns that cell); an elevated grid over a finite ground is
    not refused (0113 is served); and NOTHING over ``GN 1`` or free space is
    refused, because over a PERFECT ground the image cancels the contact
    charge EXACTLY — ``C₂ = 1``, ``1 − C₂ = 0`` — and the singularity this
    sentence is about is not there to find.  The corpus decides the scope of
    anything wider.

    One wider cell did arrive with ``NE 1`` (momwire#1257): a POINT BELOW a
    finite ground, which a spherical grid reaches the moment θ passes 90°.
    Over the Sommerfeld ground it is served since momwire#1653 — the field in
    the soil is the transmitted one, and :mod:`momwire._near_buried` reads it
    from the same kernels the buried fill solves with.  Under a bare ``GD``
    it still refuses (:data:`_REFUSE_NEAR_FIELD_BELOW` says why), checked
    first because it is the grid's shape rather than one unlucky cell.  A
    point below a PERFECT ground is not refused: both engines print the same
    direct-plus-image sum there (measured on a ``GN 1`` spherical grid
    through the nadir).
    """
    if not isinstance(deck.ground, (Nec5MininecGround, Nec5SommerfeldGround)):
        return None
    verdict = near_point_refusal(
        _grid_points(request),
        [
            np.array(wire.path or (wire.end1, wire.end2), dtype=float)
            for wire in deck.wires
        ],
        0.0,
        below=isinstance(deck.ground, Nec5MininecGround),
    )
    if verdict is None:
        return None
    kind, point, wire = verdict
    template = (
        _REFUSE_NEAR_FIELD_BELOW if kind == "below" else _REFUSE_NEAR_FIELD_CONTACT
    )
    return template.format(
        card=_near_field_card(request),
        x=point[0],
        y=point[1],
        z=point[2],
        tag=None if wire is None else deck.wires[wire].tag,
    )


def _load_probe_refusal(deck: Nec5Deck) -> str | None:
    """``None`` when every ``EX 0`` on a MIXED deck is one of EZNEC's load
    probes, the sentence that names the first one that is not.

    EZNEC Pro writes ``EX 0,tag,node,0,1.E-10,0.`` beside every lumped load and
    reads the load current back out of that row of ``ANTENNA INPUT
    PARAMETERS``.  momwire#1099 served that beside ANOTHER ``EX 0``; this
    serves it beside an ``EX 4``, which is what every terminated or
    current-driven EZNEC model with a load writes.  Two conditions, and each
    one is the whole reason a different deck refuses:

    * **the volts** — ``|V| <= _PROBE_VOLTS``.  A probe is defined by being
      negligible, not by being labelled: 1e-10 V against the hundred-odd volts
      an ``EX 4`` of 1.414214 A puts across its own port is a relative 1e-12,
      seven decades below the last of the five digits a row prints.  A real
      generator voltage beside a set current is a different boundary-value
      problem and nothing has printed one.
    * **the load** — the node carries an ``LD`` card.  A probe with no load
      under it is reading nothing back, so whatever it is, it is not this.

    A probe at a ``TL``/``NT`` end is served too (momwire#2097), and there it
    is NOT negligible: at a connection point the card holds the network's end
    at its own near-zero volts, with the ``LD`` in series in the wire, so the
    drive rows move by ohms.  Capture 0120 with a probe at ``1,-1``, one of its
    ``TL`` ends, moves its two drive rows from 0.22391 + 48.345j and
    49.710 - 4.6729j Ω to 8.7300 + 58.204j and 59.304 - 5.8734j, and
    :func:`_multi_drive_state` reproduces that with no change of its own: a
    driven connection point is already a held port of the reducer, so the
    probe is a V-set site whose termination carries antenna plus network
    (``tests/fixtures/eznec_load_probes_1110/M_0120_ex4_plus_probe``,
    ``tests/fixtures/nec5_network_sources_2099/``).

    Read off the CARDS, like every other sentence in this block, so
    :func:`refusal` stays the cheap answer.  Addresses compare as
    :class:`~momwire.deck._nec5.Nec5Node` does — by ``(tag, node)`` and nothing
    else — which is the same non-canonicalization the rest of this dialect
    depends on: ``2,3`` and ``3,-1`` are two ports here even when they are one
    point, and W7EL's own oracle triple is what says so.
    """
    loaded = {load.at for load in deck.loads}

    kinds = [source.kind for source in deck.sources]
    voltages = kinds.count(0)
    for source in deck.sources:
        if source.kind != 0:
            continue
        at = f"{source.at.tag},{source.at.written}"
        why = None
        if abs(source.drive) > _PROBE_VOLTS:
            why = (
                f"sets {abs(source.drive):g} V, which is a generator rather "
                f"than a probe"
            )
        elif source.at not in loaded:
            why = "sits at a node no LD card loads, so it reads no load current"
        if why is not None:
            return _REFUSE_MIXED_DRIVE_KINDS.format(
                count=len(kinds),
                voltages=voltages,
                currents=len(kinds) - voltages,
                at=at,
                why=why,
            )
    return None


def _network_points(deck: Nec5Deck) -> dict[Nec5Node, str]:
    """Every ``TL``/``NT`` end, named by the first card that reaches it."""
    network: dict[Nec5Node, str] = {}
    for line in deck.transmission_lines:
        for at in (line.end_a, line.end_b):
            network.setdefault(at, _network_card_name("TL", line.end_a, line.end_b))
    for net in deck.networks:
        for at in (net.end_a, net.end_b):
            network.setdefault(at, _network_card_name("NT", net.end_a, net.end_b))
    return network


def _network_card_name(mnemonic: str, end_a: Nec5Node, end_b: Nec5Node) -> str:
    """``"the NT card between 5,1 and 1,34"`` — a card named the way a reader
    would find it in the deck, by its mnemonic and its two written ends."""
    return (
        f"the {mnemonic} card between {end_a.tag},{end_a.written} and "
        f"{end_b.tag},{end_b.written}"
    )


def _drive_refusal(deck: Nec5Deck) -> str | None:
    """The multi-``EX`` shapes this seam still has no capture for.

    One ``EX`` is always in scope and always has been.  Several are in scope
    since #504 U4 in one shape and since momwire#511 in two: every card an
    ``EX 4``, one card per port, with or without a ``TL``/``NT`` network on the
    deck.  U4's shape is the network-free one the corpus prints twice (0031's
    four phased verticals over a bare ``GD``, 0032's two over a perfect
    ground); #511's is the same drive reaching the structure THROUGH a network,
    which the corpus now prints four more times (0116/0117's four-square with a
    ``TL``, 0120/0121's cardioid over an ``NT`` and two ``TL``s).  A THIRD
    shape is in scope since momwire#1110: those same cards beside EZNEC's
    1e-10 V load probes, the only mixed drive anything has printed a
    trustworthy row for.  A FOURTH is in scope since momwire#1105: several
    ``EX 0`` cards THROUGH a network, gated on 0120 rewritten from its
    captured ``EX 4`` pair to ``EX 0`` at the same two nodes
    (tests/fixtures/eznec_multi_voltage_network_1105/, 2026-09-17).  The
    refusals below are the ways a deck can leave all four, and each is worth
    naming separately rather than folding into one "unsupported drive" line,
    because each would be fixed by a different capture.

    A GENUINE mixed drive would need the engine's rule for a generator voltage
    and a set current in one matrix; a multi-``EX 0`` would need its rule for
    several set voltages; and two cards at one address would need it to say
    which of two set currents wins.  All three were 0 of 53.

    Three have LEFT since, and each left the way a refusal should: not because
    the answer became obvious but because printouts arrived to check it
    against.  The phased drive through a network went first — its sentence used
    to say that "a constrained drive composed with the network reducer is
    unobserved", and that was the exact truth until 2026-08-20.  The MIXED
    drive followed it (momwire#1110), and only part way: what is served is the
    one mixed shape EZNEC itself writes, an ``EX 4`` beside the 1e-10 V load
    probes it puts at lumped loads, and :func:`_load_probe_refusal` is the line
    between that shape and the two that are not it.  The multi-``EX 0``
    drive through a network went last (momwire#1105, 2026-09-17): EZNEC writes
    a voltage-driven deck as its current-driven twin with the ``EX`` type field
    alone changed (captures 0186/0187 vs 0188/0189 proved that conversion is
    the type field alone, payload untouched), so 0120's own two ``EX 4`` cards
    rewritten to ``EX 0`` is EZNEC's own shape and the licensed engine's
    printout for it is the oracle the refusal needed.

    A FOURTH way out lands two cards on one port through two different
    addresses, and only the mesh can see it — :func:`_check_one_port_per_drive`
    catches that one, on the far side of :func:`build_mesh`.
    """
    kinds = [source.kind for source in deck.sources]
    if len(kinds) == 1:
        return None
    voltages = kinds.count(0)
    if voltages and voltages != len(kinds):
        # A mixed drive is served where the EX 0 cards are EZNEC's load probes
        # and refused by name where they are not; the helper carries both
        # sentences and the reason each one applies.
        mixed = _load_probe_refusal(deck)
        if mixed is not None:
            return mixed
    # Both shapes above fall through to here when they are SERVED.  An
    # all-EX-0 deck (`voltages == len(kinds)`) falls through unconditionally,
    # network or none: momwire#1105 served the last of the three (2026-09-17,
    # tests/fixtures/eznec_multi_voltage_network_1105/), so the sentence that
    # used to sit here - "a multi-VOLTAGE drive is not served through a
    # network" - is gone rather than moved.  What is SERVED, either way, is
    # EZNEC's load probe: the 1e-10 V source it writes beside every lumped
    # load to read that load's current back from its ANTENNA INPUT PARAMETERS
    # row.  Several EX 0 with no network since momwire#1099
    # (tests/fixtures/eznec_probe_ex_1099/), the probes beside an EX 4 since
    # momwire#1110 (tests/fixtures/eznec_load_probes_1110/), and several EX 0
    # THROUGH a network since momwire#1105 - one row per card either way, and
    # the drive row unmoved by the probe.
    #
    # A repeated address is served when every card at it is an EX 0, off the
    # network.  Several set voltages on one gap are generators in SERIES
    # across it: the gap is driven by their sum, they all carry the one gap
    # current, and NEC-5 prints one row per card, in card order, each with
    # its own volts, that shared current, and its own V/I and power (licensed
    # NEC-5, black box: two 0.5 V cards print the one 1 V card's current, and
    # so do three cards whose volts sum to 1 V).  SimNEC writes that shape
    # when two of a model's ports sit at one point - one XQ per port, 1 V on
    # one card and 1e-10 V on the rest - and EZNEC writes it as stacked-trap
    # load probes, two identical 1e-10 V cards at one node (momwire#1787,
    # where on a mixed deck `_load_probe_refusal` above has already vetted
    # each of them).  `_multi_drive_state` adds the volts.
    #
    # One repeat stays refused: any card at the address an EX 4.  NEC-5
    # itself refuses a voltage and a current source on one segment, and two
    # set currents on one path are the existing sentence's case.
    #
    # A repeated EX 0 at a TL/NT CONNECTION POINT is served (momwire#2095),
    # and there the sum is not what the network sees.  Measured black box on
    # tests/fixtures/nec5_series_ex/network_two_halves (two 0.5 V cards at a
    # TL end) and the decks in tests/fixtures/nec5_network_sources_2099/: the
    # network's end is held at the FIRST card's volts, the later cards are
    # generators in series inside the wire's gap, so the structure is driven
    # by the sum, and every card's row prints antenna current plus network
    # current.  `_multi_drive_state` splits such a site in two to say so.
    seen: dict[Nec5Node, int] = {}
    for source in deck.sources:
        first = seen.get(source.at)
        if first is not None and not (first == 0 and source.kind == 0):
            return _REFUSE_DUPLICATE_EX.format(
                at=f"{source.at.tag},{source.at.written}"
            )
        seen.setdefault(source.at, source.kind)
    return None


def _interleaves_networks(deck: Nec5Deck) -> bool:
    """Does this deck write an ``NT`` card BEFORE a ``TL`` card?

    Read off the deck's own text rather than off the model, and it has to be:
    :class:`~momwire.deck._nec5.Nec5Deck` keeps its two card kinds in two
    tuples, which is the right shape for everything else this seam does with
    them and the one shape that cannot answer this question.  The card images
    are already the printout's source of truth for the echo, so reading them
    again here is the same reading applied to the same file.
    """
    kinds = [
        card.mnemonic
        for card in tokenize(deck.source_text)
        if card.mnemonic in ("TL", "NT")
    ]
    if "TL" not in kinds or "NT" not in kinds:
        return False
    return kinds.index("NT") < len(kinds) - 1 - kinds[::-1].index("TL")


class ServeRefusal(Exception):
    """A rung-1 deck this engine still cannot stand behind, named.

    Raised from inside the translation for the refusals :func:`refusal`
    cannot see from the cards alone — an address that lands on a free wire
    end, a source on a grounded junction — so the shell reports them through
    the same ``NEC ERROR`` line as the rest.
    """


# --------------------------------------------------------------------------
# the structure, in the deck's own node vocabulary
# --------------------------------------------------------------------------


def node_points(wire: Nec5Wire) -> list[tuple[float, float, float]]:
    """A ``GW``'s ``segment_count + 1`` node points, end 1 first.

    The two authored endpoints are handed back UNTOUCHED rather than
    recomputed at ``t = 0`` and ``t = 1``: ``a + (b - a) * 1.0`` is not
    always bitwise ``b``, and two wires that share an endpoint have to fuse
    into one node without leaning on the tolerance to save them (the same
    line ``momwire.deck._polylines`` draws).
    """
    return _wire_nodes(wire)[0]


def _node_grid(wire: Nec5Wire) -> np.ndarray:
    """``node_points`` as one ``(segment_count + 1, 3)`` array, ends authored.

    Built in one shot rather than a node at a time (momwire#1445): the same
    ``a + (b - a) * (k / n)`` per element -- ``arange / n`` is ``k / n``
    correctly rounded, exactly as the Python division is -- so the same
    bits, at a fraction of the per-node array overhead.
    """
    if wire.path:
        # A GA arc or GH helix (momwire#1669) carries its own nodes.
        return np.array(wire.path, dtype=float)
    n = wire.segment_count
    a = np.asarray(wire.end1, dtype=float)
    b = np.asarray(wire.end2, dtype=float)
    grid = a + (b - a) * (np.arange(n + 1) / n)[:, None]
    grid[0] = wire.end1
    grid[-1] = wire.end2
    return grid


def _wire_nodes(
    wire: Nec5Wire,
) -> tuple[list[tuple[float, float, float]], list[tuple[int, int, int]]]:
    """A wire's ``node_points`` and their ``_node_key`` s, from one grid.

    The points keep their old element types (``numpy.float64`` inside, the
    authored values at the ends), and the keys are ``_node_key``'s own
    rounding -- division by the tolerance, then round-half-even -- done as
    one array; anything ``rint`` could not hand back as an exact int64 (a
    non-finite or astronomically large coordinate) takes ``_node_key``
    itself, node by node.
    """
    grid = _node_grid(wire)
    points = list(map(tuple, grid))
    points[0] = wire.end1
    points[-1] = wire.end2
    scaled = np.rint(grid / _NODE_EPS)
    if np.all(np.abs(scaled) < 2.0**62):
        keys = list(map(tuple, scaled.astype(np.int64).tolist()))
    else:
        keys = [_node_key(point) for point in points]
    return points, keys


def _node_key(point) -> tuple[int, int, int]:
    return tuple(round(c / _NODE_EPS) for c in point)  # type: ignore[return-value]


@dataclass(frozen=True)
class Structure:
    """A deck's geometry counted the way the printout counts it.

    Every field is derived from the CARDS — nothing here has met a solver —
    because the four numbers the STRUCTURE SPECIFICATION block prints are
    properties of the deck, not of whatever basis answers it.
    """

    wires: tuple[Nec5Wire, ...]
    points: tuple[tuple[tuple[float, float, float], ...], ...]
    # fused node key -> how many ELEMENT ends meet there, image included
    degree: dict[tuple[int, int, int], int]
    ground_plane: bool
    # each wire's `_node_key` per node, beside `points`
    keys: tuple[tuple[tuple[int, int, int], ...], ...] = ()

    @property
    def node_count(self) -> int:
        return len(self.degree)

    @property
    def wire_element_count(self) -> int:
        return sum(w.segment_count for w in self.wires)

    @property
    def patch_element_count(self) -> int:
        """Always zero.  This dialect has no ``SP``/``SM`` and refuses both."""
        return 0

    @property
    def unknown_count(self) -> int:
        """``Σ max(degree − 1, 0)`` over the fused nodes.

        DERIVED from the ten printouts committed when this rule was written,
        and it reproduces all thirty-nine committed since:
        an interior node of a wire has two element ends and one unknown; a
        free wire end has one and none; a junction of ``m`` wires has ``m``
        and ``m − 1`` (0013's five-wire apex contributes 4, which is what
        turns 30 nodes into 28 unknowns); and a wire end standing in a
        declared ground plane counts its IMAGE as one more element end, which
        is what turns 0019's 11 nodes into 10 unknowns rather than 9.

        The ``GROUND PLANE SPECIFIED`` note and this ``+1`` come off the same
        card — ``GE``'s first field — because that is the card whose note
        says the current "will be interpolated to image in ground plane".
        All 49 captured decks pair a nonzero ``GE`` with a ground ``GN``/
        ``GD``, so no capture can tell ``GE`` from the ground card here.
        """
        return sum(max(count - 1, 0) for count in self.degree.values())

    def index_of(self, tag: int) -> int:
        for index, wire in enumerate(self.wires):
            if wire.tag == tag:
                return index
        raise ServeRefusal(f"no GW card declares tag {tag}")

    def first_element(self, tag: int) -> int:
        """The GLOBAL element number of a tag's first segment, 1-based.

        The ``ANTENNA INPUT PARAMETERS`` row's SEG column is global, not
        wire-local: 0013 drives ``EX 4,5,-1`` and prints ``5    25``, wire 5's
        first segment after the four six-segment radials; 0035 drives
        ``EX 4,12,2`` and prints ``12    21``.
        """
        return 1 + sum(w.segment_count for w in self.wires[: self.index_of(tag)])


def _symmetry_counts(
    deck: Nec5Deck, structure: Structure
) -> tuple[int, int, int] | None:
    """The ``Reflection symmetry`` block's three numbers (momwire#1669): the
    last GX's sections, the unknowns of the wires it copied counted on their
    own, and whatever the whole structure has beyond ``sections`` times that
    -- the rule :class:`~momwire.deck._nec5.Nec5Symmetry` records, which
    reproduces every probe printout (y1-y16, z1-z11, g1, g3)."""
    symmetry = deck.symmetry
    if symmetry is None:
        return None
    block = structure_of(replace(deck, wires=deck.wires[: symmetry.block_wires]))
    per_section = block.unknown_count
    return (
        symmetry.sections,
        per_section,
        structure.unknown_count - symmetry.sections * per_section,
    )


def structure_of(deck: Nec5Deck) -> Structure:
    """Count a deck's nodes, elements and unknowns."""
    nodes = [_wire_nodes(w) for w in deck.wires]
    points = tuple(tuple(wire_points) for wire_points, _ in nodes)
    ground_plane = deck.ge_flag != 0
    degree: dict[tuple[int, int, int], int] = {}
    for wire, (_, keys) in zip(deck.wires, nodes, strict=True):
        last = wire.segment_count
        for k, key in enumerate(keys):
            ends = 1 if k in (0, last) else 2
            degree[key] = degree.get(key, 0) + ends
    if ground_plane:
        for wire, wire_points in zip(deck.wires, points, strict=True):
            for k in (0, wire.segment_count):
                if abs(wire_points[k][2]) <= _NODE_EPS:
                    key = _node_key(wire_points[k])
                    degree[key] += 1
    return Structure(
        wires=tuple(deck.wires),
        points=points,
        degree=degree,
        ground_plane=ground_plane,
        keys=tuple(tuple(wire_keys) for _, wire_keys in nodes),
    )


# EZNEC's phantom wire, in wavelengths.  Both numbers separate two populations
# measured over the 80 committed decks (`tests/test_eznec_gyrator_1134.py`
# re-measures them): 23 of those decks park ONE wire whose nearest
# endpoint-to-endpoint distance to anything else is 173.01-173.50 lambda and
# whose own end-to-end extent is 0.0035-0.0087 lambda, and the other 286 wires
# in the corpus stand 0.0-0.2625 lambda clear.  The clearance line is drawn at
# 10 lambda because that is inside a gap of nearly three decades - 38x above
# the widest gap in a real structure, 17x below the closest parked wire - and
# it is antennaknobs' own measured `_ANCHOR_CLEARANCE_LAMBDA`.
#
# The EXTENT line is what stops a genuinely remote ANTENNA - an element in a
# coupling study, fed through a feedline - being read as a circuit node: the
# corpus's smallest real wire is 0.0001 lambda, so extent alone separates
# nothing, and it is extent TOGETHER with a clearance many times it that names
# the idiom.  The parked wires clear their own extent by ~20,000x.
_PHANTOM_CLEARANCE_LAMBDA = 10.0
_PHANTOM_EXTENT_LAMBDA = 0.05
_PHANTOM_CLEARANCE_EXTENTS = 100.0

# The piece index of a deck element or a site that has no polyline behind it —
# a phantom wire's (momwire#1139).  Negative so that every consumer that
# forgets it INDEXES BACKWARDS into a real piece rather than reading a
# plausible zero, which is the failure a sentinel of 0 would hide.
_NO_PIECE = -1


def _phantom_tags(deck: Nec5Deck, wavelength: float) -> frozenset[int]:
    """The tags of wires EZNEC parked ~100 lambda away to use as circuit NODES.

    The deck usually names the construction itself (``CM ! *Wire #3 for
    virtual segments.``), but a comment is corroboration and not a rule, so
    this is structural: a wire is the phantom when it is electrically
    negligible and stands clear of everything else by the thresholds above.

    ``clearance`` is the nearest endpoint-to-endpoint distance to any other
    wire, which is a LOWER bound on true separation rather than the separation
    itself - ample at the 173 lambda the idiom parks at, and the same bound
    antennaknobs' ``_remote_wire_tests`` computes.  It also makes the "shares
    no node with the structure" test redundant: a wire 10 lambda clear of
    every other endpoint shares none of them.

    Answering in TAGS rather than in wire indices is safe here only because
    the dialect refuses a repeated tag at the parse (``_gw``: "this engine's
    nec5 dialect gives each wire its own tag, because a node address names one
    wire's segment boundary").  Without that guarantee a tag shared between a
    parked wire and a real one would put a real node in this set, since
    :meth:`Structure.index_of` resolves a tag to the FIRST wire carrying it.

    Read on EVERY deck since momwire#1139, from :func:`build_mesh`, because
    the GEOMETRY question is asked of every deck and not only of one that
    wrote a gyrator card.  The readout half (:func:`_gyrator_drives`) asks the
    same question later and takes the same answer.
    """
    if len(deck.wires) < 2:
        return frozenset()
    # momwire#1580 (Ward AE6TY's launch-angle deck): only a wire a TL or NT
    # card connects to can be the circuit node. A short wire nothing connects
    # to -- a 2-segment probe 236 m from a vertical -- is an ordinary wire,
    # however small and far: read as the phantom it carried no current and
    # the transfer it measures was lost, where NEC-5 solves it.
    connected = {
        at.tag
        for card in (*deck.transmission_lines, *deck.networks)
        for at in (card.end_a, card.end_b)
    }
    if not connected:
        return frozenset()
    tags = _phantom_tags_geometric(deck, wavelength)
    # EZNEC's parked node is a GW; a GA or GH is geometry (momwire#1669), and
    # its end-to-end extent is no measure of its size (a closed arc has none).
    bent = {wire.tag for wire in deck.wires if wire.path}
    return frozenset(tag for tag in tags if tag in connected and tag not in bent)


def _phantom_tags_geometric(deck: Nec5Deck, wavelength: float) -> frozenset[int]:
    """:func:`_phantom_tags`' geometric half: small and standing clear."""
    if len(deck.wires) < 2:
        return frozenset()
    # `math.dist` on plain tuples, not `np.linalg.norm` on 3-vectors: this is
    # O(wires^2) scalar work, where numpy's per-call overhead dominates its
    # arithmetic.  Measured over the committed corpus, the numpy spelling cost
    # 58 ms on the 55-wire 0035 and 114 ms across all 80 decks; this one costs
    # 1.3 ms and 3.0 ms.  3.0 ms for the whole corpus is what makes it
    # affordable on every deck rather than only behind a candidate card.
    ends = [(tuple(wire.end1), tuple(wire.end2)) for wire in deck.wires]
    # momwire#1420: the same three tests, asked in an order that stops early.
    # A wire too long to be the phantom needs no clearance at all, and the
    # clearance tests, "the nearest endpoint is farther than both floors",
    # are "EVERY endpoint is farther than the larger floor", which the first
    # near endpoint settles: on a real antenna that is the first one tried,
    # so the scan is O(wires) rather than O(wires^2). Exact, not close: the
    # same `math.dist` values meet the same comparisons. A non-finite
    # coordinate or wavelength keeps the full scan, whose `min` over a NaN
    # depends on where in the list the NaN sits.
    if not (
        math.isfinite(wavelength)
        and all(math.isfinite(c) for pair in ends for end in pair for c in end)
    ):
        return _phantom_tags_full(deck, ends, wavelength)
    tags = []
    for index, (a, b) in enumerate(ends):
        extent = math.dist(a, b)
        if not extent < _PHANTOM_EXTENT_LAMBDA * wavelength:
            continue
        floor = max(
            _PHANTOM_CLEARANCE_LAMBDA * wavelength, _PHANTOM_CLEARANCE_EXTENTS * extent
        )
        if all(
            math.dist(here, there) > floor
            for other, pair in enumerate(ends)
            if other != index
            for here in (a, b)
            for there in pair
        ):
            tags.append(deck.wires[index].tag)
    return frozenset(tags)


def _phantom_tags_full(deck: Nec5Deck, ends, wavelength: float) -> frozenset[int]:
    """:func:`_phantom_tags`' full scan, the spelling before momwire#1420,
    kept for the non-finite decks whose answer depends on its order."""
    tags = []
    for index, (a, b) in enumerate(ends):
        extent = math.dist(a, b)
        clearance = min(
            math.dist(here, there)
            for other, pair in enumerate(ends)
            if other != index
            for here in (a, b)
            for there in pair
        )
        if (
            extent < _PHANTOM_EXTENT_LAMBDA * wavelength
            and clearance > _PHANTOM_CLEARANCE_LAMBDA * wavelength
            and clearance > _PHANTOM_CLEARANCE_EXTENTS * extent
        ):
            tags.append(deck.wires[index].tag)
    return frozenset(tags)


# --------------------------------------------------------------------------
# the mesh: one polyline per GW, cut at every addressed interior node
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class _Piece:
    """One momwire polyline: a run of one ``GW``'s elements, or a chain of
    runs of collinear cards (:func:`_chain_collinear`, momwire#2507).

    A ``GW`` is one piece unless a card addressed a node INSIDE it AND the
    basis spells a series EMF as a ``node_gaps`` port, in which case it is cut
    there — that port needs the node to be a wire END on both sides, which is
    the same forcing ``momwire.deck._polylines`` applies for a node gap.

    The cut is the NODE-GAP spelling's alone (:func:`build_mesh`, "Two ways to
    spell one series EMF").  A basis without node gaps drives the same node as
    a delta gap at an interior knot of the WHOLE wire, and cutting for it would
    be worse than pointless: a cut that lands one element from a wire's end
    manufactures a one-segment polyline, which no basis asked for.  Such a
    piece is served (momwire#608 — a junctioned one-segment wire carries the
    tents an interior segment carries), so this is a conditioning preference
    now and not a refusal.

    Every basis also cuts a ``GW`` at a node inside it that another wire's
    node lands on (:func:`_junction_cuts`, momwire#2093): a crossing or a T is
    a junction, and the mesh junctions piece ends only.
    """

    tag: int
    first_node: int
    last_node: int
    points: np.ndarray
    radius: float
    # A half of the one segment a card crossing z = 0 is cut inside
    # (momwire#1281): its `points` run from a deck node to the crossing or
    # from the crossing to a deck node, so the end at the crossing names no
    # deck node.  `first_node`/`last_node` are still the cut segment's two
    # nodes, which keeps `n_elements` at 1.
    cut_start: bool = False
    cut_end: bool = False
    # A chain of collinear cards (:func:`_chain_collinear`, momwire#2507):
    # `points` is each card run's start and the last one's end, and this is
    # each run's element count, so the piece is one polyline whose edges are
    # the runs. Empty for every other piece. `tags` are the chained cards'
    # tags in chain order (`tag` is the first); `first_node` is the node of
    # the first run's card at the piece's start and `last_node` that of the
    # last run's card at its end, so `n_elements` reads `edge_counts` instead.
    # A run may go against its own card (momwire#2535): the elements that do
    # are `_Mesh.reversed_elements`.
    edge_counts: tuple[int, ...] = ()
    tags: tuple[int, ...] = ()

    @property
    def n_elements(self) -> int:
        if self.edge_counts:
            return sum(self.edge_counts)
        return self.last_node - self.first_node

    @property
    def bent(self) -> bool:
        """A run of a GA arc or GH helix (momwire#1669): ``points`` is its
        nodes, one element per edge, rather than one straight edge."""
        return len(self.points) > 2 and not self.edge_counts

    @property
    def labels(self) -> tuple[int, ...]:
        """The deck's ``GW`` tags behind this piece (``wire_labels``)."""
        return self.tags or (self.tag,)

    @property
    def edge_elements(self) -> list[int]:
        """The solver's ``edge_elements`` row for this piece."""
        if self.edge_counts:
            return list(self.edge_counts)
        return [1] * (len(self.points) - 1) if self.bent else [self.n_elements]

    @property
    def length(self) -> float:
        if self.bent or self.edge_counts:
            return float(np.sum(norm3(self.points[1:] - self.points[:-1])))
        return float(norm3(self.points[1] - self.points[0]))

    def arclength_at(self, node: int) -> float:
        """Metres along the piece to deck node ``node`` (inside it)."""
        if self.bent:
            k = node - self.first_node
            return float(np.sum(norm3(self.points[1 : k + 1] - self.points[:k])))
        return float(norm3(self.points[0] - self.points[0]))  # pragma: no cover

    def element_centres(self) -> np.ndarray:
        """Metres along the piece to each element's centre."""
        if self.bent:
            edges = norm3(self.points[1:] - self.points[:-1])
            return np.cumsum(edges) - 0.5 * edges
        if self.edge_counts:
            # each run's own uniform centres, offset by the runs before it
            edges = norm3(self.points[1:] - self.points[:-1])
            starts = np.concatenate([[0.0], np.cumsum(edges)[:-1]])
            return np.concatenate(
                [
                    start + (np.arange(n) + 0.5) * (edge / n)
                    for start, edge, n in zip(
                        starts, edges, self.edge_counts, strict=True
                    )
                ]
            )
        step = self.length / self.n_elements
        return (np.arange(self.n_elements) + 0.5) * step


@dataclass
class _Site:
    """One card address, and the momwire port it reaches.

    A site is a DECK port: everything on it — its load, its drive, its rows
    in the two port tables — is in the deck's own convention.  Two fields
    carry it across to the solver's, and they are the whole of the sign story
    (module docstring, "Two conventions"):

    :attr:`column` is the momwire port it lands on, and :attr:`weight` is the
    ``+-1`` that relates the two.  They are usually one address to one port,
    with the weight equal to :attr:`sign`; the exception is the far side of a
    cut another address already declared, which shares the column and takes
    the opposite weight.
    """

    at: Nec5Node
    # "gap" (a ``feeds`` delta gap), "node" (a ``node_gaps`` series EMF), or
    # "virtual" (a circuit node on a wire that is not geometry, momwire#1139 —
    # :attr:`piece` is :data:`_NO_PIECE` and :attr:`column` stays negative).
    # Which one a through-current node becomes is the BASIS's choice, not the
    # deck's — see :func:`build_mesh`, "Two ways to spell one series EMF".
    spelling: str
    piece: int
    end: str  # "start" | "end" | "interior"
    # +1 when momwire's port quantities are already in NEC's direction: the
    # current the deck's EX drives flows along the favored wire's own
    # end-1 -> end-2 sense.  A node gap named through a wire's END sees the
    # node's outflow the other way round (momwire's sigma), and that sign is
    # the only thing standing between a served current table and one printed
    # 180 degrees out.  The start and end meant are the CARD's: on a chained
    # piece that runs against the card (momwire#2535) the card's end 1 is a
    # piece END and its sigma is still +1 (:func:`_site_for`).
    sign: float
    # Where along :attr:`piece` a "gap" spelling sits, in metres from that
    # piece's first point.  Unread by "node", which names an END and not a
    # length.  Decided here rather than in :func:`_solver_for` because an
    # interior gap is the one site whose arclength is not one of the two ends.
    arclength: float = 0.0
    # A gap between a grounded wire END and the plane.  It shares no column
    # with anything: momwire gives each end standing at a grounded point a
    # tent of ITS OWN (`RazorSolver._feed_knots`), because the gap a source
    # there occupies is between the plane and that one wire, so there is no
    # branch pair left to name.  The other two gap sites sit on a knot INSIDE
    # the structure, where a second address is the far side of one port.
    contact: bool = False
    # A node gap or delta gap ON a crossing junction's node in the ground
    # plane (:func:`_crossing_site`, momwire#1282).  Read only to name that
    # site in a basis refusal; the port itself is an ordinary junction site.
    crossing: bool = False
    index: int = -1
    # A NEGATIVE column means this site reaches no momwire port at all, which
    # is the "virtual" spelling and nothing else: :func:`_transform` leaves
    # its row of ``T`` empty, so the composed ``T^T Y T`` carries a zero row
    # AND a zero column there and the node is pure circuit.
    column: int = -1
    weight: float = 0.0
    load: complex = 0j
    driven: bool = False


@dataclass(frozen=True)
class _SplitElement:
    """A deck element cut in two at z = 0, read back in the deck's numbering.

    Its current is the mean of its two END-node currents, which is the rule
    every other element prints by (:func:`_element_currents_and_charges`), so
    :attr:`lower` / :attr:`upper` name the pieces holding the element's first
    and last node.  Its charge density is read AT its old centre, on
    :attr:`centre_piece`, :attr:`centre_s` metres from that piece's start.
    """

    lower: int
    upper: int
    centre_piece: int
    centre_s: float


@dataclass
class _Mesh:
    pieces: list[_Piece] = field(default_factory=list)
    junctions: list[list[tuple[int, str]]] = field(default_factory=list)
    sites: list[_Site] = field(default_factory=list)
    # deck element index (0-based, global) -> (piece, element within piece),
    # with :data:`_NO_PIECE` for an element of a wire that never became a
    # polyline.  Every deck element has an entry, phantom included, because
    # the current and charge tables print one row per element and the ENGINE
    # counts the phantom's (momwire#1139).
    element_of: list[tuple[int, int]] = field(default_factory=list)
    # The solver's ports, in momwire's own order — every gap feed, then every
    # node gap — each named by the site that DECLARED it.  A site that shares
    # a column appears in neither list.
    feeds: list[_Site] = field(default_factory=list)
    gaps: list[_Site] = field(default_factory=list)
    # deck element index -> its read-back on the two pieces a z = 0 cut made
    # of it (momwire#1281).  `element_of` still names the piece holding the
    # element's centre; this is what the current and charge tables read.
    split_elements: dict[int, _SplitElement] = field(default_factory=dict)
    # The deck elements (0-based, global) whose card runs AGAINST the chained
    # piece that holds them (:func:`_chain_collinear`, momwire#2535): their
    # current is minus the piece's, their charge density the same.
    reversed_elements: set[int] = field(default_factory=set)

    @property
    def n_columns(self) -> int:
        return len(self.feeds) + len(self.gaps)


def _network_ends(deck: Nec5Deck):
    """Every ``TL``/``NT`` endpoint, card by card, end A before end B.

    Lines-then-networks, and since #504 U3 that is a MEASURED order rather than
    a vacuous one.  It used to be true by default — no deck that reached here
    wrote both kinds — and the three that do now reach it, so the claim was
    checked against them instead: 0000's two ``TL`` and one ``NT`` print four
    connection points, 0023's four and one print six, 0025's four and three
    print eight, and all three blocks are in this order to the row.  Every
    captured mixed deck writes its ``TL`` cards first, so the deck's own card
    order and this one are the same order; a deck that interleaves them refuses
    in :func:`refusal` rather than pick which one this becomes.

    The order is not decoration.  The ``STRUCTURE EXCITATION DATA`` block
    prints its connection points in exactly this discovery order, a point named
    twice printed once (0028's six rows against its five cards, and 0025's
    eight against its seven).
    """
    for card in (*deck.transmission_lines, *deck.networks):
        yield card.end_a
        yield card.end_b


def _addressed_nodes(deck: Nec5Deck) -> dict[int, set[int]]:
    """Every ``(tag, node)`` a card puts a port at, gathered per tag."""
    at: dict[int, set[int]] = {}
    for source in deck.sources:
        at.setdefault(source.at.tag, set()).add(source.at.node)
    for load in deck.loads:
        at.setdefault(load.at.tag, set()).add(load.at.node)
    for end in _network_ends(deck):
        at.setdefault(end.tag, set()).add(end.node)
    return at


def _junction_cuts(
    structure: Structure, phantom: frozenset[int]
) -> dict[int, tuple[int, ...]]:
    """wire index -> the nodes inside it that another wire's node lands on.

    NEC-5 connects wires wherever they share a node, interior or end: two
    wires crossing at an interior node of each give the impedance their
    four-wire spelling gives, and a wire whose end lands mid-wire is a T
    (momwire#2093; licensed NEC-5, black box: 69.718 - j106.22 ohm for both
    spellings of the crossing deck, `tests/test_nec5_junction_cuts_2093.py`).
    The mesh junctions piece ENDS, so each such node becomes one by cutting
    the wire there, which is lossless: the same elements, the same nodes, and
    the junction's KCL row is the connection.

    An interior node has two element ends of its own wire, so a degree above
    two (:attr:`Structure.degree`, which adds a ground image at wire ends
    only) is another wire there.  A phantom wire is no geometry and stands
    clear of everything by construction, so it is skipped.

    A node where either of the wire's own elements is also another wire's
    element is not cut: that is overlapping metal, not a junction, and it is
    meshed as before (an exact copy is the solver's duplicate-wire rule,
    momwire#1042; a node gap on one stays the solver's refusal).
    """
    degree = structure.degree
    candidates: dict[int, list[int]] = {}
    for index, (wire, keys) in enumerate(
        zip(structure.wires, structure.keys, strict=True)
    ):
        if wire.tag in phantom:
            continue
        joins = [k for k in range(1, len(keys) - 1) if degree[keys[k]] > 2]
        if joins:
            candidates[index] = joins
    if not candidates:
        return {}
    # element (its two node keys, unordered) -> the wires carrying it
    carriers: dict[tuple, set[int]] = {}
    for index, (wire, keys) in enumerate(
        zip(structure.wires, structure.keys, strict=True)
    ):
        if wire.tag in phantom:
            continue
        for a, b in zip(keys[:-1], keys[1:]):
            carriers.setdefault((a, b) if a <= b else (b, a), set()).add(index)

    def shared(index: int, a, b) -> bool:
        return len(carriers[(a, b) if a <= b else (b, a)] - {index}) > 0

    cuts: dict[int, tuple[int, ...]] = {}
    for index, joins in candidates.items():
        keys = structure.keys[index]
        kept = tuple(
            k
            for k in joins
            if not shared(index, keys[k - 1], keys[k])
            and not shared(index, keys[k], keys[k + 1])
        )
        if kept:
            cuts[index] = kept
    return cuts


def _join_branches(
    deck: Nec5Deck, structure: Structure, cuts: dict[int, tuple[int, ...]]
) -> dict[tuple[int, int], str]:
    """``(tag, node)`` at a junction cut -> the end of the piece a card there
    names: ``"end"`` (the piece holding segment ``node``) or ``"start"`` (the
    piece holding segment ``node + 1``).

    At a node where only the wire itself passes the two are one series gap; at
    a junction cut they are two branches, and NEC-5 puts the card in the
    branch of the segment the card names (black box, momwire#2093): the signed
    node ``k`` and an explicit ``(segment k, end 2)`` both name segment ``k``,
    and ``(segment k + 1, end 1)`` names segment ``k + 1`` -- each answers as
    the split spelling's address on that piece does. ``TL`` and ``NT`` have
    the signed spelling only. Two cards naming the two branches of one
    address would be two sites at one ``(tag, node)``, which is refused.
    """
    joined = {
        (structure.wires[index].tag, k) for index, nodes in cuts.items() for k in nodes
    }
    if not joined:
        return {}
    branch: dict[tuple[int, int], str] = {}
    named = [(s.at, s.end_code) for s in deck.sources]
    named += [(ld.at, ld.end_code) for ld in deck.loads]
    named += [(end, 0) for end in _network_ends(deck)]
    for at, end_code in named:
        key = (at.tag, at.node)
        if key not in joined:
            continue
        which = "start" if end_code == 1 else "end"
        if branch.setdefault(key, which) != which:
            raise ServeRefusal(
                f"cards address node {at.node} of tag {at.tag} through both of "
                f"its segments ({at.node} and {at.node + 1}); another wire joins "
                f"wire {at.tag} at that node, so the two name different branches "
                f"of one junction, and this seam serves one branch per address"
            )
    return branch


def build_mesh(
    deck: Nec5Deck,
    structure: Structure,
    *,
    solver_class: type = BSplineSolver,
) -> _Mesh:
    """The deck's wires as momwire polylines, with one port per address.

    A ``GW`` is NOT chained onto its neighbours, with one exception: on the
    node-gap spelling, two cards that continue one straight line through a
    joint nothing else touches are one piece (:func:`_chain_collinear`),
    whichever way each is drawn.
    Everywhere else the joint stays a junction of two piece ends — a bend, a
    radius step, three or more ends, a port, load or network end on the
    joint, the ground plane — and the junction's KCL row carries the current
    across.  Either way every element and node keeps the deck's numbering.

    The exception reverses this docstring's older rule, "a ``GW`` is not
    chained", for that one case (Steve, 2026-12-30, momwire#2507, option 1):
    bs2's expansion is C0 at a junction, and one segment from a node gap the
    joint's extra charge freedom added a gap capacitance that did not shrink
    with the mesh (+0.34 omega eps0 a on a dipole split at its feed's
    neighbour node, 0.7 % of Zin at a = 1 cm), where the licensed NEC-5
    (black box) reads the one-card and two-card spellings alike.

    A ``GW`` IS cut, on every basis, where another wire's node lands inside it
    (:func:`_junction_cuts`): NEC-5 connects there, and the cut piece ends meet
    in an ordinary junction.  Every piece keeps its deck nodes
    (``first_node``/``last_node``), so element and node numbering stay the
    deck's; a card at the cut names the branch :func:`_join_branches` gives.

    Two ways to spell one series EMF
    --------------------------------
    A ``GW`` IS cut where a card addressed a node inside it — but only for a
    basis whose ports include ``node_gaps``, which is the one thing
    ``solver_class`` decides here (momwire#603 U1).  The cut exists solely to
    manufacture the two wire ends that port needs, and it is not free: a node
    addressed one element from a wire's end leaves a one-segment polyline,
    which every basis can host (momwire#608) and none of them wanted.

    A basis without node gaps spells the same series EMF as a ``feeds`` delta
    gap at that node's own interior knot, on the WHOLE uncut wire.  Neither
    spelling is the true one and the seam does not have to choose: they are
    two discretizations of one source, differing by whether the expansion is
    clamped on each side of the node or runs continuously through it.  On a
    5 m dipole at 30 MHz with 10 elements, fed at the centre, degree-2
    B-splines answer 80.320 + 44.899j cut and 79.117 + 46.321j whole — 2.03 %,
    the same class as the 2–6 % basis envelope this seam already reports
    against the licensed engine, and a difference confined to the two basis
    ends the cut adds.

    Which family cuts is :data:`_CUT_SPELLING`, and it is NOT read off
    ``capabilities.node_gaps`` — that was momwire#603 U1's key and U4 proved
    it a coincidence, the same "one integer meaning two things" defect
    momwire#588 was.  "Has a node-gap port" and "wants the cut" happened to
    name the same four families on the day U1 was written.  They stopped:
    ``RazorSolver`` gained the port for the K >= 3 apex (U4) and still wants
    the delta gap everywhere else, because the cut manufactures one-segment
    polylines — which it now hosts (momwire#608) and still has no use for.

    The wire that is not geometry
    -----------------------------
    A ``GW`` :func:`_phantom_tags` names becomes NO polyline (momwire#1139).
    EZNEC parks it ~100 lambda out to spell a current source or a source
    behind a transformer, and its segments are circuit NODES; handing it to
    the solver as a wire is what put its radius in the crossing serve's
    one-radius-per-side census and its POSITION in the Sommerfeld grid's
    extent, neither of which is a fact about the antenna.

    This is the LAST seam at which the phantom is still a wire, and the line
    is drawn here rather than in :func:`structure_of` on purpose: the four
    STRUCTURE SPECIFICATION counts and the current / charge tables are the
    ENGINE's, which solves the phantom as real geometry and prints its
    elements, so a printout that dropped them would stop being the engine's
    printout.  What the phantom loses is its place in the SOLVE — no
    unknowns, no radius, no extent — and its addressed nodes come out of
    :func:`_site_for` as deck ports reaching no momwire port at all.
    """
    mesh = _Mesh()
    # A deck with a crossing junction cuts like any other (momwire#2225).
    # momwire#667 gave it the delta-gap spelling on every basis because the
    # crossing serve then refused any OTHER junction on the above side, which
    # cutting an above wire at its addressed node manufactures; momwire#1133
    # serves those joins. The switch was not free: under bs2 the knot gap on a
    # BURIED wire is far from converged (deck A of #2225, eps_r 13 and 5 mS/m soil at
    # 7.1 MHz: 227.10 + j79.19 uncut against 218.20 + j43.62 cut at x1; x9
    # uncut is still 220.17 + j48.30 while cut sits at 217.56 + j41.53), so a
    # riser whose top rose a hair through the plane jumped 10-23 %.
    cut = issubclass(solver_class, _CUT_SPELLING)
    # Asked of the DECK rather than taken as an argument: the wavelength the
    # thresholds are in is the deck's own `FR`, and a caller that had to pass
    # it is a caller that can forget to.  A deck with no `FR` has already been
    # refused by name before `serve` reaches here (`_REFUSE_NO_FR`), so the
    # guard below is for this function's direct callers in the tests.
    phantom = (
        _phantom_tags(deck, SPEED_OF_LIGHT_MHZ_M / deck.frequency_mhz)
        if deck.frequency_mhz
        else frozenset()
    )
    if phantom:
        # momwire#1580: a wire the rule takes out of the solve is named, never
        # dropped silently (stderr; the printout stays the engine's).
        warnings.warn(
            "momwire reads GW tag(s) "
            + ", ".join(str(t) for t in sorted(phantom))
            + " as EZNEC's parked circuit node (a short wire a TL or NT card "
            "connects to, far from everything else): it carries no current in "
            "the solve (momwire#1139, #1580)",
            stacklevel=2,
        )
    addressed = _addressed_nodes(deck)
    joins = _junction_cuts(structure, phantom)
    branches = _join_branches(deck, structure, joins)
    crossings = _plane_crossings(deck)
    crossing_nodes = frozenset(_crossing_nodes(deck))
    # (tag, node) -> (piece, which end, +1 or -1: whether the card runs along
    # the piece or, on a chained one only, against it)
    piece_of_node: dict[tuple[int, int], tuple[int, str, int]] = {}
    # (tag, node) -> (piece, metres along it), for an addressed node STRICTLY
    # inside a piece.  Only the delta-gap spelling leaves one there; under the
    # node-gap spelling the cut has already turned every one into a piece end.
    inside_piece: dict[tuple[int, int], tuple[int, float]] = {}
    # A repeated tag (momwire#1695): its addresses are the FIRST wire's, as the
    # licensed NEC-5 counts them, so only that wire takes the tag's cuts and
    # its (tag, node) entries; a later wire carrying the tag is meshed plain.
    owned: set[int] = set()
    # piece index -> the index of the wire it was cut from, and which wires
    # own their tag, for `_chain_collinear`
    piece_wire: list[int] = []
    owners: set[int] = set()

    for wire_index, (wire, points) in enumerate(
        zip(structure.wires, structure.points, strict=True)
    ):
        last = wire.segment_count
        owner = wire.tag not in owned
        owned.add(wire.tag)
        if owner:
            owners.add(wire_index)
        if wire.tag in phantom:
            # No piece, so no junction end, no radius, no arclength and no
            # unknown — but one `element_of` entry per element, because the
            # printout still has a row for each (see the docstring).
            mesh.element_of += [(_NO_PIECE, k) for k in range(last)]
            continue
        addressed_inside = sorted(
            k for k in (addressed.get(wire.tag, ()) if owner else ()) if 0 < k < last
        )
        bounds = [0, *addressed_inside, last] if cut else [0, last]
        wire_joins = joins.get(wire_index, ())
        if wire_joins:
            bounds = sorted({*bounds, *wire_joins})
        # junction cut -> the piece ending there, for `branches`' "end"
        ending_at: dict[int, int] = {}
        lower_half = _NO_PIECE
        runs = _wire_runs(points, bounds, crossings.get(wire.tag))
        # A wire closed on itself, cut: its last and first runs become one
        # piece through the closure (`_closure_runs`). The node-gap spelling
        # only: there every addressed node is a run end, so none falls in the
        # joined run's wrapped part, which `inside_piece` cannot index.
        rerooted = (
            cut
            and len(runs) > 1
            and owner
            and crossings.get(wire.tag) is None
            and _closes_on_itself(structure, wire_index, addressed.get(wire.tag, ()))
        )
        if rerooted:
            runs = _closure_runs(runs, last)
        wire_elements = len(mesh.element_of)
        for a, b, start, end, cut_start, cut_end in runs:
            # A rerooted piece runs past node `last` (= node 0) to node b - last.
            node_b = b - last if b > last else b
            index = len(mesh.pieces)
            piece_wire.append(wire_index)
            mesh.pieces.append(
                _Piece(
                    tag=wire.tag,
                    first_node=a,
                    last_node=b,
                    # A bent wire's run is its nodes (momwire#1669); it is
                    # never split at the plane, so `start`/`end` are nodes too.
                    points=np.array(
                        (
                            np.concatenate(
                                [points[a : last + 1], points[1 : node_b + 1]]
                            )
                            if b > last
                            else points[a : b + 1]
                        )
                        if wire.path
                        else [start, end],
                        dtype=float,
                    ),
                    radius=wire.radius,
                    cut_start=cut_start,
                    cut_end=cut_end,
                )
            )
            # A node that is both one piece's END and the next piece's START
            # is recorded as the start, because that is the end whose sigma is
            # +1 — see `_Site.sign`.  Writing "start" unconditionally and
            # "end" only where nothing claimed the node yet is what makes the
            # later piece win at a cut.  The end at a z = 0 cut is no deck
            # node, so it claims nothing.
            if owner and not cut_start:
                piece_of_node[(wire.tag, a)] = (index, "start", 1)
            if owner and not cut_end:
                piece_of_node.setdefault((wire.tag, node_b), (index, "end", 1))
                ending_at[node_b] = index
            for k in addressed_inside:
                if a < k < b:
                    piece = mesh.pieces[index]
                    inside_piece[(wire.tag, k)] = (
                        index,
                        piece.arclength_at(k)
                        if piece.bent
                        else float(
                            norm3(np.asarray(points[k], dtype=float) - piece.points[0])
                        ),
                    )
            if cut_end:
                lower_half = index
                continue
            if cut_start:
                split = _split_element(mesh, points, lower_half, index)
                mesh.split_elements[len(mesh.element_of)] = split
                mesh.element_of.append((split.centre_piece, 0))
                continue
            for element in range(b - a):
                mesh.element_of.append((index, element))
        if rerooted:
            # Appended in run order, which starts at deck element b0 (the
            # first run's end) and wraps; rotated back to deck order.
            seg = mesh.element_of[wire_elements:]
            lead = last - (runs[-1][1] - last)
            mesh.element_of[wire_elements:] = seg[lead:] + seg[:lead]
        if owner:
            for k in wire_joins:
                if branches.get((wire.tag, k), "end") == "end" and k in ending_at:
                    piece_of_node[(wire.tag, k)] = (ending_at[k], "end", 1)

    if cut:
        _chain_collinear(
            deck,
            structure,
            mesh,
            piece_wire,
            owners,
            addressed,
            crossings,
            crossing_nodes,
            piece_of_node,
            inside_piece,
        )

    # -- junctions: fused node key -> the piece ends that meet there --------
    #
    # A node with ONE end is left out on purpose: momwire reads a lone wire end
    # off the geometry as free, or — when it stands in the plane — as a ground
    # contact (`_wire_endpoint_status`, momwire#151).  Declaring it as a
    # one-member junction would pin its current to zero and disconnect the
    # base-fed verticals from their own image.
    ends_at: dict[tuple[int, int, int], list[tuple[int, str]]] = {}
    for index, piece in enumerate(mesh.pieces):
        for which, point in (("start", piece.points[0]), ("end", piece.points[-1])):
            ends_at.setdefault(_node_key(point), []).append((index, which))
    for key in sorted(ends_at):
        if len(ends_at[key]) >= 2:
            mesh.junctions.append(sorted(ends_at[key], key=_canonical_end))

    # -- one site per addressed node ---------------------------------------
    for tag, nodes in sorted(addressed.items()):
        for node in sorted(nodes):
            site = _site_for(
                structure,
                mesh,
                piece_of_node,
                inside_piece,
                tag,
                node,
                node_gaps=cut,
                phantom=phantom,
                crossing_nodes=crossing_nodes,
                crossing_spelling=_crossing_spelling(solver_class),
            )
            site.index = len(mesh.sites)
            mesh.sites.append(site)
    _assign_columns(mesh)
    return mesh


def _closes_on_itself(structure: Structure, index: int, addressed) -> bool:
    """Whether wire ``index`` closes on itself (a full-circle ``GA``): its two
    ends are one node, no other wire and no ground image meets there (degree
    2), and no card addresses it (a port at the closure is a gap there)."""
    wire = structure.wires[index]
    keys = structure.keys[index]
    last = wire.segment_count
    return (
        wire.path
        and keys[0] == keys[-1]
        and structure.degree[keys[0]] == 2
        and 0 not in addressed
        and last not in addressed
    )


def _closure_runs(runs, last: int):
    """A closed wire's runs with the last and first joined through the
    closure: ``(a_last, b_first + last, ...)``, node ``last + j`` being deck
    node ``j``; the other runs unchanged, the joined run last.

    Why (momwire#2497 follow-up). Node 0 of a closed wire is where its card
    starts, not a feature of the wire. Left as two piece ends, it is a
    junction: bs2's expansion is C0 there, its charge free to jump. Next to a
    node gap that extra freedom adds gap capacitance that does not vanish with
    the mesh: a loop fed at node 1 read +0.34 omega eps0 a above the same loop
    fed at an interior node (h/a 3 to 0.1, every mesh, with the exact kernel
    on the near pairs), where the licensed NEC-5 (black box) reads both alike.
    Joined, the closure is an interior knot like every other node of the
    card, and the loop's answer no longer depends on where its card starts.
    The same C0 split at a joint of two collinear cards is joined by
    :func:`_chain_collinear` (momwire#2507)."""
    a, _b, start, _e, _cs, _ce = runs[-1]
    _a, b, _s, end, _cs2, _ce2 = runs[0]
    return [*runs[1:-1], (a, b + last, start, end, False, False)]


# `_chain_collinear`'s straightness test: the sine of the angle between the
# two cards' directions. EZNEC and 4nec2 write coordinates to six or seven
# figures, so a split written from one straight line can lean by ~1e-7 rad;
# a bend anyone draws on purpose is many decades above.
_CHAIN_SINE = 1e-6


_OTHER_END = {"start": "end", "end": "start"}


def _chain_link(
    deck: Nec5Deck,
    structure: Structure,
    mesh: _Mesh,
    piece_wire: list[int],
    owners: set[int],
    addressed: dict[int, set[int]],
    crossings: dict[int, _PlaneCrossing],
    crossing_nodes: frozenset,
    one: tuple[int, str],
    two: tuple[int, str],
) -> bool:
    """Whether the piece ends ``one`` and ``two``, each ``(piece, "start" |
    "end")``, which meet at one fused node, chain (:func:`_chain_collinear`)."""
    (p, p_end), (q, q_end) = one, two
    first, second = mesh.pieces[p], mesh.pieces[q]
    wa, wb = piece_wire[p], piece_wire[q]
    if wa == wb or wa not in owners or wb not in owners:
        return False
    a, b = structure.wires[wa], structure.wires[wb]
    if a.tag == b.tag or a.path or b.path:
        return False
    if crossings.get(a.tag) is not None or crossings.get(b.tag) is not None:
        return False
    if first.bent or second.bent or first.edge_counts or second.edge_counts:
        return False
    if first.cut_start or first.cut_end or second.cut_start or second.cut_end:
        return False
    # the joint is an end of each card, not a cut inside one, and no card
    # names it
    for piece, wire, which in ((first, a, p_end), (second, b, q_end)):
        node, end = (
            (piece.first_node, 0)
            if which == "start"
            else (piece.last_node, wire.segment_count)
        )
        if node != end or end in addressed.get(wire.tag, ()):
            return False
    if a.radius != b.radius:
        return False
    if deck.wire_conductivity.get(a.tag) != deck.wire_conductivity.get(b.tag):
        return False
    if deck.wire_distributed_rlc.get(a.tag) != deck.wire_distributed_rlc.get(b.tag):
        return False
    # the line through the joint: far end of `one`, joint, far end of `two`
    from_, joint = first.points[0], first.points[-1]
    if p_end == "start":
        from_, joint = joint, from_
    near, to = second.points[0], second.points[-1]
    if q_end == "end":
        near, to = to, near
    # neither piece touches a crossing junction: a card the seam splits at
    # z = 0 keeps its runs either side of the cut unjoined, and the hand-split
    # deck has to stay that deck's twin (momwire#1281)
    if crossing_nodes and any(
        _node_key(point) in crossing_nodes for point in (from_, joint, to)
    ):
        return False
    if (
        deck.ground is not None
        and not isinstance(deck.ground, Nec5FreeSpace)
        and abs(float(joint[2])) <= _NODE_EPS
    ):
        return False
    # scalar arithmetic, the executable's own (`_nec5_seam_core.cpp`)
    ax, ay, az = (float(v) for v in joint - from_)
    bx, by, bz = (float(v) for v in to - near)
    la = math.sqrt((ax * ax + ay * ay) + az * az)
    lb = math.sqrt((bx * bx + by * by) + bz * bz)
    if not (la > 0.0 and lb > 0.0):
        return False
    ax, ay, az = ax / la, ay / la, az / la
    bx, by, bz = bx / lb, by / lb, bz / lb
    cx, cy, cz = ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx
    dot = (ax * bx + ay * by) + az * bz
    return dot > 0.0 and math.sqrt((cx * cx + cy * cy) + cz * cz) <= _CHAIN_SINE


def _chain_runs(
    links: dict[tuple[int, str], tuple[int, str]], n_pieces: int
) -> dict[int, list[tuple[int, bool]]]:
    """The chains ``links`` makes, keyed by their first piece: each a list of
    ``(piece, reversed)`` in the order the chain runs, ``reversed`` when it
    runs from the piece's end to its start.

    A chain runs the way its LOWEST-numbered piece does. So a chain of cards
    all drawn one way runs their way with nothing reversed, which is the
    chain momwire#2507 made of them, number for number."""

    def follow(piece: int, backwards: bool) -> list[tuple[int, bool]]:
        """From ``piece``, leaving by its start if ``backwards``: each piece
        met and whether the walk crosses it from its end to its start."""
        met, leave = [(piece, backwards)], "start" if backwards else "end"
        while (piece, leave) in links:
            piece, enter = links[(piece, leave)]
            if any(piece == seen for seen, _ in met):  # pragma: no cover
                break  # straight joints cannot close a ring
            met.append((piece, enter == "end"))
            leave = _OTHER_END[enter]
        return met

    chains: dict[int, list[tuple[int, bool]]] = {}
    placed: set[int] = set()
    for index in range(n_pieces):
        if index in placed:
            continue
        # the walk back to the chain's first piece, turned round
        back = [(p, not reverse) for p, reverse in follow(index, True)]
        chain = back[:0:-1] + follow(index, False)
        placed.update(p for p, _ in chain)
        if len(chain) > 1:
            chains[chain[0][0]] = chain
    return chains


def _chain_collinear(
    deck: Nec5Deck,
    structure: Structure,
    mesh: _Mesh,
    piece_wire: list[int],
    owners: set[int],
    addressed: dict[int, set[int]],
    crossings: dict[int, _PlaneCrossing],
    crossing_nodes: frozenset,
    piece_of_node: dict[tuple[int, int], tuple[int, str, int]],
    inside_piece: dict[tuple[int, int], tuple[int, float]],
) -> None:
    """Join, in place, the pieces of cards that continue one straight line
    through a joint into one piece (momwire#2507; Steve, 2026-12-30).

    The condition, every part of it required, at a fused node where an end of
    card ``a`` meets an end of card ``b`` (either end of each, momwire#2535):

    - exactly those two element ends meet there (:attr:`Structure.degree`
      2, so no third wire, no ground image, no phantom), and the two pieces
      meeting there are the two cards' own;
    - both are straight ``GW`` cards (no ``GA`` / ``GH``), neither crosses
      z = 0 or has an end on a crossing node (a hand-split crossing card
      stays the twin of the seam's own split, momwire#1281), and the joint
      is not in a ground plane;
    - the line goes straight on through the joint: the unit directions into
      it along ``a`` and out of it along ``b`` have a positive dot product
      and a cross product at most :data:`_CHAIN_SINE`;
    - the same radius, bit for bit, and the same ``LD 5`` conductivity and
      ``LD 2`` / ``LD 3`` per-metre loading (one radius and one loading per
      solver wire);
    - no source, load, ``TL`` or ``NT`` end names the node through either
      card (a port there is a gap, momwire#2407's case, and stays one);
    - distinct tags, each wire its tag's owner (momwire#1695).

    Called on the node-gap spelling only (``_CUT_SPELLING``): there every
    addressed node is already a run end, so a chained run never holds one
    (``inside_piece`` has no entry on one), and the delta-gap bases (razor2p,
    sg) keep every joint as before.

    The chain is one polyline whose edges are the cards' runs, each with its
    own element count, so every knot sits where it sat and the joint becomes
    an interior knot, C1 across it. Element numbering is the deck's: each
    deck element maps to the chained piece at its run's offset, and the
    pieces after a chain move down by the pieces it absorbed.

    A chain has one direction and its cards may have two (momwire#2535). A
    run against its card (:func:`_chain_runs`) carries the card's points and
    elements last to first, and two things keep the deck's convention, each
    card's quantities along its own end 1 -> end 2:

    - the element current, minus the piece's (:attr:`_Mesh.reversed_elements`);
    - the port sign, which stays the card's when the card's start becomes a
      piece end (the -1 in ``piece_of_node``, :func:`_site_for`).

    The two halves of one card cut at a port can sit in two chains that run
    opposite ways, so the direction is a run's and not a card's.
    """
    pieces = mesh.pieces
    ends: dict[tuple[int, int, int], list[tuple[int, str]]] = {}
    for index, piece in enumerate(pieces):
        ends.setdefault(_node_key(piece.points[0]), []).append((index, "start"))
        ends.setdefault(_node_key(piece.points[-1]), []).append((index, "end"))
    links: dict[tuple[int, str], tuple[int, str]] = {}
    for key, members in ends.items():
        if len(members) != 2 or structure.degree.get(key) != 2:
            continue
        one, two = members
        if _chain_link(
            deck,
            structure,
            mesh,
            piece_wire,
            owners,
            addressed,
            crossings,
            crossing_nodes,
            one,
            two,
        ):
            links[one] = two
            links[two] = one
    if not links:
        return
    chains = _chain_runs(links, len(pieces))
    heads = {k: head for head, chain in chains.items() for k, _ in chain}
    # old piece -> (new piece, element offset, whether it is reversed there)
    where: dict[int, tuple[int, int, bool]] = {}
    joined: list[_Piece] = []
    for index in range(len(pieces)):
        if heads.get(index, index) != index:
            continue  # placed with its chain's first piece
        new = len(joined)
        if index not in chains:
            where[index] = (new, 0, False)
            joined.append(pieces[index])
            continue
        chain = chains[index]
        offset = 0
        points = []
        for k, reverse in chain:
            member = pieces[k]
            where[k] = (new, offset, reverse)
            offset += member.n_elements
            run = member.points[::-1] if reverse else member.points
            points += [run[-1]] if points else [run[0], run[-1]]
        head, tail = pieces[chain[0][0]], pieces[chain[-1][0]]
        joined.append(
            _Piece(
                tag=head.tag,
                first_node=head.last_node if chain[0][1] else head.first_node,
                last_node=tail.first_node if chain[-1][1] else tail.last_node,
                points=np.array(points, dtype=float),
                radius=head.radius,
                edge_counts=tuple(pieces[k].n_elements for k, _ in chain),
                tags=tuple(pieces[k].tag for k, _ in chain),
            )
        )
    for index, (pi, e) in enumerate(mesh.element_of):
        if pi == _NO_PIECE:
            continue
        new, offset, reverse = where[pi]
        if reverse:
            mesh.reversed_elements.add(index)
            e = pieces[pi].n_elements - 1 - e
        mesh.element_of[index] = (new, offset + e)
    mesh.pieces[:] = joined
    for at, (pi, which, sense) in list(piece_of_node.items()):
        if (pi, which) in links:
            del piece_of_node[at]  # inside a chain now, and no card names it
        elif where[pi][2]:
            piece_of_node[at] = (where[pi][0], _OTHER_END[which], -sense)
        else:
            piece_of_node[at] = (where[pi][0], which, sense)
    for at, (pi, s) in list(inside_piece.items()):
        inside_piece[at] = (where[pi][0], s)
    for k, split in list(mesh.split_elements.items()):
        mesh.split_elements[k] = _SplitElement(
            lower=where[split.lower][0],
            upper=where[split.upper][0],
            centre_piece=where[split.centre_piece][0],
            centre_s=split.centre_s,
        )


def _wire_runs(points, bounds: list[int], crossing: _PlaneCrossing | None):
    """One card's pieces as ``(first node, last node, start point, end point,
    cut_start, cut_end)``, in the card's own end-1 -> end-2 order.

    ``bounds`` are the deck nodes the card is already cut at.  A crossing ON a
    node adds that node to them and moves its point onto the plane (it was
    within the solver's tolerance of it).  A crossing INSIDE segment ``j``
    adds nodes ``j`` and ``j + 1`` and two one-element halves between them,
    meeting at the crossing — each half is a uniform run of its own because a
    piece is, so the runs either side end at the cut segment's old nodes and
    every deck node keeps its point (module docstring, "One card through the
    plane").
    """
    if crossing is None:
        return [
            (a, b, points[a], points[b], False, False)
            for a, b in zip(bounds[:-1], bounds[1:], strict=True)
        ]
    x = crossing.point
    if crossing.node is not None:
        k = crossing.node
        cut = sorted({*bounds, k})
        return [
            (a, b, x if a == k else points[a], x if b == k else points[b], False, False)
            for a, b in zip(cut[:-1], cut[1:], strict=True)
        ]
    j = crossing.segment
    below = sorted({n for n in bounds if n <= j} | {j})
    above = sorted({n for n in bounds if n > j} | {j + 1})
    return [
        *(
            (a, b, points[a], points[b], False, False)
            for a, b in zip(below[:-1], below[1:], strict=True)
        ),
        (j, j + 1, points[j], x, False, True),
        (j, j + 1, x, points[j + 1], True, False),
        *(
            (a, b, points[a], points[b], False, False)
            for a, b in zip(above[:-1], above[1:], strict=True)
        ),
    ]


def _split_notes(deck: Nec5Deck) -> tuple[str, ...]:
    """The printout's one line per card split at z = 0 (momwire#1281), in the
    deck's own tag and segment numbering, which is the numbering every table
    under it keeps."""

    def segments(a: int, b: int) -> str:
        return f"SEGMENT {a}" if a == b else f"SEGMENTS {a}-{b}"

    notes = []
    crossings = _plane_crossings(deck)
    for wire in deck.wires:
        crossing = crossings.get(wire.tag)
        if crossing is None:
            continue
        n = wire.segment_count
        first, second = ("BELOW", "ABOVE") if wire.end1[2] < 0.0 else ("ABOVE", "BELOW")
        if crossing.node is not None:
            k = crossing.node
            notes.append(
                f"   WIRE {wire.tag} CROSSES Z = 0 AT NODE {k}: SPLIT THERE INTO "
                f"{segments(1, k)} {first} AND {segments(k + 1, n)} {second} "
                f"(momwire#1281)."
            )
            continue
        s = crossing.segment + 1
        points = node_points(wire)
        centre_z = 0.5 * (points[s - 1][2] + points[s][2])
        notes.append(
            f"   WIRE {wire.tag} CROSSES Z = 0 INSIDE SEGMENT {s}: SPLIT THERE INTO "
            f"{segments(1, s)} {first} AND {segments(s, n)} {second}, SEGMENT {s} "
            f"SOLVED AS TWO AND PRINTED AT ITS CENTRE, "
            f"{'BELOW' if centre_z < 0.0 else 'ABOVE'} (momwire#1281)."
        )
    return tuple(notes)


def _split_element(mesh: _Mesh, points, lower: int, upper: int) -> _SplitElement:
    """The read-back of the deck element whose two halves are pieces ``lower``
    and ``upper``: the half holding the element's old centre is where its
    charge is read, and on the half it lands in rather than the nearer node,
    because the centre is where the printout says the row is."""
    first = mesh.pieces[lower]
    a = np.asarray(points[first.first_node], dtype=float)
    b = np.asarray(points[first.last_node], dtype=float)
    centre = 0.5 * (a + b)
    s = float(norm3(centre - first.points[0]))
    if s <= first.length:
        return _SplitElement(lower, upper, lower, s)
    second = mesh.pieces[upper]
    return _SplitElement(lower, upper, upper, float(norm3(centre - second.points[0])))


def _canonical_end(end: tuple[int, str]) -> tuple[int, int]:
    """momwire's own order for the ends of one junction — wire, then start.

    ``momwire._junction_rule.canonical_groups`` is the owner of this rule and
    documents what rides on it: a junction's FIRST end is the one detection
    would have found first, and :meth:`RazorSolver._junction_wings` calls that
    end "side A" — the branch +1 A of the junction's through current flows
    IN along.  :func:`_assign_columns` needs that to sign a delta gap driven
    at the junction, so the seam sorts by momwire's key rather than by the
    tuple's own order, in which ``"end"`` sorts before ``"start"``.

    The two orders differ only where ONE piece brings both of its ends to one
    node — a wire closed into a loop — which no capture writes.  Sorting the
    momwire way regardless is free: a declared spec goes through
    ``canonical_groups`` on the way in, so the solver reorders anything else
    to this anyway, and agreeing by construction beats agreeing by accident.
    """
    return (end[0], 0 if end[1] == "start" else 1)


def _assign_columns(mesh: _Mesh) -> None:
    """Give every site a solver port and the sign that reaches it.

    One site is one port, except where two addresses name the two sides of
    one cut — ``2,3`` and ``3,-1`` at a two-wire node, which is config C of
    the W7EL triple.  momwire allows ONE series gap per two-wire junction and
    is right to: there the second gap is not a second cut, it is the far
    side of the first, carrying the same current with the EMFs in series.  So
    the second address shares the first's column and takes the opposite
    weight, and the two-port those two addresses present is the rank-1 one
    the physics has (0017 prints both sides with the same current, 7.7427E-01
    − 4.9839E-01j, and voltages in the 2:1 ratio of their two admittances —
    which is series, and is what makes C 195.34 − j57.458 where A and B are
    114.47 + j21.096).  At K >= 3 nothing is shared: each address cuts its
    own member off the node, so it is its own port with its own sigma — the
    module docstring's "One cut, two addresses" has NEC-5's numbers for it.

    The weight follows from KCL and nothing else.  ``sign`` is momwire's
    sigma: the current from the node into the named wire is the current along
    that wire's own direction, times ``sign``.  At a two-wire node the two
    outflows sum to zero, so the far side's momwire current is minus the
    declared side's — which is the ``-sign`` below, and which comes out as
    two EQUAL deck-convention currents whenever the two wires run through the
    node (the 0017 case) and two opposite ones when they meet head to head.

    A delta gap driven AT that junction — the same two addresses under a basis
    without node gaps — shares its column the same way and for the same
    reason, but reads its weight off the junction instead of off the order the
    addresses arrived in.  There is one through-current unknown at the node
    and momwire orients it once: ``+1 A`` flows IN along the junction's first
    end and OUT along the other (:meth:`RazorSolver._junction_wings`, "side
    A"), whoever names it.  So the deck's ``+1`` is ``-sign`` on side A and
    ``+sign`` on side B — the same two numbers the node spelling reaches,
    since ``sign`` is ``+1`` at a ``start`` and ``-1`` at an ``end`` — and
    which end is side A is :func:`_canonical_end`, not arrival order.  A
    ground CONTACT gap is exempt and shares nothing: momwire gives each end
    standing at a grounded point a tent of its own (:attr:`_Site.contact`).
    """
    junction_of = {
        member: index
        for index, members in enumerate(mesh.junctions)
        for member in members
    }
    declared: dict[int, _Site] = {}
    for site in mesh.sites:
        if site.spelling == "virtual":
            # No momwire port, so no column and no weight: the defaults ARE
            # the answer here (:class:`_Site`, "A NEGATIVE column").  It joins
            # neither `feeds` nor `gaps`, which is what keeps it out of
            # `_solver_for`'s two port lists and out of `n_columns`.
            continue
        junction = None if site.contact else junction_of.get((site.piece, site.end))
        # Only a K = 2 node has a far side to share.  At K >= 3 each address
        # cuts its OWN member off the node — NEC-5 puts an object in the
        # branch of the wire its card names (momwire#1300) — so a second
        # address there is a second port and opens its own column below,
        # weighted by its own sigma exactly as a first address is.
        shared = junction is not None and len(mesh.junctions[junction]) == 2
        first = declared.get(junction) if shared else None

        # The weight, decided once and in one place.
        if site.spelling == "node":
            # momwire's sigma at the end that named the cut — and the far side
            # of a cut already declared is minus it, by KCL.
            site.weight = site.sign if first is None else -site.sign
        elif junction is None:
            # A ground contact, or a delta gap at a node this wire alone
            # passes through: its own knot, driven in its own direction.
            site.weight = site.sign
        else:
            # A delta gap ON a junction, whose single through-current unknown
            # momwire orients once regardless of who names it.
            side_a = mesh.junctions[junction][0] == (site.piece, site.end)
            site.weight = -site.sign if side_a else site.sign

        # The column, likewise: a second address at a two-wire junction
        # shares the first's, and everything else opens its own.
        if first is not None:
            site.column = first.column
            continue
        if shared:
            declared[junction] = site
        ports = mesh.feeds if site.spelling == "gap" else mesh.gaps
        site.column = len(ports)
        ports.append(site)
    # momwire orders its ports [gap feeds..., junction ports..., node gaps...]
    # and this seam declares no junction ports, so a node gap's column is its
    # place in that list offset by the feeds.  Applied here rather than at the
    # readout because a port index that is wrong is a printout addressed to
    # the wrong wire and nothing red anywhere.
    for site in mesh.sites:
        if site.spelling == "node":
            site.column += len(mesh.feeds)


def _transform(mesh: _Mesh) -> np.ndarray:
    """``T``: solver ports on one side, deck ports on the other.

    ``V_solver = T . V_deck`` for the drives and ``I_deck = T^T . I_solver``
    for the readouts — one matrix for both, which is what keeps the composed
    admittance ``T^T Y T`` symmetric and the power identical on the two
    sides.  It is a signed selection matrix: one nonzero per site, and one
    column per site rather than per port, because a shared cut has two sites
    on one port.

    A site with a NEGATIVE column contributes nothing — it is a circuit node
    on a wire that never became geometry, so the antenna's admittance at it is
    ZERO rather than small (momwire#1139).  Skipping it is not the same as
    letting the ``-1`` index through: that would write the weight into the
    LAST port's row and hand the phantom another wire's admittance.
    """
    t = np.zeros((mesh.n_columns, len(mesh.sites)))
    for site in mesh.sites:
        if site.column < 0:
            continue
        t[site.column, site.index] = site.weight
    return t


def _interior_site(
    structure: Structure,
    mesh: _Mesh,
    inside: tuple[int, float],
    tag: int,
    node: int,
) -> _Site:
    """A series EMF at a node INSIDE a piece, as a delta gap on that piece.

    Reached only under the delta-gap spelling, because the node-gap spelling
    cut the wire here and left no node inside a piece to reach
    (:func:`build_mesh`, "Two ways to spell one series EMF").

    The sign is ``+1`` and there is no case to pick between: the deck's port
    current is the one flowing along the favored wire's own end-1 → end-2
    direction, momwire's delta gap drives the knot's tent in the direction of
    increasing arc length, and on an uncut ``GW`` those are the same
    direction.  That is the same ``+1`` the node-gap spelling reaches by
    another route — its cut hands the address to the LATER piece's ``start``,
    whose sigma is ``+1`` — so the two spellings agree on the sign as well as
    on the source.

    The node must be one this wire alone passes through.  Its degree counts
    ELEMENT ends (:meth:`Structure.unknown_count`), so an untouched interior
    node has exactly two.  Another wire's node landing there is a junction
    cut (:func:`_junction_cuts`, momwire#2093) and never reaches here; what
    can is overlapping metal, which a delta gap on one wire's knot would
    leave unconnected, so it refuses.
    """
    piece_index, arclength = inside
    point = structure.points[structure.index_of(tag)][node]
    degree = structure.degree[_node_key(point)]
    if degree != 2:
        raise ServeRefusal(
            f"{tag},{Nec5Node(tag, node).written} addresses a node INSIDE "
            f"wire {tag} where {degree - 2} more element ends meet; this "
            f"basis spells a series EMF as a delta gap, which drives one "
            f"wire's own knot and would leave the others unconnected"
        )
    return _Site(
        at=Nec5Node(tag=tag, node=node),
        spelling="gap",
        piece=piece_index,
        end="interior",
        sign=1.0,
        arclength=arclength,
    )


def _crossing_spelling(solver_class: type) -> str:
    """How a series EMF ON a crossing junction's node reaches ``solver_class``.

    The node is one through-current path between the rising wire and the
    buried one, and the source has to drive that path rather than either
    member's end alone — NEC-5 answers ``1,-1`` and ``6,-1`` on Dan AC6LA's
    deck with the same 70.787 − j0.696 Ω (momwire#1282).  Which port is that
    path depends on how the basis represents the node:

    * ``RazorSolver`` carries ONE tent across the crossing node, so a delta
      gap on the knot already is the through-current: both spellings answer
      bit for bit alike;
    * the B-spline and sinusoidal-Galerkin families leave the members' end
      bases independent at a crossing node (continuity emerges from the
      crossing fill, ``_crossing_fill``), so a gap at one member's end is a
      source between the node and THAT member only — the two spellings
      measured 0.25 + 0.54j Ω apart on bspline and 0.25 + 0.46j Ω on SG.  Their port is the node gap, and
      each solver imposes the junction's continuity while one is declared
      there, which is what makes the two spellings one port;
    * a family with neither (the point-matched sinusoidal one) gets the gap,
      which :func:`_check_basis_can_host` refuses by name.

    Asked of the capability ROW, not of the class (momwire#1336): "carries
    one tent across a junction node" is exactly what a False
    ``junction_ports`` cell says — razor's own refusal for it reads "a
    junction basis is already a through-current unknown" — so the node port
    is the spelling only where a family has BOTH a node port and junction
    ports, and a future family is answered by its row instead of by an
    ``issubclass`` nobody remembered to extend.
    """
    caps = solver_class.capabilities
    return "node" if caps.node_gaps and caps.junction_ports else "gap"


def _crossing_site(
    mesh: _Mesh,
    piece_index: int,
    which: str,
    tag: int,
    node: int,
    *,
    spelling: str,
) -> _Site:
    """A series EMF on a crossing junction's node (momwire#1282).

    Served for the junction the crossing serve was built around: ONE wire
    rising from the node and ONE buried wire ending on it.  The address names
    the node through either member, and the two addresses are the two sides of
    one port — :func:`_assign_columns` gives the second the first's column
    with the weight KCL fixes, exactly as at any other two-wire junction.

    Under ONE rising wire with K - 1 >= 2 buried wires ending on the node
    (momwire#1569) it is the node port on the named wire: the source a deck
    writes one segment up the rising wire converges onto it under refinement,
    on bspline and razor alike. More than one rising wire is refused by name.
    """
    at = Nec5Node(tag=tag, node=node)
    members = next(group for group in mesh.junctions if (piece_index, which) in group)

    def _side(member: tuple[int, str]) -> str:
        points = mesh.pieces[member[0]].points
        tol = _ground_spec.ground_touch_tol(points)
        if float(points[:, 2].max()) > tol:
            return "above"
        if float(points[:, 2].min()) < -tol:
            return "below"
        return "in-plane"

    sides = sorted(_side(m) for m in members)
    if not (
        sides.count("above") == 1 and sides.count("in-plane") == 0 and len(sides) >= 2
    ):
        if "above" in sides and "below" in sides:
            raise ServeRefusal(
                _REFUSE_CROSSING_FAN.format(
                    at=f"{tag},{at.written}",
                    count=len(members),
                    others=len(members) - 1,
                    above=sides.count("above"),
                    below=sides.count("below"),
                )
            )
        raise ServeRefusal(
            f"{tag},{at.written} addresses a node where several wires meet IN "
            f"the ground plane; a series source at a grounded junction is not "
            f"served at this seam"
        )
    return _Site(
        at=at,
        # at three or more members an arclength cannot name the branch the
        # source is in, so it is the node port on the named (rising) wire
        spelling="node" if len(members) >= 3 else spelling,
        piece=piece_index,
        end=which,
        sign=1.0 if which == "start" else -1.0,
        arclength=0.0 if which == "start" else mesh.pieces[piece_index].length,
        crossing=True,
    )


def _site_for(
    structure: Structure,
    mesh: _Mesh,
    piece_of_node: dict[tuple[int, int], tuple[int, str, int]],
    inside_piece: dict[tuple[int, int], tuple[int, float]],
    tag: int,
    node: int,
    *,
    node_gaps: bool,
    phantom: frozenset[int] = frozenset(),
    crossing_nodes: frozenset[tuple[int, int, int]] = frozenset(),
    crossing_spelling: str = "gap",
) -> _Site:
    """Which momwire port a ``(favored tag, node)`` address becomes.

    A node in the ground plane that a buried wire ENDS on
    (``crossing_nodes``, :func:`_crossing_nodes`) is a crossing junction
    rather than a grounded one, and :func:`_crossing_site` answers it in the
    spelling ``crossing_spelling`` names (momwire#1282).

    A node on a PHANTOM wire becomes none of them (momwire#1139).  It is a
    circuit node EZNEC spelled as a segment address, so it is a deck port
    with a load, a drive and its rows in the port tables, and no momwire port
    underneath: the antenna's admittance at it is zero because the antenna is
    not there.  Every geometric refusal below is skipped with it, and that is
    the point rather than a leak — a card landing on a free END of a phantom
    is the idiom's datum pin, not an address with no current path.

    The sign is the CARD's, not the piece's (momwire#2535). With ``sense`` -1
    the card runs against its chained piece, so its end 1 stands at a piece
    end. A node gap's port current is the outflow from the node into the
    named wire: along the card at its start and against it at its end,
    whichever way the piece runs, so the sign is ``sense`` times the piece
    end's sigma. A contact gap's port current runs along the piece, so its
    sign is ``sense``. The EMF takes the same sign (:func:`_transform`).
    """
    if tag in phantom:
        return _Site(
            at=Nec5Node(tag=tag, node=node),
            spelling="virtual",
            piece=_NO_PIECE,
            end="none",
            sign=0.0,
        )
    inside = inside_piece.get((tag, node))
    if inside is not None:
        return _interior_site(structure, mesh, inside, tag, node)
    where = piece_of_node.get((tag, node))
    if where is None:  # pragma: no cover - the parser bounds-checks the node
        raise ServeRefusal(f"no wire piece carries node {node} of tag {tag}")
    piece_index, which, sense = where
    piece = mesh.pieces[piece_index]
    point = piece.points[0 if which == "start" else -1]
    key = _node_key(point)
    # A crossing junction is asked of the MESH, before the card-level degree:
    # where a card is split ON a node (momwire#1281) that node is interior to
    # the card, so `structure.degree` counts two element ends and no image and
    # would read it as a lone end in the plane - a ground contact, a silent
    # wrong feed - and a node within the tolerance of z = 0 has moved onto the
    # plane, so its key is not even in that table.  Nor does it depend on the
    # GE card: the soil under a crossing node is the GN card's.
    if key in crossing_nodes and any(
        (piece_index, which) in group for group in mesh.junctions
    ):
        return _crossing_site(
            mesh, piece_index, which, tag, node, spelling=crossing_spelling
        )
    grounded = structure.ground_plane and abs(point[2]) <= _NODE_EPS
    meeting = structure.degree[key] - (1 if grounded else 0)

    if meeting >= 2:
        if grounded:
            raise ServeRefusal(
                f"{tag},{Nec5Node(tag, node).written} addresses a node where "
                f"several wires meet IN the ground plane; a series source at a "
                f"grounded junction is not served at this seam"
            )
        return _Site(
            at=Nec5Node(tag=tag, node=node),
            # A K = 2 node is a through-current path, and a basis without node
            # gaps drives it as a delta gap on the junction's own through-
            # current unknown — the same port the interior case reaches, and
            # measured to be the same port: a 12 m dipole at 30 MHz split into
            # two 6-element pieces and driven at the joint answers the uncut
            # 12-element wire driven at its middle knot to the last ulp (2e-16
            # in the impedance, 7e-16 across all thirteen knot currents), and
            # the two ways to NAME the joint answer each other bit for bit.
            # K >= 3 stays a node gap: momwire refuses a delta gap
            # there ("a delta-gap voltage there is ambiguous — it would have
            # to name which pair of branches it drives"), and so it must.
            spelling="node" if node_gaps or meeting >= 3 else "gap",
            piece=piece_index,
            end=which,
            sign=float(sense if which == "start" else -sense),
            arclength=0.0 if which == "start" else piece.length,
        )
    # momwire#2222: a BURIED wire's lone end in the plane is no contact. The
    # solver reads it as ending in the soil (`_medium_spec.soil_free_ends`),
    # so it is a free end, and an address on it is refused as one.
    other = piece.points[-1 if which == "start" else 0]
    if grounded and not float(other[2]) < -_ground_spec.ground_touch_tol(piece.points):
        return _Site(
            at=Nec5Node(tag=tag, node=node),
            spelling="gap",
            piece=piece_index,
            end=which,
            sign=float(sense),
            arclength=0.0 if which == "start" else piece.length,
            contact=True,
        )
    raise ServeRefusal(
        f"{tag},{Nec5Node(tag, node).written} addresses a FREE end of wire "
        f"{tag} - nothing carries current past a lone conductor end, so there "
        f"is no path for a source, a load or a network connection to sit in"
    )


# --------------------------------------------------------------------------
# the solve
# --------------------------------------------------------------------------


def _medium(ground: Nec5Ground, wavelength: float) -> GroundMedium | None:
    """A finite ground's ``(εr, σ, εc)``, or ``None`` for the two that have none.

    THREE cards arrive here and one medium leaves: ``GN 0``, ``GN 2`` and the
    bare ``GD``, which carry the same two media fields on different mnemonics
    and print the same three cells from them.  What the medium is FOR differs —
    ``GN 0`` solves in it, ``GD`` only reflects off it (module docstring, "One
    medium, two things to do with it") — and that difference is
    :func:`_solver_for`'s and :func:`_far_ground`'s, not this function's.

    Both spellings of the sixth field arrive here too and only one leaves
    (module docstring, "One finite ground"): a POSITIVE field is a conductivity
    and ``εc = εr − j·σ·λ·59.96``; a NEGATIVE one IS ``Im εc``, and the
    conductivity printed beside it is the engine's own back-derivation, which
    is the same division run the other way.  Measured against the linux oracle
    2026-08-20, and it is an identity rather than an approximation:
    ``-12.84`` at 7 MHz prints ``CONDUCTIVITY= 5.000E-03`` and ``-3851.99``
    prints ``1.500E+00``, both to every printed digit.

    The two records spell that ONE convention two ways and the difference is
    the parser's, not the engine's: ``GD`` carries a ``sigma_sets_im_epsc``
    flag (the dialect study measured the convention on that card first), and
    ``GN 0`` carries no flag at all, so its own sign IS the flag — the parser
    sets ``GD``'s from exactly the same ``sigma < 0`` test.  Read the flag
    where there is one; read the sign where there is not.
    """
    if isinstance(ground, Nec5MininecGround):
        negative = ground.sigma_sets_im_epsc
    elif isinstance(ground, Nec5SommerfeldGround):
        negative = ground.sigma < 0.0
    else:
        return None
    if negative:
        eps_c = complex(ground.eps_r, ground.sigma)
        sigma = -ground.sigma / (wavelength * EPSC_CONDUCTIVITY_FACTOR)
    else:
        sigma = ground.sigma
        eps_c = complex(ground.eps_r, -sigma * wavelength * EPSC_CONDUCTIVITY_FACTOR)
    return GroundMedium(eps_r=ground.eps_r, sigma=sigma, eps_c=eps_c)


def _ground_kwargs(deck: Nec5Deck, medium: GroundMedium | None) -> dict[str, object]:
    """The three ground kwargs, and which of them appear.

    Its own function because :func:`_check_basis_can_host` has to ask the one
    question this answers — is the solver being handed a ``ground_eps``? —
    and asking it by re-deriving the branch would be two spellings of one
    condition, which is how a refusal comes to fire on a deck it was never
    about (a ``GD`` gets a PERFECT image here, so a wire end in ITS plane is
    contact over a PEC plane and every basis serves it).
    """
    if isinstance(deck.ground, (Nec5PerfectGround, Nec5MininecGround)):
        return {"ground_z": 0.0}
    if medium is not None:
        return {
            "ground_z": 0.0,
            "ground_eps": (medium.eps_r, medium.sigma),
            "ground_model": "sommerfeld",
        }
    return {}


def _solver_for(
    deck: Nec5Deck,
    mesh: _Mesh,
    wavelength: float,
    medium: GroundMedium | None,
    solver_class: type = BSplineSolver,
    basis_kwargs: Mapping[str, object] = MappingProxyType({}),
    extended_kernel: bool = False,
    extended_kernel_default: bool = False,
    basis_name: str = "",
):
    """The constructed solver, one port per declared site.

    ``extended_kernel`` with ``extended_kernel_default`` is this dialect's
    default (momwire#1326): on, unless the basis or the deck cannot take it,
    which :func:`~momwire.deck._solver.construct_solver` resolves — the same
    resolution the nec2 front end's ``build_solver`` asks it for.
    Off passes no kwarg at all, so a reduced-kernel solve is the constructor
    call this seam always made.

    A "cut" until momwire#603 U1, which is no longer the word: under the
    delta-gap spelling nothing is cut, and the ports are a ground contact, an
    interior knot and a junction's through-current knot.

    Two kwargs carry the deck's ports and momwire orders their rows
    ``[gap feeds…, junction ports…, node gaps…]`` — the order
    :func:`_assign_columns` already wrote down.  WHICH of them the family
    takes, and how the call is spelled, is
    ``momwire.deck._solver.construct_solver``'s to decide and not this
    module's (momwire#603 U3, momwire#1336): the nec2 front end constructs
    through the same function, and the roster's differences are refusals by the
    presence of a keyword rather than by its value, so a seam that spelled
    its own rule here would be a second copy of a list that has to stay
    exactly the first one.  ``basis_kwargs`` is the roster entry's own —
    ``degree`` for ``bs1``, ``nec5_quadrature`` for ``razor2p`` —
    which is why no degree is named here: ``BSplineSolver``'s default IS the
    2 this seam wants, and passing it explicitly is what a family without a
    degree axis refuses.

    Three ground kwargs carry the environment, and which of them appear is the
    whole of the difference between the rungs.  ``GN 1`` is ``ground_z``
    alone.  ``GN 0`` adds the medium and asks for momwire's SOMMERFELD model
    rather than its reflection-coefficient one — not a preference: the
    captured decks stand a wire END in the plane, and the refl-coef model is
    documented valid only from about 0.1λ up (``docs/refl-coef-ground-plan.md``,
    momwire#151), so it is the wrong tool for a base-fed vertical by exactly
    the geometry every one of these captures writes.  The medium goes in as
    ``(εr, σ)`` and momwire folds it with the SI ε₀; the 5e-5 that separates
    that from the engine's printed εc is discussed in the module docstring.

    And the bare ``GD`` is ``ground_z`` alone — the SAME constructor call
    ``GN 1`` makes, with no ``ground_eps`` and no ``ground_model``.  That line
    is the mechanical origin of the identity the module docstring measures: the
    MININEC-type ground solves its currents over a PERFECT image and spends its
    medium entirely on the far field, so the deck's ε and σ reach
    :func:`_far_ground` and reach nothing else.  A ``GD`` routed down the
    branch above it would be ``GN 0``, which is 34 % wrong in R.
    """
    # Arclength 0 is the grounded end of the piece that starts there; the "end"
    # spelling is the mirror case — a wire whose END stands in the plane —
    # which no capture writes, and which is served because leaving it out would
    # be a silent wrong feed rather than a missing one.  A site INSIDE a piece
    # is neither, and it is why the arclength is decided at the site rather
    # than re-derived from `end` here (momwire#603 U1).
    feeds = [(site.piece, site.arclength, 0j) for site in mesh.feeds]
    gaps = [(site.piece, site.end, 0j) for site in mesh.gaps]

    ground = _ground_kwargs(deck, medium)

    # `LD 5` conductivity, one entry per PIECE and NOT per wire: a piece
    # cut from a wire (`_Piece.tag`, "Two ways to spell one series EMF")
    # keeps that wire's tag, so this array is already right for the cut
    # case with no extra bookkeeping.  Solvers take a per-wire array with
    # NaN for "not this one" and infer the rest (`_wire_loading.py`); no
    # kwarg at all is what a bare wire was built against, so it is omitted
    # rather than passed all-NaN.
    loading: dict[str, object] = {}
    if deck.wire_conductivity:
        loading["wire_conductivity"] = np.array(
            [
                deck.wire_conductivity.get(piece.tag, float("nan"))
                for piece in mesh.pieces
            ]
        )
    # `LD 2` / `LD 3` per-metre RLC (momwire#1088), the same per-PIECE fan-out
    # over the same tags, with None where NaN stands above because the entry
    # is an object rather than a float.  It rides beside the conductivity
    # rather than instead of it: the two ADD in `series_impedance_per_wire`,
    # which is what lets antennaknobs' own a'+L' pair (its #1523) — an `LD 2`
    # inductance beside an `LD 5` conductivity on one wire — serve as written.
    if deck.wire_distributed_rlc:
        loading["distributed_rlc"] = [
            deck.wire_distributed_rlc.get(piece.tag) for piece in mesh.pieces
        ]

    # momwire#1649: a piece cut at z = 0 is as long as where the plane fell
    # on its card, not as the user meshed it, so "auto" does not ask its
    # segments whether the exact kernel is needed. Only a deck with a cut
    # passes the keyword, so every other deck's call is the one it was.
    if basis_kwargs.get("exact_kernel") == "auto":
        cut = tuple(
            i for i, piece in enumerate(mesh.pieces) if piece.cut_start or piece.cut_end
        )
        if cut:
            basis_kwargs = MappingProxyType(
                {**basis_kwargs, "exact_kernel_auto_skip": cut}
            )

    return construct_solver(
        solver_class,
        basis_kwargs,
        polylines=[piece.points for piece in mesh.pieces],
        edge_elements=[piece.edge_elements for piece in mesh.pieces],
        feeds=feeds,
        radii=[piece.radius for piece in mesh.pieces],
        wavelength=wavelength,
        junctions=mesh.junctions,
        node_gaps=gaps,
        loading=loading,
        ground=ground,
        extended_kernel=extended_kernel,
        extended_kernel_default=extended_kernel_default,
        basis=basis_name,
        # construct_solver -> _solver_for -> serve -> serve's caller
        warn_depth=2,
        # momwire#2111: messages name the deck's GW tags; a piece cut from a
        # card keeps that card's tag, and a chain names every card in it
        # (momwire#2507).
        wire_labels=[piece.labels for piece in mesh.pieces],
    )[0]


# --------------------------------------------------------------------------
# the networks: two cards, one composed circuit
# --------------------------------------------------------------------------


def _segment_of(structure: Structure, at: Nec5Node) -> int:
    """The GLOBAL element number a ``(tag, node)`` address prints as.

    Node 0 and node 1 share one: 0012's ``3,-1`` prints segment 10 and 0018's
    ``2,2`` prints 8, so the rule is the tag's first element plus the node,
    with node 0 reading as node 1 and the SIGN carried separately (the
    ``NETWORK DATA`` table prints it as ``-10``; the excitation table prints
    ``10`` and a trailing 2).
    """
    return structure.first_element(at.tag) + max(at.node, 1) - 1


def _node_point(structure: Structure, at: Nec5Node) -> np.ndarray:
    return np.asarray(
        structure.points[structure.index_of(at.tag)][at.node], dtype=float
    )


@dataclass(frozen=True)
class _Card:
    """One ``TL``/``NT`` card, resolved: where it attaches and what it prints.

    :attr:`card` is the nec2 dialect's own record, carrying this card's six
    fields in NEC's order so that :func:`~momwire.deck._networks.card_branches`
    — the one place in the tree that says what they mean — can read them.  Its
    ADDRESSES are not used and cannot be: they are ``(wire, arclength)`` pairs
    from a dialect whose connections land on segment centres, and this one's
    land on nodes.  The two indices beside it are this seam's addressing, and
    the length is resolved before the record is built for the same reason.
    """

    card: NetworkCard
    site_a: int
    site_b: int
    row: NetworkRow | LineRow


def _line_card(
    line: Nec5TransmissionLine, structure: Structure, sites: dict[Nec5Node, int]
) -> _Card:
    """One ``TL``.

    NEC's zero-length rule, measured: a card whose length field is zero is
    the straight-line distance between the two addressed NODES, and the
    printout shows the RESOLVED number.  0028's four crossed feeders all
    write ``0.`` and print 9.9764E-01, 7.9826E-01, 6.3831E-01 and 5.1090E-01,
    which are the node-to-node distances to every printed digit.  SEGMENT
    centres — what the nec2 dialect's own reader measures between, a NEC-2
    network landing on a segment rather than on a node — would give four
    different numbers, so the captured column is what picks the reading.
    """
    length = line.length_m or float(
        norm3(_node_point(structure, line.end_a) - _node_point(structure, line.end_b))
    )
    if length == 0.0:
        raise ServeRefusal(
            _REFUSE_ZERO_LENGTH_LINE.format(
                first=f"{line.end_a.tag},{line.end_a.written}",
                second=f"{line.end_b.tag},{line.end_b.written}",
            )
        )
    return _Card(
        # F1 keeps its sign: `card_branches` reads the crossed-line polarity
        # flag off it and takes the magnitude for the impedance, which is not
        # the same circuit as a negated Z0.
        card=NetworkCard(kind="TL", payload=(line.z0, length, *line.shunt)),
        site_a=sites[line.end_a],
        site_b=sites[line.end_b],
        row=LineRow(
            tag_from=line.end_a.tag,
            segment_from=_signed_segment(structure, line.end_a),
            tag_to=line.end_b.tag,
            segment_to=_signed_segment(structure, line.end_b),
            z0=abs(line.z0),
            length_m=length,
            shunt_a=complex(line.shunt[0], line.shunt[1]),
            shunt_b=complex(line.shunt[2], line.shunt[3]),
            crossed=line.crossed,
        ),
    )


def _network_card(
    net: Nec5Network, structure: Structure, sites: dict[Nec5Node, int]
) -> _Card:
    """One ``NT``: three complex entries, and ``Y21 = Y12`` by construction."""
    return _Card(
        card=NetworkCard(
            kind="NT",
            payload=(
                net.y11.real,
                net.y11.imag,
                net.y12.real,
                net.y12.imag,
                net.y22.real,
                net.y22.imag,
            ),
        ),
        site_a=sites[net.end_a],
        site_b=sites[net.end_b],
        row=NetworkRow(
            tag_from=net.end_a.tag,
            segment_from=_signed_segment(structure, net.end_a),
            tag_to=net.end_b.tag,
            segment_to=_signed_segment(structure, net.end_b),
            y11=net.y11,
            y12=net.y12,
            y22=net.y22,
        ),
    )


def _source_segment_and_end(
    structure: Structure, source: Nec5Source
) -> tuple[int, int]:
    """The ``ANTENNA INPUT PARAMETERS`` ``SEG.`` column and trailing end
    digit for one ``EX`` card, covering both dialect spellings.

    ``end_code == 0`` (EZNEC's own spelling, all 49 captures) is
    :func:`_segment_of` on the decoded node plus the sign rule
    :class:`~momwire.dropin.nec5._printout.PortRow` documents, unchanged.

    ``end_code in (1, 2)`` (antennaknobs' explicit end code, momwire#1092)
    prints DIFFERENTLY even when it names the same node as some signed
    spelling: measured against our licensed materials on a probe deck of
    our own (``tests/fixtures/eznec_endcode_1092/``), segment 5 end 2 and
    segment 6 end 1 both decode to node 5 on a 9-segment wire, but the
    first prints ``5 1`` and the second ``6 2`` — the SEG. column is
    ``abs`` of the written middle field (:attr:`Nec5Source.printed_location`,
    the same rule :class:`~momwire.deck._nec5.Nec5Load` prints its loading
    row by), carried through the tag's global element offset, and the
    trailing digit is 2 for an explicit end 1 and 1 for an explicit end 2 —
    the INVERSE of the digit each end code names, measured on the same
    probe and not derived from anything else.
    """
    if source.end_code in (1, 2):
        segment = structure.first_element(source.at.tag) + source.printed_location - 1
        end_index = 2 if source.end_code == 1 else 1
        return segment, end_index
    segment = _segment_of(structure, source.at)
    end_index = 2 if source.at.written == -1 else 1
    return segment, end_index


def _signed_segment(structure: Structure, at: Nec5Node) -> int:
    """The ``NETWORK DATA`` address: the segment, negated for a ``-1`` node.

    "Negative segment numbers are a flag, not an index" (capture study,
    "Dialect notes"): the table echoes the deck's own spelling through a
    tag-to-global conversion that the sign survives — 0012's ``NT 3,-1``
    prints ``3   -10`` and 0016's ``NT 2,3`` prints ``2     9`` for the same
    physical point.
    """
    segment = _segment_of(structure, at)
    return -segment if at.written == -1 else segment


def _cards(deck: Nec5Deck, structure: Structure, mesh: _Mesh) -> tuple[_Card, ...]:
    """The deck's network cards, resolved onto sites, in deck order."""
    sites = {site.at: site.index for site in mesh.sites}
    return tuple(
        [_line_card(line, structure, sites) for line in deck.transmission_lines]
        + [_network_card(net, structure, sites) for net in deck.networks]
    )


def _connection_points(cards: tuple[_Card, ...]) -> tuple[int, ...]:
    """The connection-point sites, in the order the printout lists them.

    Discovery order — a card's end A before its end B, cards in deck order, a
    site named twice named once — which reproduces all six captured blocks
    including 0028's, where five cards give six rows.  Unlike the NEC-2
    printout this seam's sibling serves, there is no sourced/unsourced
    partition: 0027 prints its DRIVEN point first because its first card
    names it first, and 0028 prints its driven point fifth for the same
    reason.
    """
    seen: list[int] = []
    for card in cards:
        for site in (card.site_a, card.site_b):
            if site not in seen:
                seen.append(site)
    return tuple(seen)


def _printed_connections(
    deck: Nec5Deck,
    mesh: _Mesh,
    points: tuple[int, ...],
    rows: tuple[PortRow, ...],
) -> tuple[PortRow, ...]:
    """The ``STRUCTURE EXCITATION DATA AT NETWORK CONNECTION POINTS`` rows in
    the order NEC-5 prints them (momwire#2098).

    A point whose address carries an ``EX 0`` prints AFTER every point that
    does not, each group in :func:`_connection_points`' discovery order, and
    when every point carries one the table is not printed at all.  Licensed
    NEC-5, black box: 36 decks of the 2026-11-21 seam survey and capture 0120
    with a probe at a ``TL`` end
    (``tests/fixtures/eznec_load_probes_1110/M_0120_ex4_plus_probe``).  An
    ``EX 4`` point does not move.  Only the PRINT moves: the budget's network
    term reads every point (:func:`_finish_run`).
    """
    voltage_at = {source.at for source in deck.sources if source.kind == 0}
    held = [mesh.sites[index].at in voltage_at for index in points]
    if all(held):
        return ()
    return tuple(row for row, h in zip(rows, held, strict=True) if not h) + tuple(
        row for row, h in zip(rows, held, strict=True) if h
    )


def _held_sources(
    deck: Nec5Deck, mesh: _Mesh, points: tuple[int, ...]
) -> tuple[bool, ...]:
    """Which ``EX`` cards, in deck order, NEC-5's budget holds at a network end
    rather than counting as feeding the structure (momwire#2274).

    Licensed NEC-5, black box, on the invented decks of
    ``scratch/2274-power-budget/``: an ``EX 0`` is held exactly when its
    address is a network connection point; an ``EX 4`` is held exactly when
    the nearest ``EX 0`` card above it is held, wherever the ``EX 4`` itself
    sits (an ``EX 4`` alone at a ``TL`` end is NOT held, which is capture
    0027's 200 % budget).  EZNEC's gyrator current source is an ``EX 0`` on
    an ``NT`` end of its parked wire, so it is held, and NEC-5 prints
    ``tests/fixtures/eznec_gyrator_1134/gyrator_current`` at 100 %, not
    200 %.  Swapping the order of an off-network ``EX 4`` and a
    ``TL``-end probe moves NEC-5's ``NETWORK LOSS`` by the ``EX 4``'s whole
    input power.  A held card's row watts go to ``NETWORK LOSS``
    (:func:`_finish_run`).
    """
    network_at = {mesh.sites[index].at for index in points}
    held = False
    out: list[bool] = []
    for source in deck.sources:
        if source.kind == 0:
            held = source.at in network_at
        out.append(held)
    return tuple(out)


def _reducer_for(
    cards: tuple[_Card, ...],
    n_sites: int,
    voltages: np.ndarray,
    driven: tuple[int, ...],
) -> NetworkReducer:
    """The deck's cards as one flat network over the site ports.

    Every port that is NOT a network endpoint is pinned with a ``Driven``
    source at its applied voltage, zero included — the reducer floats an
    untouched port at ``I_ext = 0``, which is an OPEN gap, where this
    pipeline's undriven port is a SHORTED one.  A zero-volt pin is the
    reducer's own hard ``V = 0``, so the two conventions meet exactly where
    the network stops.  An endpoint that IS driven gets its source anyway,
    and the reducer's termination branch then carries antenna plus network.

    ``driven`` is what says which endpoints those are, and it is a parameter
    rather than "the ports whose voltage is not zero" because momwire#511's
    probes ask for exactly that distinction.  With one source the two readings
    agree — the probe is a 1 at the driven port — and the sources list this
    builds for a single-source deck is character for character the one #504 U3
    built.  With several, one probe at a time, the OTHER driven ports carry a
    probe voltage of zero and still have to be sources: a driven endpoint that
    silently became a floating network node between the probes and the final
    solve would be two different circuits superposed, which is not superposition
    at all.
    """
    # `wires=()` is safe and is the point of resolving the length above: the
    # zero-length rule is the only thing `card_branches` would reach for
    # geometry for, and this dialect's rule measures something else.
    network, port_to_idx = flat_network(
        [(entry.card, (entry.site_a, entry.site_b)) for entry in cards],
        n_sites,
        voltages,
        held=tuple(driven),
    )
    return NetworkReducer(network, port_to_idx, n_sites)


def _reduced_state(
    cards: tuple[_Card, ...],
    n_sites: int,
    voltages: np.ndarray,
    driven: tuple[int, ...],
    y_eff: np.ndarray,
    wavelength: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One reducer solve: ``(V_applied, I_structure, I_source)`` at every site.

    The one place this module hands a loaded antenna and a deck's network cards
    to :class:`~momwire.networks.NetworkReducer`, and it is one place on
    purpose: the single-source path, momwire#511's N unit probes and #511's
    final solve all have to go through the SAME reduced system or the
    superposition between them means nothing.  Sharing the function is how that
    is said structurally rather than in a comment — the probes cannot drift from
    the solve they are probing, because there is only one of them.

    Three vectors out and they are three different numbers (:class:`_PortState`
    says which table prints which).  ``V_applied`` is the solve's, with the
    PINNED ports written back from their own boundary condition rather than read
    out — round-off in a number that was exact going in decides the sign of a
    zero, and the printout shows that byte (momwire#456 phase C).  ``I_source``
    is ``I_structure`` everywhere except at a driven site, where it is the
    reducer's TERMINATION-branch current: antenna plus network, which is what
    the generator actually delivered (0027, where one port is 1.4142 A of source
    and 3.3124E-09 A of structure, all of the difference having gone down two
    transmission lines).

    A site that nothing reaches is HELD at its voltage, which is zero
    (:func:`_unreached_sites`).  It is held only for the reducer: ``driven``,
    which says whose termination current the printout reads, is unchanged.
    """
    held = tuple(driven) + tuple(
        k for k in _unreached_sites(cards, y_eff) if k not in driven
    )
    reducer = _reducer_for(cards, n_sites, voltages, held)
    return reduced_ports(reducer, y_eff, wavelength, n_sites, driven)


def _unreached_sites(cards: tuple[_Card, ...], y_eff: np.ndarray) -> list[int]:
    """Network endpoints that no admittance reaches, from either side.

    EZNEC saves a "parallel connected load" as a ONE-port ``NT`` — ``Y11``
    only, its port 2 parked on a virtual wire with ``Y12 = Y22 = 0``
    (momwire#1314, antennaknobs#1880).  The card stamps nothing at port 2, and
    a virtual site has no antenna admittance (momwire#1139), so that site's
    KCL row is identically zero and the reducer is singular.  The decks EZNEC
    hands an engine pin those ends with ``LD 4 … 1.E+10``
    (:func:`_series_loads`), which is the only thing that kept them solvable.

    Holding such a site at zero volts is exact, not a guess at what the pin
    would have done: with ``Y12 = 0`` and no antenna admittance, nothing else
    in the system reads its voltage, so whatever it is set to moves no other
    number.  A site the antenna does reach — a real segment whose ``NT``
    happens to be zero there — is left floating, which is NEC's own reading:
    no network current, so an open gap.
    """
    reached: set[int] = set()
    endpoints: set[int] = set()
    for entry in cards:
        a, b = entry.site_a, entry.site_b
        endpoints.update((a, b))
        if entry.card.kind != "NT":
            reached.update((a, b))
            continue
        y11, y12, y22 = (
            complex(entry.card.payload[i], entry.card.payload[i + 1]) for i in (0, 2, 4)
        )
        if y11 or y12:
            reached.add(a)
        if y22 or y12:
            reached.add(b)
    return sorted(
        k
        for k in endpoints - reached
        if not np.any(y_eff[k, :]) and not np.any(y_eff[:, k])
    )


def _series_loads(mesh: _Mesh, y: np.ndarray, z_load: np.ndarray) -> np.ndarray:
    """The loads that stand in a port's CURRENT PATH, with ``y`` pinned for the
    rest.

    On a wire an ``LD`` sits in SERIES inside the port, because the port is a
    gap in a conductor and the load is in the current's path
    (:func:`_port_state`, "``V_gap = (1 + Z·Y)^-1 · V_applied``").  A virtual
    site has no conductor and no gap (momwire#1139), so a series impedance
    there is in series with an open circuit and composes to nothing —
    ``Y_eff = Y(1 + ZY)^-1`` is zero when ``Y`` is, and the node vanishes from
    the system rather than being pinned by its own card.

    What the card means at such a node is the admittance BETWEEN it and the
    return, which is what EZNEC spells with it: the idiom pins every virtual
    segment it addresses with ``LD 4 … 1.E+10`` for an open, and the same card
    at ``0`` would be a short.  All 43 addressed phantom nodes across the 23
    committed decks that park a wire carry one, and so does WA7ARK's
    ``LD 4,7,1,0,1.E+10,0.``.

    It is also what NEC's own answer comes to, less the geometry this issue
    removes: NEC composes the pin in series with the phantom SEGMENT's
    admittance, and 0026 prints that as ``1.0000E+10 -2.0958E+04`` — the pin,
    plus the little wire's own reactance.  Reading the pin alone keeps the
    resistance and drops the reactance, which is the phantom's geometry and
    is precisely what is meant to leave.

    Without this the five ``NT``-terminated decks (0012, 0014, 0016, 0017,
    0018) are SINGULAR: their ``NT`` spells a parallel load, with
    ``Y12 = Y22 = 0``, so the card stamps nothing at all at the virtual end
    and only the pin can reach it.

    A ZERO load is left alone rather than read as a short, for the same reason
    ``_port_state``'s composition leaves one alone: ``LD 4 … 0,0`` on a
    segment is no load, not a bond to the return.

    Only the COMPOSITION's copy loses it.  ``z_load`` is untouched, because
    the POWER BUDGET charges the card's watts where the engine charges them:
    NEC dissipates the pin in a wire's segment and prints it on the WIRE LOSS
    line — 7.5402E-08 W on 0001, 5.0797E-54 W on 0012 — and this seam's
    budget is gated against that.  The current through the pin is the same
    either way, so keeping the row is keeping a number, not a fiction.
    """
    z_series = z_load.copy()
    for site in mesh.sites:
        if site.spelling != "virtual" or not z_load[site.index]:
            continue
        y[site.index, site.index] = 1.0 / z_load[site.index]
        z_series[site.index] = 0j
    return z_series


@dataclass(frozen=True)
class _PortState:
    """What the solve says at every site, in the DECK's convention.

    Four vectors and they are four different numbers, which is the whole
    reason this is a record rather than a return tuple:

    * :attr:`v_applied` — the voltage ACROSS the site, load drop included.
      Both port tables print it.
    * :attr:`v_gap` — what is left of it at the gap, and therefore what
      drives the structure and reconstructs the currents.
    * :attr:`i_port` — the STRUCTURE current at the gap.  The wire-current
      table and the ``STRUCTURE EXCITATION DATA`` block print it.
    * :attr:`i_source` — what the GENERATOR delivered, antenna plus network.
      The ``ANTENNA INPUT PARAMETERS`` row prints it, and it differs from
      ``i_port`` only where the deck drives a network connection point —
      0027, where the same port prints 1.4142 A as a source and 3.3124E-09 A
      as a structure current, all of the difference having gone down the two
      transmission lines.
    """

    v_applied: np.ndarray
    v_gap: np.ndarray
    i_port: np.ndarray
    i_source: np.ndarray
    z_load: np.ndarray


def _port_state(
    deck: Nec5Deck,
    mesh: _Mesh,
    cards: tuple[_Card, ...],
    y_solver: np.ndarray,
    wavelength: float,
) -> _PortState:
    """Solve the deck's ports, networks and all.

    The antenna arrives as momwire's port admittance and is turned once, by
    ``T^T Y T``, into the deck's own convention; everything below that line
    is in the deck's terms and can be read straight off a card or into a
    printed row.

    An ``LD`` is an impedance in the port's own current path, so the deck's
    loads fold in exactly as they do in the portal's NEC-2 half:
    ``V_gap = (1 + Z·Y)^-1 · V_applied`` and ``I = Y·V_gap``.  The generator
    stays ideal — NEC's ``EX`` is an ideal source, and a source impedance
    would divide the drive.  With networks the SAME loaded structure is
    handed to :class:`~momwire.networks.NetworkReducer` as one admittance,
    ``Y_eff = Y·(1 + Z·Y)^-1``, which is the port admittance of the loaded
    structure and therefore what NEC's own network solve sees after ``LD``
    has been added to the matrix diagonal.  The loads are not restamped in
    the reducer: they are already inside, in series inside the port, which is
    where an ``LD`` and a ``TL`` on one node have to meet (0027 pins its
    driven virtual node with ``LD 4,3,1,0,1.E+10,0.`` and hangs both lines
    off it).

    The drive is a UNIT probe and the answer is rescaled afterwards, which is
    what the scored matrix means by ``EX 4`` being a "readout transform":
    with one source the whole system is linear in its voltage, so the volts
    that deliver ``I0`` are found by dividing rather than by a second fill.
    ``EX 0`` takes the same road with the scale known in advance.

    A PHASED drive is that same trick with the division become an inversion,
    and it goes down :func:`_multi_drive_state` rather than through here.  The
    single-source path below is left exactly as #504 U3 left it — not for
    elegance but because forty-six captured printouts are byte-gated against
    it, and a rearrangement that is algebraically identical is not necessarily
    identical in its last bits.
    """
    t = _transform(mesh)
    y = _lapack.matmul(_lapack.matmul(t.T, y_solver), t)
    n = len(mesh.sites)
    z_load = np.array([site.load for site in mesh.sites], dtype=np.complex128)
    # Two load vectors from here down, and they differ only at a VIRTUAL site
    # (:func:`_series_loads`): `z_series` is what stands in a port's current
    # path and composes with `y`, `z_load` is what the cards declare and what
    # the budget charges.
    z_series = _series_loads(mesh, y, z_load)
    if len(deck.sources) > 1:
        return _multi_drive_state(deck, mesh, cards, y, z_load, z_series, wavelength)
    (source,) = deck.sources
    (driven,) = [site.index for site in mesh.sites if site.driven]
    probe = np.zeros(n, dtype=np.complex128)
    probe[driven] = 1.0
    loaded = np.eye(n, dtype=np.complex128) + _cmul.cmul(z_series[:, None], y)

    if not cards:
        # No network reaches this deck, so the source current IS the port
        # current and the applied voltage is the gap's plus the load drop.
        # This branch is U4's arithmetic, conjugated by T and no more, which
        # is what keeps every bare capture's printout where it was.
        v_gap = _lapack.solve_stacked(loaded, probe)
        i_port = _lapack.matmul(y, v_gap)
        i_source = i_port
        v_applied = v_gap + _cmul.cmul(z_series, i_port)
    else:
        y_eff = y if not np.any(z_series) else _lapack.solve_stacked(loaded.T, y.T).T
        v_applied, i_port, i_source = _reduced_state(
            cards, n, probe, (driven,), y_eff, wavelength
        )
        v_gap = v_applied - _cmul.cmul(z_series, i_port)

    scale = (
        source.drive
        if source.kind == 0
        else source.drive / complex(i_source[driven])  # EX 4: the current is set
    )
    return _PortState(
        v_applied=_cmul.cmul(v_applied, scale),
        v_gap=_cmul.cmul(v_gap, scale),
        i_port=_cmul.cmul(i_port, scale),
        i_source=_cmul.cmul(i_source, scale),
        z_load=z_load,
    )


def _multi_drive_state(
    deck: Nec5Deck,
    mesh: _Mesh,
    cards: tuple[_Card, ...],
    y: np.ndarray,
    z_load: np.ndarray,
    z_series: np.ndarray,
    wavelength: float,
) -> _PortState:
    """Several ``EX`` cards at once: the CONSTRAINED drive, partitioned.

    A phased array is the one place in this dialect where a drive is not a
    scale.  Four cards fix four currents simultaneously, the four ports are
    coupled through the structure, and no single number rescales the answer —
    0031's own row table is the proof, since its four ports report four
    different impedances and one of them is NEGATIVE.

    The algebra is the single-source branch's, read the other way round.  The
    loaded structure's port admittance ``Y_eff = Y·(1 + Z·Y)^-1`` maps applied
    voltages to port currents; an UNDRIVEN site is shorted, ``V = 0``, which is
    the same boundary condition the unit probe already imposes on every site it
    is not at; so the drive is the square sub-block on the driven sites::

        Y_eff[driven, driven] · V_driven = I_spec

    one solve, no second fill, and the whole of what "phased" costs over
    "scaled".  The undriven sites then read out of the same ``Y_eff`` and the
    gap voltages come back through the load drop exactly as they do above.

    Every driven site being an ``EX 4`` is the shape that equation is written
    for, and it is not the only one this function serves.  The general drive
    PARTITIONS the driven sites: an ``EX 4`` sets a current (the **I-set**), an
    ``EX 0`` sets a voltage (the **V-set**), and the V-set's volts are known
    before anything is solved.  So only the I-block is inverted, with the
    V-set's contribution carried to the right-hand side::

        Y_eff[I, I] · V_I  =  I_spec  −  Y_eff[I, V] · V_V

    which degenerates to the line above when the V-set is empty (every
    captured multi-``EX`` deck, #504 U4 and momwire#511), and to "there is
    nothing to invert" when the I-set is: the driven sites take their volts
    and either ``I = Y_eff·V`` answers directly (momwire#1099, network-free)
    or one reducer solve at those volts does (momwire#1105, THROUGH a
    network) — no map is measured either way, because there is nothing left
    to solve for.  The MIXED row between those two is momwire#1110's, and the
    deck that writes it is EZNEC's own: an ``EX 4`` drive beside the 1e-10 V
    probes EZNEC puts at lumped loads to read their currents back.
    ``_drive_refusal`` is what says which mixed decks arrive here — the
    probes have to be probes, at a load — so OFF the network the V-set below
    is negligible against the I-set and the printout cannot be told from the
    unprobed deck's.  AT a connection point (momwire#2097) the same 1e-10 V
    holds the network's end at nearly zero volts, which is not negligible,
    and the partition is then the genuine mixed solve it is written as.

    A repeated ``EX 0`` at a connection point (momwire#2095) is the one
    V-set site that is not one port.  The network's end is held at the FIRST
    card's volts and the later cards are generators in series inside the
    wire's gap, so the structure sees the sum while the network sees the
    first card alone (licensed NEC-5, black box: on two 0.5 V cards at a
    ``TL`` end this reading lands every row of both excitation tables within
    2e-4, where driving both sides with the 1 V sum prints 3.7 times the
    oracle's source current).  Such a
    site is SPLIT: its network cards move to a new port with no antenna
    admittance, held at the first card's volts, and the antenna side keeps
    the site, held at the sum.  The reducer then solves the split system
    exactly as any other, and the two termination currents add back to the
    one current every card at the site prints.

    ``I_spec`` is in the DECK's convention, which is where every number in this
    module lives (module docstring, "Two conventions"): the current an ``EX 4``
    sets is the one flowing along the favored wire's own end-1 → end-2
    direction, and ``T`` has already put ``y`` on that side of the transform.

    The set currents are restored afterwards rather than read back.  They come
    out of the solve equal to what went in, to round-off — that is what the
    equation says — and round-off is exactly what would print ``1.1102E-16``
    where the capture prints ``0.0000E+00`` (0032's second row sets a pure
    imaginary current and its real part is a zero that has to stay one).  The
    U1 restore rule, once per row.

    And with a NETWORK on the deck (momwire#511) the sub-block ``Y_eff`` is not
    the map to invert, because what an ``EX 4`` fixes is the SOURCE current —
    antenna plus network, the reducer's termination branch — and at a driven
    site that is also a connection point those are two different numbers.  0120
    prints both: the same port reads 1.4142 A of source and 3.1645E-11 A of
    structure, the rest having gone down an ``NT`` and two ``TL``s.  So the map
    is measured instead, one column at a time, exactly as this module measures
    everything else it cannot write down: N unit probes through the SAME reduced
    system the final solve uses (:func:`_reduced_state`), each giving one column
    of ``M``, the map from the driven sites' applied VOLTAGES to their source
    currents.  ``M·V = I_spec`` is then the same N×N solve U4 already does, and
    one last reducer solve at ``V`` produces the full state.  ``M`` is measured
    at EVERY driven site, V-set included, because the partition happens on the
    MAP and not on the measurement: the V-set's columns are what moves to the
    right-hand side, and a map missing them would be the map of a different
    circuit.  0192 is the capture — a terminated folded dipole fed ``EX 4``
    through an ``NT``, with an 820 Ω ``LD`` and its probe on the other
    conductor.

    N + 1 reducer solves where the network-free branch does one, and that is the
    honest price rather than an accepted inefficiency: N is 2 or 4 on every deck
    the corpus writes, the antenna's own fill and factor happened once before any
    of this, and a one-solve formulation that reproduced the captures would still
    have had to be checked against this one.  Superposition is what makes it
    exact — every probe and the final solve carry the same branches, the same
    zero-volt pins on the undriven non-endpoint sites and the same
    network-governed endpoints, so the columns are columns of ONE linear map and
    not four different circuits.  The load is inside ``Y_eff`` on all of them
    (module docstring; :func:`_port_state`), which is what keeps 0120's four
    ``LD`` cards — two 18 Ω base resistors and two 1e10 Ω virtual pins — in the
    probes as well as in the answer.
    """
    n = len(mesh.sites)
    driven = [site.index for site in mesh.sites if site.driven]
    loaded = np.eye(n, dtype=np.complex128) + _cmul.cmul(z_series[:, None], y)
    y_eff = y if not np.any(z_series) else _lapack.solve_stacked(loaded.T, y.T).T

    site_of = {site.at: site.index for site in mesh.sites}
    row_of = {index: k for k, index in enumerate(driven)}
    spec = np.zeros(len(driven), dtype=np.complex128)
    kind_of: dict[int, int] = {}
    endpoints = {site for card in cards for site in (card.site_a, card.site_b)}
    # site -> the later cards' volts, for a repeated EX 0 at a connection
    # point: the series EMF inside its gap (docstring, momwire#2095)
    emf: dict[int, complex] = {}
    for source in deck.sources:
        index = site_of[source.at]
        if index in kind_of and index in endpoints:
            emf[index] = emf[index] + source.drive if index in emf else source.drive
        elif index in kind_of:
            # A repeated address reaches here only with an EX 0 on every card
            # at it (`_drive_refusal`): generators in series across one gap,
            # so the gap is driven by the SUM of their volts, which is what
            # NEC-5 does with them.  The first card is written rather than
            # added to a zero, so a deck with no repeat keeps its bits.
            spec[row_of[index]] = spec[row_of[index]] + source.drive
        else:
            spec[row_of[index]] = source.drive
        kind_of[index] = source.kind
    split: dict[int, int] = {}
    if emf:
        # The split (docstring): `split[k]` is the new port that takes site
        # k's network ends, appended past the mesh so every other index - and
        # with it every other row of the map - keeps its place.
        split = {k: n + j for j, k in enumerate(sorted(emf))}
        cards = tuple(
            replace(
                card,
                site_a=split.get(card.site_a, card.site_a),
                site_b=split.get(card.site_b, card.site_b),
            )
            for card in cards
        )
        widened = np.zeros((n + len(split), n + len(split)), dtype=np.complex128)
        widened[:n, :n] = y_eff
        y_eff = widened
        spec = np.concatenate([spec, np.zeros(len(split), dtype=np.complex128)])
        for k, port in split.items():
            row_of[port] = len(driven)
            driven.append(port)
            kind_of[port] = 0
            spec[row_of[port]] = spec[row_of[k]]
            spec[row_of[k]] = spec[row_of[k]] + emf[k]
        n += len(split)
    # The partition, in two spellings each: SITE indices to write a vector
    # over the whole mesh with, ROW positions to cut the driven-by-driven map
    # with.  `driven` is in site order and so are both lists, which is what
    # lets `spec[rows]` and `sites` be read together.
    i_sites = [index for index in driven if kind_of[index] != 0]
    v_sites = [index for index in driven if kind_of[index] == 0]
    i_rows = [row_of[index] for index in i_sites]
    v_rows = [row_of[index] for index in v_sites]

    volts = np.zeros(n, dtype=np.complex128)
    volts[v_sites] = spec[v_rows]
    if i_sites:
        # There is an I-block to invert, so the map from applied volts to
        # source currents has to exist first.  Network-free, it IS `Y_eff` on
        # the driven sites, nothing to measure; with a network (momwire#511,
        # momwire#1110) it is measured a column at a time through the SAME
        # reduced system the final solve below uses.
        if not cards:
            m = y_eff[np.ix_(driven, driven)]
        else:
            m = np.zeros((len(driven), len(driven)), dtype=np.complex128)
            for column, index in enumerate(driven):
                probe = np.zeros(n, dtype=np.complex128)
                probe[index] = 1.0
                _v, _i, i_probe = _reduced_state(
                    cards, n, probe, tuple(driven), y_eff, wavelength
                )
                m[:, column] = i_probe[driven]
        # `I_spec`, less the current the V-set's own volts already deliver to
        # the I-set rows.  With no V-set the subtraction is SKIPPED rather
        # than written as a zero: every captured multi-EX deck comes down this
        # line and its `rhs` has to carry `spec`'s own bits into the solve,
        # unrounded, or a byte-gated printout could move in its last digit.
        rhs = spec[i_rows]
        if v_sites:
            rhs = rhs - _lapack.matmul(m[np.ix_(i_rows, v_rows)], spec[v_rows])
        volts[i_sites] = _lapack.solve_stacked(m[np.ix_(i_rows, i_rows)], rhs)
    # With no I-set (momwire#1099, momwire#1105) `volts` above IS the answer -
    # there is no map to measure and nothing to invert, network or none: the
    # applied voltages are the deck's own set quantity, not a current a map
    # has to be inverted to reach.

    if not cards:
        v_applied = volts
        i_port = _lapack.matmul(y_eff, v_applied)
        i_source = i_port.copy()
    else:
        v_applied, i_port, i_source = _reduced_state(
            cards, n, volts, tuple(driven), y_eff, wavelength
        )
    if i_sites:
        # The I-set's currents are restored rather than read back (the U1
        # rule); the V-set's are NOT, because a probe's current is the answer
        # it was written to read - and through a network it is the reducer's
        # termination branch, antenna plus network, which `_reduced_state`
        # already put here.
        i_source[i_sites] = spec[i_rows]
    elif cards:
        # momwire#1105: an all-voltage drive through a network has no I-set to
        # restore (the line above), but the reducer solve is where `v_applied`
        # picks up whatever round-off a network reduction adds, and
        # `_source_row` only overrides an EX 0's PRINTED voltage with its own
        # card, not the state this function returns - so a driven site that is
        # ALSO a network connection point would otherwise print that round-off
        # in `_port_row`'s STRUCTURE EXCITATION DATA table.  The applied volts
        # are the set quantity here (same U1 rule, on the other card), so they
        # are restored byte-exact rather than read back.
        v_applied[v_sites] = spec[v_rows]
    if split:
        # Back onto the mesh: the antenna side's held sum drives the gap, the
        # network port's held volts are what the site prints, and the current
        # the cards share is what both terminations delivered.
        n -= len(split)
        v_gap = v_applied[:n] - _cmul.cmul(z_series, i_port[:n])
        for k, port in split.items():
            v_applied[k] = v_applied[port]
            i_source[k] = i_source[k] + i_source[port]
        return _PortState(
            v_applied=v_applied[:n],
            v_gap=v_gap,
            i_port=i_port[:n],
            i_source=i_source[:n],
            z_load=z_load,
        )
    return _PortState(
        v_applied=v_applied,
        v_gap=v_applied - _cmul.cmul(z_series, i_port),
        i_port=i_port,
        i_source=i_source,
        z_load=z_load,
    )


# --------------------------------------------------------------------------
# the readouts
# --------------------------------------------------------------------------


def _ratio(numerator: complex, denominator: complex) -> complex:
    """``a / b``, answering an open port with an infinity rather than raising.

    The infinity still reaches no capture.  The ZERO branch does since
    momwire#1139: 0012, 0014 and 0016 park an ``NT`` whose ``Y12 = Y22 = 0``
    on a virtual node — a parallel load written as a two-port — so with the
    phantom out of the solve nothing at all reaches that node, and its row is
    ``0/0``.  NEC prints ~1e+25 Ω there instead, which is the ratio of two
    dust readings on a conductor this engine no longer carries; ``0`` is what
    a node with no voltage and no current has.
    """
    if denominator == 0:
        return complex(math.inf, math.inf) if numerator else 0j
    return numerator / denominator


def _port_row(
    structure: Structure, mesh: _Mesh, state: _PortState, index: int
) -> PortRow:
    """One ``STRUCTURE EXCITATION DATA AT NETWORK CONNECTION POINTS`` row.

    The voltage is the one ACROSS the site, load drop included: 0027's driven
    virtual node prints 1.0000E+10 − 2.6855E+04j there, which is its ``LD``
    pin plus the little wire's own gap impedance, and only an applied voltage
    can say that.  The current is the STRUCTURE's, not the source's.
    """
    site = mesh.sites[index]
    voltage = complex(state.v_applied[index])
    current = complex(state.i_port[index])
    return PortRow(
        tag=site.at.tag,
        segment=_segment_of(structure, site.at),
        # The trailing index tracks the DECK's spelling, 9 of 9 rows in the
        # capture study: node 0 written -1 prints 2, a positive node field
        # prints 1.  Both sides of 0017's junction are connection points and
        # they print 2 and 1 accordingly, on one geometric node.
        end_index=2 if site.at.written == -1 else 1,
        voltage=voltage,
        current=current,
        impedance=_ratio(voltage, current),
        admittance=_ratio(current, voltage),
        power=0.5 * (voltage * current.conjugate()).real,
    )


# A gyrator's whole transfer IS its off-diagonal, and that off-diagonal is
# purely reactive.  Below this susceptance the branch forces nothing, so
# reading it as a current source would be reading float noise as a drive.
# EZNEC writes `Y12 = +-j` exactly, and so does 4nec2 building the same
# construction from the other side (antennaknobs `_GYRATOR_MIN_B`).
_GYRATOR_MIN_B = 1e-12


@dataclass(frozen=True)
class _Gyrator:
    """One ``EX 0`` read as the current source its ``NT`` gyrator makes of it.

    :attr:`at` is the REAL node the forced current lands on; :attr:`current`
    is that current, ``-Y12 * V``.
    """

    at: Nec5Node
    current: complex


def _gyrator_drives(deck: Nec5Deck, wavelength: float) -> Mapping[Nec5Node, _Gyrator]:
    """Every ``EX 0`` this deck writes to spell a CURRENT source, by address.

    NEC-2 has no current-source ``EX`` card, so EZNEC spells one as a
    GYRATOR: an ``NT`` with ``Y11 = Y22 = 0`` and ``Y12 = Y21 = jB`` tying a
    phantom node (:func:`_phantom_tags`) carrying an ``EX 0`` to the real node
    it drives.  Read literally the CIRCUIT is right - that is what this seam
    already solves, and this function changes none of it - but the READOUT is
    not: a gyrator inverts impedance, so a driving point reported where the
    source SITS is the reciprocal of the antenna's.  Measured on Dan AC6LA's
    Cardioid, the same antenna EZNEC also wrote with a native ``EX 4``:
    0.021006 + 0.011503j against 36.6235 - 20.0547j (momwire#1134, and
    antennaknobs#1595, which fixed the same defect on the other seam).

    The forced current is ``I = -Y12 * V``.  The card stamps ``Y`` as a nodal
    admittance block, so ``(Y·V)_real = Y12·V_phantom`` is the current leaving
    the real node INTO the branch, and the antenna receives its negative.
    Scale and sign are EZNEC's own to check: ``Y12 = +j`` with
    ``V = 1.414214j`` gives ``I = 1.414214``, which is exactly what the
    NEC-4.2 twin's ``EX 6`` asks for, and on the Cardioid's other port
    ``V = 1.414214`` gives ``-1.414214j``, again the ``EX 6`` value.  Two
    ports, two different phases, so a GLOBAL flip cannot be what agrees.

    Detection has to be NARROW, because the same phantom wire legitimately
    spells a source behind a TRANSFORMER or a transmission LINE, and there the
    source-side impedance is precisely what the operator asked for.  All of
    these hold (antennaknobs' ``_collapse_gyrator_drives`` is the same list,
    condition for condition):

    * **zero diagonal, purely reactive off-diagonal.**  An EZNEC transformer
      is an all-real ``Y``; a lossy line is lossy, so its 2x2 has a nonzero
      diagonal.  Neither survives this line, and neither does the whole
      corpus: all 17 ``NT`` cards across the 10 committed decks that write one
      carry ``Y11`` from 1.5041E-7 to 10., so no printout can move.
      ``Y21 = Y12`` needs no test here - :class:`~momwire.deck._nec5.Nec5Network`
      forces it at the parse (:func:`_network_card`, "``Y21 = Y12`` by
      construction");
    * **exactly one end on a phantom wire, the other on real geometry.**  A
      card between two phantom nodes drives nothing, and a gyrator between two
      real ports is a COMPONENT of the model rather than a source;
    * **the real node is not already driven**, and no other gyrator has
      claimed it.  It becomes the driven one, and a second drive there would
      be two boundary conditions on one port;
    * **the phantom node carries exactly one ``EX``, an ``EX 0`` with a
      nonzero drive** - the voltage the gyrator converts.  A zero EMF is the
      idiom's datum pin, not a drive.  That last clause is the one condition
      no DECK can reach here, and it is kept rather than dropped because it
      is the precedent's: :meth:`~momwire.deck._nec5._Reader._ex` normalises a
      zero-volt ``EX 0`` to 1 V before a deck exists (momwire#1041, measured
      on NEC-5's own behaviour), so the datum pin arrives as a 1 V drive and
      the guard only ever fires on a deck built in code.  0000's and 0027's
      ``EX 4`` on a phantom node is what the corpus writes instead, and the
      ``kind`` half of this line is what leaves it alone;
    * **no other ``TL``/``NT`` card touches that phantom node.**  This is
      antennaknobs' "every other branch there is a 1-port", in the vocabulary
      this seam has: its only 1-port is an ``LD``, which is not a branch at
      all here but a load folded into the site's own ``Y_eff``, so what is
      left to exclude is a second two-port.
    """
    # The CARD test first and the geometry second, which is an ordering rather
    # than an optimisation: the idiom is a card shape, and a deck writing no
    # such card has no gyrator however its wires are arranged.  It also keeps
    # `_phantom_tags`'s O(wires^2) sweep off every deck in the corpus, all 17
    # of whose NT cards carry a nonzero diagonal.
    candidates = [
        net
        for net in deck.networks
        if not (net.y11 or net.y22)
        and not net.y12.real
        and abs(net.y12.imag) >= _GYRATOR_MIN_B
    ]
    if not candidates:
        return MappingProxyType({})
    phantom = _phantom_tags(deck, wavelength)
    if not phantom:
        return MappingProxyType({})
    cards: dict[Nec5Node, int] = {}
    for line in deck.transmission_lines:
        for at in (line.end_a, line.end_b):
            cards[at] = cards.get(at, 0) + 1
    for net in deck.networks:
        for at in (net.end_a, net.end_b):
            cards[at] = cards.get(at, 0) + 1
    driven: dict[Nec5Node, list[Nec5Source]] = {}
    for source in deck.sources:
        driven.setdefault(source.at, []).append(source)

    found: dict[Nec5Node, _Gyrator] = {}
    claimed: set[Nec5Node] = set()
    for net in candidates:
        on_phantom = [at for at in (net.end_a, net.end_b) if at.tag in phantom]
        if len(on_phantom) != 1:
            continue
        (at,) = on_phantom
        real = net.end_b if at == net.end_a else net.end_a
        if driven.get(real) or real in claimed:
            continue
        held = driven.get(at, ())
        if len(held) != 1 or cards[at] != 1:
            continue
        (source,) = held
        if source.kind != 0 or not source.drive:
            continue
        claimed.add(real)
        found[at] = _Gyrator(at=real, current=-net.y12 * source.drive)
    return MappingProxyType(found)


def _gyrator_row(
    structure: Structure,
    by_address: dict[Nec5Node, _Site],
    state: _PortState,
    gyrator: _Gyrator,
) -> PortRow:
    """One ``ANTENNA INPUT PARAMETERS`` row for an ``EX 0`` behind a gyrator.

    :func:`_source_row`'s row, moved to the node the card actually drives.
    Nothing about the SOLVE differs - the phantom wire, its ``EX 0`` and the
    ``NT`` are all still in it, and :class:`_PortState` already carries the
    real node's numbers, because that node is a network connection point and
    the reducer solved it with everything else.  What was wrong was only which
    site the row read from (momwire#1134).

    The current is the card's ``-Y12·V`` rather than ``state.i_port`` at the
    real site, and that is the U1 restore rule rather than a second opinion:
    a gyrator carries a SET voltage to a set current, so the current is a
    boundary condition and reading it back out of the solve only adds the
    round-off that decides the sign of a zero.  Measured on the Cardioid, the
    two agree to 4.9e-17 on one port and 1.9e-17 on the other, and those
    residues are exactly the ``1.1102E-16`` an ``EX 4`` row restores away.

    The VOLTAGE is read out, because it is the answer: ``v_applied`` at the
    real site is the voltage across it, load drop included, which is the same
    quantity :func:`_source_row` prints and what makes ``V/I`` the driving
    point the native ``EX 4`` / ``EX 6`` twin reports.
    """
    site = by_address[gyrator.at]
    voltage = complex(state.v_applied[site.index])
    current = gyrator.current
    return PortRow(
        tag=gyrator.at.tag,
        segment=_segment_of(structure, gyrator.at),
        # The trailing digit tracks the DECK's spelling of the node the row
        # now names, which is the NT card's own end - the same rule
        # `_port_row` prints the connection-point table by.
        end_index=2 if gyrator.at.written == -1 else 1,
        voltage=voltage,
        current=current,
        impedance=_ratio(voltage, current),
        admittance=_ratio(current, voltage),
        power=0.5 * (voltage * current.conjugate()).real,
    )


def _source_row(
    structure: Structure, site: _Site, state: _PortState, source: Nec5Source
) -> PortRow:
    """One ``ANTENNA INPUT PARAMETERS`` row, for one ``EX`` card.

    Whichever of the two quantities the card SET is a boundary condition, not a
    result: reading it back out of the solve only adds round-off to a number
    that was exact going in, and it decides the sign of a zero — 0010's
    ``EX 4 … 1.414214,0.`` came back with an imaginary part of 1.1e-16 and
    printed ``1.1102E-16`` where the capture prints ``0.0000E+00``.  The portal
    restores its driven port voltages for the same reason (momwire#456 phase
    C); this is that rule on the other card, and #504 U4 applies it once per
    row rather than once per deck.

    ``POWER`` is this row's own ``½·Re(V·I*)`` and it is allowed to be
    NEGATIVE.  0031's tag-1 row prints ``-1.7790E+00`` watts against a
    ``-1.7790E+00`` Ω resistance: the element is absorbing from the other three
    through the mutual coupling, its generator is being driven rather than
    driving, and the array's INPUT POWER is the sum of the four rows with that
    one taken off.  Nothing here clamps, flags or apologises for it — a
    negative row is arithmetic, and the budget that carries it is the engine's.
    """
    voltage = complex(state.v_applied[site.index])
    current = complex(state.i_source[site.index])
    if source.kind == 0:
        voltage = source.drive
    else:
        current = source.drive
    # SEG. and the trailing end digit: `_source_segment_and_end` covers
    # EZNEC's own sign-of-the-node-field spelling (9 of 9 capture-study
    # rows: node 0 written -1 prints 2, a positive node field prints 1 —
    # 0031 and 0032 print 2 on every one of their six rows, six more of the
    # same) and antennaknobs' explicit end code alike (momwire#1092).
    segment, end_index = _source_segment_and_end(structure, source)
    return PortRow(
        tag=source.at.tag,
        segment=segment,
        end_index=end_index,
        voltage=voltage,
        current=current,
        impedance=_ratio(voltage, current),
        admittance=_ratio(current, voltage),
        power=0.5 * (voltage * current.conjugate()).real,
    )


def _check_one_port_per_drive(
    deck: Nec5Deck, by_address: dict[Nec5Node, _Site]
) -> None:
    """Two ``EX`` cards on one solver column through two addresses.

    :func:`_drive_refusal` already judged the cards that write the SAME
    address; this is the other way to reach one port, and only the mesh can
    see it — ``2,3`` and ``3,-1`` are two addresses, two sites and one cut,
    sharing a column by :func:`_assign_columns` because that is the rank-1
    two-port they really are.

    Set voltages there are SERVED (momwire#2096): generators in series across
    the one port, each card's row under its own address and spelling, every
    row the one current ``(V1 + V2)/Z``.  That is what the site algebra
    already computes with no change — both sites are V-set sites, ``T`` maps
    each one's volts onto the shared column with its own orientation, and
    ``Y_eff·V`` reads the column's current back out at each — and it is what
    licensed NEC-5 prints (black box, ``tests/fixtures/nec5_network_sources_2099/``).

    Refused by name: an ``EX 4`` among the cards, which makes two set
    currents (or a current and a voltage) one boundary condition on one port
    (NEC-5 prints NaN for two ``EX 4`` there); and a network end on either
    side, which no printout has shown.

    A VIRTUAL site is exempt, and by construction rather than by leniency: it
    reaches no momwire port, so it shares none, and two cards on one phantom
    node are two cards at one ADDRESS, which :func:`_drive_refusal` already
    judged.  Keying on its negative column instead would make every phantom
    drive in a deck collide with every other — 0120 and 0121 drive a phantom
    node and a real one, and a second phantom drive is a shape EZNEC can write.
    """
    network = _network_points(deck)
    on_column: dict[int, list[Nec5Source]] = {}
    for source in deck.sources:
        site = by_address[source.at]
        if site.column >= 0:
            on_column.setdefault(site.column, []).append(source)
    for sources in on_column.values():
        addresses = list(dict.fromkeys(source.at for source in sources))
        if len(addresses) < 2:
            continue
        why = None
        if any(source.kind != 0 for source in sources):
            why = _TWO_DRIVES_WITH_A_CURRENT
        else:
            for at in addresses:
                if at in network:
                    why = _TWO_DRIVES_AT_A_NETWORK.format(
                        at=f"{at.tag},{at.written}", card=network[at]
                    )
                    break
        if why is not None:
            first, second = addresses[:2]
            raise ServeRefusal(
                _REFUSE_TWO_DRIVES_ONE_PORT.format(
                    first=f"{first.tag},{first.written}",
                    second=f"{second.tag},{second.written}",
                    why=why,
                )
            )


def _check_pinned_phantoms(deck: Nec5Deck, by_address: dict[Nec5Node, _Site]) -> None:
    """A network end on a parked (virtual) node must carry EZNEC's pin.

    EZNEC parks a network end that has nowhere else to go on a short wire far
    from the antenna and pins that node with an ``LD`` (``LD 4 ... 1.E+10`` for
    an open stub end).  It does NOT pin a parked node that a source drives or
    that two cards chain through: Dan's cardioid drives its parked nodes, and
    WA7ARK's OCF deck runs two ``NT`` cards through one, both unpinned, and
    both measured against their oracles.  So only a DANGLING end - one card,
    no source - is required to carry the pin.  This seam
    reads the parked wire as a circuit node with no geometry (momwire#1139),
    and pinned, that is NEC's own answer less the little wire's reactance.
    Unpinned, the two readings part: NEC-5 solves the parked wire as metal, so
    an "open" stub ends on its few-picofarad gap, and momwire#1314's open-stub
    deck moves 1.3 % between them.  Neither is a defect to pick, so the deck
    is refused by name (Steve, 2026-10-27).

    Only an end the network actually REACHES counts.  A one-port ``NT``'s far
    end (``Y12 = Y22 = 0``) stamps nothing there, so nothing reads the node
    and both readings agree exactly; that is the File > Save shape of EZNEC's
    parallel loads, and it is served (:func:`_unreached_sites`).
    """
    ends: list[tuple[str, Nec5Node]] = []
    for line in deck.transmission_lines:
        ends += [("a TL card", line.end_a), ("a TL card", line.end_b)]
    for net in deck.networks:
        if net.y11 or net.y12:
            ends.append(("an NT card", net.end_a))
        if net.y22 or net.y12:
            ends.append(("an NT card", net.end_b))
    count: dict[Nec5Node, int] = {}
    for _card, at in ends:
        count[at] = count.get(at, 0) + 1
    pinned = {load.at for load in deck.loads}
    for card, at in ends:
        site = by_address[at]
        if (
            site.spelling == "virtual"
            and at not in pinned
            and not site.driven
            and count[at] == 1
        ):
            raise ServeRefusal(
                _REFUSE_UNPINNED_PHANTOM.format(
                    card=card, at=f"{at.tag},{at.written}", tag=at.tag
                )
            )


def _element_geometry(structure: Structure, wavelength: float):
    """``(centres, lengths, tags)`` for every deck element, in global order.

    Both columns are WAVELENGTH-NORMALIZED, which is what the mixed-case note
    over each table says and what the captures show: 0019's 1.03 m segments
    print 2.40494E-02 = 1.03/(299.8/7).
    """
    centres, lengths, tags = [], [], []
    for wire, points in zip(structure.wires, structure.points, strict=True):
        n = wire.segment_count
        if n <= 0:
            continue
        # momwire#1420: one array per wire rather than two per element. The
        # centre is the same elementwise ``0.5 * (a + b) / wavelength``, and
        # the length is `norm3`'s, row by row: the per-element walk this
        # replaced took ``sqrt(d.dot(d))``, BLAS ``ddot``, which is `norm3`'s
        # order on the reference machines and fused on AVX-512 ones.
        p = np.asarray(points[: n + 1], dtype=float)
        a, b = p[:-1], p[1:]
        centres.extend(0.5 * (a + b) / wavelength)
        lengths.extend(float(length) / wavelength for length in norm3(b - a))
        tags.extend([wire.tag] * n)
    return centres, lengths, tags


def _element_currents_and_charges(
    solver: BSplineSolver, mesh: _Mesh, coeffs: np.ndarray, omega: float
):
    """Per deck element: the current at its centre and the charge density there.

    The current is the mean of the element's two end-knot currents, which is
    momwire's own element convention (``_ElementCurrents``).  The charge
    density is ``q = −(1/jω)·dI/ds`` evaluated AT the centre through
    :meth:`~momwire.bspline.BSplineSolver.current_slopes` — differentiated in
    the basis rather than around it, so the printed C/m is the one this
    expansion actually carries rather than a difference of two samples of it.

    Both are read along each piece's own arc, which is its ``GW``'s end-1 →
    end-2 direction for every element but those of a card a chain runs
    against (:attr:`_Mesh.reversed_elements`, momwire#2535).  Such an element
    prints MINUS the piece's current, NEC's convention being the card's own
    direction.  Its charge needs no sign: ``dI/ds`` is unchanged when ``I``
    and ``s`` both turn round.

    An element of a PHANTOM wire has no piece to read along, and its row is
    exactly zero (momwire#1139): the wire is not in the solve, so it carries
    no current rather than a small one.  The row is still WRITTEN, because the
    engine's table has one per deck element and this table is gated against
    it.
    """
    knot_currents = solver.currents_at_knots(coeffs)
    centres_per_piece = []
    for piece in mesh.pieces:
        centres_per_piece.append(piece.element_centres())
    # A deck element cut at z = 0 (momwire#1281) reads its charge at its OLD
    # centre, one extra sample appended to the half that holds it; that half
    # has one element, so its own centre stays at index 0 and is unread.
    for split in mesh.split_elements.values():
        centres_per_piece[split.centre_piece] = np.append(
            centres_per_piece[split.centre_piece], split.centre_s
        )
    slopes = solver.current_slopes(coeffs, centres_per_piece)

    # momwire#1420: each piece's knot array converted once, not once per
    # element; the per-element arithmetic is unchanged, scalar for scalar.
    knot_currents = [np.asarray(k) for k in knot_currents]
    jw = 1j * omega
    split_elements = mesh.split_elements
    reversed_elements = mesh.reversed_elements
    currents, charges = [], []
    for index, (piece_index, element) in enumerate(mesh.element_of):
        if piece_index == _NO_PIECE:
            currents.append(0j)
            charges.append(0j)
            continue
        split = split_elements.get(index) if split_elements else None
        if split is not None:
            first = knot_currents[split.lower][0]
            last = knot_currents[split.upper][-1]
            currents.append(0.5 * (first + last))
            charges.append(-slopes[split.centre_piece][-1] / jw)
            continue
        knots = knot_currents[piece_index]
        current = 0.5 * (knots[element] + knots[element + 1])
        currents.append(-current if index in reversed_elements else current)
        charges.append(-slopes[piece_index][element] / jw)
    return currents, charges


def _far_ground(deck: Nec5Deck, medium: GroundMedium | None) -> Ground:
    """The environment in the far-field readout's own vocabulary.

    Three shapes and no fourth: ``pec`` is the geometric image, ``free`` is no
    image at all, and a MEDIUM is that image weighted by the Fresnel
    coefficients of it.  The name is the PORTAL's for a family of ground
    models and not a claim about which integral answered the near field — the
    far field of a Sommerfeld solve is a Fresnel-weighted image in NEC too
    (the reflected wave is a plane wave at infinity), which is why one shape
    covers both halves here.

    Which is also why the two finite rungs spell that shape differently while
    reaching the same arithmetic.  ``refl`` and ``sommerfeld`` are ONE branch
    in ``_far_moments`` — both fall through to ``_image_coeffs``, and the seam
    gates that they answer bit for bit — so the choice between them buys
    nothing but a name, and a name is worth spending on the truth.  ``GN 0``
    says ``sommerfeld`` because a Sommerfeld integral really did answer its
    near field and the far field is that same run's.  ``GD`` says ``refl``
    because nothing Sommerfeld happened anywhere in its solve: the currents
    came off a PEC image (:func:`_solver_for`) and the only thing the medium
    ever did was weight the reflection.  Claiming otherwise in a served run's
    own vocabulary would be the banner's lie repeated where nobody forced it —
    the captures make the ENGINE print ``SOMMERFELD SOLUTION`` over a ``GD``
    run and this seam reproduces that byte for byte, but it does not have to
    believe it.
    """
    if isinstance(deck.ground, Nec5PerfectGround):
        return Ground("pec")
    if medium is None:
        return Ground("free")
    if isinstance(deck.ground, Nec5MininecGround):
        return Ground("refl", medium.eps_r, medium.sigma)
    return Ground("sommerfeld", medium.eps_r, medium.sigma)


def _pattern_rows(
    thetas: np.ndarray,
    phis: np.ndarray,
    e_theta: np.ndarray,
    e_phi: np.ndarray,
    g_v: np.ndarray,
    g_h: np.ndarray,
    below_horizon: np.ndarray | None,
    floor_scale: float,
    range_m: float,
    range_phase_deg: float | None,
) -> tuple[PatternRow, ...]:
    """The ``(n_theta, n_phi)`` grid's rows, phi-major as the printout walks
    them (every theta of the first phi, then the next phi).

    This was a per-point loop over the scalar readouts until momwire#1448,
    and on a small deck SimNEC paid more for it than for the solve. It is now
    the same arithmetic over the whole grid at once — the grid forms in
    :mod:`momwire._far_readout` are the scalar ones operation for operation
    (that module's note says how the bits are kept) — and every printed-digit
    rule the loop carried is a mask here, applied in the loop's order.
    """
    # Phi-major, the printed order: row r is (theta[r % n_theta], phi[r // n_theta]).
    n_theta, n_phi = len(thetas), len(phis)
    et = e_theta.T.ravel()
    ep = e_phi.T.ravel()
    # A component that is EXACTLY zero — the vertical's zenith, a linear
    # dipole's co-polar null, where a spherical unit vector has an exactly
    # zero component and every moment term cancels term for term — still
    # carries the sign of its zeros out of the sum, and ``atan2(-0.0, 0.0)``
    # prints ``-0.00`` where the capture prints ``0.00``.  The angle of zero
    # is not a number; normalize the zero rather than invent an angle for it.
    #
    # ...and a component that is merely dust is zeroed outright, for the same
    # reason one decimal further down: its magnitude and its phase are both
    # noise, and they move with thread count and process history (momwire#578,
    # class A — 92.5% of the moving lines). Done BEFORE the polarisation so
    # the ellipse is formed from what the row actually prints. An exact zero
    # is under this floor too, so the one mask carries both rules; either way
    # the component becomes a POSITIVE ``0j``, which is what the ``0.00``
    # phase needs.
    #
    # Zeroing one component does not blank the row's TILT: with ``a = 0`` the
    # tilt is ``½·atan2(±0.0, -b²)``, and the sign of that zero is the sign of
    # ``cos δ``, so the row prints TILT +90 or -90 by the phase of E(PHI). The
    # grid form keeps that signed zero because it is the same IEEE product.
    # (0010's capture prints -90 on its exact-zero ``phi = 0`` row and +90 on
    # the dust rows after it, whose own phase it kept; this seam zeroes that
    # dust, so it prints -90 on all of them, as it did before #1448 too.)
    et = np.where(et.real * et.real + et.imag * et.imag <= _PRINTED_DUST_FLOOR2, 0j, et)
    ep = np.where(ep.real * ep.real + ep.imag * ep.imag <= _PRINTED_DUST_FLOOR2, 0j, ep)
    below = None
    if below_horizon is not None and below_horizon.any():
        # Rows the engine does not compute (see the caller) are not computed
        # here either: zeroed going in, and overwritten coming out.
        below = np.tile(below_horizon, n_phi)
        et[below] = 0j
        ep[below] = 0j
    et_mag = _libm(abs, et)
    ep_mag = _libm(abs, ep)
    et_deg = _phase_deg_grid(et)
    ep_deg = _phase_deg_grid(ep)
    axial, tilt, sense = _polarisation_grid(
        et_mag, ep_mag, et_deg, ep_deg, floor_scale, linear_below=_AXIAL_PRINTS_ZERO
    )
    if range_phase_deg is not None:
        et_mag, ep_mag = et_mag / range_m, ep_mag / range_m
        et_deg = et_deg + range_phase_deg
        ep_deg = ep_deg + range_phase_deg
    g_v_rows = g_v.T.ravel()
    g_h_rows = g_h.T.ravel()
    vert = _gain_db_grid(g_v_rows)
    hor = _gain_db_grid(g_h_rows)
    total = _gain_db_grid(g_v_rows + g_h_rows)
    if below is not None:
        # The licensed engine's all-zero row (see the caller): its gains are
        # already at the floor (the caller zeroed g_v/g_h), and everything
        # else prints 0, with no range phase added to it.
        for column in (axial, tilt, et_mag, et_deg, ep_mag, ep_deg):
            column[below] = 0.0
        sense[below] = ""
    theta_col = np.tile(thetas, n_phi).tolist()
    phi_col = np.repeat(phis, n_theta).tolist()
    return tuple(
        map(
            PatternRow,
            theta_col,
            phi_col,
            vert.tolist(),
            hor.tolist(),
            total.tolist(),
            axial.tolist(),
            tilt.tolist(),
            sense.tolist(),
            et_mag.tolist(),
            et_deg.tolist(),
            ep_mag.tolist(),
            ep_deg.tolist(),
        )
    )


def _pattern(
    request: Nec5FarFieldRequest,
    solver: BSplineSolver,
    coeffs: np.ndarray,
    ground: Ground,
    frequency_mhz: float,
    wavelength: float,
    p_in: float,
    lower_k: complex | None = None,
    *,
    ground_z: float = 0.0,
    cliff=None,
    p_radiated: float | None = None,
    nec4_average: bool = False,
) -> PatternBlock:
    """One ``RP 0`` card's answer.

    A card with one theta or one phi (``NTH = 1`` or ``NPH = 1``) does not
    read XNDA's A digit (momwire#1962: no average-gain trailer at A = 1 or 3,
    and A = 2 prints its rows, exactly as at A = 0, whatever the step on
    either axis). Measured black-box on x13, and on licensed NEC-4.2 too
    (``tests/fixtures/nec42_rp_normalized_gain/``' cut and phicut decks, at
    N = 0 and N = 5), so it holds on both slots.

    ``nec4_average``: whether the average itself keeps what the NEC-4.2 slot
    has always printed, which no NEC-4.2 capture yet measures. The NEC-5
    engine's average (False) is the trapezoid rule in phi
    (:func:`~momwire._far_readout.average_gain`'s ``trapezoid_phi``,
    ``tests/fixtures/rp_average_quadrature/``), NaN over a zero step.

    ``ground_z`` and ``cliff`` are the NEC-4.2 slot's (momwire#1295), which
    shares this row builder: its decks may put the interface anywhere, and a
    ``GD`` card reflects the far field off its second medium on every ``RP``
    (:func:`~momwire._far_readout._far_moments` ``cliff``).  The NEC-5 seam
    passes neither, so its interface is ``z = 0`` and it has no cliff.

    The moments, the E components and the polarisation ellipse are the
    portal's — one owner for the far-field readout — and the two conventions
    a reader would want checked are checked against captures: the printed E
    is ``r·E`` in volts (0010's 8.89384E+01 at ``theta = 90`` gives
    ``4πr²·|E|²/2η / P_in`` = 1.650 = 2.18 dB, the HOR column on that row),
    and a gain below NEC's own ``DB10`` floor prints -999.99 with a blank
    SENSE (0013's zenith row, where both components are 1e-13 dust).

    Negative theta needs no special case: 0044 sweeps 90 degrees down to -90
    and its rows are what the spherical formulae give when a negative theta
    is put straight into them (the E(THETA) phase flips by 180 across the
    zenith, 87.28 to -92.72, which is theta_hat turning over).

    Neither does the HORIZON, and that is the ground rung's own evidence.
    0044 over perfect ground prints its PEAK, 5.15 dB, at theta = 90; 0047,
    the same wire over 13/0.005 earth, prints -999.99 there and 0.06 dB from
    the capture at every other angle of the same cut.  Nothing here tests for
    grazing incidence: the Fresnel coefficients go to -1 as theta_i goes to
    90, the direct wave and its weighted image cancel term for term, and the
    null falls out of ``_far_moments`` on the row the capture put it.

    Nor does a BURIED wire, since momwire#570.  ``_far_moments`` carries an
    element below the interface to the far zone through the transmitted
    Fresnel factors rather than through an image, so this function asks
    nothing about which side of the plane the current is on and there is no
    branch here to keep equal with the portal's.  The horizon row goes to
    -999.99 for the same reason it does above ground: every transmitted
    factor vanishes with ``cos theta``.  The soil's absorption is in the
    pattern itself — a deep element's contribution decays with its depth —
    and NOT in the power budget, which follows NEC's books and reports the
    input power minus the structure's own loss.
    """
    thetas = request.theta0_deg + request.d_theta_deg * np.arange(request.n_theta)
    phis = request.phi0_deg + request.d_phi_deg * np.arange(request.n_phi)
    k = 2.0 * math.pi / wavelength
    # The far-field sources: the solved current integrated along each
    # segment (`_ElementCurrents.far_elements`, momwire#1664).
    # A cliff's medium is picked per SEGMENT, at its midpoint (`seg_mid`).
    mid, moment, seg_mid = solver.far_elements(coeffs, segment_mids=True)
    e_theta, e_phi, g_v, g_h = pattern_fields(
        mid,
        moment,
        k,
        thetas,
        phis,
        ground,
        ground_z,
        frequency_mhz * 1e6,
        p_in,
        cliff=cliff,
        cliff_mid=seg_mid,
    )
    # Over ANY ground a direction below the horizon (θ > 90°) is not computed:
    # the licensed engine prints the row as all zeros, gains at the -999.99
    # floor and phases 0.00, with or without a range (momwire#1237, captured
    # over GN 1 and GN 2 at RFLD 0 and 1000). EZNEC's patterns stop at the
    # horizon, so no EZNEC capture carries such a row. Zeroed before the
    # average-gain sum, which then integrates what the engine printed.
    below_horizon = (thetas > 90.0 + 1e-9) if ground.kind != "free" else None
    if below_horizon is not None and below_horizon.any():
        g_v = np.where(below_horizon[:, None], 0.0, g_v)
        g_h = np.where(below_horizon[:, None], 0.0, g_h)
    floor_scale = 1.0 / wavelength

    # RFLD > 0 (momwire#1230, SimNEC's RP): the licensed printout divides
    # each E by the range and adds the phase of exp(-jkR) to each E phase in
    # DEGREES, without re-wrapping the sum (it prints -332.80), so a
    # component at zero prints the bare shift. k is the engine's own
    # (wavelength at c = 299.8 MHz*m: the SI c prints -164.24 where the
    # capture prints -164.02). The gains do not move. RFLD = 0 takes no
    # arithmetic at all, so every EZNEC capture stays byte for byte.
    range_m = request.range_m
    if range_m:
        range_phase_deg = math.degrees(
            math.atan2(-math.sin(k * range_m), math.cos(k * range_m))
        )
    else:
        range_phase_deg = None

    # XNDA's D digit (momwire#1503): 1 asks for DIRECTIVE gains in the rows,
    # the same pattern normalised to the RADIATED power rather than the input
    # power -- measured black-box on the NEC-5 engine with a 40 ohm load in
    # the wire (76.9 % efficiency): every row moves by 10*log10(Pin/Prad) and
    # the average-gain trailer does not move (it stays a power gain). Only a
    # caller that passes the budget's radiated power can ask for it.
    directive = p_radiated is not None and request.xnda // 10 % 10 == 1
    g_v_rows, g_h_rows = g_v, g_h
    if directive:
        scale = p_in / p_radiated if p_radiated > 0 else 0.0
        g_v_rows, g_h_rows = g_v * scale, g_h * scale
    rows = _pattern_rows(
        thetas,
        phis,
        e_theta,
        e_phi,
        g_v_rows,
        g_h_rows,
        below_horizon,
        floor_scale,
        range_m,
        range_phase_deg,
    )

    ranged = {"range_m": range_m, "range_phase_deg": range_phase_deg} if range_m else {}
    if directive:
        ranged["directive"] = True
    kind = request.xnda // 100 % 10
    if kind:
        ranged.update(
            _normalized_gains(kind, rows, g_v_rows + g_h_rows, request.gnor_db)
        )
    if range_m and lower_k is not None:
        # Over a finite ground the range form adds the LOWER medium's
        # exp(-j k_m R)/R (momwire#1237, captured over GN 0, GN 2 and GD; a
        # PEC ground prints no such line), at k_m = k·sqrt(eps_c).
        kr = lower_k.real * range_m
        ranged["lower_range_mag"] = math.exp(lower_k.imag * range_m) / range_m
        ranged["lower_range_phase_deg"] = math.degrees(
            math.atan2(-math.sin(kr), math.cos(kr))
        )
    average_digit = request.xnda % 10
    if request.n_theta == 1 or request.n_phi == 1:
        # A single cut on either axis averages nothing, on the NEC-5 engine
        # and on NEC-4.2 alike: the card prints as at A = 0 (momwire#1962,
        # the docstring above).
        average_digit = 0
    if average_digit == 0:
        # XNDA's A digit asks for the average gain; 1000 (0010, 0044) does
        # not and 1001 (0013, 0035) does.  So do 1003 (4nec2's default, the
        # same printout as 1001) and 1002, which prints the trailer with no
        # rows (momwire#1503, measured black-box on the NEC-5 engine).
        return PatternBlock(rows=rows, **ranged)
    if average_digit == 2:
        rows = ()
    average, solid = average_gain(
        g_v + g_h,
        thetas,
        request.d_theta_deg,
        request.d_phi_deg,
        request.n_phi,
        trapezoid_phi=not nec4_average,
    )
    return PatternBlock(
        rows=rows,
        **ranged,
        average_power_gain=average,
        solid_angle_pi=abs(solid) / math.pi,
        power_radiated_4pi=average * p_in,
    )


def _normalized_gains(
    kind: int, rows: tuple[PatternRow, ...], total: np.ndarray, gnor_db: float
) -> dict:
    """XNDA's N digit: the NORMALIZED GAIN table's cells, for
    :class:`PatternBlock`.

    Read off licensed x13 printouts of synthetic decks
    (``tests/fixtures/rp_normalized_gain/``; the five N are the public NEC-2
    user's manual's): each cell is the row's gain in dB, at the rows' own
    ``-999.99`` floor, less the NORMALIZATION FACTOR, which is the RP card's
    GNOR in dB when it is nonzero and otherwise the table's largest gain, so
    the peak cell prints ``0.00`` and a cell a hair under it ``-0.00``. The
    gains are the rows' (directive under D = 1, the factor then directive
    too; zero below the horizon over ground), computed BEFORE A = 2 drops
    the rows, which still prints the table.

      1  major axis gain   the total over 1 + AR², AR the row's axial ratio
      2  minor axis gain   the total times AR² over 1 + AR²
      3  vertical gain     the VERT. column
      4  horizontal gain   the HOR. column
      5  total gain        the TOTAL column

    The polarisation ellipse splits the total power gain between its axes
    as AR² : 1. A LINEAR row (axial ratio printed 0) has no minor axis here,
    so its minor-axis gain is the floor; x13 prints its own round-off there
    instead (-164.43 dB on a tilted dipole), which no other solver's dust
    reproduces, and on a linear antenna the whole N = 2 table is that dust.
    """
    if kind in (1, 2):
        ar = np.array([row.axial_ratio for row in rows])
        ar2 = ar * ar
        share = 1.0 + ar2
        gains = total.T.ravel()
        gains = gains / share if kind == 1 else (gains * ar2) / share
        db = _gain_db_grid(gains).tolist()
    else:
        field = {3: "vert_db", 4: "hor_db", 5: "total_db"}[kind]
        db = [getattr(row, field) for row in rows]
    factor = gnor_db if gnor_db != 0.0 else max(db)
    return {
        "normalized_kind": kind,
        "normalization_db": factor,
        "normalized": tuple(
            (row.theta_deg, row.phi_deg, gain - factor)
            for row, gain in zip(rows, db, strict=True)
        ),
    }


def _near_field(
    request: Nec5NearFieldRequest,
    solver: BSplineSolver,
    coeffs: np.ndarray,
    deck: Nec5Deck,
    mesh: _Mesh,
    wavelength: float,
    medium: GroundMedium | None,
) -> NearFieldBlock:
    """One ``NE``/``NH`` card's answer, over all four ground cards.

    The readout, the composition and the ground remainder are the ones every
    seam shares (:mod:`momwire._near_readout`, momwire#1336): this function
    owns the grid, which ground the composition is over, and the units.

    THE GRID is :func:`_grid_points`', shared with the refusal so that the
    points a table prints and the points a refusal inspects are one list.

    THE GROUND is the solve's, with one dialect exception:

      ``GN -1``  the elements alone
      ``GN 1``   the elements plus their geometric mirror
      ``GN 0``   ``direct + C₂·image + remainder``, ε̃ off the Sommerfeld solve
      ``GD``     the same, ε̃ off the deck's medium (the currents are the
                 PEC-image solve's; the near field is still in the medium)

    THE UNITS.  Volts and amps per metre at the point, PEAK, in whatever basis
    the deck's own ``EX`` card set — nothing is scaled.  EZNEC writes
    ``1.414214`` for 1 A and its GUI divides the printed field back down by
    √2 to display RMS (0107: 6.6673E+02 printed, 471.465 shown).

    A component the geometry kills exactly — ``EY`` everywhere on an
    axis-symmetric vertical's grid, ``HX`` and ``HZ`` on the same one — comes
    out of the sum as a signed zero or as fill round-off, and the angle of a
    zero is not a number.  Floored at the portal's own bar and printed as
    ``0.0000E+00     0.00``, which is what the captures print in those columns
    (0109's whole ``EY`` column, 0111's ``HZ``).  The engine's own finite-ground
    tables print interpolation DUST in those columns instead (0110's ``EY`` at
    1.7342E-02 of a 1.5E+01 table), which is why the served envelopes gate them
    by magnitude and never by phase.
    """
    points = _grid_points(request)
    k = 2.0 * math.pi / wavelength
    radius = min(piece.radius for piece in mesh.pieces)
    elements = solver.element_currents(coeffs, subdiv=_NEAR_FIELD_SUBDIV)
    # `GD` evaluates its near field IN its medium though its currents were
    # solved over a PERFECT image; that medium is handed over here and only
    # here (module docstring, "One near field, four grounds and one point").
    ground = near_ground(
        solver,
        medium=(medium.eps_r, medium.sigma)
        if isinstance(deck.ground, Nec5MininecGround)
        else None,
    )
    field = near_field_at(
        points,
        elements,
        k,
        radius,
        request.magnetic,
        ground,
        solver.omega,
        counts=element_counts(solver),
        subdiv=_NEAR_FIELD_SUBDIV,
    )

    return near_field_block(points, field, request.magnetic)


def near_field_block(points, field, magnetic: bool) -> NearFieldBlock:
    """The rows both EZNEC slots print a near field as (NEC-5's layout, which
    NEC-4.2 shares to the byte): one row per point, each component floored
    at ``_FIELD_FLOOR2`` before its magnitude and phase are read, because the
    angle of a zero is not a number."""
    rows = []
    for point, value in zip(points, field, strict=True):
        cells = [complex(component) for component in value]
        for index, cell in enumerate(cells):
            if cell.real * cell.real + cell.imag * cell.imag <= _FIELD_FLOOR2:
                cells[index] = 0j
        rows.append(
            NearFieldRow(
                point=(float(point[0]), float(point[1]), float(point[2])),
                magnitudes=tuple(abs(cell) for cell in cells),
                phases_deg=tuple(
                    math.degrees(math.atan2(cell.imag, cell.real)) for cell in cells
                ),
            )
        )
    return NearFieldBlock(rows=tuple(rows), magnetic=magnetic)


# --------------------------------------------------------------------------
# the unit
# --------------------------------------------------------------------------


def _check_basis_can_host(
    mesh: _Mesh,
    ground: Mapping[str, object],
    basis: str,
    solver_class: type,
) -> None:
    """Refuse BY NAME what this basis cannot do with this deck.

    Every sentence here is a refusal momwire would raise anyway, moved
    forward one step so it arrives as a printout rather than as the internal
    error :func:`~momwire.dropin.nec5._shell.main` writes when nothing has a
    sentence.  The prose is not written here: it is read off the solver's own
    :class:`~momwire._capabilities.Capabilities` row, which exists so a
    consumer stops keeping its own copy of what each family serves.

    Four things a capture actually asks for and some basis cannot give:

    * a NODE GAP, which only a K >= 3 apex still needs after momwire#603 U1
      (0013 and 0033) — no family that reaches this seam refuses one today,
      momwire#603 having given razor the port as well, so the gate below
      reads the row rather than naming a family;
    * a gap ON THE KNOT the deck named, which the sinusoidal family does not
      place — it snaps to the nearest segment centre — and which is the only
      one of the four whose absence is otherwise SILENT (momwire#611);
    * ground CONTACT over a finite ground.  The gate below asks the row,
      and since momwire#624 lifted razor's refusal no family that reaches
      this seam declares one: the tree's remaining contact refusal is
      ``contact+refl-coef`` and this dialect's finite grounds are Sommerfeld
      (:func:`_ground_kwargs`);
    * an INERT one-segment ``GW`` — one junctioned at neither end, which the
      razor family refuses because it carries no basis and would scatter
      nothing (momwire#608) — the only one of the three with no capability
      cell to read, so it is asked of the roster by the shape of the deck
      instead.

    That third rule used to refuse EVERY one-segment ``GW``, and cost this
    seam five captures.  A one-segment wire that meets another wire at one
    end or both carries the junction tents an interior segment carries, so it
    is served; :func:`_inert_pieces` is the narrowed question, and
    ``test_eznec_one_segment_wire.py`` gates it against what ``RazorSolver``
    itself refuses rather than trusting two copies of one rule to stay equal.
    """
    if mesh.gaps and not solver_class.capabilities.node_gaps:
        site = mesh.gaps[0]
        raise ServeRefusal(
            f"{site.at.tag},{site.at.written} needs a series source AT a node "
            f"where {len(mesh.junctions[0]) if mesh.junctions else 0} wires "
            f"meet, and basis {basis!r} has no node port: "
            f"{solver_class.capabilities.refusal('node_gaps')}"
        )

    # Every delta gap this seam writes sits on a KNOT — an interior knot, a
    # junction's through-current knot, or a grounded wire end at arclength 0
    # — because that is what a node address means in this dialect.  A family
    # that resolves a `feeds` arclength to the nearest segment CENTRE answers
    # half a segment away and raises nothing (momwire#611), which is the one
    # failure shape a refusal-by-name exists to prevent: the printout would
    # be well-formed, plausible, and about a different antenna.  Measured
    # before it was closed: 75 of the 77 servable captures would have moved,
    # every one of them by exactly 0.500 h.
    if not solver_class.capabilities.knot_feeds:
        crossing = next((site for site in mesh.feeds if site.crossing), None)
        if crossing is not None:
            raise ServeRefusal(
                _REFUSE_CROSSING_SOURCE_NO_KNOT.format(
                    at=f"{crossing.at.tag},{crossing.at.written}", basis=basis
                )
            )
    if mesh.feeds and not solver_class.capabilities.knot_feeds:
        site = mesh.feeds[0]
        raise ServeRefusal(
            f"{site.at.tag},{site.at.written} puts a series source AT a node, "
            f"and basis {basis!r} does not place a gap there: "
            f"{solver_class.capabilities.refusal('knot_feeds')}"
        )

    # A contact site over a ground the solver is given a MEDIUM for — the
    # `ground_eps` key and nothing else, because that key is exactly what
    # separates the two finite rungs from the two that solve over a perfect
    # image (:func:`_ground_kwargs`).
    if "ground_eps" in ground and any(site.contact for site in mesh.sites):
        reason = solver_class.capabilities.refusal("contact", "sommerfeld")
        if reason is not None:
            site = next(site for site in mesh.sites if site.contact)
            raise ServeRefusal(
                f"{site.at.tag},{site.at.written} stands a wire END in a "
                f"FINITE ground plane and basis {basis!r} does not serve "
                f"that: {reason}"
            )

    # A BURIED wire under a ground the solver is given a MEDIUM for. Same
    # `ground_eps` key as the contact check above, for the same reason: only a
    # real lower half-space can have a wire IN it, and a `GD`/perfect image has
    # none, so a wire below THAT plane is a different (and separately refused)
    # geometry.
    #
    # Which cell to ask about is a geometry question this seam can answer, and
    # it asks `_medium_spec` rather than re-deriving it: a junction whose
    # shared point is in the plane, with two or more members and at least one
    # reaching above it, is the DECLARED-crossing case and has its own
    # sentence (momwire#850); anything else buried is the base `buried` cell.
    # Two spellings of that test is how a refusal comes to fire on a deck it
    # was never about, which is momwire#848's lesson in the trunk.
    if "ground_eps" in ground and mesh.pieces:
        gz = float(ground.get("ground_z", 0.0))
        polylines = [piece.points for piece in mesh.pieces]
        below = [
            i
            for i, pl in enumerate(polylines)
            if float(pl[:, 2].min()) < gz - _ground_spec.ground_touch_tol(pl)
        ]
        if below:
            crossing = _medium_spec.grounded_crossing_exemption(
                polylines, gz, mesh.junctions
            )
            cells = ("buried", "crossing_junction") if crossing else ("buried",)
            reason = solver_class.capabilities.refusal(*cells)
            if reason is not None:
                tag = mesh.pieces[below[0]].tag
                raise ServeRefusal(
                    f"wire {tag} runs below a FINITE ground plane and basis "
                    f"{basis!r} does not serve that: {reason}"
                )

    inert = _inert_pieces(mesh, ground)
    if inert and issubclass(solver_class, _NATIVE_LOADING):
        raise ServeRefusal(
            f"wire {mesh.pieces[inert[0]].tag} is one segment long and meets "
            f"no other wire at either end, so basis {basis} has no basis "
            f"function to put on it and it would scatter nothing "
            f"(momwire#608); this deck declares {len(inert)} such GW card"
            f"{'s' if len(inert) > 1 else ''}"
        )


def _inert_pieces(mesh: _Mesh, ground: dict) -> list[int]:
    """Indices of the pieces ``RazorSolver`` cannot put a basis on.

    A one-segment polyline carries no interior knot, so its only possible
    bases are junction tents — one per end that meets something.  An end
    meets something if it is in a junction group, or if it stands in the
    ground plane, where the grounded tent's lower wing is its own image.  A
    one-segment piece with neither is inert: it holds no current, and a solve
    including it is bit-identical to one that omits it.

    The ground question is asked with ``_ground_spec.ground_touch_tol``, which
    is the tolerance ``RazorSolver._ground_ends`` asks it with — the same
    function, not a second number that agrees today.
    """
    joined = {end for group in mesh.junctions for end in group}
    gz = ground.get("ground_z")
    return [
        i
        for i, piece in enumerate(mesh.pieces)
        if piece.n_elements < 2
        and (i, "start") not in joined
        and (i, "end") not in joined
        and not (
            gz is not None
            and any(
                abs(float(point[2]) - gz) <= _ground_spec.ground_touch_tol(piece.points)
                for point in piece.points
            )
        )
    ]


def _loading_row(card: Nec5Load | Nec5Conductivity) -> LoadRow:
    """One ``STRUCTURE IMPEDANCE LOADING`` row, from either load-card shape.

    Dispatches on TYPE rather than a shared field: a :class:`Nec5Load`
    carries a symbolic :class:`~momwire.deck.model.LoadSpec` and a
    :class:`Nec5Conductivity` carries a segment range with no node in it at
    all.  No branch needs a frequency: the printed RESISTANCE / INDUCTANCE /
    CAPACITANCE cells are the LD 0/1 card's own R, L, C (momwire#1085), and
    LD 4's REAL/IMAGINARY cells are its R, X directly -- an impedance
    evaluated at a frequency is a SOLVE question this table never answers.
    """
    if isinstance(card, Nec5Conductivity):
        return LoadRow(
            tag=card.tag,
            node_from=card.segment_from,
            node_thru=card.segment_thru,
            conductivity=card.sigma,
            kind="WIRE",
        )
    if isinstance(card, Nec5DistributedRLC):
        # ``LD 2`` / ``LD 3`` (momwire#1088): the header's own RESISTANCE /
        # INDUCTANCE / CAPACITANCE cells, a field the card wrote as zero
        # printing BLANK, so the numbers are passed as written (0.0
        # included) and :func:`_load_row` decides the cell.
        return LoadRow(
            tag=card.tag,
            node_from=card.segment_from,
            node_thru=card.segment_thru,
            resistance=card.spec.r,
            inductance=card.spec.l,
            capacitance=card.spec.c,
            kind=(
                "SERIES (PER METER)"
                if card.spec.kind == "series"
                else "PARALLEL (PER METER)"
            ),
        )
    spec = card.spec
    if spec.kind == "fixed":
        return LoadRow(
            tag=card.at.tag,
            node_from=card.printed_location,
            node_thru=card.printed_location,
            resistance=spec.r,
            reactance=spec.x or None,
        )
    return LoadRow(
        tag=card.at.tag,
        node_from=card.printed_location,
        node_thru=card.printed_location,
        resistance=spec.r or None,
        inductance=spec.l or None,
        capacitance=spec.c or None,
        kind="SERIES" if spec.kind == "series" else "PARALLEL",
    )


def serve(deck: Nec5Deck, *, basis: str = BASIS, shared: dict | None = None) -> RunData:
    """Solve one rung-1 deck and return everything its printout reports.

    ``basis`` is one of ``momwire.deck._solver.BASES`` — the same names
    antennaknobs' ``--basis`` takes and the same ones the nec2 front end
    resolves, so a deck asked for the same physics through either seam is
    asked for it by the same word (momwire#603 U3).  The default is the one
    this seam shipped with and every committed printout is gated against.

    Raises :class:`ServeRefusal` for a deck :func:`refusal` passed but the
    translation cannot stand behind; call :func:`refusal` first for the
    cheap, card-level answer.  A basis that cannot host THIS deck refuses
    here too, by name, through the same channel — a printout that says which
    basis could not do what is worth more than a traceback EZNEC discards.

    ``shared`` is a stepping ``FR``'s sweep state (momwire#1508): one dict
    for every frequency of one deck, which keeps the fill's
    wavenumber-independent half (:func:`_port_solution`) across them.
    ``None`` is a one-point deck, solved exactly as it always was.
    """
    return _finish(deck, _prepare(deck, basis=basis, shared=shared))


def serve_runs(decks: list[Nec5Deck], *, basis: str = BASIS) -> list[RunData]:
    """Solve a multi-run deck's runs (:func:`split_runs`), sharing one fill and
    factorisation across them (momwire#1395).

    :func:`split_runs` guarantees every run carries the first block's
    structure, ground, loads and frequency; the runs differ only in their
    source values and requests. SimNEC writes exactly that: one run per port,
    1 V there and 1e-10 V on the others, so every run drives the SAME sites.
    Those runs reuse the first run's prepared port solution, and each costs
    only its own drive and tables, as a run does in the licensed engine
    (measured: each extra run there costs about a tenth of the first).

    A run whose sources sit on a different set of sites would be meshed and
    ported differently, so it is served on its own; its answer is then
    exactly what :func:`serve` gives, as is every shared run's.
    """
    answers: list[RunData] = []
    prepared: _Prepared | None = None
    for deck in decks:
        # Every run is refused or served on its own cards, shared or not: a
        # later run's request (an RP range, say) is checked as it always was.
        reason = refusal(deck)
        if reason is not None:
            raise ServeRefusal(reason)
        sites = frozenset(source.at for source in deck.sources)
        if prepared is None or sites != prepared.source_sites:
            prepared = _prepare(deck, basis=basis)
        answers.append(_finish(deck, prepared))
    return answers


@dataclass
class _Prepared:
    """What a run needs from its structure: the solved solver and its port
    solution, with the mesh and stamped sites they were built on. Everything
    here depends on the structure, ground, loads, frequency and WHICH sites
    carry sources, never on the source values (momwire#1395)."""

    structure: Structure
    mesh: _Mesh
    by_address: dict
    cards: tuple
    frequency: float
    wavelength: float
    omega: float
    medium: GroundMedium | None
    solver: object
    solution: object
    source_sites: frozenset
    # MOMWIRE_TIMES: the solve's fill and factor seconds, printed in the
    # MATRIX TIMING of the first run that uses this preparation (0 when off)
    fill_seconds: float = 0.0
    factor_seconds: float = 0.0
    # One deck's advisory memory (momwire#2496): a stepping FR's frequencies
    # share it through ``shared``, and the runs of `serve_runs` through this
    # preparation, so the point-gap advisory speaks once per deck.
    advisories: dict = field(default_factory=dict)


def _prepare(
    deck: Nec5Deck, *, basis: str = BASIS, shared: dict | None = None
) -> _Prepared:
    """The structure half of :func:`serve`: refusals, mesh, fill, factor and
    the per-port solution. ``shared``: :func:`serve`'s."""
    reason = refusal(deck)
    if reason is not None:
        raise ServeRefusal(reason)

    try:
        solver_class, basis_kwargs = basis_entry(basis)
    except ValueError as exc:
        raise ServeRefusal(str(exc)) from None
    if not set(solver_class.capabilities.axes.get("charge_support", ())) - {"point"}:
        # The printout carries a CHARGE DENSITY table, read from the basis at
        # each element centre through `current_slopes`.  Asked of the ROW's
        # charge support (momwire#1336) rather than of the method's presence:
        # a family that leaves its charge as POINT charges at the segment
        # ends (`PulseSolver`) has no density at a centre to print, and one
        # whose row says nothing has not been checked against this table.
        # Every roster entry declares a support with a density today, so
        # this is a refusal waiting for a family, not one a deck can reach;
        # `test_eznec_basis_choice.py` holds the row and the method equal.
        raise ServeRefusal(
            f"basis {basis!r} cannot answer this dialect: its printout "
            f"carries a CHARGE DENSITY table, q = -(1/jw)*dI/ds at each "
            f"element centre, and this family's charge support has no "
            f"density there to read"
        )
    if deck.wire_conductivity or deck.wire_distributed_rlc:
        # Asked of the ROW rather than left to the constructor: an
        # unsupported family either has no `wire_conductivity` parameter at
        # all (a bare `TypeError`, momwire#1082) or silently ignores it, and
        # this seam's other basis refusals all arrive as a named
        # `ServeRefusal` rather than either of those.
        reason = solver_class.capabilities.refusal("wire_loading")
        if reason is not None:
            cards = []
            if deck.wire_conductivity:
                cards.append("LD 5 sets a wire conductivity")
            kinds = {card.spec.kind for card in deck.distributed_rlc}
            cards += sorted(
                "LD 2 sets a per-unit-length series RLC"
                if kind == "series"
                else "LD 3 sets a per-unit-length parallel RLC"
                for kind in kinds
            )
            raise ServeRefusal(
                f"{' and '.join(cards)} and basis {basis!r} does not "
                f"serve wire loading: {reason}"
            )

    structure = structure_of(deck)
    mesh = build_mesh(deck, structure, solver_class=solver_class)
    # Read before the loads loop below (nec2's own `_lumped_loads` reads it
    # the same way): a load's `LoadSpec` is SYMBOLIC on the deck model — `LD`
    # may precede `FR` in card order — so it is stamped at the frequency
    # here, in the serve path, not at parse time (momwire#1085).
    frequency = float(deck.frequency_mhz or 0.0)
    frequency_hz = frequency * 1e6

    by_address = {site.at: site for site in mesh.sites}
    for load in deck.loads:
        by_address[load.at].load += load.spec.impedance(frequency_hz)
    for source in deck.sources:
        by_address[source.at].driven = True
    _check_one_port_per_drive(deck, by_address)
    _check_pinned_phantoms(deck, by_address)

    wavelength = SPEED_OF_LIGHT_MHZ_M / frequency
    omega = 2.0 * math.pi * frequency * 1e6

    medium = _medium(deck.ground, wavelength)
    _check_basis_can_host(mesh, _ground_kwargs(deck, medium), basis, solver_class)
    cards = _cards(deck, structure, mesh)
    # The extended kernel by default (momwire#1326): NEC-5's kernel behaves as
    # EK-on and the dialect has no card for it, so this seam solves EK-on
    # unless the basis or the deck cannot take it, and then falls back to the
    # reduced kernel with an `ExtendedKernelDefault` advisory, not a refusal.
    # Buried wires on a B-spline, razor or Sin-Galerkin basis: extended above
    # ground, reduced on the buried wires, same advisory (momwire#1170 stage
    # 0, momwire#1614, momwire#1626).
    try:
        solver = _solver_for(
            deck,
            mesh,
            wavelength,
            medium,
            solver_class,
            basis_kwargs,
            extended_kernel=True,
            extended_kernel_default=True,
            basis_name=basis,
        )
    except NotImplementedError as exc:
        # The crossing serve's scope (momwire#524 phase 2: one above member,
        # no other junction on the above side) is stated by the solver as
        # NotImplementedError; on this seam that is a refusal by name, not
        # an INTERNAL ERROR frame (momwire#667).
        raise ServeRefusal(str(exc)) from None
    except ValueError as exc:
        # A wire listed twice that the constructor cannot merge (momwire#1042)
        # is a statement about the deck, refused by name in its GW tags, not
        # an INTERNAL ERROR frame (momwire#2107).
        duplicate = getattr(exc, "duplicate", None)
        if duplicate is not None:
            named, copy = _duplicate_tags(duplicate, mesh)
            raise ServeRefusal(
                f"the GW wires of {named} are one wire listed twice, and "
                f"{duplicate.why}, so they cannot be merged into one conductor: "
                f"delete the copy (tag {copy}), or make the two copies "
                f"identical - momwire#1042"
            ) from None
        _refuse_if_ends_in_plane(exc)
        _refuse_if_grazing(exc)
        raise
    _thread_policy.measured(*_solve_size(mesh, medium))
    times = _times.current()
    fill_seconds = factor_seconds = 0.0
    try:
        if times is None:
            solution = _port_solution(solver, shared)
        else:
            fill0, factor0 = times.elapsed_ms("fill"), times.elapsed_ms("factor")
            with _times.stage("fill"):
                solution = _port_solution(solver, shared)
            fill_seconds = (times.elapsed_ms("fill") - fill0) / 1e3
            factor_seconds = (times.elapsed_ms("factor") - factor0) / 1e3
    except StandOffFloorError as exc:
        # The basis is built in the solve, so the stand-off floor (momwire#865)
        # is met here: a statement about the deck's geometry, refused by name
        # as the NEC-4.2 slot refuses it, not an INTERNAL ERROR frame.
        raise ServeRefusal(str(exc)) from None
    except NotImplementedError as exc:
        # The same crossing-serve scope as the constructor's, met where a
        # basis builds its junctions in the solve (bs2: a spread of radii
        # among the buried members AT a crossing node, census 11-17; one
        # member there with other buried wires at depth is served since
        # momwire#2192), refused by name in the same sentence the
        # executables print, not an INTERNAL ERROR frame.
        raise ServeRefusal(str(exc)) from None
    except ValueError as exc:
        _refuse_if_ends_in_plane(exc)
        _refuse_if_grazing(exc)
        raise
    return _Prepared(
        structure=structure,
        mesh=mesh,
        by_address=by_address,
        cards=cards,
        frequency=frequency,
        wavelength=wavelength,
        omega=omega,
        medium=medium,
        solver=solver,
        solution=solution,
        source_sites=frozenset(source.at for source in deck.sources),
        fill_seconds=fill_seconds,
        factor_seconds=factor_seconds,
        advisories={} if shared is None else shared.setdefault("advisories", {}),
    )


def _solve_size(mesh: _Mesh, medium: GroundMedium | None) -> tuple[int, int, int]:
    """The executable's three measures of a solve (`threads_for`): its size,
    its crossing block's above x below segments, and a wholly-buried run's
    segments squared. Segments stand in for basis functions, which every
    family here has within a few of (the rule's steps are at 128 and 384)."""
    above = below = 0
    for piece in mesh.pieces:
        segments = piece.n_elements
        if medium is not None and float(np.mean(piece.points[:, 2])) < 0.0:
            below += segments
        else:
            above += segments
    if not below:
        return above, 0, 0
    if above:
        return above + below, above * below, 0
    return below, 0, below * below


def _duplicate_tags(duplicate, mesh: _Mesh) -> tuple[str, int]:
    """``(named, copy tag)`` for a wire listed twice that the solver cannot
    merge (momwire#2107; ``duplicate`` is its ValueError's
    ``_wire_spec.DuplicateWireRefusal``): the deck's own ``GW`` tags, which
    :func:`_prepare` refuses in. The solver's wires are the mesh's pieces,
    one for one (:func:`_solver_for`), and a piece carries its card's tag."""
    first = mesh.pieces[duplicate.twin].tag
    copy = mesh.pieces[duplicate.copy].tag
    return (f"tags {first} and {copy}" if first != copy else f"tag {first}"), copy


def _refuse_if_ends_in_plane(exc: ValueError) -> None:
    """:class:`ServeRefusal` for a buried wire that ends in the ground plane
    with no crossing junction there (momwire#2057).

    The solver's interface check says it in a sentence about the deck's
    geometry (``_medium_spec._REFUSE_ENDS_IN_PLANE``), raised as ValueError
    from the constructor, which this seam printed as an INTERNAL ERROR frame.
    The shape that reaches it is a junction of buried wires whose ends meet at
    z = 0 with nothing above it to cross to; a lone buried wire's free end in
    the plane is read as ending in the soil and served (momwire#2222). Any
    other ValueError passes.
    """
    if _medium_spec.is_ends_in_plane_refusal(exc):
        raise ServeRefusal(str(exc)) from None


def _refuse_if_grazing(exc: ValueError) -> None:
    """:class:`ServeRefusal` for a buried plan's grazing-floor refusal.

    The below/below plan (and the cross block's) refuses a deck whose pairs
    graze the interface below the grid's floor, in a sentence about the
    deck's geometry (``_below_interface.BURIED_GRAZING_REFUSAL``). It is
    raised as ValueError inside the fill, which this seam printed as an
    INTERNAL ERROR frame until the 11-17 census (bs2, a deck whose grazing
    pairs lie inside the Sommerfeld range cap); the NEC-4.2 slot and the
    executables print it as the refusal it is. Any other ValueError passes.
    """
    if _below_interface._is_grazing_refusal(exc):
        raise ServeRefusal(str(exc)) from None


def _port_solution(solver, shared: dict | None):
    """``solver.compute_port_solution()``, sharing the fill's
    wavenumber-independent half across a stepping ``FR``'s frequencies
    (momwire#1508).

    Every frequency still gets its OWN solver, built by the one-point path
    (:func:`_prepare`), so everything that moves with frequency — the
    loads' impedances, the ground's ε̃(ω), networks and lines, the wire
    loading — is stamped per step exactly as a one-point deck stamps it.
    What is shared is what the solvers' own swept entry points share
    (``RazorSolver._port_solutions_swept``): razor's
    ``_assemble_Z_prepare`` — the wing/path stencils and the closed-form
    static segment moments — built once and replayed per frequency through
    ``compute_port_solution(prepared=...)``, the composition that method is
    documented to be. It is keyed on the geometry it was built from (a
    frequency that meshes differently builds its own) and on the kernel,
    and taken only where the solver's ``compute_port_solution`` is
    razor's own rather than a subclass's.

    Every other family, and razor's subclasses, solve as a one-point deck
    does; their per-frequency caches (the Sommerfeld grids and anchors) are
    shared by running every step in this one process.
    """
    if shared is None:
        return solver.compute_port_solution()
    from ...razor import RazorSolver

    if (
        type(solver).compute_port_solution is BSplineSolver.compute_port_solution
        and not solver.use_singular_enrichment
    ):
        geom = solver._build_geometry()
        # A fill that reads the `pair_reuse` plan reads no prep: its classes
        # hold the same-edge pairs (momwire#2063 step 3).
        if solver._reuse_on and solver._reuse_plan(geom) is not None:
            return solver.compute_port_solution()
        # Whole-edge blocks, where the one-point fill builds them per
        # observer window (momwire#968): shared only while the static and
        # the per-k regularised block fit the solver's own sweep budget.
        nm = solver.degree + 1
        sum_ne2 = sum(
            (sl.stop - sl.start) ** 2 for sl in solver._same_edge_slices(geom)
        )
        if 2 * nm * nm * sum_ne2 * 16 > solver.swept_mem_mb * 2**20:
            return solver.compute_port_solution()
        key = ("bs2", type(solver), solver.extended_kernel, _geometry_digest(geom))
        prep = shared.get(key)
        if prep is None:
            prep = shared[key] = solver._same_edge_prep(geom)
        ((_ki, _k, same_edge_k),) = solver._same_edge_prep_swept_chunks(
            prep, np.array([solver.k])
        )
        return solver.compute_port_solution(same_edge_prep=same_edge_k)
    if type(solver).compute_port_solution is not RazorSolver.compute_port_solution:
        return solver.compute_port_solution()
    if solver._rotational_map is not None:
        # A sector route (momwire#2323) fills one sector's rows and reads no
        # shared square stencils.
        return solver.compute_port_solution()
    # The opt-in crossing_anchors: the sweep's plan and anchor cache
    # (`_shell._answer`'s), read only when the feature is on.
    solver._crossing_anchor_plan = shared.get("crossing_anchor_plan")
    geom = solver._build_geometry()
    key = (type(solver), solver.extended_kernel, _geometry_digest(geom))
    prepared = shared.get(key)
    if prepared is None:
        prepared = shared[key] = solver._assemble_Z_prepare(geom)
    return solver.compute_port_solution(prepared=prepared)


def _geometry_digest(value) -> str:
    """A content hash of a solver's geometry dict: every array's dtype, shape
    and bytes and every scalar's repr, walked in key order."""
    import hashlib

    h = hashlib.sha256()

    def walk(v):
        if isinstance(v, np.ndarray):
            h.update(f"a{v.dtype.str}{v.shape}".encode())
            h.update(np.ascontiguousarray(v).tobytes())
        elif isinstance(v, Mapping):
            h.update(b"{")
            for k in sorted(v, key=repr):
                h.update(repr(k).encode())
                walk(v[k])
            h.update(b"}")
        elif isinstance(v, (list, tuple)):
            h.update(b"[")
            for item in v:
                walk(item)
            h.update(b"]")
        else:
            h.update(repr(v).encode())

    walk(value)
    return h.hexdigest()


def _finish(deck: Nec5Deck, prepared: _Prepared) -> RunData:
    """The run half of :func:`serve`: this deck's sources driven through the
    prepared port solution, then every table its printout reports.

    Under MOMWIRE_TIMES (:mod:`momwire._times`) it is the ``run`` stage, and
    the first run of a preparation carries its solve's MATRIX TIMING."""
    times = _times.current()
    before = None if times is None else times.snapshot()
    with _times.stage("run"):
        data = _finish_run(deck, prepared)
    _times.count_run()
    if prepared.fill_seconds or prepared.factor_seconds:
        data = replace(
            data,
            fill_seconds=prepared.fill_seconds,
            factor_seconds=prepared.factor_seconds,
        )
        prepared.fill_seconds = prepared.factor_seconds = 0.0
    if times is not None:
        data = replace(data, phases=_phases(times, before[0]))
    return data


def _phases(times, before: dict) -> RunPhases:
    """The run's MOMWIRE_TIMES phase lines: the ground tables counted since
    the previous run (its preparation's included) and this run's readouts."""
    ms, counts = times.snapshot()
    mark_ms, mark_counts = times.mark
    times.mark = (ms, counts)
    return RunPhases(
        ground_seconds=(ms["ground"] - mark_ms["ground"]) / 1e3,
        ground_built=counts["built"] - mark_counts["built"],
        ground_disk=counts["disk"] - mark_counts["disk"],
        ground_blended=counts["blended"] - mark_counts["blended"],
        fill_threads=_times.fill_threads(),
        factor_threads=_times.factor_threads(),
        solution_seconds=(ms["run"] - before["run"]) / 1e3,
        rp_seconds=(ms["rp"] - before["rp"]) / 1e3,
        near_seconds=(ms["near"] - before["near"]) / 1e3,
    )


def _in_stage(name: str, build):
    """``build()`` in the timing stage ``name`` (MOMWIRE_TIMES)."""
    with _times.stage(name):
        return build()


def _advise_r_resolution(deck, solver, solution, mesh, state, by_address, gyrators):
    """momwire#1101: hand an H-matrix solve its served drive, so it can say
    when its own error estimate is as large as the R it served
    (`HMatrixSolver.advise_r_resolution`). One voltage source only, where the
    served drive is its own adjoint. True when the solver asks for the dense
    fallback, which the caller then answers from."""
    advise = getattr(solver, "advise_r_resolution", None)
    if advise is None or len(deck.sources) != 1:
        return False
    (source,) = deck.sources
    if source.at in gyrators:
        return False
    index = by_address[source.at].index
    current = complex(state.i_source[index])
    if current == 0:
        return False
    advise(
        _lapack.matmul(_transform(mesh), state.v_gap),
        current,
        complex(state.v_applied[index]) / current,
        coeffs=solution.coeffs,
    )
    return solver.r_dense_fallback_due


def _advise_point_gaps(deck: Nec5Deck, prepared: _Prepared, source_rows) -> None:
    """momwire#2496: `_point_gap`'s advisory for each EX, a gap of zero
    width at a node, read on its own printed V/I. Reads only, once a deck."""
    structure = prepared.structure
    # MININECs ground is solved as the perfect planes image (`_ground_kwargs`)
    if isinstance(deck.ground, (Nec5PerfectGround, Nec5MininecGround)):
        ground = "pec"
    elif prepared.medium is not None:
        ground = complex(prepared.medium.eps_c)
    else:
        ground = None
    gaps = []
    for source, row in zip(deck.sources, source_rows, strict=True):
        index = structure.index_of(source.at.tag)
        points = np.asarray(structure.points[index], dtype=float)
        node = source.at.node
        steps = [
            float(norm3(points[n + 1] - points[n]))
            for n in (node - 1, node)
            if 0 <= n < len(points) - 1
        ]
        kind, eps_r = _point_gap.situation(
            None if ground is None else float(points[node][2]),
            min(steps),
            ground,
        )
        gaps.append(
            _point_gap.Gap(
                f"the source on tag {source.at.tag}, node {node}",
                float(structure.wires[index].radius),
                complex(row.impedance),
                kind,
                eps_r,
            )
        )
    _point_gap.warn(gaps, prepared.omega, prepared.frequency, prepared.advisories)


def _finish_run(deck: Nec5Deck, prepared: _Prepared) -> RunData:
    structure = prepared.structure
    mesh = prepared.mesh
    by_address = prepared.by_address
    cards = prepared.cards
    frequency = prepared.frequency
    wavelength = prepared.wavelength
    omega = prepared.omega
    medium = prepared.medium
    solver = prepared.solver
    solution = prepared.solution
    state = _port_state(deck, mesh, cards, solution.y, wavelength)
    # Back across T: the structure is driven by the SOLVER's gap EMFs, which
    # is the one place besides the admittance that the two conventions meet.
    coeffs = _lapack.matmul(
        solution.coeffs, _lapack.matmul(_transform(mesh), state.v_gap)
    )

    # One row per EX card, in DECK order — which is the order 0031 prints its
    # four in, and which is not the order the sites were built in (those are
    # sorted by tag and node).  Every row is the same three spelling rules the
    # single-source row always followed; what is new is that there are several
    # of them and that the budget is their SUM.
    #
    # A card EZNEC wrote to spell a CURRENT source reports at the node its
    # gyrator drives rather than at the phantom it sits on (momwire#1134).
    # The solve above is untouched by that — `state` already carries the real
    # node, which is a network connection point like any other — so a deck
    # with no gyrator on it cannot move a byte.
    gyrators = _gyrator_drives(deck, wavelength)
    source_rows = tuple(
        _gyrator_row(structure, by_address, state, gyrators[source.at])
        if source.at in gyrators
        else _source_row(structure, by_address[source.at], state, source)
        for source in deck.sources
    )
    p_in = float(sum(row.power for row in source_rows))
    _advise_point_gaps(deck, prepared, source_rows)
    if _advise_r_resolution(deck, solver, solution, mesh, state, by_address, gyrators):
        # momwire#1101: the run again, from the dense solution, which the
        # preparation keeps for every later run on it. Judged once, since a
        # dense solve leaves nothing to judge.
        prepared.solution = solver.dense_port_solution()
        return _finish_run(deck, prepared)
    # Every wire was a perfect conductor at this seam through momwire#1082
    # (the dialect had no LD 5 and no IS), so the budget's WIRE LOSS line
    # used to carry the LD loads' watts and nothing else — which is where
    # 0012's two 1.E+10 pins print theirs (5.0797E-54 W) and where 0027's
    # single pin prints 7.1165E-08.  It now adds the metal's OWN dissipation
    # — `wire_loss_power` integrates ½ Re[Z'(w)]·|I(l)|² along every loaded
    # wire from the same `coeffs` the current/charge tables read — 0.0 when
    # `deck.wire_conductivity` is empty, so every captured printout keeps
    # its identity untouched.
    # The loads' watts through the one shared definition (momwire#1340).
    p_load = lumped_load_power(state.z_load, state.i_port)[0]
    if deck.wire_conductivity:
        p_load += solver.wire_loss_power(coeffs, omega)[0]
    points = _connection_points(cards)
    connections = tuple(_port_row(structure, mesh, state, index) for index in points)
    printed = _printed_connections(deck, mesh, points, connections)
    # The budget's own arithmetic (module docstring): RADIATED is INPUT plus
    # what the connection points delivered, less the load's watts, and the
    # NETWORK LOSS line is the negative of the first sum — printed only when
    # it clears the presence floor (``_NETWORK_LOSS_DUST``), which is 4 of
    # the 6 captured network budgets.  A source held at a network end adds
    # its own row's watts to the loss (momwire#2274, :func:`_held_sources`);
    # with none held the expression is the one it always was.
    held = _held_sources(deck, mesh, points)
    if any(held):
        p_network = sum(
            row.power for row, h in zip(source_rows, held, strict=True) if h
        ) - sum(row.power for row in connections)
    else:
        p_network = -sum(row.power for row in connections)
    p_radiated = p_in - p_network - p_load

    centres, lengths, tags = _element_geometry(structure, wavelength)
    currents, charges = _element_currents_and_charges(solver, mesh, coeffs, omega)

    def phase(value: complex) -> float:
        return math.degrees(math.atan2(value.imag, value.real))

    return RunData(
        split_notes=_split_notes(deck),
        symmetry=_symmetry_counts(deck, structure),
        print_currents=deck.pt != -1,
        node_count=structure.node_count,
        wire_element_count=structure.wire_element_count,
        patch_element_count=structure.patch_element_count,
        unknown_count=structure.unknown_count,
        frequency_mhz=frequency,
        wavelength_m=wavelength,
        environment=(
            ENVIRONMENT_FINITE_GROUND
            if medium is not None
            else ENVIRONMENT_PERFECT_GROUND
            if isinstance(deck.ground, Nec5PerfectGround)
            else ENVIRONMENT_FREE_SPACE
        ),
        ground=medium,
        # One row per LD card (0/1/4/5 alike), in DECK order -- momwire#1085
        # probe, verified against our licensed materials: a deck mixing LD
        # types prints its rows in the order the cards were written, not
        # grouped by type, so `deck.load_cards` (not `loads` then
        # `conductivities`) is what this table walks.
        loads=tuple(_loading_row(card) for card in deck.load_cards),
        networks=tuple(card.row for card in cards),
        network_excitation=printed,
        sources=source_rows,
        currents=tuple(
            WireCurrentRow(
                element=index + 1,
                tag=tag,
                center=tuple(centre),
                length=length,
                real=value.real,
                imag=value.imag,
                magnitude=abs(value),
                phase_deg=phase(value),
            )
            for index, (tag, centre, length, value) in enumerate(
                zip(tags, centres, lengths, currents, strict=True)
            )
        ),
        charges=(
            tuple(
                ChargeRow(
                    element=index + 1,
                    tag=tag,
                    center=tuple(centre),
                    length=length,
                    magnitude=abs(value),
                    phase_deg=phase(value),
                )
                for index, (tag, centre, length, value) in enumerate(
                    zip(tags, centres, lengths, charges, strict=True)
                )
            )
            if deck.pq is not None
            else ()
        ),
        power=PowerBudget(
            input_power=p_in,
            radiated_power=p_radiated,
            wire_loss=p_load,
            network_loss=(
                p_network if p_network > _NETWORK_LOSS_DUST * max(p_in, 1.0) else None
            ),
            efficiency_percent=(100.0 * p_radiated / p_in) if p_in > 0 else 0.0,
        ),
        near_fields=_in_stage(
            "near",
            lambda: tuple(
                _near_field(request, solver, coeffs, deck, mesh, wavelength, medium)
                for request in deck.requests
                if isinstance(request, Nec5NearFieldRequest)
            ),
        ),
        patterns=_in_stage(
            "rp",
            lambda: tuple(
                _pattern(
                    request,
                    solver,
                    coeffs,
                    _far_ground(deck, medium),
                    frequency,
                    wavelength,
                    p_in,
                    lower_k=None
                    if medium is None
                    else (2.0 * math.pi / wavelength) * cmath.sqrt(medium.eps_c),
                    p_radiated=p_radiated,
                )
                for request in deck.requests
                if isinstance(request, Nec5FarFieldRequest)
            ),
        ),
    )
