# momwire's NEC dialect

**The normative grammar lives on the site:
[momwire.dev/reference/deck-grammar-nec2/](https://momwire.dev/reference/deck-grammar-nec2/)**
— source at `site/src/content/docs/reference/deck-grammar-nec2.md`.

That page is the spec `momwire.deck.parse(text, dialect="nec2")` implements
and the parser's tests cite by anchor (`#gw--straight-wire`,
`#ex--voltage-source`, …). It is card by card and field by field: what each
supported card means, which fields are read and which are ignored, and the
exact text of every refusal. Change the behaviour and the page changes in the
same commit, or a citing test goes red.

This file exists so a repo-only reader finds the spec. Everything below is
implementation context that does not belong in a normative document.

## Where the semantics came from

The dialect is a **descriptive** spec of proven behaviour, not an invention.
Ground truth, in priority order:

1. `antennaknobs/src/antennaknobs/nec_portal.py` — the SimNEC-facing contract.
   Card handling (`parse_deck`), the refusal voice (`_DEFERRED_CARDS`), the
   `RP` mode gate (`_validate_rp`), the `EX` type gate, `GN`/`GD` reading,
   excitation retention, arming.
2. `antennaknobs/src/antennaknobs/nec_import.py` — the geometry translator the
   portal delegates to: `GW`/`GM`/`GS`, `(tag, segment)` resolution, `LD`
   translation, and `_snap_nec_connections`.
3. `antennaknobs/tests/fixtures/nec_portal/*.deck` — 44 decks of real usage,
   most of them captured SimNEC traffic.

Where the two readers disagree the portal wins; the site page's appendix
tabulates every disagreement.

## Deliberate deviations from today's portal

The spec is stricter than the portal's current code in six places. Each is a
case where the portal accepts a card and then silently drops its physics —
which produces a wrong answer rather than a refusal — or where the portal's
own stated intent and its control flow disagree. The parser units implement
the spec; the portal converges on it in the rewire phase.

| # | site section | portal today | spec |
|---|---|---|---|
| 1 | [refusals](https://momwire.dev/reference/deck-grammar-nec2/#cards-refused-by-name) | `TL`/`NT` translate into circuit branches | refused by name, message points at antennaknobs |
| 2 | same | `GA`/`GH`/`GX`/`GR` pass through to the importer and build geometry | refused by name — the corpus never uses them |
| 3 | [`LD`](https://momwire.dev/reference/deck-grammar-nec2/#ld--loading) | types 2 and 3 print in the loading report and move nothing | refused |
| 4 | same | a ranged `LD 5` over part of a wire is dropped with a note | refused, matching the `IS` precedent |
| 5 | same | an `LD` range over 8 segments, or a second `LD` on one segment, is dropped with a note | refused |
| 6 | [arming](https://momwire.dev/reference/deck-grammar-nec2/#arming) | `GN` is listed in `_ARMING_CARDS`, but its branch `continue`s before the arming test, so a `GN` between two execute cards never re-arms | `GN` arms — a ground change moves the operator, and the second run must be real |

Item 6 is a defect in the portal, not a design choice: no fixture pins it (all
16 corpus `GN` cards sit in the preamble), and the intent is unambiguous in the
code. It wants an oracle measurement (`… XQ / GN 1 / XQ`) to confirm which side
NEC-2 is on before the portal changes.

## The plural-dialect seam

`parse()` returns a **dialect-neutral** `DeckModel` — wires, arclengths, feeds,
loads, ground, frequencies, requests — and `build_solver(model, basis=...)`
maps it onto the solver families. The `nec4` dialect (EZNEC's NEC-4.2 slot,
momwire#1295) is a second parser onto that model and nothing more. Nothing
NEC-2-specific may enter the model's vocabulary.

The NEC-5 dialect is NOT a `DeckModel` reader, and it is worth saying why
rather than repeating the older plan that it would be. `parse_nec5` returns its
own `Nec5Deck`, and `momwire.eznec._serve.build_mesh` meshes it, because what
its addresses mean has no `DeckModel` spelling: a source names a NODE, and
where it lands depends on the basis (the cut spelling the byte-gated bspline
printouts are pinned to, a delta gap on the knot elsewhere, a node port only at
a K >= 3 apex), on a card crossing z = 0 being split there, and on EZNEC's
phantom wires, which are circuit nodes rather than geometry. `DeckModel.node_gaps`
was added for those sources and no dialect writes it.

What the two pipelines share is everything AFTER the mesh (momwire#1336): the
solver is constructed by `deck._solver.construct_solver` (the second half of
`build_solver`), a network deck's circuit is `deck._networks.flat_network`, the
pattern is `_far_readout.pattern_fields` / `average_gain`, and the near field —
element sum, image, and the finite-ground `direct + C₂·image + remainder`
composition — is `momwire._near_readout`. What stays in each seam is what a
host reads: addressing, printout layout, dust floors, refusal sentences.

One addressing contrast between the dialects is worth naming because it cost
a re-derivation (momwire#706): NEC-2's `EX` excites a SEGMENT and the port
lands at that segment's centre, while the NEC-5/EZNEC dialect's `EX 4,tag,k`
drives the far NODE of segment k — arclength k·h from the wire's start. The
measurements pinning the node convention (engine current-table
reconstruction, the `EX 4,1,N` sweep) live with the gates in
`tests/test_eznec_reactive_drive_agreement.py`, and the eznec seam's module
docstring (`src/momwire/eznec/_serve.py`) states the spelling.

## The mesh `build_solver` builds

`DeckModel` describes conductors span by span; a solver wants each electrical
wire as one polyline with the shared nodes named in `junctions=`. That
translation is `momwire/deck/_polylines.py`, and it is written to reproduce
antennaknobs' `geometry.flat_wires_to_polylines` **bitwise** — the same
polylines, in the same order, with the same junction groups and the same port
arclengths, evaluated with the same float expressions.

That is a deliberately strong target, and the reason is the rewire phase:
after it the portal's answers come from here, and the reference path that
could have noticed a moved number is gone. `tests/test_deck_nec2_corpus.py`
holds the measurement — all 41 antenna decks of the corpus, constructor
arguments and then `compute_port_solution().y`, bitwise.

Two pieces of the translation are worth naming because they are not obvious
from the model alone:

* **A port's element becomes its own edge.** A feed or a load is stamped in
  one element, and giving that element an edge of its own puts the port at
  half of one edge length instead of a running sum over the mesh. The
  exception is a port already sitting at its edge's midpoint — the only port
  on an odd-element edge — where the split would move nothing and add two
  knots.
* **Cycles are cut at one node, chosen from the geometry alone.** A loop has
  no node of degree other than 2, so nothing ends a polyline; the cut opens
  it at the start of its lowest-numbered model edge, and the loop becomes one
  polyline whose two ends there are a two-member junction, so KCL still
  carries the current round. Until momwire#2444 the cut went through the
  loop's first port edge, which made the port's element a polyline of its own
  between two junctions: bs2 answers a gap there about 3 % off the same gap
  in a run of the loop, and the cut moved with the port set, so an extra `EX`
  card on another segment moved the first port's admittance. The cut no
  longer depends on the ports. A loop of two spans on the same two nodes is
  one wire listed twice, and stays two polylines so the solver refuses it by
  name.

One scoping difference from the reference is known and deliberate. The
midpoint exception above is tested per EDGE here; antennaknobs tests it per
NEC WIRE, so a wire that the junction shatter has already cut takes the split
there and not here. No corpus deck reaches it — the shatter fires on no deck
in the corpus — and the model has no way to say "NEC wire", which is the
vocabulary the reference's version needs. Should a deck ever exercise both at
once, the two meshes differ by two knots on one edge and by float noise in
the answer, not by physics.

A second difference, since momwire#2444: antennaknobs'
`flat_wires_to_polylines` still cuts a loop through its first port edge, so
on a fed loop the two meshes differ in where the loop is opened, and under
bs2 the driving-point answer by up to a few percent (about 3 % on the
invented loop in `tests/test_cycle_cut_2444.py`). No deck in the NEC-2
corpus is a pure cycle, so the corpus measurement does not reach it.
