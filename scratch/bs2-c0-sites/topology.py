"""Q3 and Q4's premise: where a deck's radius steps, medium crossings and
bends land in bs2's basis, read off the solver each front end builds.

bs2 is C0 exactly at a WIRE end (a junction: each end keeps its value-1
boundary basis, tied by a KCL row) and C1 at every knot inside a wire,
including a polyline's bend vertex. So the question for each spelling is
only whether the front end ends a polyline there. Printed per case: the
polylines (vertex count, segments, radius) and the junctions.

    python topology.py
"""

from __future__ import annotations

import warnings

from momwire import bspline, deck

DECKS = {
    # nec4: two collinear GW cards, different radii, fed on the first
    "radius step, nec4": (
        "nec4",
        "CE\nGW 1,5,0,0,10,0,2.5,10,.001\nGW 2,5,0,2.5,10,0,5,10,.002\nGE 0\n"
        "FR 0,1,0,0,14.\nEX 0,1,3,0,1.,0.\nXQ\nEN\n",
    ),
    "radius step, nec5": (
        "nec5",
        "CE\nGW 1,6,0,0,10,0,2.5,10,.001\nGW 2,6,0,2.5,10,0,5,10,.002\nGE 0\n"
        "FR 0,1,0,0,14.\nEX 4,1,3,0,1.,0.\nPQ 0\nXQ 0\nEN\n",
    ),
    # a 90 deg bend between two GW cards of one radius
    "bend, nec4": (
        "nec4",
        "CE\nGW 1,5,0,0,10,0,2.5,10,.001\nGW 2,5,0,2.5,10,0,2.5,7.5,.001\nGE 0\n"
        "FR 0,1,0,0,14.\nEX 0,1,3,0,1.,0.\nXQ\nEN\n",
    ),
    "bend, nec5": (
        "nec5",
        "CE\nGW 1,6,0,0,10,0,2.5,10,.001\nGW 2,6,0,2.5,10,0,2.5,7.5,.001\nGE 0\n"
        "FR 0,1,0,0,14.\nEX 4,1,3,0,1.,0.\nPQ 0\nXQ 0\nEN\n",
    ),
    # one GW crossing the ground plane under a Sommerfeld ground
    "ground crossing, nec4": (
        "nec4",
        "CE\nGW 1,11,0,0,-1,0,0,4,.001\nGE -1\n"
        "FR 0,1,0,0,14.\nGN 2,0,0,0,13.,.005\nEX 0,1,6,0,1.,0.\nXQ\nEN\n",
    ),
    # NEC-4.2's GH with two wire radii: a tapered helix
    "tapered GH, nec4": (
        "nec4",
        "CE\nGH 1,8,2.,1.,.2,.2,.001,.002\nGE 0\n"
        "FR 0,1,0,0,14.\nEX 0,1,4,0,1.,0.\nXQ\nEN\n",
    ),
    # constant-radius GH: one polyline, C1 at every vertex
    "constant GH, nec4": (
        "nec4",
        "CE\nGH 1,8,2.,1.,.2,.2,.001,.001\nGE 0\n"
        "FR 0,1,0,0,14.\nEX 0,1,4,0,1.,0.\nXQ\nEN\n",
    ),
    # a GC card (tapered continuation) and a GW announcing a taper
    "GC, nec2": (
        "nec2",
        "CE\nGW 1,5,0,0,10,0,2.5,10,.001\nGC 0,0,1.1,.001,.002\nGE 0\n"
        "FR 0,1,0,0,14.\nEX 0,1,3,0,1.,0.\nXQ\nEN\n",
    ),
    "GW radius 0, nec4": (
        "nec4",
        "CE\nGW 1,5,0,0,10,0,2.5,10,0.\nGE 0\n"
        "FR 0,1,0,0,14.\nEX 0,1,3,0,1.,0.\nXQ\nEN\n",
    ),
}


def solver_of(text, dialect):
    """The BSplineSolver the launcher entry builds for this deck."""
    from momwire.dropin.nec5 import _shell

    seen = []
    orig = bspline.BSplineSolver.__init__

    def spy(self, *a, **kw):
        seen.append(kw)
        orig(self, *a, **kw)

    bspline.BSplineSolver.__init__ = spy
    try:
        out = _shell.render(text, basis="bs2", dialect=dialect)
    finally:
        bspline.BSplineSolver.__init__ = orig
    return seen, out


def main():
    warnings.simplefilter("ignore")
    for name, (dialect, text) in DECKS.items():
        if dialect == "nec2":
            try:
                deck.parse(text, dialect="nec2")
                print(f"{name}: parsed")
            except deck.DeckError as exc:
                print(f"{name}: refused: {exc}")
            continue
        seen, out = solver_of(text, dialect)
        if not seen:
            err = [ln for ln in out.splitlines() if "ERROR" in ln or "refus" in ln]
            print(f"{name}: no solver built; {err[:2]}")
            continue
        kw = seen[-1]
        radii = kw.get("radii") or kw.get("wire_radius")
        print(f"{name}:")
        for i, w in enumerate(kw["wires"]):
            r = radii[i] if isinstance(radii, list | tuple) else radii
            print(
                f"   wire {i}: {len(w)} vertices, "
                f"{sum(kw['n_per_edge_per_wire'][i])} segments, radius {r}"
            )
        print(f"   junctions {kw.get('junctions')}")


if __name__ == "__main__":
    main()
