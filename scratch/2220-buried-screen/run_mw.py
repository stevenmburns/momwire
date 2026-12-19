"""momwire's Z on the #2220 decks.

    python run_mw.py DECKDIR ENGINE [ARC]   prints one JSON line

ARC (M7): move the deck's one feed to arclength ARC metres on its wire, on
the same build_solver path (an UNCUT point gap for bs2; no cut is made).

ENGINE, for a NEC-4.2-dialect deck (DECKDIR/model.nec, segment-centre feed):
  bs2         the slot's bs2: BASES["bs2"] exactly (point delta gap at the
              segment centre, exact_kernel="auto")
  bs2seg      the same entry plus feed_model="segment" (NEC's uniform
              E = V/Delta over the fed segment, sinusoidal's source)
  bs2smooth   the same entry plus feed_smoothing_factor=1.0 (cos^2 bump one
              cell wide; a bounded source like bs2seg)
  sinusoidal  BASES["sinusoidal"]
  <any>_rk    the same with extended_kernel=False (reduced kernel)
The ONLY change from the slot is the extra kwarg, patched into the roster
entry so build_solver's own wiring (ground, kernel, ports) is unchanged.
`seamcheck` in the README compares the bs2 lane with the shipped
`momwire-nec42-bs2` launcher's printout on the same deck.
"""

import json
import sys
import time
import warnings
from pathlib import Path
from types import MappingProxyType

import momwire
from momwire.deck import _solver
from momwire.deck._nec4 import parse_nec4

EXTRA = {
    "bs2": ("bs2", {}),
    "bs2seg": ("bs2", {"feed_model": "segment"}),
    "bs2smooth": ("bs2", {"feed_smoothing_factor": 1.0}),
    # README addendum 2026-12-19: the shipped opt-in cut (momwire#2407)
    "bs2fb": ("bs2", {"feed_break": True}),
    "sinusoidal": ("sinusoidal", {}),
}
# "<engine>_rk": the same, with build_solver(extended_kernel=False) -- the
# reduced thin-wire kernel, which is what sinusoidal falls back to here.


def _feed_break_report(s):
    """Did feed_break engage: its own predicate, the broken knots, and the
    knots it inserted (read off the solver's cached geometry)."""
    if not hasattr(s, "_feed_break_acts"):
        return None
    rep = {"on": bool(getattr(s, "_feed_break", False)), "acts": s._feed_break_acts()}
    cache = getattr(s, "_feed_break_cache", None)
    if cache is not None:
        geom, sites = cache
        rep["sites"] = {str(w): [int(k) for k in ks] for w, ks in sites.items()}
        rep["inserted_arc"] = {}
        for w in sites:
            arc = geom["per_wire"][w]["arc_at_knot"]
            ins = s._inserted_knots(geom, w)
            rep["inserted_arc"][str(w)] = [round(float(arc[i]), 6) for i in ins]
            rep[f"n_knots_wire_{w}"] = len(arc)
    return rep


def main():
    deck_dir, engine = Path(sys.argv[1]), sys.argv[2]
    reduced = engine.endswith("_rk")
    basis, extra = EXTRA[engine.removesuffix("_rk")]
    if extra:
        cls, kw = _solver.BASES[basis]
        roster = dict(_solver.BASES)
        roster[basis] = (cls, MappingProxyType({**kw, **extra}))
        _solver.BASES = MappingProxyType(roster)
    model = parse_nec4((deck_dir / "model.nec").read_text())
    if len(sys.argv) > 3:
        # The nec2 seam re-centres a feed in its segment, so a knot cannot be
        # named through the model. Instead the roster CLASS is wrapped: the
        # solver is built exactly as the slot builds it, then its one feed is
        # moved to ARC before anything reads it. `solver_feeds` in the record
        # is the check that the move reached the solver.
        arc = float(sys.argv[3])
        cls, kw = _solver.BASES[basis]

        class AtArc(cls):
            def __init__(self, *a, **k):
                super().__init__(*a, **k)
                ((w, _a, v),) = self.feeds
                self.feeds = [(w, arc, v)]

        AtArc.__name__ = cls.__name__
        roster = dict(_solver.BASES)
        roster[basis] = (AtArc, kw)
        _solver.BASES = MappingProxyType(roster)
        engine += f"@{arc:g}"
    t0 = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        built = _solver.build_solver(
            model, basis=basis, extended_kernel=False if reduced else None
        )
        z, _ = built.solver.compute_impedance()
    s = built.solver
    rec = {
        "deck": deck_dir.name,
        "engine": engine,
        "z": [complex(z).real, complex(z).imag],
        "wall_s": round(time.perf_counter() - t0, 3),
        "feeds": [[w, round(a, 6)] for w, a, _v in model.feeds],
        "extended_kernel": built.extended_kernel,
        "solver": type(s).__name__,
        "feed_model": getattr(s, "feed_model", None),
        "solver_feeds": [[int(f[0]), float(f[1])] for f in s.feeds],
        "exact_kernel": str(getattr(s, "exact_kernel", None)),
        "warnings": sorted({str(w.message)[:120] for w in caught}),
        "feed_break": _feed_break_report(s),
        "momwire": getattr(momwire, "__version__", None)
        or __import__("importlib.metadata").metadata.version("momwire"),
    }
    print(json.dumps(rec))


if __name__ == "__main__":
    main()
