"""momwire#2225 probe 3: which route serves deck A, and its basis / KCL shapes."""

import sys
import warnings
import collections

sys.path.insert(0, "scratch/2222-free-end")
from decks import deck
from momwire import bspline
from momwire.deck._nec5 import parse_nec5
from momwire.dropin.nec5 import _serve

calls = collections.Counter()
for name in [
    "_kcl_row_junctions",
    "_build_basis_polynomials",
    "_compute_Z_operator_buried",
    "_crossing_junctions",
    "_grounded_junctions",
]:
    f = getattr(bspline.BSplineSolver, name)

    def wrap(self, *a, _f=f, _n=name, **k):
        calls[_n] += 1
        r = _f(self, *a, **k)
        if _n == "_build_basis_polynomials":
            print(
                "  feeds",
                getattr(self, "feeds", None),
                "node_gaps",
                getattr(self, "node_gaps", None),
                "jports",
                getattr(self, "junction_ports", None),
                "deg",
                self.degree,
                "qp",
                self.n_qp_pair,
            )
            print(
                "  wires",
                [len(p) for p in self.wires_polylines],
                "junctions",
                self.junctions,
                "kcl_A",
                r[2].shape,
                "nb",
                r[0].shape[0],
            )
            for i, p in enumerate(self.wires_polylines):
                print(
                    "   w",
                    i,
                    p.tolist(),
                    self.n_per_edge_per_wire[i]
                    if hasattr(self, "n_per_edge_per_wire")
                    else "",
                )
        if _n in ("_crossing_junctions", "_grounded_junctions", "_kcl_row_junctions"):
            calls[_n + "=" + str(sorted(r))] += 1
        return r

    setattr(bspline.BSplineSolver, name, wrap)
for ze in [float(v) for v in sys.argv[2].split(",")]:
    calls.clear()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = _serve.serve(parse_nec5(deck(sys.argv[1], ze)), basis="bs2")
    print(ze, r.sources[0].impedance, dict(calls))
    print("  CROSSING_CHEB_ROUTE", getattr(bspline, "_CROSSING_CHEB_ROUTE", None))
