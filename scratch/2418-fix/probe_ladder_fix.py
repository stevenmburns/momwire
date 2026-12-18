"""momwire#2418 fix: the split dipole ladders, one JSON row per solve.

Cases (all invented; a dipole along y split at the feed knot into two wires
of n segments, driven by a node gap there):
  b300   the study's: 0.5 m, 1 m deep in eps_r 13 / sigma 0.005, 299.79 MHz,
         a = 0.5 mm
  b715   10 m, 1 m deep in the same soil, 7.15 MHz, a = 1 mm
  fs300  the 0.5 m dipole in free space, 299.79 MHz, a = 0.5 mm (control)

Usage: probe_ladder_fix.py CASE SOLVER N[,N...] [key=val ...]
  SOLVER bs2 | bs1 | razor2p
"""

import json
import sys
import time
import warnings

import numpy as np

from momwire import BSplineSolver, RazorSolver

C0 = 299792458.0
CASES = {
    "b300": dict(L=0.5, z=-1.0, f=299.7925e6, a=0.5e-3, soil=(13.0, 0.005)),
    "b715": dict(L=10.0, z=-1.0, f=7.15e6, a=1e-3, soil=(13.0, 0.005)),
    "fs300": dict(L=0.5, z=0.0, f=299.7925e6, a=0.5e-3, soil=None),
}


def parse_val(v):
    for f in (int, float):
        try:
            return f(v)
        except ValueError:
            pass
    return {"True": True, "False": False, "None": None}.get(v, v)


def build(case, solver, n, extra):
    c = CASES[case]
    L, z = c["L"], c["z"]
    p0, pc, p1 = (0.0, -L / 2, z), (0.0, 0.0, z), (0.0, L / 2, z)
    kw = dict(wavelength=C0 / c["f"], wire_radius=c["a"])
    if c["soil"] is not None:
        kw.update(ground_z=0.0, ground_eps=c["soil"], ground_model="sommerfeld")
    if solver == "razor2p":
        cls = RazorSolver
        kw["nec5_quadrature"] = True
    else:
        cls = BSplineSolver
        kw["degree"] = {"bs2": 2, "bs1": 1}[solver]
    kw.update(extra)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return cls(
            wires=[np.array([p0, pc]), np.array([pc, p1])],
            n_per_edge_per_wire=[[n], [n]],
            feeds=[],
            junctions=[[(0, "end"), (1, "start")]],
            node_gaps=[(0, "end", 1.0 + 0j)],
            **kw,
        )


def main(argv):
    case, solver, ns = argv[:3]
    extra = {k: parse_val(v) for k, v in (s.split("=", 1) for s in argv[3:])}
    for n in (int(x) for x in ns.split(",")):
        t0 = time.perf_counter()
        s = build(case, solver, n, extra)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            z = complex(np.atleast_1d(s.compute_impedance()[0])[0])
        y = 1 / z
        print(
            json.dumps(
                {
                    "case": case,
                    "solver": solver,
                    "n": n,
                    "h_over_a": CASES[case]["L"] / (2 * n) / CASES[case]["a"],
                    "R": z.real,
                    "X": z.imag,
                    "G": y.real,
                    "B": y.imag,
                    "extra": extra,
                    "exact_ran": bool(getattr(s, "exact_kernel", False)),
                    "estimate": getattr(s, "exact_kernel_gap_estimate", None),
                    "t": round(time.perf_counter() - t0, 2),
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main(sys.argv[1:])
