"""momwire#2430 fat-wire ladders: does bs2's self-term quadrature move its limit?

Invented geometries, free space, lambda = 1 m:
  dipole  L = 0.5 m straight along z, centre point feed; n = total segments
  loop    square loop, side 0.25 m (perimeter = lambda), fed at the middle of
          side 0; n = segments per side

Solvers (the roster's bindings, spelled out):
  bs2      BSplineSolver(degree 2, exact_kernel="auto")      (deck seam's bs2)
  bs2-ek0  BSplineSolver(degree 2, exact_kernel=False)       (thin-wire kernel)
  bs2-ek1  BSplineSolver(degree 2, exact_kernel=True)
  bs1      BSplineSolver(degree 1)
  razor2p  RazorSolver(nec5_quadrature=True, exact_kernel="auto")
  sin      SinusoidalSolver()
Every solver takes extended_kernel=EK (argv); any extra key=val goes to the
constructor (e.g. n_qp_pair_same_edge=16).

Usage: ladder.py GEOM SOLVER A_MM N[,N...] EK [key=val ...]
"""

import json
import sys
import time
import warnings

import numpy as np

from momwire import BSplineSolver, RazorSolver, SinusoidalSolver

L_DIP = 0.5
SIDE = 0.25


def build(geom, solver, a, n, ek, extra):
    if geom == "dipole":
        wires = [np.array([[0, 0, -L_DIP / 2], [0, 0, L_DIP / 2]], dtype=float)]
        split = [[n]]
        feed = (0, L_DIP / 2, 1.0 + 0j)
    else:
        s = SIDE
        wires = [
            np.array(
                [[0, 0, 0], [s, 0, 0], [s, s, 0], [0, s, 0], [0, 0, 0]], dtype=float
            )
        ]
        split = [[n] * 4]
        feed = (0, s / 2, 1.0 + 0j)
    kw = dict(
        wires=wires,
        n_per_edge_per_wire=split,
        wavelength=1.0,
        wire_radius=a,
        feeds=[feed],
        extended_kernel=ek,
    )
    if solver.startswith("bs2"):
        cls = BSplineSolver
        kw["degree"] = 2
        kw["exact_kernel"] = {"bs2": "auto", "bs2-ek0": False, "bs2-ek1": True}[solver]
    elif solver == "bs1":
        cls = BSplineSolver
        kw["degree"] = 1
    elif solver == "razor2p":
        cls = RazorSolver
        kw["nec5_quadrature"] = True
        kw["exact_kernel"] = "auto"
    elif solver == "sin":
        cls = SinusoidalSolver
    else:
        raise SystemExit(f"unknown solver {solver}")
    kw.update(extra)
    return cls(**kw)


def parse_val(v):
    for f in (int, float):
        try:
            return f(v)
        except ValueError:
            pass
    return {"True": True, "False": False, "None": None}.get(v, v)


def main(argv):
    geom, solver, a_mm, ns, ek = argv[:5]
    ek = parse_val(ek)
    extra = {k: parse_val(v) for k, v in (s.split("=", 1) for s in argv[5:])}
    a = float(a_mm) * 1e-3
    for n in (int(x) for x in ns.split(",")):
        h = (L_DIP / n) if geom == "dipole" else SIDE / n
        t0 = time.perf_counter()
        err = None
        ex = None
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                s = build(geom, solver, a, n, ek, extra)
                zin, _ = s.compute_impedance()
            z = complex(np.atleast_1d(zin)[0])
            ex = getattr(s, "exact_kernel", None)
        except Exception as e:  # noqa: BLE001 — a probe records a refusal and moves on
            z, err = complex("nan"), f"{type(e).__name__}: {str(e)[:200]}"
        row = {
            "geom": geom,
            "solver": solver,
            "a_mm": float(a_mm),
            "n": n,
            "h_over_a": h / a,
            "ek": ek,
            "extra": extra,
            "exact_ran": None if ex is None else bool(ex),
            "re": z.real,
            "im": z.imag,
            "t": time.perf_counter() - t0,
            "err": err,
        }
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
