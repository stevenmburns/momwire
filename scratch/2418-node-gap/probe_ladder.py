"""momwire#2418 probe: bs2 / bs1 / razor2p on the invented 0.5 m dipole.

Spellings (all on one straight 0.5 m wire along y):
  split   two wires meeting at the centre, driven by a node gap there
  one     one wire of 2n segments, point feed at the centre knot
  unfed   two wires meeting at +L/4 (an unfed node), point feed at the centre

Media:
  fs      free space, 299.7925 MHz (lambda = 1 m)
  bur     1 m below a Sommerfeld ground, eps_r 13, sigma 0.005
  burl    the same, sigma 0 (lossless)
  hom     free space at lambda / sqrt(13), Z divided by sqrt(13): an unbounded
          lossless eps_r 13 medium, exactly (a homogeneous medium rescales k and
          eta and nothing else)

  graded:D:M  the split, each half meshed n segments up to D mm from the node
          and M segments over the last D mm

Usage: probe_ladder.py SOLVER MEDIUM SPELLING N[,N...] [A_MM[,A_MM...]] [key=val ...]
Prints one JSON line per row.
"""

import json
import math
import sys
import time

import numpy as np

from momwire import BSplineSolver, RazorSolver

L = 0.5
EPS_R = 13.0


def medium_kwargs(medium):
    if medium == "fs":
        return 1.0, {}, 1.0
    if medium == "hom":
        return 1.0 / math.sqrt(EPS_R), {}, 1.0 / math.sqrt(EPS_R)
    sigma = {"bur": 0.005, "burl": 0.0}[medium]
    return (
        1.0,
        {"ground_z": 0.0, "ground_eps": (EPS_R, sigma), "ground_model": "sommerfeld"},
        1.0,
    )


def build(solver, medium, spelling, n, a, extra):
    wavelength, gkw, _ = medium_kwargs(medium)
    z = -1.0 if medium in ("bur", "burl") else 0.0
    p0, pc, p1 = (0.0, -L / 2, z), (0.0, 0.0, z), (0.0, L / 2, z)
    kw = dict(wavelength=wavelength, wire_radius=a, **gkw, **extra)
    if solver == "razor2p":
        cls = RazorSolver
    else:
        cls = BSplineSolver
        kw["degree"] = {"bs2": 2, "bs1": 1}[solver]
    if spelling == "split":
        return cls(
            wires=[np.array([p0, pc]), np.array([pc, p1])],
            n_per_edge_per_wire=[[n], [n]],
            feeds=[],
            junctions=[[(0, "end"), (1, "start")]],
            node_gaps=[(0, "end", 1.0 + 0j)],
            **kw,
        )
    if spelling == "one":
        return cls(
            wires=[np.array([p0, p1])],
            n_per_edge_per_wire=[[2 * n]],
            feeds=[(0, L / 2, 1.0 + 0j)],
            **kw,
        )
    if spelling.startswith("graded"):
        # graded:<near_len_mm>:<near_n>  -- each half is two edges: n segments
        # from the far end to near_len from the node, then near_n segments
        # over the last near_len (the node's own neighbourhood)
        _, d_mm, near_n = spelling.split(":")
        d = float(d_mm) * 1e-3
        qm, qp = (0.0, -d, z), (0.0, d, z)
        return cls(
            wires=[np.array([p0, qm, pc]), np.array([pc, qp, p1])],
            n_per_edge_per_wire=[[n, int(near_n)], [int(near_n), n]],
            feeds=[],
            junctions=[[(0, "end"), (1, "start")]],
            node_gaps=[(0, "end", 1.0 + 0j)],
            **kw,
        )
    if spelling == "unfed":
        pq = (0.0, L / 4, z)
        return cls(
            wires=[np.array([p0, pq]), np.array([pq, p1])],
            n_per_edge_per_wire=[[3 * n // 2], [n // 2]],
            feeds=[(0, L / 2, 1.0 + 0j)],
            junctions=[[(0, "end"), (1, "start")]],
            **kw,
        )
    raise SystemExit(f"unknown spelling {spelling}")


def parse_val(v):
    for f in (int, float):
        try:
            return f(v)
        except ValueError:
            pass
    return {"True": True, "False": False, "None": None}.get(v, v)


def main(argv):
    solver, medium, spelling, ns = argv[:4]
    radii = (
        [0.5]
        if len(argv) < 5 or "=" in argv[4]
        else [float(x) for x in argv[4].split(",")]
    )
    extra = {
        k: parse_val(v) for k, v in (s.split("=", 1) for s in argv[4:] if "=" in s)
    }
    _, _, zscale = medium_kwargs(medium)
    for a_mm in radii:
        for n in (int(x) for x in ns.split(",")):
            a = a_mm * 1e-3
            t0 = time.perf_counter()
            try:
                s = build(solver, medium, spelling, n, a, extra)
                zin, _ = s.compute_impedance()
                zc = complex(np.atleast_1d(zin)[0]) * zscale
                err = None
            except Exception as e:  # noqa: BLE001 — a probe records a refusal and moves on
                zc, err = complex("nan"), f"{type(e).__name__}: {str(e)[:160]}"
            h = L / (2 * n)
            y = 1 / zc if err is None else complex("nan")
            row = {
                "solver": solver,
                "medium": medium,
                "spelling": spelling,
                "n": n,
                "a_mm": a_mm,
                "h_over_a": h / a,
                "R": zc.real,
                "X": zc.imag,
                "G": y.real,
                "B": y.imag,
                "extra": extra,
                "t": round(time.perf_counter() - t0, 2),
                "err": err,
            }
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
