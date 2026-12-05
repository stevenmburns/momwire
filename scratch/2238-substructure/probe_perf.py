"""momwire#2238 step 2: the split against the dense bs2 solve, one deck per
fresh process, free space.

    python probe_perf.py <a|b|c4> <N> <split|dense>

Deck (a) at measuring size: N radials x 44 segments (5 m, sloped 1.5 m),
a 12-segment mast, a zig-zag head of 2 x 3 x 16 + 24 = 120 segments; (b)
the same field with one 7 m counterpoise of 60 segments; (c4) a 4-wire top
hat of 4 x 12 segments (served whole by the rotation reading; the split
reads it only under "prefer").

Prints one JSON line: a cold solve (the BLAS pool's start included), a warm
second solve of the same solver, the warm solve's fill and factor seconds
from the fill report, the split's own clocks, and the peak RSS."""

import json
import resource
import sys
import time
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

import decks  # noqa: E402
from momwire import BSplineSolver  # noqa: E402
from momwire import _substructure as ss  # noqa: E402

WL = 20.0
SIZES = dict(n_arm=44, slope=1.5)
KINDS = {
    "a": lambda n: decks.headed(n, n_edge=16, n_bar=24, **SIZES),
    "b": lambda n: decks.counterpoise(n, n_cp=60, **SIZES),
    "c4": lambda n: decks.hatted(n, n_hat=4, n_hat_seg=12, **SIZES),
}


def main():
    kind, n, mode = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    ss.SUBSTRUCTURE = "prefer" if kind == "c4" else "fallback"
    wires, npe, feeds = KINDS[kind](n)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s = BSplineSolver(
            wires=wires,
            n_per_edge_per_wire=npe,
            feeds=feeds,
            wavelength=WL,
            wire_radius=0.002,
            degree=2,
            rotational_symmetry=(mode == "split"),
        )
    if mode == "split":
        assert s._rotational_map.split is not None
    else:
        assert s._rotational_map is None
    before = ss.RUNS["bs2"]
    t0 = time.perf_counter()
    z, _c = s.compute_impedance()
    cold = time.perf_counter() - t0
    cold_rep = s.fill_report(wires=False)["times"]
    t0 = time.perf_counter()
    z, _c = s.compute_impedance()
    wall = time.perf_counter() - t0
    ran = ss.RUNS["bs2"] - before
    assert ran == (2 if mode == "split" else 0)
    rep = s.fill_report(wires=False)["times"]
    out = {
        "deck": kind,
        "N": n,
        "mode": mode,
        "segments": int(sum(sum(e) for e in npe)),
        "cold_wall_s": round(cold, 3),
        "wall_s": round(wall, 3),
        "fill_s": round(rep["fill_s"] - cold_rep["fill_s"], 3),
        "factor_s": round(rep["factor_s"] - cold_rep["factor_s"], 3),
        "peak_rss_mb": round(
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1
        ),
        "z": [float(np.real(z)), float(np.imag(z))],
    }
    if mode == "split":
        st = s.rotational_symmetry_stats
        out.update(
            n_unknowns=st["n"],
            m=st["m"],
            p=st["p"],
            fill_rows=st["fill_rows"],
            split_fill_s=round(st["fill_s"], 3),
            split_harmonic_factor_s=round(st["harmonic_factor_s"], 3),
            split_schur_s=round(st["schur_s"], 3),
            split_solve_s=round(st["solve_s"], 3),
        )
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
