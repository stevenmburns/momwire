"""momwire#2238 step 1, gate 6: deck (b) at about 1,500 segments, the
mirror route against the dense solve, one solve per fresh process.

    python probe_perf.py <bspline|sinusoidal> <route|dense>

prints one JSON line: wall, fill and factor seconds, peak RSS (MB), the
route's block size per irrep and |Z|. Run it interleaved and paired
(`run_perf.sh`); a single run is not a measurement."""

import json
import resource
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import momwire_serve_client

momwire_serve_client.pin_cpu_env()

import numpy as np  # noqa: E402

import decks  # noqa: E402
from momwire import BSplineSolver, SinusoidalSolver  # noqa: E402
from momwire import _mirror_symmetry as ms  # noqa: E402

ms.MIRRORS = "fallback"

# 32 radials x 40 segments, a 96-segment mast, a 3 x 16 + 3 x 16 + 24
# segment head: 1,400 + 120 = 1,520 segments.
N_RAD, N_ARM, N_MAST = 32, 40, 96
WL = 8.0


def deck():
    wires, npe, feeds = decks.headed(
        N_RAD,
        arm=2.0,
        mast=1.9,
        n_arm=N_ARM,
        n_mast=N_MAST,
        a=0.6,
        b=0.25,
        n_edge=16,
        n_bar=24,
    )
    return wires, npe, [(0, 0.05, 1 + 0j)]


def main():
    family, mode = sys.argv[1], sys.argv[2]
    cls = BSplineSolver if family == "bspline" else SinusoidalSolver
    wires, npe, feeds = deck()
    kw = dict(wires=wires, n_per_edge_per_wire=npe, feeds=feeds, wavelength=WL)
    kw["wire_radius"] = 0.004
    if cls is BSplineSolver:
        kw["degree"] = 2
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s = cls(rotational_symmetry=(mode == "route"), **kw)
    t0 = time.perf_counter()
    z, _c = s.compute_impedance()
    cold = time.perf_counter() - t0
    cold_rep = s.fill_report(wires=False)["times"]
    # A second solve of the same solver, warm: the first one pays the BLAS
    # pool start, which at this size is most of the factor clock.
    t0 = time.perf_counter()
    z, _c = s.compute_impedance()
    wall = time.perf_counter() - t0
    rep = s.fill_report(wires=False)
    for key in ("fill_s", "factor_s"):
        rep["times"][key] -= cold_rep[key]
    out = {
        "family": family,
        "mode": mode,
        "segments": int(sum(sum(e) for e in npe)),
        "cold_wall_s": round(cold, 3),
        "wall_s": round(wall, 3),
        "fill_s": round(rep["times"]["fill_s"], 3),
        "factor_s": round(rep["times"]["factor_s"], 3),
        "peak_rss_mb": round(
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1
        ),
        "z": [float(np.real(z)), float(np.imag(z))],
    }
    st = getattr(s, "rotational_symmetry_stats", None)
    if mode == "route" and st:
        out.update(
            group=st["group"],
            n=st["n"],
            fill_rows=st["fill_rows"],
            blocks=st["blocks"],
            irreps=st["irreps"],
            route_fill_s=round(st["fill_s"], 3),
            route_assemble_s=round(st["assemble_s"], 3),
            route_factor_s=round(st["factor_s"], 3),
        )
    print(json.dumps(out))


if __name__ == "__main__":
    main()
