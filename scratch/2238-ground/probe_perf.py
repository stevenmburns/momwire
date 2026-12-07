"""momwire#2238 step 3, gate 5: the route against the dense bs2 solve, one
deck per fresh process, over Sommerfeld and buried.

    python probe_perf.py <over|buried> <head|feed|far> <N> <dense|mirror|split> [reuse]

A fifth argument "reuse" builds the solver with pair_reuse=True (the
over-ground route then declines its plan by name; `run_reuse.sh`).

The measuring deck (`decks.measuring`, fine = 1): N radials of 11 + 3 + 30
segments, a 24-segment mast, the 120-segment zig-zag head, Sommerfeld
ground; "feed" adds a 40-segment feed line off one side, "far" a 3-segment
far wire. "mirror" is MIRRORS = "prefer" (C2v, A1 only), "split" is
SUBSTRUCTURE = "prefer".

Prints one JSON line: a cold solve (first LAPACK and OpenMP calls, the
Sommerfeld grid build), a warm second solve of the same solver, the warm
solve's fill and factor seconds from the fill report, the route's own
clocks, the peak RSS, and Z (the pairs' agreement at measuring size)."""

import json
import resource
import sys
import time
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import decks  # noqa: E402
from momwire import BSplineSolver  # noqa: E402
from momwire import _mirror_symmetry as ms  # noqa: E402
from momwire import _substructure as ss  # noqa: E402


def main():
    ground, variant, n, mode = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
    reuse = len(sys.argv) > 5 and sys.argv[5] == "reuse"
    if mode == "mirror":
        ms.MIRRORS = "prefer"
    elif mode == "split":
        ss.SUBSTRUCTURE = "prefer"
    kw, _ = decks.measuring(
        n, ground=ground, fine=1.0, feedline=variant == "feed", farwire=variant == "far"
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s = BSplineSolver(
            rotational_symmetry=(mode != "dense"), pair_reuse=reuse or None, **kw
        )
        smap = s._rotational_map
        if mode == "dense":
            assert smap is None
        elif mode == "mirror":
            assert smap.group is not None
        else:
            assert smap.split is not None
        before = ms.RUNS["bs2"] + ss.RUNS["bs2"]
        t0 = time.perf_counter()
        z, _c = s.compute_impedance()
        cold = time.perf_counter() - t0
        cold_rep = s.fill_report(wires=False)["times"]
        t0 = time.perf_counter()
        z, _c = s.compute_impedance()
        wall = time.perf_counter() - t0
    ran = ms.RUNS["bs2"] + ss.RUNS["bs2"] - before
    assert ran == (0 if mode == "dense" else 2)
    rep = s.fill_report(wires=False)["times"]
    out = {
        "ground": ground,
        "variant": variant,
        "N": n,
        "mode": mode + ("+reuse" if reuse else ""),
        "pair_reuse_declined": s.pair_reuse_declined,
        "segments": int(sum(sum(e) for e in kw["n_per_edge_per_wire"])),
        "cold_wall_s": round(cold, 3),
        "wall_s": round(wall, 3),
        "fill_s": round(rep["fill_s"] - cold_rep["fill_s"], 3),
        "factor_s": round(rep["factor_s"] - cold_rep["factor_s"], 3),
        "peak_rss_mb": round(
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1
        ),
        "z": [float(z.real), float(z.imag)],
    }
    if mode != "dense":
        st = s.rotational_symmetry_stats
        out["route"] = {
            k: (round(v, 4) if isinstance(v, float) else v)
            for k, v in st.items()
            if k
            in (
                "n",
                "m",
                "p",
                "fill_rows",
                "fill_s",
                "factor_s",
                "assemble_s",
                "harmonic_factor_s",
                "schur_s",
                "solve_s",
                "blocks",
                "group",
            )
        }
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
