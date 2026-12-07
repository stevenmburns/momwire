"""momwire#2238: dense against the harmonic route against
`partial_rotational_symmetry`, one solve per fresh process.

    python probe_switch_perf.py <over|buried> <screen|head|mixed|feed> <N> <dense|rot|partial>

Decks from `scratch/2238-ground/decks.py` at measuring size (fine = 1):
"screen" is the radial field and mast with no head (C_N whole, so the
harmonic route serves it), "head" adds the zig-zag head (C2v; the harmonic
route refuses it), "mixed" is the headed deck with the mast and head at
1.5x the radials' radius (the split refuses it; the mirror group serves),
"feed" a feed line off one side (G trivial). "rot" is
rotational_symmetry=True, "partial" partial_rotational_symmetry=True.

One JSON line: the reading, a cold and a warm solve, the warm fill and
factor from the fill report, peak RSS and Z."""

import json
import resource
import sys
import time
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "2238-ground"))

import decks  # noqa: E402
from momwire import BSplineSolver  # noqa: E402


def main():
    ground, deck, n, mode = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
    kw, _ = decks.measuring(
        n, ground=ground, fine=1.0, head=deck != "screen", feedline=deck == "feed"
    )
    if deck == "mixed":
        nw = len(kw["wires"])
        t = {0, nw - 3, nw - 2, nw - 1}
        kw["wire_radius"] = [0.003 if w in t else 0.002 for w in range(nw)]
    flags = {
        "dense": dict(rotational_symmetry=False),
        "rot": dict(rotational_symmetry=True),
        "partial": dict(partial_rotational_symmetry=True),
    }[mode]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s = BSplineSolver(**flags, **kw)
        smap = s._rotational_map
        reading = (
            "dense"
            if smap is None
            else f"mirror {smap.group.name}"
            if smap.group is not None
            else f"split N={smap.n_sectors}"
            if smap.split is not None
            else f"harmonic N={smap.n_sectors}"
        )
        t0 = time.perf_counter()
        z, _c = s.compute_impedance()
        cold = time.perf_counter() - t0
        cold_rep = s.fill_report(wires=False)["times"]
        t0 = time.perf_counter()
        z, _c = s.compute_impedance()
        wall = time.perf_counter() - t0
    rep = s.fill_report(wires=False)["times"]
    print(
        json.dumps(
            {
                "ground": ground,
                "deck": deck,
                "N": n,
                "mode": mode,
                "reading": reading,
                "cold_wall_s": round(cold, 3),
                "wall_s": round(wall, 3),
                "fill_s": round(rep["fill_s"] - cold_rep["fill_s"], 3),
                "factor_s": round(rep["factor_s"] - cold_rep["factor_s"], 3),
                "peak_rss_mb": round(
                    resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1
                ),
                "z": [float(z.real), float(z.imag)],
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
