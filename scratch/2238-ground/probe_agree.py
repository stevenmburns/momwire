"""momwire#2238 step 3, gate 1: the symmetry route against the DENSE solve of
the same deck, over ground and buried.

    python probe_agree.py [N ...]

Decks from `decks.measuring` at `fine=0.5`: grounds "over" (Sommerfeld, every
wire in the air), "image" (reflection-coefficient), "pec", "buried"
(Sommerfeld, radials crossing into the soil), and "free" as the control.
Variants: the headed deck (C2v: the mirror route under MIRRORS="prefer", and
the split under SUBSTRUCTURE="prefer"), the feed line off one side and the
EZNEC-style far wire (G trivial: the split only).

One JSON line per (deck, route): |dZ|/|Z| and max|dI|/max|I| for
compute_impedance, and the same for the port solution's Y and X. The dense
solve is built with rotational_symmetry=False, and each route's run counter
is read before and after it, so a dense comparison that went through a route
(or a route solve that did not) fails the probe instead of agreeing with
itself.

Run once as is and once with PROBE_GROUNDS=buried MOMWIRE_CROSSING_FORCE_DENSE=1 (the crossing
fill's far blocks then skip their 1e-7 ACA pass; read at import, so a fresh
process): the buried rows separate the route's own error from the dense
fill's ACA floor."""

import json
import os
import sys
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

import decks  # noqa: E402
from momwire import BSplineSolver, SinusoidalSolver  # noqa: E402
from momwire import _mirror_symmetry as ms  # noqa: E402
from momwire import _rotational_symmetry as rs  # noqa: E402
from momwire import _substructure as ss  # noqa: E402

FINE = 0.5
# PROBE_GROUNDS=buried runs the buried rows alone (the ACA-off rerun).
GROUNDS = os.environ.get("PROBE_GROUNDS", "free,pec,image,over,buried").split(",")


def build(cls, kw, rot):
    kw = dict(kw)
    if cls is not BSplineSolver:
        kw.pop("degree")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return cls(rotational_symmetry=rot, **kw)


def rel(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


def runs():
    return ms.RUNS["bs2"] + ms.RUNS["sinusoidal"] + ss.RUNS["bs2"]


def route(cls, kw, mode):
    ms.MIRRORS, ss.SUBSTRUCTURE = (
        ("prefer", "off") if mode == "mirror" else ("off", "prefer")
    )
    rs._SECTOR_MAP_CACHE.clear()
    try:
        s = build(cls, kw, True)
        smap = s._rotational_map
        if mode == "mirror":
            assert smap.group is not None, "the mirror route did not read"
        else:
            assert smap.split is not None, "the split did not read"
        before = runs()
        z, c = s.compute_impedance()
        st = dict(s.rotational_symmetry_stats)
        ps = s.compute_port_solution()
        assert runs() == before + 2, "the route did not run"
        return smap, z, c, ps, st
    finally:
        ms.MIRRORS, ss.SUBSTRUCTURE = "off", "off"
        rs._SECTOR_MAP_CACHE.clear()


def main():
    ns = [int(a) for a in sys.argv[1:]] or [8, 16]
    worst = {}
    cases = []
    for n in ns:
        for ground in GROUNDS:
            for variant in ("head", "feed", "far"):
                modes = ("mirror", "split") if variant == "head" else ("split",)
                for mode in modes:
                    cases.append((BSplineSolver, n, ground, variant, mode))
        for ground in [g for g in ("image", "over") if g in GROUNDS]:
            cases.append((SinusoidalSolver, n, ground, "head", "mirror"))
    dense_cache = {}
    for cls, n, ground, variant, mode in cases:
        kw, _ = decks.measuring(
            n,
            ground=ground,
            fine=FINE,
            feedline=variant == "feed",
            farwire=variant == "far",
        )
        key = (cls, n, ground, variant)
        if key not in dense_cache:
            d = build(cls, kw, False)
            assert d._rotational_map is None
            before = runs()
            dense_cache[key] = (d.compute_impedance(), d.compute_port_solution())
            assert runs() == before, "the dense solve went through a route"
        (zd, cd), pd = dense_cache[key]
        smap, z, c, ps, st = route(cls, kw, mode)
        out = {
            "family": cls.__name__,
            "N": n,
            "ground": ground,
            "variant": variant,
            "route": mode,
            "group": None if smap.group is None else smap.group.name,
            "n": st.get("n"),
            "fill_rows": st.get("fill_rows"),
            "zin": [round(float(np.real(zd)), 6), round(float(np.imag(zd)), 6)],
            "dz": rel(z, zd),
            "dI": rel(c, cd),
            "dY": rel(ps.y, pd.y),
            "dX": rel(ps.coeffs, pd.coeffs),
        }
        if mode == "mirror":
            out["solved"] = st.get("solved")
        else:
            out["transpose_spread"] = st.get("transpose_spread")
        for k in ("dz", "dI", "dY", "dX"):
            g = (ground == "buried", k)
            worst[g] = max(worst.get(g, 0.0), out[k])
        print(json.dumps(out), flush=True)
    print(
        json.dumps(
            {
                "force_dense": bool(os.environ.get("MOMWIRE_CROSSING_FORCE_DENSE")),
                "worst_not_buried": {k: v for (b, k), v in worst.items() if not b},
                "worst_buried": {k: v for (b, k), v in worst.items() if b},
            }
        )
    )


if __name__ == "__main__":
    main()
