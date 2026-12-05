"""momwire#2238 step 2: the split against the dense bs2 solve of the same
deck, free space, decks (a) (b) (c) at N = 8, 16, 32, flat and sloped.

    python probe_agree.py

One JSON line per deck: the route's reading (N, R and T segments, fill
rows), |dZ|/|Z| and max|dI|/max|I| for compute_impedance, the same for the
port solution's Y and X, and the spread between the directly filled
Z(R_0, T) and Z(T, R_0)^T. The dense solve is a solver built with
rotational_symmetry=False, and the split's run counter is read before and
after it to prove it did not go through the split."""

import json
import sys
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

import decks  # noqa: E402
from momwire import BSplineSolver  # noqa: E402
from momwire import _rotational_symmetry as rs  # noqa: E402
from momwire import _substructure as ss  # noqa: E402

WL = 20.0


def build(deck, rot):
    wires, npe, feeds = deck
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return BSplineSolver(
            wires=wires,
            n_per_edge_per_wire=npe,
            feeds=feeds,
            wavelength=WL,
            wire_radius=0.002,
            degree=2,
            rotational_symmetry=rot,
        )


def rel(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


def one(kind, n, slope, **extra):
    mode = "prefer" if kind.startswith("c") else "fallback"
    ss.SUBSTRUCTURE = mode
    rs._SECTOR_MAP_CACHE.clear()
    deck = decks.DECKS[kind[0]](n, slope=slope, **extra)
    s = build(deck, True)
    smap = s._rotational_map
    assert smap is not None and smap.split is not None, "the split did not read"
    before = ss.RUNS["bs2"]
    zs, cs = s.compute_impedance()
    assert ss.RUNS["bs2"] == before + 1
    st = dict(s.rotational_symmetry_stats)
    ps = s.compute_port_solution()
    assert ss.RUNS["bs2"] == before + 2
    ss.SUBSTRUCTURE = "off"
    d = build(deck, False)
    assert d._rotational_map is None
    zd, cd = d.compute_impedance()
    pd = d.compute_port_solution()
    assert ss.RUNS["bs2"] == before + 2, "the dense solve went through the split"
    return {
        "deck": kind,
        "N": n,
        "slope": slope,
        "n_sectors": smap.n_sectors,
        "r_segs": smap.split.r_segs,
        "t_segs": smap.split.t_segs,
        "unknowns": st["n"],
        "m": st["m"],
        "p": st["p"],
        "fill_rows": st["fill_rows"],
        "zin": [float(np.real(zd)), float(np.imag(zd))],
        "dz": rel(zs, zd),
        "dI": rel(cs, cd),
        "dY": rel(ps.y, pd.y),
        "dX": rel(ps.coeffs, pd.coeffs),
        "transpose_spread": st["transpose_spread"],
    }


def main():
    worst = {"dz": 0.0, "dI": 0.0, "dY": 0.0, "dX": 0.0}
    for kind, extra in (("a", {}), ("b", {}), ("c", {}), ("c4", {"n_hat": 4})):
        for n in (8, 16, 32):
            for slope in (0.0, 1.5):
                out = one(kind, n, slope, **extra)
                for k in worst:
                    worst[k] = max(worst[k], out[k])
                print(json.dumps(out), flush=True)
    print(json.dumps({"worst": worst}))


if __name__ == "__main__":
    main()
