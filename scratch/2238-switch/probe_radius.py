"""momwire#2238: why the split misses the dense solve on a deck whose mast is
not the radials' radius, on invented decks.

    python probe_radius.py [--force-dense]

The bs2 fill regularises each OBSERVER row with its own wire's radius
(`bspline.py`, "Per-wire radius"), so Z(i, j) and Z(j, i) differ wherever
wires i and j differ in radius: Z is not symmetric. The split reads
Z(R_s, T) for s != 0 as Z(T, R_s)^T. On a deck where T (the mast, the head)
and R (the radials) carry different radii, that read is a different matrix
from the one the dense solve factors.

One JSON line per (ground, N, T radius / R radius, property): the largest
|Z - Z^T| over the R x T blocks of the dense fill (of max|Z|), the split's
own `transpose_spread`, the dense Z_in solved with the transpose read
substituted (which isolates the read), and the split route's |dZ|/|Z|
against dense. `decks.measuring` at fine = 0.5; R's radius 2 mm."""

import json
import sys
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "2238-ground"))

import numpy as np  # noqa: E402

import decks  # noqa: E402
from momwire import BSplineSolver  # noqa: E402
from momwire import _rotational_symmetry as rs  # noqa: E402
from momwire import _substructure as ss  # noqa: E402

FINE = 0.5


def variant(n, ground, ratio, prop):
    kw, _ = decks.measuring(n, ground=ground, fine=FINE)
    nw = len(kw["wires"])
    t_wires = {0, nw - 3, nw - 2, nw - 1}  # the mast and the head
    a = 0.002
    if prop == "radius":
        kw["wire_radius"] = [a * ratio if w in t_wires else a for w in range(nw)]
    elif prop == "jacket":
        kw["wire_radius"] = a
        kw["insulation_radius"] = [3 * a if w in t_wires else None for w in range(nw)]
        kw["insulation_eps_r"] = [2.3 if w in t_wires else None for w in range(nw)]
    elif prop == "conductivity":
        kw["wire_radius"] = a
        kw["wire_conductivity"] = [3.5e7 if w in t_wires else 5.8e7 for w in range(nw)]
    return kw


def solve_with(s, M, geom, wire_knots, wbg, n, kcl_A):
    v, port_vectors, _vpf, all_voltages, kcl_con = s._feed_drive_and_readout(
        geom, wire_knots, wbg, n, kcl_A
    )
    sol = np.linalg.solve(M, np.column_stack([v, kcl_con.T]))
    w, X = sol[:, 0], sol[:, 1:]
    if kcl_con.shape[0]:
        w = w - X @ np.linalg.solve(kcl_con @ X, kcl_con @ w)
    return complex(s._per_feed_z(w, port_vectors, all_voltages))


def one(n, ground, ratio, prop):
    kw = variant(n, ground, ratio, prop)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dense = BSplineSolver(rotational_symmetry=False, **kw)
    zd, _ = dense.compute_impedance()
    ss.SUBSTRUCTURE = "prefer"
    rs._SECTOR_MAP_CACHE.clear()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            s = BSplineSolver(rotational_symmetry=True, **kw)
        assert s._rotational_map.split is not None, "the split did not read"
        before = ss.RUNS["bs2"]
        zs, _ = s.compute_impedance()
        assert ss.RUNS["bs2"] == before + 1, "the split did not run"
        spread = s.rotational_symmetry_stats["transpose_spread"]
        geom, supp, polys, kcl_A, knots, wbg, nb, sectors, tdofs, D = ss._bs2_prepare(s)
        Z = np.asarray(s._compute_Z_operator(geom, supp, polys))
    finally:
        ss.SUBSTRUCTURE = "off"
        rs._SECTOR_MAP_CACHE.clear()
    assert D is None
    sc = float(np.max(np.abs(Z)))
    asym = max(
        float(np.max(np.abs(Z[np.ix_(r, tdofs)] - Z[np.ix_(tdofs, r)].T)))
        for r in sectors
    )
    M = Z.copy()
    for r in sectors:
        M[np.ix_(r, tdofs)] = Z[np.ix_(tdofs, r)].T
    z_full = solve_with(s, Z, geom, knots, wbg, nb, kcl_A)
    z_read = solve_with(s, M, geom, knots, wbg, nb, kcl_A)
    return {
        "ground": ground,
        "N": n,
        "prop": prop,
        "ratio": ratio,
        "zin": [round(zd.real, 6), round(zd.imag, 6)],
        "asym_RT": asym / sc,
        "transpose_spread": spread,
        "dz_read_only": abs(z_read - z_full) / abs(z_full),
        "dz_split": abs(zs - zd) / abs(zd),
    }


def main():
    for ground in ("free", "over", "buried"):
        for n in (8, 16):
            for ratio in (1.0, 1.5, 3.0, 6.35, 12.7):
                print(json.dumps(one(n, ground, ratio, "radius")), flush=True)
            for prop in ("jacket", "conductivity"):
                print(json.dumps(one(n, ground, 1.0, prop)), flush=True)


if __name__ == "__main__":
    main()
