"""momwire#1251 hub re-reference probe: route vs dense on invented decks with
the mast listed first / in the middle / last.

Usage: python probe.py [N ...]   (default 4 16 32)
One JSON line per (family, N, hat, order, variable).
"""

import importlib.util
import json
import math
import os
import sys
import warnings

import numpy as np

from momwire import _features, _razor_sector, razor
from momwire.dropin.nec5 import _serve
from momwire.dropin.nec5._shell import render

razor._SECTOR_MIN_TABLE_SEGMENTS = 0  # the cost rule set aside (r4)
ROT = "MOMWIRE_X_ROTATIONAL_SYMMETRY"
PARTIAL = "MOMWIRE_X_PARTIAL_ROTATIONAL_SYMMETRY"
MAIN = os.environ.get("MAIN_SECTOR")  # main's _razor_sector.py, for gate 2


def deck(family, n, hat, order, apex=False):
    """Invented: `buried` -- an 8 m vertical from 0.2 m over n radials 1.5 m
    down to the soil then sloping 0.2 m deep to 10 m; `elev` -- a vertical
    from 1 m over n horizontal 10 m radials at 1 m. `hat` adds a flat
    two-arm head at the top (C2v under partial). `order`: where the mast's
    GW card sits (first / middle / last), its tag kept as 1. `apex` tops the
    mast with a small triangle: two 0.2 m arms out along x from the mast's
    top, and from their tips an inverted V of two one-segment wires up to
    an apex 0.2 m above the mast, on the axis, where nothing else meets
    (momwire#1251's apex: a two-end junction with no axial member)."""
    gw = []
    z0, top = (0.2, 8.0) if family == "buried" else (1.0, 9.0)
    mast = f"GW 1,24,0,0,{z0},0,0,{top},0.0125"
    t = 2
    for i in range(n):
        a = 2 * math.pi * i / n
        c, s = math.cos(a), math.sin(a)
        if family == "buried":
            gw.append(f"GW {t},4,0,0,{z0},{1.5 * c:.8f},{1.5 * s:.8f},0,0.001")
            gw.append(
                f"GW {t + 1},14,{1.5 * c:.8f},{1.5 * s:.8f},0,"
                f"{10 * c:.8f},{10 * s:.8f},-0.2,0.001"
            )
            t += 2
        else:
            gw.append(f"GW {t},14,0,0,{z0},{10 * c:.8f},{10 * s:.8f},{z0},0.001")
            t += 1
    if hat:
        gw.append(f"GW {t},8,0,0,{top},3.0,0,{top},0.0025")
        gw.append(f"GW {t + 1},8,0,0,{top},-3.0,0,{top},0.0025")
    if apex:
        for sx in (1, -1):
            gw.append(f"GW {t},1,0,0,{top},{0.2 * sx},0,{top},0.0025")
            gw.append(f"GW {t + 1},1,{0.2 * sx},0,{top},0,0,{top + 0.2},0.0025")
            t += 2
    pos = {"first": 0, "middle": len(gw) // 2, "last": len(gw)}[order]
    gw.insert(pos, mast)
    head = [f"CM invented: {family} vertical over {n} radials, hat={hat}", "CE"]
    tail = ["GE -1", "FR 0,1,0,0,7", "GN 2,0,0,0,13,0.005", "EX 0,1,1,1,1.,0.", "XQ"]
    return "\n".join(head + gw + tail + ["EN"]) + "\n"


def solve(text, var):
    for f in _features.FEATURES.values():
        for v in (f.env, *f.aliases):
            os.environ.pop(v, None)
    if var:
        os.environ[var] = "1"
    got = {}
    sf, ps = _serve._solver_for, _serve._port_solution

    def solver_seen(*a, **k):
        got["s"] = sf(*a, **k)
        return got["s"]

    def y_seen(solver, shared):
        r = ps(solver, shared)
        got["y"] = np.array(r.y)
        got["x"] = np.array(r.coeffs)
        return r

    _serve._solver_for, _serve._port_solution = solver_seen, y_seen
    runs = dict(_razor_sector.RUNS)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = render(text, basis="razor2p")
    finally:
        _serve._solver_for, _serve._port_solution = sf, ps
        if var:
            os.environ.pop(var)
    sector = razor._razor_sector
    d = {k: sector.RUNS.get(k, 0) - runs.get(k, 0) for k in sector.RUNS}
    s = got["s"]
    return {
        "z": np.linalg.inv(got["y"]),
        "x": got["x"],
        "out": out,
        "served": s._rotational_map is not None,
        "declined": s.rotational_symmetry_declined,
        "runs": d,
    }


def rel(a, b):
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


def main_module():
    spec = importlib.util.spec_from_file_location("momwire._razor_sector_main", MAIN)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


APEX = sys.argv[1:2] == ["apex"]
ns = [int(a) for a in sys.argv[1 + APEX :]] or [4, 16, 32]
cases = []
for fam in ("buried", "elev"):
    for n in ns:
        if APEX:
            cases.append((fam, n, False, ROT))
            cases.append((fam, n, False, PARTIAL))
            continue
        cases.append((fam, n, False, ROT))
        cases.append((fam, n, True, PARTIAL))
        cases.append((fam, n, True, ROT))
for fam, n, hat, var in cases:
    for order in ("first", "middle", "last"):
        text = deck(fam, n, hat, order, apex=APEX)
        ref = solve(text, None)
        got = solve(text, var)
        row = {
            "deck": f"{fam}{n}{'h' if hat else ''}{'a' if APEX else ''}",
            "order": order,
            "var": "partial" if var == PARTIAL else "rot",
            "served": got["served"],
            "declined": got["declined"],
            "runs": got["runs"],
            "z_rel": rel(got["z"], ref["z"]),
            "x_rel": rel(got["x"], ref["x"]),
            "z": [complex(v).__repr__() for v in np.ravel(got["z"])],
        }
        if MAIN:
            # the base module (main's, or the branch this one sits on)
            mine = razor._razor_sector
            razor._razor_sector = main_module()
            try:
                old = solve(text, var)
            finally:
                razor._razor_sector = mine
            row["base_served"] = old["served"]
            row["base_declined"] = old["declined"]
            row["main_bits"] = bool(
                np.array_equal(old["z"], got["z"])
                and np.array_equal(old["x"], got["x"])
            )
            row["main_out_same"] = old["out"] == got["out"]
        print(json.dumps(row), flush=True)
