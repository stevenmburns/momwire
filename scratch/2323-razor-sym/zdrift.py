"""Port Z of razor2p through the NEC-5 drop-in, default against each sector
route config (momwire#2323). Usage: python zdrift.py CFG DECK...
CFG: rot, partial, reuse_rot, reuse_partial (the reference is default, or
reuse for the reuse_* configs). One JSON line per deck: |dZ|/|Z|, the route
taken (sectors / group) or the decline, the crossing-table routes, line 2."""

import json
import os
import sys
import time
import warnings
import numpy as np
from momwire import razor, _razor_sector
from momwire.dropin.nec5 import _serve
from momwire.dropin.nec5._shell import render

warnings.simplefilter("ignore")
VARS = (
    "MOMWIRE_X_ROTATIONAL_SYMMETRY",
    "MOMWIRE_X_PARTIAL_ROTATIONAL_SYMMETRY",
    "MOMWIRE_X_PAIR_REUSE",
)
L = {}
o_sf, o_ps = _serve._solver_for, _serve._port_solution


def cap_sf(*a, **k):
    s = o_sf(*a, **k)
    L["s"] = s
    return s


def cap_ps(solver, shared):
    r = o_ps(solver, shared)
    L["y"] = np.array(r.y)
    return r


_serve._solver_for = cap_sf
_serve._port_solution = cap_ps


def run(text, cfg):
    for v in VARS:
        os.environ.pop(v, None)
    if "rot" in cfg:
        os.environ[VARS[0]] = "1"
    if "partial" in cfg:
        os.environ[VARS[1]] = "1"
    if "reuse" in cfg:
        os.environ[VARS[2]] = "1"
    razor._CROSSING_CHEB_ROUTE.clear()
    runs = dict(_razor_sector.RUNS)
    t0 = time.perf_counter()
    out = render(text, basis="razor2p")
    t = time.perf_counter() - t0
    s = L["s"]
    smap = s._rotational_map
    return {
        "Z": np.linalg.inv(L["y"]),
        "t": round(t, 3),
        "routes": dict(razor._CROSSING_CHEB_ROUTE),
        "runs": {k: v - runs[k] for k, v in _razor_sector.RUNS.items() if v != runs[k]},
        "sectors": None if smap is None else int(smap.n_sectors),
        "group": None if smap is None or smap.group is None else smap.group.name,
        "declined": s.rotational_symmetry_declined,
        "reuse_declined": s.pair_reuse_declined,
        "line2": out.splitlines()[1],
    }


cfg = sys.argv[1]
for deck in sys.argv[2:]:
    text = open(deck).read()
    ref = run(text, "reuse" if cfg.startswith("reuse") else "default")
    got = run(text, cfg)
    d = float(np.max(np.abs(got["Z"] - ref["Z"])) / np.max(np.abs(ref["Z"])))
    print(
        json.dumps(
            {
                "deck": os.path.basename(deck),
                "cfg": cfg,
                "rel": d,
                "Z_ref": [ref["Z"].ravel()[0].real, ref["Z"].ravel()[0].imag],
                "t_ref": ref["t"],
                "t": got["t"],
                **{k: v for k, v in got.items() if k not in ("Z", "t")},
                "ref_routes": ref["routes"],
                "ref_line2": ref["line2"],
            }
        ),
        flush=True,
    )
