"""momwire#2182 probe: which dense LU route each golden render takes, and the
condition of every matrix it factors (exact kappa_1, gecon's estimate, and the
pivot ratio min|u_ii|/max|u_ii| the free screen reads).

    python scratch/2182-condition/probe_routes.py [--stable] [--limit N] > out.jsonl
"""

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import scipy.linalg

from momwire import _lapack

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "golden_printouts", ROOT / "scripts" / "golden_printouts.py"
)
G = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(G)

RECORDS = []


def _measure(route, a):
    a = np.asarray(a)
    if a.ndim != 2 or a.shape[0] != a.shape[1] or a.shape[0] == 0:
        RECORDS.append({"route": route, "shape": list(a.shape)})
        return
    a = np.array(a, dtype=np.complex128, order="F")
    n = a.shape[0]
    anorm = np.abs(a).sum(axis=0).max()
    lu, piv = scipy.linalg.lu_factor(a)
    d = np.abs(np.diagonal(lu))
    gecon = scipy.linalg.get_lapack_funcs("gecon", (lu,))
    rcond = float(gecon(lu, anorm, norm="1")[0])
    rec = {
        "route": route,
        "n": n,
        "rcond_est": rcond,
        "pivot_ratio": float(d.min() / d.max()) if d.max() > 0 else 0.0,
    }
    c = np.abs(a).max(axis=0)
    if c.min() > 0:
        ae = a / c
        lue = scipy.linalg.lu_factor(ae)[0]
        rec["rcond_coleq"] = float(
            gecon(lue, np.abs(ae).sum(axis=0).max(), norm="1")[0]
        )
    if n <= 3000:
        inv = np.linalg.inv(a)
        rec["rcond_exact"] = float(1.0 / (anorm * np.abs(inv).sum(axis=0).max()))
    RECORDS.append(rec)


def _wrap(name, argpos=0):
    orig = getattr(_lapack, name)

    def w(*args, **kw):
        a = args[argpos] if len(args) > argpos else kw.get("a")
        try:
            if name == "solve_stacked":
                a1 = np.asarray(a)
                if a1.ndim == 2:
                    _measure(name, a1)
                else:
                    RECORDS.append({"route": name, "shape": list(a1.shape)})
            else:
                _measure(name, a)
        except Exception as e:  # noqa: BLE001 - probe
            RECORDS.append({"route": name, "error": repr(e)})
        return orig(*args, **kw)

    setattr(_lapack, name, w)


for nm in ("lu_factor", "solve", "solve_transposed", "solve_stacked"):
    _wrap(nm)

# C++ routes that factor without coming back through _lapack.
CXX = {}
from momwire import razor  # noqa: E402

for cls_name in dir(razor):
    cls = getattr(razor, cls_name)
    if isinstance(cls, type):
        for meth in ("_cxx_front_port_solution",):
            if meth in cls.__dict__:
                orig = cls.__dict__[meth]

                def mk(orig, key):
                    def w(self, *a, **k):
                        out = orig(self, *a, **k)
                        CXX[key] = CXX.get(key, 0) + (out is not None)
                        return out

                    return w

                setattr(cls, meth, mk(orig, f"{cls_name}.{meth}"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stable", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    if args.stable:
        cases = [(d, dia, b) for d, dia, b in G.STABLE_CASES]
    else:
        cases = (
            [(e["deck"], "nec5", e["basis"]) for e in G.MANIFEST_ENTRIES]
            if hasattr(G, "MANIFEST_ENTRIES")
            else [
                (e["deck"], "nec5", e["basis"])
                for e in json.loads(G.MANIFEST.read_text())["entries"]
            ]
        )
    if args.limit:
        cases = cases[: args.limit]
    for deck, dialect, basis in cases:
        RECORDS.clear()
        CXX.clear()
        err = None
        try:
            G.render_raw(deck, basis, dialect)
        except Exception as e:  # noqa: BLE001 - probe
            err = repr(e)[:200]
        print(
            json.dumps(
                {
                    "deck": deck,
                    "dialect": dialect,
                    "basis": basis,
                    "solves": list(RECORDS),
                    "cxx": dict(CXX),
                    "error": err,
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
