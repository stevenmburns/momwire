"""momwire#2289 stage 1, gate 2: every fixture deck whose bs2 fill reaches the
cross family's far-block ACA, Z through the C++ route against Z through the
Python loop, bit for bit.

    python probe_fixtures.py [max_segments]

Walks tests/fixtures/**/*.nec, reads each deck's runs through the C++ front
(`bspline_front_geometry`, as tests/test_crossing_live_support_cxx_1941.py
does), and builds each run's BSplineSolver. A run whose C++-route fill
factored no far block by ACA is counted and skipped; the rest are filled
again with `_crossing_fill._ACA_CXX = False` and compared as uint64. One
JSON line per compared run, then a summary line."""

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np

from momwire import BSplineSolver, _accel
from momwire import _crossing_fill as cf

ROOT = Path(__file__).resolve().parents[2]
MAX_SEGS = int(sys.argv[1]) if len(sys.argv) > 1 else 3000


def z_of(kwargs, cxx):
    cf._ACA_CXX = cxx
    before = (cf._ROUTES["far_aca_cxx"], cf._ROUTES["far_aca_py"])
    s = BSplineSolver(**kwargs)
    g = s._build_geometry()
    supp, polys, *_ = s._build_basis_polynomials(g)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        Z = np.ascontiguousarray(s._compute_Z_operator(g, supp, polys))
    ran = (cf._ROUTES["far_aca_cxx"] - before[0], cf._ROUTES["far_aca_py"] - before[1])
    return Z, ran


def main():
    acc = _accel.acc
    seen = compared = same = skipped_big = no_aca = unread = 0
    for path in sorted((ROOT / "tests" / "fixtures").rglob("*.nec")):
        try:
            entries = acc.bspline_front_geometry(path.read_bytes())
        except Exception:  # noqa: BLE001 — a deck the front does not read is not this gate's
            unread += 1
            continue
        for k, e in enumerate(entries):
            kw = e.get("kwargs") if isinstance(e, dict) else None
            if not kw or kw.get("ground_model") != "sommerfeld":
                continue
            seen += 1
            nseg = sum(sum(x) for x in kw.get("n_per_edge_per_wire", [[0]]))
            if nseg > MAX_SEGS:
                skipped_big += 1
                continue
            try:
                t0 = time.perf_counter()
                zc, ran = z_of(kw, True)
                tc = time.perf_counter() - t0
            except Exception as exc:  # noqa: BLE001 — a refused run is not this gate's
                print(
                    json.dumps(
                        {
                            "deck": str(path.relative_to(ROOT)),
                            "run": k,
                            "error": type(exc).__name__,
                        }
                    )
                )
                continue
            if ran[0] == 0:
                no_aca += 1
                continue
            t0 = time.perf_counter()
            zp, ran_p = z_of(kw, False)
            tp = time.perf_counter() - t0
            assert ran_p[0] == 0 and ran_p[1] == ran[0], (ran, ran_p)
            eq = bool(np.array_equal(zc.view(np.uint64), zp.view(np.uint64)))
            compared += 1
            same += eq
            rel = float(np.max(np.abs(zc - zp)) / np.max(np.abs(zp)))
            print(
                json.dumps(
                    {
                        "deck": str(path.relative_to(ROOT)),
                        "run": k,
                        "segments": nseg,
                        "aca_sandwiches": ran[0],
                        "bit_identical": eq,
                        "max_rel": rel,
                        "cxx_s": round(tc, 2),
                        "py_s": round(tp, 2),
                    }
                ),
                flush=True,
            )
    print(
        json.dumps(
            {
                "summary": True,
                "sommerfeld_runs": seen,
                "compared": compared,
                "bit_identical": same,
                "no_aca": no_aca,
                "skipped_over_max_segments": skipped_big,
                "unread_decks": unread,
            }
        )
    )


if __name__ == "__main__":
    main()
