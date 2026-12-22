"""momwire#2309: dump the installed evaluator's six integrals at a points file.

usage: python eval_dump.py points.json out.json
Records, per point, the C++ evaluator (lanes, rtol 1e-6 and 1e-9, auto form,
plus forced Bessel form=1 at 1e-9), its scalar walk, the Python twin, and the
best-of-3 wall time of each C++ call.
"""

import json
import sys
import time

import numpy as np

from momwire import _sommerfeld as som
from momwire._accel import acc


def call(eps_t, k2, rho, h, rtol, form, lanes):
    kw = {} if lanes else {"lanes": False}
    best = np.inf
    for _ in range(3):
        t0 = time.perf_counter()
        out = acc.somm_six_integrals_batch(
            eps_t, k2, np.array([rho]), np.array([h]), rtol, form, 0, **kw
        )
        best = min(best, time.perf_counter() - t0)
    return [[float(v.real), float(v.imag)] for v in out[0]], best


def main():
    spec = json.load(open(sys.argv[1]))
    eps_t = complex(*spec["eps_t"])
    k2 = float(spec["k2"])
    rows = []
    for rho, h in spec["pts"]:
        row = {"rho": rho, "h": h}
        for name, rtol, form, lanes in (
            ("auto6", 1e-6, 0, True),
            ("auto9", 1e-9, 0, True),
            ("auto9_scalar", 1e-9, 0, False),
            ("bessel9", 1e-9, 1, True),
        ):
            v, t = call(eps_t, k2, rho, h, rtol, form, lanes)
            row[name] = v
            row[name + "_s"] = t
        py = som._six_integrals(eps_t, k2, rho, h, 1e-9)
        row["python9"] = [[float(v.real), float(v.imag)] for v in py]
        rows.append(row)
    json.dump({"eps_t": spec["eps_t"], "k2": k2, "rows": rows}, open(sys.argv[2], "w"))


if __name__ == "__main__":
    main()
