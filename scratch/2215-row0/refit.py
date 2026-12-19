"""momwire#2215: fit n = ceil((1 + K max(F - F0, 0)^b) * scale), with
F = max(Re k_m - k_p, 0)/k_p * min(k_p r_max, c/alpha), against the measured
requirement: req = max(largest failing n, first passing n * (its worst/1e-3)^(1/4)).
Cells that never pass are reported and held to their largest n tried."""

import json
import math
import sys
import os
import numpy as np

C0 = 299792458.0
E0 = 8.8541878128e-12
T = 1e-3
axis = sys.argv[1]
recs = []
for fn in sys.argv[2:]:
    for l in open(fn):
        if not l.startswith("{"):
            continue
        r = json.loads(l)
        k = "n" if "n" in r["runs"][0] else "m"
        fails = [x[k] for x in r["runs"] if x["worst"] > T]
        passes = [x for x in r["runs"] if x["worst"] <= T]
        if not passes and r["runs"][-1]["worst"] >= 3.0:
            print(
                "SKIP spurious theta=90 record (pre-global-floor)",
                r["er"],
                r["sigma"],
                r["f_MHz"],
                r["zp"],
                r["r_top_wl"],
            )
            continue
        if passes:
            p0 = min(passes, key=lambda x: x[k])
            req = max(
                max(fails, default=0) + 0.01,
                p0[k] * (max(p0["worst"], 1e-12) / T) ** 0.25,
            )
        else:
            req = r["runs"][-1][k] * (r["runs"][-1]["worst"] / T) ** 0.25
            print(
                "NEVER PASSED",
                fn,
                r["er"],
                r["sigma"],
                r["f_MHz"],
                r["zp"],
                r["r_top_wl"],
                r["runs"][-1]["worst"],
            )
        om = 2 * math.pi * r["f_MHz"] * 1e6
        et = complex(r["er"], -r["sigma"] / (om * E0))
        km = np.sqrt(et)
        km = km.conjugate() if km.imag > 0 else km
        scale = 1.0 if (axis == "R" or r["r_top_wl"] <= 2) else 0.5
        recs.append(
            (
                req,
                -km.imag,
                km.real,
                2 * math.pi * r["r_top_wl"],
                scale,
                (r["er"], r["sigma"], r["f_MHz"], r["zp"], r["r_top_wl"]),
            )
        )


def rule(c, F0, b, K, rec):
    req, a, re, X, sc, _ = rec
    F = max(re - 1, 0) * min(X, c / a if a > 0 else 1e9)
    return max(1, math.ceil((1 + K * max(F - F0, 0) ** b) * sc - 1e-9)), F


res = []
for c in (1.0, 1.5, 2.0, 3.0, 4.0, 6.0):
    for F0 in (0, 1, 2, 3, 4, 5):
        for b in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2):
            Ks = []
            ok = True
            for rec in recs:
                req, a, re, X, sc, _ = rec
                F = max(re - 1, 0) * min(X, c / a if a > 0 else 1e9)
                need = req / sc - 1
                if need <= 0:
                    continue
                if F <= F0:
                    ok = False
                    break
                Ks.append(need / (F - F0) ** b)
            if not ok:
                continue
            K = max(Ks)
            tot = sum(rule(c, F0, b, K, rec)[0] for rec in recs)
            res.append((tot, c, F0, b, K))
res.sort()
print("ideal", sum(max(1, math.ceil(r[0])) for r in recs), "cells", len(recs))
for x in res[:8]:
    print("total %d c %.1f F0 %g b %.1f K %.4f" % x)
if os.environ.get("SHOW"):
    c, F0, b, K = (float(v) for v in os.environ["SHOW"].split(","))
    for rec in sorted(recs, key=lambda r: r[5]):
        n, F = rule(c, F0, b, K, rec)
        print(
            "  %-32s req %5.2f rule %3d F %6.2f %s"
            % (rec[5], rec[0], n, F, "UNDER" if n < rec[0] else "")
        )
