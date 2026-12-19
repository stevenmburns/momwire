"""momwire#2215: refit the theta gain with the validation sweep's own
requirement estimates (m * (T_worst/1e-3)^(1/4) at the rule's lattice) joined
to the theta sweep's. F0 1.9, envelope 1, b and K searched."""

import json
import math
import numpy as np

C0 = 299792458.0
E0 = 8.8541878128e-12
T = 1e-3
pts = {}


def F_of(er, sg, f, rt, c=1.0):
    om = 2 * math.pi * f * 1e6
    et = complex(er, -sg / (om * E0))
    km = np.sqrt(et)
    km = km.conjugate() if km.imag > 0 else km
    a = -km.imag
    X = 2 * math.pi * rt
    return max(km.real - 1, 0) * min(X, c / a if a > 0 else 1e9)


for l in open("theta_2wl_f3.jsonl"):
    if not l.startswith("{"):
        continue
    r = json.loads(l)
    fails = [x["m"] for x in r["runs"] if x["worst"] > T]
    passes = [x for x in r["runs"] if x["worst"] <= T]
    if not passes:
        continue
    p0 = min(passes, key=lambda x: x["m"])
    req = max(
        max(fails, default=0) + 0.01, p0["m"] * (max(p0["worst"], 1e-12) / T) ** 0.25
    )
    k = (r["er"], r["sigma"], r["f_MHz"], r["zp"], r["r_top_wl"])
    pts[k] = max(pts.get(k, 0), req)
vals = {}
for l in open("val.jsonl"):
    if not l.startswith("{"):
        continue
    r = json.loads(l)
    req = r["m"] * (max(r["T_worst"], 1e-12) / T) ** 0.25
    k = (r["er"], r["sigma"], r["f_MHz"], r["zp"], r["r_top_wl"])
    vals[k] = req
pts.update(vals)  # the validation ran at the final ln R lattice: it wins
for b in (1.0, 1.2, 1.5):
    Ks = []
    for (er, sg, f, zp, rt), req in pts.items():
        sc = 1.0 if rt <= 2 else 0.5
        F = F_of(er, sg, f, rt)
        need = (math.ceil(req - 1e-9) - 1) / sc - 1  # units must exceed this
        if need < 0:
            continue
        if F <= 1.9:
            print(
                "  below knee but needs",
                (er, sg, f, zp, rt),
                round(req, 2),
                round(F, 2),
            )
            continue
        Ks.append(((need + 1e-6) / (F - 1.9) ** b, (er, sg, f, zp, rt), round(req, 2)))
    Ks.sort(reverse=True)
    K = Ks[0][0]
    tot = sum(
        max(
            1,
            math.ceil(
                (1 + K * max(F_of(*k[:3], k[4]) - 1.9, 0) ** b)
                * (1.0 if k[4] <= 2 else 0.5)
                - 1e-9
            ),
        )
        for k in pts
    )
    print("b %.1f K %.4f total %d binding %s %s" % (b, K, tot, Ks[0][1:], Ks[1][1:]))
