"""momwire#2309: evaluator dumps (eval_dump.py) against ref_mp.py's reference.

usage: python cmp.py ref.json before.json [after.json]
Per point and evaluator column: the worst per-integral relative error
max_i |I_i - ref_i| / |ref_i| ("rel") and the issue's surface metric
max_S |dS| / |c1|, with S / c1 = R1 e^{j k2 R1} k^2 (integral combination).
"""

import json
import sys

import numpy as np


def cx(v):
    return np.array([complex(a, b) for a, b in v])


def surf(six, k2, eps_t, r1):
    v_rr, v_zz, v_rz, v_r1, v, u = six
    k1s = k2 * k2 * eps_t
    k2s = k2 * k2
    ph = r1 * np.exp(1j * k2 * r1)
    return np.array(
        [
            ph * k1s * v_rz,
            ph * k1s * (v_zz + k2s * v),
            ph * k2s * (v_rr + u),
            -ph * k2s * (v_r1 + u),
        ]
    )


def main():
    ref = json.load(open(sys.argv[1]))
    dumps = [json.load(open(p)) for p in sys.argv[2:]]
    eps_t = complex(*ref["eps_t"])
    k2 = float(ref["k2"])
    cols = ("auto6", "auto9", "bessel9", "python9")
    tags = ["before", "after"][: len(dumps)]
    print(f"eps_t={eps_t} k2={k2} ref dps={ref['dps']}")
    hdr = "| R1 (m) | theta | form | ref check |"
    for t in tags:
        for c in cols:
            hdr += f" {t} {c} rel / dS |"
        hdr += f" {t} ms (auto6 / bessel9) |"
    print(hdr)
    print("|" + "---|" * (hdr.count("|") - 1))
    for k, r in enumerate(ref["rows"]):
        rho, h = r["rho"], r["h"]
        r1 = float(np.hypot(rho, h))
        th = float(np.arctan2(h, rho))
        R = cx(r["six"])
        SR = surf(R, k2, eps_t, r1)
        line = f"| {r1:.0e} | {th:.2f} | {'J' if rho < 2 * h else 'H'} | {r.get('check', float('nan')):.0e} |"
        for d in dumps:
            row = d["rows"][k]
            assert (row["rho"], row["h"]) == (rho, h)
            for c in cols:
                v = cx(row[c])
                rel = np.max(np.abs(v - R) / np.abs(R))
                ds = np.max(np.abs(surf(v, k2, eps_t, r1) - SR))
                line += f" {rel:.1e} / {ds:.1e} |"
            line += f" {1e3 * row['auto6_s']:.2f} / {1e3 * row['bessel9_s']:.2f} |"
            if not np.array_equal(cx(row["auto9"]), cx(row["auto9_scalar"])):
                line += " LANES!=SCALAR"
        print(line)


if __name__ == "__main__":
    main()
