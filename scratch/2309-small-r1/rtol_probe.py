"""Hankel-form |dS|/|c1| against the reference as rtol tightens (form forced H)."""

import json
import sys

import numpy as np

from momwire._accel import acc

ref = json.load(open(sys.argv[1]))
eps = complex(*ref["eps_t"])
k2 = ref["k2"]


def surf(six, r1):
    v_rr, v_zz, v_rz, v_r1, v, u = six
    k1s = k2 * k2 * eps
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


print("| R1 | theta | rtol 1e-9 | 1e-11 | 1e-12 | 1e-13 |")
print("|---|---|---|---|---|---|")
for row in ref["rows"]:
    rho, h = row["rho"], row["h"]
    if rho < 2 * h:
        continue
    r1 = float(np.hypot(rho, h))
    sr = surf(np.array([complex(*p) for p in row["six"]]), r1)
    errs = []
    for rt in (1e-9, 1e-11, 1e-12, 1e-13):
        v = acc.somm_six_integrals_batch(
            eps, k2, np.array([rho]), np.array([h]), rt, 2, 0
        )[0]
        errs.append(float(np.max(np.abs(surf(v, r1) - sr))))
    print(
        f"| {r1:.0e} | {np.arctan2(h, rho):.2f} | "
        + " | ".join(f"{e:.1e}" for e in errs)
        + " |"
    )
