"""|dS|/|c1| of the installed evaluator on the committed reference fixture.

usage: python fixture_errs.py   (run under each tree's PYTHONPATH)
"""

import json
import time
from pathlib import Path

import numpy as np

import momwire
import momwire._sommerfeld as sm
from momwire._accel import acc

REF = json.loads(
    (Path.home() / "sh-22/tests/fixtures/somm_small_r1_2309/reference.json").read_text()
)
K2 = REF["k2"]


def surf(six, eps, r1):
    v_rr, v_zz, v_rz, v_r1, v, u = six
    k1s = K2 * K2 * eps
    k2s = K2 * K2
    ph = r1 * np.exp(1j * K2 * r1)
    return np.array(
        [
            ph * k1s * v_rz,
            ph * k1s * (v_zz + k2s * v),
            ph * k2s * (v_rr + u),
            -ph * k2s * (v_r1 + u),
        ]
    )


print(momwire.__file__)
print(
    "| ground | R1 | theta | auto 1e-9 | auto 1e-12 | forced J 1e-9 | forced J 1e-12 | Python 1e-9 | Python s |"
)
print("|---|---|---|---|---|---|---|---|---|")
for g in REF["grounds"]:
    eps = complex(*g["eps_t"])
    for row in g["rows"]:
        rho, h = row["rho"], row["h"]
        r1 = float(np.hypot(rho, h))
        sr = surf(np.array([complex(*p) for p in row["six"]]), eps, r1)

        def e(six, eps=eps, r1=r1, sr=sr):
            return float(np.max(np.abs(surf(six, eps, r1) - sr)))

        cols = []
        for form in (0, 1):
            for rt in (1e-9, 1e-12):
                if form == 1 and h == 0.0:
                    cols.append("-")
                    continue
                v = acc.somm_six_integrals_batch(
                    eps, K2, np.array([rho]), np.array([h]), rt, form, 0
                )[0]
                cols.append(f"{e(v):.1e}")
        t0 = time.perf_counter()
        py = sm._six_integrals(eps, K2, rho, h, 1e-9)
        dt = time.perf_counter() - t0
        cols += [f"{e(py):.1e}", f"{dt:.2f}"]
        print(
            f"| {g['name']} | {row['r1']:g} | {row['theta']} | "
            + " | ".join(cols)
            + " |"
        )
