"""The Bessel form's residual at 10 um against the adaptive depth cap."""

import sys
import numpy as np

sys.path.insert(
    0, str(__import__("pathlib").Path(__file__).resolve().parents[2] / "tests")
)
import momwire._sommerfeld as S
import test_somm_small_r1_2309 as T

seg = S._adaptive_segment
for g, row in [c.values for c in T.CASES]:
    if row["h"] == 0 or row["r1"] > 1.1e-4:
        continue
    e = complex(*g["eps_t"])
    o = []
    for depth in (14, 18, 22, 26):
        mn = [99]

        def w(f, a, b, rt, d=None, whole=None, D=depth, mn=mn):
            d = D if d is None else d
            mn[0] = min(mn[0], d)
            return seg_(f, a, b, rt, d, whole)

        def seg_(f, z0, z1, rtol, d, whole):
            whole = S._gauss_segment(f, z0, z1) if whole is None else whole
            m = 0.5 * (z0 + z1)
            l = S._gauss_segment(f, z0, m)
            r = S._gauss_segment(f, m, z1)
            be = l + r
            if d <= 0 or np.max(np.abs(be - whole)) <= rtol * max(
                np.max(np.abs(be)), 1e-300
            ):
                return be
            return w(f, z0, m, rtol, d - 1, l) + w(f, m, z1, rtol, d - 1, r)

        S._adaptive_segment = w
        o.append(
            "depth %d: %.1e (min left %d)"
            % (
                depth,
                T._err(
                    S._six_integrals(e, T.K2, row["rho"], row["h"], 1e-12, "J"), g, row
                ),
                mn[0],
            )
        )
    S._adaptive_segment = seg
    print(g["name"], "k2", round(T.K2, 4), "r1", row["r1"], row["theta"], " | ".join(o))
