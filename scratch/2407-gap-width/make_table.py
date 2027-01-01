# ruff: noqa: B023, BLE001, E402, E731, F401, F403, F405, F841 - study script, kept as it ran
"""The constants of src/momwire/_feed_gap.py, from canonical.py's formulas.

Per h/a: bs2's point admittance less a uniform 2a gap's, in units 4jwea, for
a broken segment centre, a broken knot, and the centre port's image half a
segment the other side of a ground plane (distance h). Prints python."""

import sys
import numpy as np
from scipy.integrate import quad
from scipy.special import i0e, k0e
from canonical import _ft


def one(ha):
    c = min(1.0, ha)
    s = 0.02 * c
    N = int(2 ** round(np.log2(160 / c)))
    P = int(max(700, 3 * ha)) if ha > 50 else 1200
    P = min(P, 40000)
    if P > 5000:
        N = 64
        s = 0.05
    m = np.arange(0, N * P) + 0.5  # q > 0; even by symmetry
    q = 2 * np.pi * np.concatenate([-m[::-1], m]) / N
    Q = np.sqrt(q * q + s * s)
    W = Q * Q * i0e(Q / ha) * k0e(Q / ha) / ha
    w = 0.25 * 2 * np.pi / N
    fold = lambda v: v.reshape(2 * P, N).sum(0)
    z = q / ha
    Yg = ((np.sin(z) / z) ** 2 / W).sum() * w
    K = 2 * np.pi * P  # the gap's tail past the last q
    # mean of sin^2 is 1/2 there; W -> q/2 once q >> ha, else the exact W
    Yg += (
        0.5
        * quad(
            lambda t: (
                0.5
                * ha**2
                / (
                    np.exp(2 * t)
                    * (np.exp(2 * t) * i0e(np.exp(t) / ha) * k0e(np.exp(t) / ha) / ha)
                )
                * np.exp(t)
            ),
            np.log(K),
            np.log(K) + 14,
            limit=200,
        )[0]
    )
    out = []
    for kind in ("centre", "knot"):
        base, ex = (
            ((-0.5, 0.5, 1.5, 2.5), [(-0.5, 0, 0, 0.5), (-0.5, 0, 0.5, 1.5)])
            if kind == "centre"
            else ((0.0, 1.0, 2.0, 3.0), [(-1.0, 0.0, 0.0, 1.0)])
        )
        fb = _ft(base, q)
        k = fold(W * abs(fb) ** 2)
        for sites in ((0,), (0, 1)) if kind == "centre" else ((0,),):
            sh = [np.exp(-1j * q * n) for n in sites]
            fe = [_ft(t, q) * p for p in sh for t in ex]
            b = [fold(np.conj(fb) * p) for p in sh]
            C = [fold(np.conj(fb) * W * f) for f in fe]
            n, r_ = len(fe), len(sites)
            S = np.array(
                [
                    [
                        (np.conj(fe[i]) * W * fe[j]).sum()
                        - (np.conj(C[i]) * C[j] / k).sum()
                        for j in range(n)
                    ]
                    for i in range(n)
                ]
            )
            R = np.array(
                [
                    [
                        (np.conj(fe[i]) * sh[p]).sum()
                        - (np.conj(C[i]) * b[p] / k).sum()
                        for p in range(r_)
                    ]
                    for i in range(n)
                ]
            )
            Y = np.array(
                [
                    [(np.conj(b[i]) * b[j] / k).sum() for j in range(r_)]
                    for i in range(r_)
                ]
            )
            Y = (Y + np.conj(R.T) @ np.linalg.solve(S, R)).real * w
            out.append(Y[0, -1] - Yg)
    return out[0], out[2], out[1]  # centre, knot, image


if __name__ == "__main__":
    lo, hi, per = -1.25, 5.0, 8
    x = np.linspace(lo, hi, round((hi - lo) * per) + 1)
    rows = []
    for v in x:
        r = one(10**v)
        rows.append(r)
        print(f"# {10**v:.4g}", *np.round(r, 5), file=sys.stderr, flush=True)
    for name, col in zip(("CENTRE", "KNOT", "IMAGE"), np.array(rows).T):
        print(f"{name} = (" + ", ".join(f"{c:.4f}" for c in col) + ")")
