"""momwire#2296 probe 2: localise the error on the issue's deck.

For d = 5 mm, m = 1: the census, the per-pair relative error of the fill's
8-point product rule against the graded rule, binned by closest approach
over the longer segment; and where the Z change lands (which blocks).

    python probe2.py
"""

from __future__ import annotations

import sys
import warnings

import numpy as np

sys.path.insert(0, "scratch/2296-close-parallel")
from probe1 import deck  # noqa: E402

from momwire import _bspline_close_pairs as cp  # noqa: E402
from momwire.bspline import BSplineSolver  # noqa: E402


def main():
    warnings.simplefilter("ignore")
    d = 0.005
    s = BSplineSolver(**deck(d))
    geom = s._build_geometry()
    sl, sr = geom["seg_l"], geom["seg_r"]
    a = s._seg_radius(geom)
    I, J = s._close_pair_census(geom)
    n1 = int(geom["seg_offsets"][1])
    print(
        f"segments {geom['n_segs_total']}, close pairs {I.size}, "
        f"cross-wire {int(np.sum((I < n1) & (J >= n1)))}"
    )
    L = np.linalg.norm(sr - sl, axis=1)
    rows = []
    tg, wg = cp._gl01(cp.N_QP)
    tp, wp = cp._gl01(8)
    for i, j in zip(I, J):
        g = (sl[i], sr[i], sl[j], sr[j], float(a[i]), float(a[j]), s.k, False, 2)
        Jg = cp._graded_pair(*g, tg, wg)
        Jp = cp._product_pair(*g, tp, wp)
        dm = cp._closest(sl[i], sr[i], sl[j], sr[j])[2]
        rows.append(
            (
                float(dm / max(L[i], L[j])),
                float(np.max(np.abs(Jp - Jg)) / np.max(np.abs(Jg))),
            )
        )
    rows = np.array(rows)
    for lo, hi in ((0, 0.05), (0.05, 0.1), (0.1, 0.25), (0.25, 0.5), (0.5, 0.75)):
        m = (rows[:, 0] >= lo) & (rows[:, 0] < hi)
        if m.any():
            print(
                f"d_min/L in [{lo}, {hi}): {int(m.sum()):3d} pairs, "
                f"product-rule error median {np.median(rows[m, 1]):.2e} max {rows[m, 1].max():.2e}"
            )
    # where the Z change lands
    supp, polys = s._build_basis_polynomials(geom)[:2]
    cp.ENABLED = False
    Z0 = s._compute_Z_operator(geom, supp, polys)
    cp.ENABLED = True
    Z1 = s._compute_Z_operator(geom, supp, polys)
    dZ = np.abs(Z1 - Z0)
    wire_of = (
        np.searchsorted(np.asarray(geom["seg_offsets"]), supp.max(axis=1), side="right")
        - 1
    )
    for wa in (0, 1):
        for wb in (0, 1):
            blk = dZ[np.ix_(wire_of == wa, wire_of == wb)]
            ref = np.abs(Z0)[np.ix_(wire_of == wa, wire_of == wb)]
            print(
                f"Z block wire{wa}-wire{wb}: max |dZ| {blk.max():.3e} "
                f"(max |Z| there {ref.max():.3e})"
            )
    k = np.unravel_index(np.argmax(dZ), dZ.shape)
    print(f"largest change at basis ({k[0]}, {k[1]}): {Z0[k]:.4f} -> {Z1[k]:.4f}")


if __name__ == "__main__":
    main()
