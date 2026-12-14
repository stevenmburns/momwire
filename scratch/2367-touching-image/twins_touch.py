"""momwire#2367: C++ against numpy on the touching image pairs, per deck:
the census (with touching pairs) and the graded-minus-product terms over the
image census at the deck's own order and ladder, real k and the soil's k_m.
Reports the largest |C++ - numpy| over the A and charge sums, beside the
largest graded moment of the touching pairs (the scale the difference
cancels from).

    python twins_touch.py DECK [DECK ...]
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "2366-buried-orders"))

import census_touch as ct  # noqa: E402

from momwire import _bspline_close_pairs as cp  # noqa: E402


def main():
    warnings.simplefilter("ignore")
    for deck in sys.argv[1:]:
        ct.GRAB.clear()
        ct.po.run(deck)
        s = ct.GRAB[-1]
        g = s._build_geometry()
        supp, polys = s._build_basis_polynomials(g)[:2]
        sl, sr = g["seg_l"], g["seg_r"]
        a = s._seg_radius(g)
        gz = float(s.ground_z)
        skip = np.full(sl.shape[0], -1, np.int64)
        I, J = cp.close_pair_census_image(sl, sr, a, gz, skip, coaxial=True)
        In, Jn = cp.close_pair_census_image_numpy(sl, sr, a, gz, skip, coaxial=True)
        same = np.array_equal(I, In) and np.array_equal(J, Jn)
        ml, mr = cp.mirror(sl, gz), cp.mirror(sr, gz)
        try:
            _e, _em, k_p, k_m, _c2, _am = s._buried_medium()
            ks = (("k_p", k_p), ("k_m", k_m))
        except Exception:  # noqa: BLE001 — an above-ground deck has no medium
            ks = (("k", s.k),)
        lad = s._image_fill_ladder(s.k, sl, sr, None)
        worst = []
        for name, k in ks:
            args = (sl, sr, ml, mr, a, I, J, supp, polys, k, s.n_qp_pair, False, lad)
            got = cp.close_pair_terms(*args)
            ref = cp.close_pair_terms_numpy(*args)
            idx = all(np.array_equal(x, y) for x, y in zip(got[:5], ref[:5]))
            d = max(float(np.max(np.abs(x - y))) for x, y in zip(got[5:], ref[5:]))
            tg, wg = cp._gl01(cp.N_QP)
            scale = 0.0
            for i, j in zip(I, J):
                _s, _t, dm = cp._closest(sl[i], sr[i], ml[j], mr[j])
                if dm <= 1e-9 * max(
                    np.linalg.norm(sr[i] - sl[i]), np.linalg.norm(sr[j] - sl[j])
                ):
                    Jg = cp._graded_pair(
                        sl[i], sr[i], ml[j], mr[j], a[i], a[j], k, False, 2, tg, wg
                    )
                    scale = max(scale, float(np.max(np.abs(Jg))))
            worst.append(
                f"{name}: index arrays equal {idx}, max|diff| {d:.1e}, "
                f"touching graded moment scale {scale:.2e} (rel {d / scale if scale else float('nan'):.1e})"
            )
        print(
            f"{Path(deck).name}: base {s.n_qp_pair} ladder {lad}; census equal {same}, "
            f"{len(I)} pairs"
        )
        for w in worst:
            print("   ", w)


if __name__ == "__main__":
    main()
