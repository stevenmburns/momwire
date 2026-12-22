"""momwire#2430 quadrature-error study: bs2's same-edge (self-term) reg moments.

The same-edge block is J = J_static (closed form) + J_reg (Gauss-Legendre,
`n_qp_pair_same_edge` points a side). Only J_reg carries quadrature error.
For a uniform straight edge of N segments of length h, radius a, wavenumber k,
this measures, for each candidate order n, the error of J_reg(n) against
J_reg(48), relative to the largest |J_total| of the same (p, q) moment
(what enters Z), max over p, q and every segment pair. Reduced and extended
kernel. Prints one JSON line per (kernel, h/a, kh, n).
"""

import json
import sys

import numpy as np

from momwire._bspline_kernels import _seg_seg_reg_moments, _seg_seg_static_moments
from momwire.bspline import _EK_SAME_EDGE

N = 6
D = 2
REF = 48
ORDERS = (2, 3, 4, 6, 8, 12, 16)
H_OVER_A = (0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0, 30.0, 100.0, 1000.0, 1e4)
KH = (1e-3, 0.03, 0.1, 0.3, 1.0)


def main():
    h = 1.0
    seg = np.arange(N + 1, dtype=np.float64) * h
    for ek_on in (False, True):
        ek = _EK_SAME_EDGE if ek_on else None
        for hoa in H_OVER_A:
            a = h / hoa
            st = _seg_seg_static_moments(seg, a, max_d=D, ek=ek)
            for kh in KH:
                k = kh / h
                ref = _seg_seg_reg_moments(seg, a, k, D, REF, ek=ek)
                tot = st + ref
                scale = np.max(np.abs(tot), axis=(2, 3))  # (p, q)
                for n in ORDERS:
                    J = _seg_seg_reg_moments(seg, a, k, D, n, ek=ek)
                    err = np.abs(J - ref) / scale[:, :, None, None]
                    self_err = max(
                        float(np.max(np.abs(J[:, :, i, i] - ref[:, :, i, i]) / scale))
                        for i in range(N)
                    )
                    print(
                        json.dumps(
                            {
                                "ek": ek_on,
                                "h_over_a": hoa,
                                "kh": kh,
                                "n_qp": n,
                                "err": float(np.max(err)),
                                "self_err": self_err,
                            }
                        ),
                        flush=True,
                    )


if __name__ == "__main__":
    sys.exit(main())
