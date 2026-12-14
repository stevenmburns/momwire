"""momwire#2296: the #1438 swapped exact path, close-pair rule on vs off,
and what its census holds."""

import sys
import warnings

import numpy as np

sys.path.insert(0, "tests")
import test_exact_kernel_two_radius_1438 as T  # noqa: E402

from momwire import _bspline_close_pairs as cp  # noqa: E402
from momwire import _exact_kernel as EK  # noqa: E402
from momwire import BSplineSolver  # noqa: E402
from momwire._bspline_kernels import _ek_factor_floored  # noqa: E402

warnings.simplefilter("ignore")


def k2(zz, a1, a2, k):
    R = np.sqrt(np.asarray(zz) ** 2 + a1 * a1)
    b = np.broadcast_to(a2, np.shape(R))
    return np.exp(-1j * k * R) / (4 * np.pi * R) * _ek_factor_floored(R, a1, k, b)


EK._USE_ACCEL = False
EK.ring_kernel = T._extended
EK.ring_kernel_split = lambda zz, a, k: (
    np.zeros(np.shape(zz), complex),
    T._extended(zz, a, k),
)
EK.ring_kernel2 = k2
for on in (False, True):
    cp.ENABLED = on
    kw = dict(
        extended_kernel=True, n_qp_pair_same_edge=8, n_qp_pair=16, exact_kernel=True
    )
    s = BSplineSolver(wavelength=1.0, **T.STEP, **kw)
    zz = complex(np.ravel(s.compute_impedance()[0])[0])
    I, J = s._close_pair_census(s._build_geometry())
    print(f"swapped exact rule={on}: {zz!r} census={list(zip(I.tolist(), J.tolist()))}")
