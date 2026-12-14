"""momwire#2296: the #1438 step (1:4 radius step) under EK. The base fill with
the close-pair rule off at rising n_qp_pair (its quadrature limit), on at
16 / 32, and the swapped exact path (ring kernels replaced by the fill's own
EK kernel, the test's recipe) at 16 / 32 / 64."""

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


def z(nqp, **kw):
    kw = dict(extended_kernel=True, n_qp_pair_same_edge=8, n_qp_pair=nqp, **kw)
    s = BSplineSolver(wavelength=1.0, **T.STEP, **kw)
    return complex(np.ravel(s.compute_impedance()[0])[0])


cp.ENABLED = False
for nqp in (16, 32, 64, 128):
    print(f"base rule=off nqp={nqp}: {z(nqp)!r}", flush=True)
cp.ENABLED = True
for nqp in (16, 32):
    print(f"base rule=on  nqp={nqp}: {z(nqp)!r}", flush=True)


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
for nqp in (16, 32, 64):
    print(f"swapped exact nqp={nqp}: {z(nqp, exact_kernel=True)!r}", flush=True)
