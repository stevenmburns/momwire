"""momwire#2407 PR 2, requirement 4: the 8-radial ground-plane vertical fed
on the mast (rot_check.py's invented deck), feed_break on, exact_kernel
"auto": the sector route (rotational_symmetry=True) against the dense solve
of the same deck, and against the dense solve with the kernel forced on (the
answer "auto" gave before this change)."""

import sys
import warnings

import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from rot_check import deck  # noqa: E402
from momwire import BSplineSolver  # noqa: E402
from momwire._rotational_symmetry import RotationalSymmetryDeclined  # noqa: E402

for gnd in (False, True):
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always")
        sec = BSplineSolver(
            **deck(gnd), feed_break=True, exact_kernel="auto", rotational_symmetry=True
        )
        z_sec = complex(np.atleast_1d(sec.compute_impedance()[0])[0])
    declined = [w for w in wl if issubclass(w.category, RotationalSymmetryDeclined)]
    dense = BSplineSolver(**deck(gnd), feed_break=True, exact_kernel="auto")
    z_d = complex(np.atleast_1d(dense.compute_impedance()[0])[0])
    ek = BSplineSolver(**deck(gnd), feed_break=True, exact_kernel=True)
    z_ek = complex(np.atleast_1d(ek.compute_impedance()[0])[0])
    print(
        f"ground={gnd}: sector map={sec._rotational_map is not None} rot={sec.rotational_symmetry} "
        f"declined={len(declined)} ek(sector)={sec.exact_kernel} ek(dense auto)={dense.exact_kernel} "
        f"est(dense)={dense.exact_kernel_gap_estimate:.3g}"
    )
    print(
        f"   Z sector={z_sec:.8f}  dense={z_d:.8f}  |dZ|/|Z|={abs(z_sec - z_d) / abs(z_d):.2e}"
    )
    print(
        f"   dense with kernel={z_ek:.8f}  kernel move |dZ|/|Z|={abs(z_ek - z_d) / abs(z_ek):.2e}"
    )
