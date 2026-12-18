"""momwire#2418 fix, P1: is Re(k_m) a good enough wavenumber for the buried
correction?

The study's split 0.5 m dipole, 1 m deep, eps_r 13, at 299.79 MHz, n segments
a half, bs2 with exact_kernel=True. For each soil conductivity sigma:

  rek   the shipped route: the buried pairs' correction at Re(k_m)
  cplx  the reference: the same correction at the complex k_m itself, through
        the numpy exact kernel (the C++ kernel takes a real k only), the base
        at k_m too

and the bound k_i |k_m| a^2 (`_exact_kernel_seam.below_kernel_wavenumber`).
sigma = 0 is the lossless soil, where k_m is real and the two are one route.

Usage: probe_rek.py N A_MM SIGMA[,SIGMA...]
"""

import builtins
import json
import sys
import warnings

import numpy as np

from momwire import BSplineSolver
from momwire import _exact_kernel as EK
from momwire import _exact_kernel_seam as SEAM

L = 0.5


def _float_abs(x):
    return abs(complex(x)) if np.iscomplexobj(x) else builtins.float(x)


def solve(n, a, sigma, cplx):
    p0, pc, p1 = (0.0, -L / 2, -1.0), (0.0, 0.0, -1.0), (0.0, L / 2, -1.0)
    orig_wn, orig_acc = SEAM.below_kernel_wavenumber, EK._USE_ACCEL
    if cplx:
        SEAM.below_kernel_wavenumber = lambda k_m: complex(k_m)
        EK._USE_ACCEL = False
        # the numpy kernel's one real-k line: its series length reads float(k rho)
        EK.float = _float_abs
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            s = BSplineSolver(
                wires=[np.array([p0, pc]), np.array([pc, p1])],
                n_per_edge_per_wire=[[n], [n]],
                feeds=[],
                junctions=[[(0, "end"), (1, "start")]],
                node_gaps=[(0, "end", 1.0 + 0j)],
                wavelength=1.0,
                wire_radius=a,
                degree=2,
                ground_z=0.0,
                ground_eps=(13.0, sigma),
                ground_model="sommerfeld",
                exact_kernel=True,
            )
            z = complex(np.atleast_1d(s.compute_impedance()[0])[0])
            k_m = s._buried_medium()[3]
    finally:
        SEAM.below_kernel_wavenumber, EK._USE_ACCEL = orig_wn, orig_acc
        EK.__dict__.pop("float", None)
    return z, complex(k_m)


def main(argv):
    n, a = int(argv[0]), float(argv[1]) * 1e-3
    for sigma in (float(x) for x in argv[2].split(",")):
        zr, k_m = solve(n, a, sigma, False)
        zc, _ = solve(n, a, sigma, True)
        print(
            json.dumps(
                {
                    "n": n,
                    "a_mm": a * 1e3,
                    "sigma": sigma,
                    "k_m": [k_m.real, k_m.imag],
                    "Z_rek": [zr.real, zr.imag],
                    "Z_cplx": [zc.real, zc.imag],
                    "rel_diff": abs(zr - zc) / abs(zc),
                    "bound_kikma2": abs(k_m.imag) * abs(k_m) * a * a,
                    "kma2": (abs(k_m) * a) ** 2,
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main(sys.argv[1:])
