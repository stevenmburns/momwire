"""momwire#2418 fix: f(h/a) = (B_kernel - B_exact) / (w eps a) at a node gap.

The study's split 0.5 m dipole in a homogeneous lossless medium (free space at
a scaled wavelength, which is exact: a homogeneous medium rescales k and eta
and nothing else). B from the node-gap admittance. kernel = reduced or
extended (the fill's two thin-wire kernels), against exact_kernel=True.

Usage: probe_f.py KERNEL LAM_OVER_L A_MM N[,N...]
  KERNEL      reduced | extended
  LAM_OVER_L  wavelength over the dipole length L = 0.5 m
Prints one JSON line per (a, n).
"""

import json
import math
import sys
import warnings

import numpy as np

from momwire import BSplineSolver

L = 0.5
EPS0 = 8.854187817e-12
C0 = 299792458.0


def z_split(n, a, lam, **kw):
    p0, pc, p1 = (0.0, -L / 2, 0.0), (0.0, 0.0, 0.0), (0.0, L / 2, 0.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s = BSplineSolver(
            wires=[np.array([p0, pc]), np.array([pc, p1])],
            n_per_edge_per_wire=[[n], [n]],
            feeds=[],
            junctions=[[(0, "end"), (1, "start")]],
            node_gaps=[(0, "end", 1.0 + 0j)],
            wavelength=lam,
            wire_radius=a,
            degree=2,
            **kw,
        )
        zin, _ = s.compute_impedance()
    return complex(np.atleast_1d(zin)[0])


def main(argv):
    kernel, lam_over_l, a_mm, ns = argv[:4]
    lam = float(lam_over_l) * L
    a = float(a_mm) * 1e-3
    w = 2 * math.pi * C0 / lam
    kw = {"extended_kernel": kernel == "extended"}
    for n in (int(x) for x in ns.split(",")):
        zk = z_split(n, a, lam, **kw)
        ze = z_split(n, a, lam, exact_kernel=True)
        f = ((1 / zk).imag - (1 / ze).imag) / (w * EPS0 * a)
        row = {
            "kernel": kernel,
            "lam_over_L": float(lam_over_l),
            "a_mm": float(a_mm),
            "n": n,
            "h_over_a": L / (2 * n) / a,
            "ka": 2 * math.pi / lam * a,
            "Zk": [zk.real, zk.imag],
            "Ze": [ze.real, ze.imag],
            "rel_shift": abs(zk - ze) / abs(ze),
            "est_ratio": abs(zk - ze) / abs(ze) / (abs(ze) * w * EPS0 * a),
            "f": f,
        }
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
