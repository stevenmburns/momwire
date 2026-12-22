"""momwire#2182: the #2063/#2181 small loop (0.3 m square at 137 kHz, R ~1e-11
ohm against ~1.16 ohm of X): its rcond, whether it warns, and how far a rigid
translation moves R and X (the fill's own noise floor, #2181)."""

import warnings

import numpy as np

from momwire import _lapack, razor
from momwire.razor import RazorSolver

seen = []
real = _lapack._warn_ill


def spy(rcond, dtype, x, stacklevel=4):
    seen.append(float(rcond))
    return real(rcond, dtype, x, stacklevel=stacklevel + 1)


_lapack._warn_ill = spy
razor._RAZOR_CXX = False


def zin(shift):
    side = 0.3
    p = [[0, 0, 2], [side, 0, 2], [side, side, 2], [0, side, 2]]
    wires = [np.array([p[i], p[(i + 1) % 4]], dtype=float) + shift for i in range(4)]
    sol = RazorSolver(
        wires=wires,
        n_per_edge_per_wire=[[110]] * 4,
        feeds=[(0, 0.37 * side, 1 + 0j)],
        wire_radius=0.0005,
        wavelength=2190.0,
        nec5_quadrature=True,
        extended_kernel=True,
        exact_kernel=False,
    )
    return complex(1.0 / sol.compute_port_solution().y[0, 0])


with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    z0 = zin([0.0, 0.0, 0.0])
    z1 = zin([3.7, 0.0, 0.0])
print(
    f"rconds={[f'{r:.2e}' for r in seen]} kappa*eps={np.finfo(float).eps / min(seen):.1e}"
)
print(f"Z0={z0} Z1={z1}")
print(
    f"|dZ|/|Z|={abs(z1 - z0) / abs(z0):.2e} dR/R={abs(z1.real - z0.real) / abs(z0.real):.2e}"
)
print("warned:", sorted({w.category.__name__ for w in caught}))
