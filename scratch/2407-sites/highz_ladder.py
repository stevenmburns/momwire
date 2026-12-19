"""The coordinator's high-impedance cases (0.108.0 Haswell, dip_ladder2.py),
re-run here: a 10.4 m dipole, a = 1 mm, free space, bs2; 28 MHz centre fed
(full wave) and 14 MHz fed 10 % from one end. Even counts 10*3^j, so both
feeds sit on a knot. Off vs feed_break."""

import json
import sys

import numpy as np

from momwire.bspline import BSplineSolver

C0 = 299792458.0
LEN = 10.4
CASES = {"fw28": (28e6, 0.5), "ocf14": (14e6, 0.1)}


def y(case, n, on):
    f, frac = CASES[case]
    s = BSplineSolver(
        wires=[np.array([(0.0, -LEN / 2, 10.0), (0.0, LEN / 2, 10.0)])],
        n_per_edge_per_wire=[[n]],
        feeds=[(0, frac * LEN, 1.0 + 0j)],
        wavelength=C0 / f,
        wire_radius=1e-3,
        feed_break=on,
    )
    return complex(np.asarray(s.compute_port_solution().y).ravel()[0])


if __name__ == "__main__":
    ns = [
        int(v)
        for v in (sys.argv[1] if len(sys.argv) > 1 else "10,30,90,270,810").split(",")
    ]
    out = {}
    for case in CASES:
        out[case] = []
        for n in ns:
            yo, yn = y(case, n, False), y(case, n, True)
            zo, zn = 1 / yo, 1 / yn
            print(
                f"{case} n={n:4d} off Z={zo.real:9.2f}{zo.imag:+9.2f}j G={yo.real:.6e}"
                f"  on Z={zn.real:9.2f}{zn.imag:+9.2f}j G={yn.real:.6e}",
                flush=True,
            )
            out[case].append([n, yo.real, yo.imag, yn.real, yn.imag])
    json.dump(out, open("highz.json", "w"), indent=1)
