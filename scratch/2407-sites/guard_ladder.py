"""momwire#2407 guard: where does feed_break stop helping, in segment length
over radius? A centre-fed dipole (odd counts, the feed at a segment centre),
free space or buried, ladders N = 11*3^j, off vs on. Invented geometry.

    python guard_ladder.py CASE RADIUS_MM [MULTS] > out
CASE: fs (free space 0.5 m at 300 MHz), bur (the same, 1 m deep, er 13,
sigma 0.005, Sommerfeld), fs14 (10 m at 14.2 MHz), bur7 (10 m at 7.15 MHz,
1 m deep)."""

import json
import sys
import time

import numpy as np

from momwire.bspline import BSplineSolver

C0 = 299792458.0
CASES = {
    "fs": dict(L=0.5, f=300e6, z=0.0, ground=None),
    "bur": dict(L=0.5, f=300e6, z=-1.0, ground=(13.0, 0.005)),
    "fs14": dict(L=10.0, f=14.2e6, z=0.0, ground=None),
    "bur7": dict(L=10.0, f=7.15e6, z=-1.0, ground=(13.0, 0.005)),
}


def y_in(case, a, n, on):
    c = CASES[case]
    L = c["L"]
    kw = {}
    if c["ground"] is not None:
        kw = dict(ground_z=0.0, ground_eps=c["ground"], ground_model="sommerfeld")
    s = BSplineSolver(
        wires=[np.array([(0.0, -L / 2, c["z"]), (0.0, L / 2, c["z"])])],
        n_per_edge_per_wire=[[n]],
        feeds=[(0, L / 2, 1.0 + 0j)],
        wavelength=C0 / c["f"],
        wire_radius=a,
        feed_break=on,
        **kw,
    )
    return complex(np.asarray(s.compute_port_solution().y).ravel()[0])


if __name__ == "__main__":
    case = sys.argv[1]
    a = float(sys.argv[2]) * 1e-3
    mults = [
        int(m) for m in (sys.argv[3] if len(sys.argv) > 3 else "1,3,9,27").split(",")
    ]
    L = CASES[case]["L"]
    rows = []
    for m in mults:
        n = 11 * m
        h = L / n
        row = {"case": case, "a": a, "n": n, "h_over_a": h / a}
        for on in (False, True):
            t0 = time.time()
            y = y_in(case, a, n, on)
            row["on" if on else "off"] = [y.real, y.imag]
            row["t_on" if on else "t_off"] = time.time() - t0
        z0, z1 = 1 / complex(*row["off"]), 1 / complex(*row["on"])
        print(
            f"{case} a={a * 1e3:g}mm n={n:4d} h/a={h / a:8.2f}  "
            f"off Z={z0.real:9.3f}{z0.imag:+9.3f}j G={row['off'][0]:.6e}  "
            f"on Z={z1.real:9.3f}{z1.imag:+9.3f}j G={row['on'][0]:.6e}",
            flush=True,
        )
        rows.append(row)
    with open(f"guard_{case}_{sys.argv[2]}.json", "w") as fh:
        json.dump(rows, fh, indent=1)
