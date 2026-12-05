"""momwire#2238 step 2: decks the harmonic route serves keep their bits.

    python probe_bytes.py [fallback|prefer-mirrors]

One line per deck: the sha256 of compute_impedance's (z, coeffs) and of the
port solution's (Y, X), bs2 and sinusoidal, rotational_symmetry=True. Run on
the base commit (no `_substructure` to switch) and on the branch with the
switch off and with "fallback"; the lines must be identical. The decks are
radial screens (flat, sloped, reversed members), #1897's 4-fold cage, a hat
over radials, and with the argument "prefer-mirrors" the step-1 headed deck
through MIRRORS = "fallback"."""

import hashlib
import math
import sys
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

import decks  # noqa: E402
from momwire import BSplineSolver, SinusoidalSolver  # noqa: E402
from momwire import _mirror_symmetry as ms  # noqa: E402
from momwire import _rotational_symmetry as rs  # noqa: E402

try:
    from momwire import _substructure as ss
except ImportError:  # the base commit
    ss = None


def cage(n=4):
    H, FOOT, R = 0.5, 0.05, 0.08
    foot = [
        (R * math.cos(2 * math.pi * i / n), R * math.sin(2 * math.pi * i / n))
        for i in range(n)
    ]
    wires = [
        np.array([(0.0, 0.0, 0.0), (0.0, 0.0, FOOT)]),
        np.array([(0.0, 0.0, FOOT), (0.0, 0.0, H)]),
    ]
    npe = [[3], [10]]
    for x, y in foot:
        wires.append(np.array([(x, y, FOOT), (x, y, H)]))
        npe.append([8])
    for i in range(n):
        (ax, ay), (bx, by) = foot[i], foot[(i + 1) % n]
        wires.append(np.array([(ax, ay, H), (bx, by, H)]))
        npe.append([3])
    for x, y in foot:
        wires.append(np.array([(0.0, 0.0, FOOT), (x, y, FOOT)]))
        npe.append([3])
    return wires, npe, [(0, 0.025, 1 + 0j)]


def reversed_field(n):
    wires, npe, feeds = decks.field(n, n_arm=8)
    for i in range(1, n + 1, 2):
        wires[i] = wires[i][::-1].copy()
    return wires, npe, feeds


DECKS = {
    "flat8": lambda: decks.field(8, n_arm=8),
    "sloped16": lambda: decks.field(16, n_arm=8, slope=1.0),
    "reversed8": lambda: reversed_field(8),
    "hat8": lambda: decks.hatted(8, n_arm=8),
    "hat4over8": lambda: decks.hatted(8, n_hat=4, n_arm=8),
    "cage4": cage,
}


def digest(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(np.asarray(a)).tobytes())
    return h.hexdigest()[:16]


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "off"
    if mode == "fallback" and ss is not None:
        ss.SUBSTRUCTURE = "fallback"
    decks_ = dict(DECKS)
    if mode == "prefer-mirrors":
        ms.MIRRORS = "fallback"
        if ss is not None:
            ss.SUBSTRUCTURE = "fallback"
        decks_ = {"headed8": lambda: decks.headed(8, n_arm=8)}
    for name, make in decks_.items():
        for cls in (BSplineSolver, SinusoidalSolver):
            rs._SECTOR_MAP_CACHE.clear()
            wires, npe, feeds = make()
            kw = dict(
                wires=wires,
                n_per_edge_per_wire=npe,
                feeds=feeds,
                wavelength=20.0 if name != "cage4" else 2.0,
                wire_radius=0.002,
                rotational_symmetry=True,
            )
            if cls is BSplineSolver:
                kw["degree"] = 2
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                s = cls(**kw)
            z, c = s.compute_impedance()
            p = s.compute_port_solution()
            print(name, cls.__name__, digest(z, c), digest(p.y, p.coeffs))


if __name__ == "__main__":
    main()
