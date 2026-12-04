"""momwire#2238: what routing a C_Nv deck through its mirrors (MIRRORS =
"prefer") moves against the harmonic route it takes today, |dZ|/|Z|."""

import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import momwire_serve_client

momwire_serve_client.pin_cpu_env()

import decks  # noqa: E402
from momwire import BSplineSolver, SinusoidalSolver  # noqa: E402
from momwire import _mirror_symmetry as ms  # noqa: E402
from momwire import _rotational_symmetry as rs  # noqa: E402


def z(cls, deck, ground, mode):
    ms.MIRRORS = mode
    rs._SECTOR_MAP_CACHE.clear()
    wires, npe, feeds = deck
    kw = dict(wires=wires, n_per_edge_per_wire=npe, feeds=feeds, wavelength=2.0)
    kw["wire_radius"] = 0.002
    if cls is BSplineSolver:
        kw["degree"] = 2
    if ground == "pec":
        kw["ground_z"] = 0.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s = cls(rotational_symmetry=True, **kw)
    g = s._rotational_map.group
    return complex(s.compute_impedance()[0]), (
        g.name if g else f"C{s._rotational_map.n_sectors}"
    )


for cls in (BSplineSolver, SinusoidalSolver):
    for ground in ("free", "pec"):
        z0 = 0.3 if ground == "pec" else 0.0
        for name, deck in (
            ("(a) 16 radials", decks.radials(16, z0=z0)),
            ("(a) 32 radials", decks.radials(32, z0=z0)),
            ("(c) cage", decks.cage(4, lift=z0)),
        ):
            zh, gh = z(cls, deck, ground, "off")
            zm, gm = z(cls, deck, ground, "prefer")
            print(
                f"{cls.__name__[:4]} {ground:4s} {name:15s} {gh}->{gm}: "
                f"|dZ|/|Z| = {abs(zm - zh) / abs(zh):.2e}  Z = {zh:.6f}"
            )
