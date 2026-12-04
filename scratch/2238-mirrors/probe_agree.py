"""momwire#2238 step 1: the mirror route against the dense solve, deck by
deck, on bs2 and sinusoidal. Prints |dZ|/|Z|, the currents' max|dc|/max|c|,
the group, the irreps solved and their block sizes, and the largest
projection of the drive onto an irrep left out."""

import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import momwire_serve_client

momwire_serve_client.pin_cpu_env()

import numpy as np  # noqa: E402

import decks  # noqa: E402
from momwire import BSplineSolver, SinusoidalSolver  # noqa: E402
from momwire import _mirror_symmetry as ms  # noqa: E402

WL = 2.0
GROUNDS = {"free": {}, "pec": dict(ground_z=0.0)}


def rel(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


def build(cls, wires, npe, feeds, rot, ground):
    kw = dict(wires=wires, n_per_edge_per_wire=npe, feeds=feeds, wavelength=WL)
    kw["wire_radius"] = 0.002
    if cls is BSplineSolver:
        kw["degree"] = 2
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return cls(rotational_symmetry=rot, **GROUNDS[ground], **kw)


def run(name, cls, wires, npe, feeds, ground="free", prefer=False):
    ms.MIRRORS = "prefer" if prefer else "fallback"
    try:
        s = build(cls, wires, npe, feeds, True, ground)
        d = build(cls, wires, npe, feeds, False, ground)
        g = s._rotational_map.group
        if g is None:
            print(
                f"{name:34s} {cls.__name__[:4]} {ground:4s}  harmonic route, N={s._rotational_map.n_sectors}"
            )
            return
        before = sum(ms.RUNS.values())
        zs, cs = s.compute_impedance()
        ran = sum(ms.RUNS.values()) - before
        zd, cd = d.compute_impedance()
        st = s.rotational_symmetry_stats
        print(
            f"{name:34s} {cls.__name__[:4]} {ground:4s} {g.name:5s} runs={ran} "
            f"dZ={rel(zs, zd):.2e} dc={rel(cs, cd):.2e} n={st['n']} rows={st['fill_rows']} "
            f"solved={st['blocks']} skipped={st['skipped']} left={st['left_out_max']:.1e}"
        )
        ps, pd = s.compute_port_solution(), d.compute_port_solution()
        print(
            f"{'':34s} ports: dY={rel(ps.y, pd.y):.2e} dX={rel(ps.coeffs, pd.coeffs):.2e} "
            f"solved={s.rotational_symmetry_stats['blocks']}"
        )
    finally:
        ms.MIRRORS = "off"


if __name__ == "__main__":
    for cls in (BSplineSolver, SinusoidalSolver):
        for ground in ("free", "pec"):
            z0 = 0.3 if ground == "pec" else 0.0
            w, n, f = decks.radials(16, z0=z0)
            run("(a) mast + 16 radials [prefer]", cls, w, n, f, ground, prefer=True)
            w, n, f = decks.headed(16, z0=z0)
            run("(b) + zig-zag head", cls, w, n, f, ground)
            w, n, f = decks.cage(4, lift=z0)
            run("(c) C4v cage [prefer]", cls, w, n, f, ground, prefer=True)
            w, n, f = decks.headed(16, z0=z0)
            run(
                "(d) (b) fed on the 0 deg radial", cls, w, n, [(1, 0.1, 1 + 0j)], ground
            )
            run(
                "(d) (b) fed on the 22.5 deg radial",
                cls,
                w,
                n,
                [(2, 0.1, 1 + 0j)],
                ground,
            )
            run(
                "(d) (b) fed on the right head arm",
                cls,
                w,
                n,
                [(17, 0.05, 1 + 0j)],
                ground,
            )
            w, n, f = decks.cage(4, lift=z0)
            run(
                "(d) cage fed on a vertical [prefer]",
                cls,
                w,
                n,
                [(2, 0.2, 1 + 0j)],
                ground,
                prefer=True,
            )
