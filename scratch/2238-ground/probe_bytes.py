"""momwire#2238 step 3, gate 3: with both switches off, every deck the route
touches keeps its bits.

    python probe_bytes.py [off|fallback]

One line per (deck, family, rotational_symmetry): the sha256 prefix of
compute_impedance's (z, coeffs) and of the port solution's (Y, X), or of the
refusal's text when the deck is refused. Decks:

* the step-3 probe set (`decks.measuring`, N = 8, fine = 0.5): free, PEC,
  reflection-coefficient, Sommerfeld over and buried; headed, feed line,
  far wire. With the switches off these are refused by the rotation reading
  (rot=True) and solved densely (rot=False);
* the harmonic route's own radial screens over every ground (#1029's buried
  screen, an elevated one over PEC, refl-coef and Sommerfeld, a hat over
  radials), which the rotation reading serves, bs2 and sinusoidal.

Run "off" on the base commit and on the branch: identical. Run "fallback" on
the branch: the harmonic decks are identical to "off" (the mirror reading
and the split are tried only where the rotation reading cannot partition the
wires), and only the probe-set refusals change, to served."""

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
from momwire import _substructure as ss  # noqa: E402
from momwire._rotational_symmetry import RotationalSymmetryRefused  # noqa: E402

SOMM = dict(ground_z=0.0, ground_eps=decks.SOIL, ground_model="sommerfeld")
REFL = dict(ground_z=0.0, ground_eps=decks.SOIL, ground_model="refl-coef")
PEC = dict(ground_z=0.0)


def screen(n, *, z0, buried=False, hat=0):
    """A mast over n radials at height z0; buried: #1029's shape (radials at
    -0.15 m to a buried hub, a rise to the crossing node, the mast above)."""
    wires, npe = [], []
    hub = -0.15 if buried else z0
    for i in range(n):
        th = 2 * math.pi * i / n
        c, s = decks._c(math.cos(th)), decks._c(math.sin(th))
        wires.append(np.array([(0.0, 0.0, hub), (6.0 * c, 6.0 * s, hub)]))
        npe.append([6])
    if buried:
        wires.append(np.array([(0.0, 0.0, hub), (0.0, 0.0, 0.0)]))
        npe.append([3])
        wires.append(np.array([(0.0, 0.0, 0.0), (0.0, 0.0, 10.0)]))
    else:
        wires.append(np.array([(0.0, 0.0, hub), (0.0, 0.0, hub + 10.0)]))
    npe.append([8])
    top = wires[-1][-1]
    for i in range(hat):
        th = math.pi / hat + 2 * math.pi * i / hat
        wires.append(
            np.array(
                [
                    top,
                    top
                    + (decks._c(1.5 * math.cos(th)), decks._c(1.5 * math.sin(th)), 0.0),
                ]
            )
        )
        npe.append([4])
    feeds = [(n + (1 if buried else 0), 0.3, 1 + 0j)]
    return dict(
        wires=wires,
        n_per_edge_per_wire=npe,
        feeds=feeds,
        wavelength=42.2,
        wire_radius=0.001,
    )


def harmonic_decks():
    out = {
        "buried8": (screen(8, z0=0.0, buried=True), SOMM, (BSplineSolver,)),
        "somm8": (screen(8, z0=0.5), SOMM, (BSplineSolver, SinusoidalSolver)),
        "refl8": (screen(8, z0=0.5), REFL, (BSplineSolver, SinusoidalSolver)),
        "pec8": (screen(8, z0=0.5), PEC, (BSplineSolver, SinusoidalSolver)),
        "hat4somm8": (screen(8, z0=0.5, hat=4), SOMM, (BSplineSolver,)),
    }
    return out


def probe_decks():
    out = {}
    for ground in ("free", "pec", "image", "over", "buried"):
        for variant in ("head", "feed", "far"):
            kw, _ = decks.measuring(
                8,
                ground=ground,
                fine=0.5,
                feedline=variant == "feed",
                farwire=variant == "far",
            )
            fams = (BSplineSolver,)
            if variant == "head" and ground in ("free", "image", "over"):
                fams = (BSplineSolver, SinusoidalSolver)
            out[f"{ground}-{variant}"] = (kw, {}, fams)
    return out


def digest(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(np.asarray(a)).tobytes())
    return h.hexdigest()[:16]


def one(cls, kw, rot):
    kw = dict(kw)
    if cls is BSplineSolver:
        kw.setdefault("degree", 2)
    else:
        kw.pop("degree", None)
    rs._SECTOR_MAP_CACHE.clear()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            s = cls(rotational_symmetry=rot, **kw)
    except RotationalSymmetryRefused as exc:
        return "refused " + hashlib.sha256(str(exc).encode()).hexdigest()[:16]
    z, c = s.compute_impedance()
    p = s.compute_port_solution()
    return f"{digest(z, c)} {digest(p.y, p.coeffs)}"


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "off"
    if mode == "fallback":
        ms.MIRRORS = ss.SUBSTRUCTURE = "fallback"
    for kind, table in (("harmonic", harmonic_decks()), ("probe", probe_decks())):
        for name, (kw, ground, fams) in table.items():
            kw = {**kw, **ground}
            for cls in fams:
                for rot in (True, False):
                    print(
                        kind,
                        name,
                        cls.__name__,
                        f"rot={rot}",
                        one(cls, kw, rot),
                        flush=True,
                    )


if __name__ == "__main__":
    main()
