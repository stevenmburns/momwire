"""momwire#2238 step 3, gate 2: the adversarial probes, over ground and buried.

    python probe_adversarial.py

(1) One radial lengthened by 1 mm, and (2) one head arm's far vertex moved
1 mm off the head's plane, on the measuring deck (N = 8, `fine=0.5`) over
Sommerfeld ("over") and buried. For each route switch ("mirror" =
MIRRORS="prefer", "split" = SUBSTRUCTURE="prefer", "both" = both on
"fallback", the reading a user would get), with rotational_symmetry=True:
either the route refuses by name (the refusal is printed), or it serves the
MOVED deck, and then its Z is held against the dense solve of the moved deck
(must agree) and against the symmetric deck's Z (must differ by far more
than the agreement: it never returns the symmetric answer).

(3) Decks whose only symmetry is a mirror the ground does not share: a
horizontal mirror plane (three wires from one node: two in the x-z plane at
+-45 deg out of the horizontal, one horizontal at an azimuth on no vertical
plane of the others), and the same deck tilted 30 deg about the y axis. Over
Sommerfeld and in free space, every switch on: the route must refuse."""

import json
import math
import sys
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

import decks  # noqa: E402
from momwire import BSplineSolver  # noqa: E402
from momwire import _mirror_symmetry as ms  # noqa: E402
from momwire import _rotational_symmetry as rs  # noqa: E402
from momwire import _substructure as ss  # noqa: E402
from momwire._rotational_symmetry import RotationalSymmetryRefused  # noqa: E402

SWITCHES = {
    "mirror": ("prefer", "off"),
    "split": ("off", "prefer"),
    "both": ("fallback", "fallback"),
}


def build(kw, rot):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return BSplineSolver(rotational_symmetry=rot, **kw)


def runs():
    return ms.RUNS["bs2"] + ss.RUNS["bs2"]


def through(kw, switch):
    ms.MIRRORS, ss.SUBSTRUCTURE = SWITCHES[switch]
    rs._SECTOR_MAP_CACHE.clear()
    try:
        try:
            s = build(kw, True)
        except RotationalSymmetryRefused as exc:
            return {"outcome": "refused", "why": str(exc)}
        smap = s._rotational_map
        reading = (
            f"group {smap.group.name}"
            if smap.group is not None
            else f"split N={smap.n_sectors} R={smap.split.r_segs} T={smap.split.t_segs}"
            if smap.split is not None
            else f"harmonic N={smap.n_sectors}"
        )
        before = runs()
        z, _c = s.compute_impedance()
        ran = runs() - before
        return {"outcome": "served", "reading": reading, "z": z, "route_runs": ran}
    finally:
        ms.MIRRORS, ss.SUBSTRUCTURE = "off", "off"
        rs._SECTOR_MAP_CACHE.clear()


def perturbed():
    for ground in ("over", "buried"):
        kw0, _ = decks.measuring(8, ground=ground, fine=0.5)
        z_sym = build(kw0, False).compute_impedance()[0]
        for what in ("radial", "head"):
            kw, _ = decks.measuring(8, ground=ground, fine=0.5, perturb=(what, 1.0))
            z_dense = build(kw, False).compute_impedance()[0]
            for switch in SWITCHES:
                out = through(kw, switch)
                row = {"ground": ground, "moved": f"{what} 1 mm", "switch": switch}
                if out["outcome"] == "refused":
                    row.update(outcome="refused", why=out["why"])
                else:
                    z = out["z"]
                    row.update(
                        outcome="served",
                        reading=out["reading"],
                        route_runs=out["route_runs"],
                        vs_dense_moved=abs(z - z_dense) / abs(z_dense),
                        vs_symmetric=abs(z - z_sym) / abs(z_sym),
                        dense_moved_vs_symmetric=abs(z_dense - z_sym) / abs(z_sym),
                    )
                print(json.dumps(row), flush=True)


def mirror_decks(tilt_deg):
    """Three wires from one node at height 4 m: (0,0,0)+(1,0,+-1)*2 m and a
    horizontal one to azimuth 63 deg -- symmetric only under z -> -z about
    the node -- then the whole deck turned `tilt_deg` about the y axis."""
    node = np.array([0.0, 0.0, 4.0])
    c, s = math.cos(math.radians(tilt_deg)), math.sin(math.radians(tilt_deg))
    turn = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
    ends = [
        np.array([2.0, 0.0, 2.0]),
        np.array([2.0, 0.0, -2.0]),
        2.0 * np.array([math.cos(math.radians(63)), math.sin(math.radians(63)), 0.0]),
    ]
    wires = [np.array([node, node + turn @ e]) for e in ends]
    return wires


def ground_mirrors():
    for tilt in (0.0, 30.0):
        wires = mirror_decks(tilt)
        for ground in ("over", "free"):
            kw = dict(
                wires=wires,
                n_per_edge_per_wire=[[12], [12], [12]],
                feeds=[(2, 0.5, 1 + 0j)],
                wavelength=decks.WL,
                wire_radius=0.002,
                degree=2,
                **decks.GROUNDS[ground],
            )
            for switch in SWITCHES:
                out = through(kw, switch)
                row = {
                    "deck": f"mirror plane {'horizontal' if tilt == 0 else f'tilted {tilt:.0f} deg'}",
                    "ground": ground,
                    "switch": switch,
                    "outcome": out["outcome"],
                }
                row["why" if out["outcome"] == "refused" else "reading"] = out.get(
                    "why", out.get("reading")
                )
                print(json.dumps(row), flush=True)


if __name__ == "__main__":
    perturbed()
    ground_mirrors()
