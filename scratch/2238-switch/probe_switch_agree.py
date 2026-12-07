"""momwire#2238: `partial_rotational_symmetry` against the DENSE solve of
the same deck, the reading chosen by the switch itself.

    python probe_switch_agree.py [N ...]

Decks from `scratch/2238-ground/decks.py` at fine = 0.5: grounds free, pec,
image (refl-coef), over (Sommerfeld) and buried; variants head (C2v), feed
(a feed line off one side, G trivial), far (an EZNEC-style far wire), and
mixed (the headed deck with its mast and head at 1.5x the radials' radius,
which the split refuses). Then the adversarial probes: one radial or one
head arm moved 1 mm (`perturb`), and the decks whose only mirror is
horizontal or tilted 30 deg (`probe_adversarial.mirror_decks`).

One JSON line per solve: the reading, fill rows, the route counter across
the solve, and |dZ|/|Z| and max|dI|/max|I| against dense (built with both
switches off and the counters held across it). Rerun with
MOMWIRE_CROSSING_FORCE_DENSE=1 (and PROBE_GROUNDS=buried) to take the
buried dense fill's ACA floor out."""

import json
import os
import sys
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "2238-ground"))

import numpy as np  # noqa: E402

import decks  # noqa: E402
from momwire import BSplineSolver, SinusoidalSolver  # noqa: E402
from momwire import _mirror_symmetry as ms  # noqa: E402
from momwire import _substructure as ss  # noqa: E402
from momwire._rotational_symmetry import RotationalSymmetryRefused  # noqa: E402
from probe_adversarial import mirror_decks  # noqa: E402

FINE = 0.5
GROUNDS = os.environ.get("PROBE_GROUNDS", "free,pec,image,over,buried").split(",")


def build(cls, kw, **flags):
    kw = dict(kw)
    if cls is not BSplineSolver:
        kw.pop("degree", None)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return cls(**kw, **flags)


def runs():
    return ms.RUNS["bs2"] + ms.RUNS["sinusoidal"] + ss.RUNS["bs2"]


def rel(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


def dense(cls, kw):
    d = build(cls, kw, rotational_symmetry=False, partial_rotational_symmetry=False)
    before = runs()
    z, c = d.compute_impedance()
    assert runs() == before and d._rotational_map is None
    return z, c


def reading_of(smap):
    if smap.group is not None:
        return f"mirror {smap.group.name}"
    if smap.split is not None:
        return f"split N={smap.n_sectors}"
    return f"harmonic N={smap.n_sectors}"


def switched(cls, kw, zd, cd):
    try:
        s = build(cls, kw, partial_rotational_symmetry=True)
    except RotationalSymmetryRefused as exc:
        return {"outcome": "refused", "why": str(exc)[:160]}
    reading = reading_of(s._rotational_map)
    before = runs()
    z, c = s.compute_impedance()
    ran = runs() - before
    harmonic = reading.startswith("harmonic")
    assert ran == (0 if harmonic else 1), "the route counter did not move"
    st = s.rotational_symmetry_stats or {}
    return {
        "outcome": "served",
        "reading": reading,
        "fill_rows": st.get("fill_rows"),
        "n": st.get("n"),
        "dz": abs(z - zd) / abs(zd),
        "dI": rel(c, cd),
    }


def variant_kw(n, ground, variant, perturb=None):
    kw, _ = decks.measuring(
        n,
        ground=ground,
        fine=FINE,
        feedline=variant == "feed",
        farwire=variant == "far",
        perturb=perturb,
    )
    if variant == "mixed":
        nw = len(kw["wires"])
        t = {0, nw - 3, nw - 2, nw - 1}
        kw["wire_radius"] = [0.003 if w in t else 0.002 for w in range(nw)]
    return kw


def main():
    ns = [int(a) for a in sys.argv[1:]] or [8, 16, 32]
    worst = {}
    aca_off = bool(os.environ.get("MOMWIRE_CROSSING_FORCE_DENSE"))
    for n in ns:
        for ground in GROUNDS:
            for variant in ("head", "feed", "far", "mixed"):
                kw = variant_kw(n, ground, variant)
                zd, cd = dense(BSplineSolver, kw)
                out = switched(BSplineSolver, kw, zd, cd)
                row = {"family": "bs2", "N": n, "ground": ground, "deck": variant}
                print(json.dumps({**row, **out}), flush=True)
                if out["outcome"] == "served":
                    k = (
                        "buried" if ground == "buried" else "other",
                        variant == "mixed",
                    )
                    worst[k] = max(worst.get(k, 0.0), out["dz"])
            if ground in ("image", "over") and n <= 16:
                kw = variant_kw(n, ground, "head")
                zd, cd = dense(SinusoidalSolver, kw)
                out = switched(SinusoidalSolver, kw, zd, cd)
                row = {"family": "sin", "N": n, "ground": ground, "deck": "head"}
                print(json.dumps({**row, **out}), flush=True)
                if out["outcome"] == "served":
                    worst[("sin", False)] = max(
                        worst.get(("sin", False), 0.0), out["dz"]
                    )
    for ground in [g for g in ("over", "buried") if g in GROUNDS]:
        kw0 = variant_kw(8, ground, "head")
        z_sym, _ = dense(BSplineSolver, kw0)
        for what in ("radial", "head"):
            kw = variant_kw(8, ground, "head", perturb=(what, 1.0))
            zd, cd = dense(BSplineSolver, kw)
            out = switched(BSplineSolver, kw, zd, cd)
            row = {"probe": f"{what} 1 mm", "ground": ground, **out}
            if out["outcome"] == "served":
                row["dense_moved_vs_symmetric"] = abs(zd - z_sym) / abs(z_sym)
            print(json.dumps(row), flush=True)
    for tilt in (0.0, 30.0):
        for ground in ("over", "free"):
            kw = dict(
                wires=mirror_decks(tilt),
                n_per_edge_per_wire=[[12], [12], [12]],
                feeds=[(2, 0.5, 1 + 0j)],
                wavelength=decks.WL,
                wire_radius=0.002,
                degree=2,
                **decks.GROUNDS[ground],
            )
            zd, cd = dense(BSplineSolver, kw)
            out = switched(BSplineSolver, kw, zd, cd)
            print(
                json.dumps(
                    {"probe": f"mirror tilted {tilt:.0f}", "ground": ground, **out}
                )
            )
    print(
        json.dumps(
            {
                "aca_off": aca_off,
                "worst_dz": {
                    f"{a}{' mixed' if m else ''}": v for (a, m), v in worst.items()
                },
            }
        )
    )


if __name__ == "__main__":
    main()
