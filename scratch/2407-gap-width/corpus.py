# ruff: noqa: B023, BLE001, E402, E731, F401, F403, F405, F841 - study script, kept as it ran
"""Part 4 (and the drop-in half of part 1): the repo's fixture decks.

corpus.py DIALECT ARM   one process per arm (the arms patch or set process
state). DIALECT nec5 | nec42: the directories scripts/nightly/corpus.txt lists
for it under tests/ (its scripts/ ones are timing decks), bs2, through `_shell.render` (the launchers' entry). DIALECT nec2:
the NEC-2 portal's fixtures through `_portal.render_deck`.

ARM  today    as shipped
     break    MOMWIRE_X_FEED_BREAK=1
     gap      MOMWIRE_X_FEED_GAP=1 (the break with it), 2 radii
     gap5     the same, 5 radii
     ref      every port drawn as a 2-radius gap on a mesh 3 times finer
              (drawnref.py), only on the decks named in DECKS (argv 3)

Every printed source impedance is kept, and what RAN on every BSplineSolver
the render built: its port list (kind, h/a, k a, medium) and basis breaks.
Writes corpus_DIALECT_ARM.jsonl."""

import json
import math
import os
import re
import sys
import time
import warnings
from pathlib import Path

DIALECT, ARM = sys.argv[1], sys.argv[2]
os.environ.pop("MOMWIRE_X_FEED_BREAK", None)
os.environ.pop("MOMWIRE_X_FEED_GAP", None)
if ARM in ("gap", "gap5"):
    os.environ["MOMWIRE_X_FEED_GAP"] = "1"
ONLY = set(open(sys.argv[3]).read().split()) if len(sys.argv) > 3 else None
if ARM in ("break", "ref"):
    os.environ["MOMWIRE_X_FEED_BREAK"] = "1"

import numpy as np  # noqa: E402

from momwire import _point_gap  # noqa: E402
from momwire.bspline import BSplineSolver  # noqa: E402
from momwire.dropin.nec2c import _portal  # noqa: E402
from momwire.dropin.nec5 import _serve, _shell  # noqa: E402

warnings.simplefilter("ignore")
ROOT = Path(__file__).resolve().parents[2]
if ARM == "gap5":
    from momwire import _feed_gap

    _feed_gap.WIDTH_RADII = 5.0

BUILT = []
_init = BSplineSolver.__init__
if ARM == "ref":
    import drawnref

    drawnref.install()
    drawnref.use(2.0, 3)
    BUILT = drawnref.BUILT
else:

    def spy(self, *a, **k):
        _init(self, *a, **k)
        BUILT.append(self)

    spy.__wrapped__ = _init
    BSplineSolver.__init__ = spy

NEC2_DIRS = ["nec_portal", "nec2_ga_gh_1651", "nec2c_gn0", "nec2_symmetry"]


def decks():
    if DIALECT == "nec2":
        dirs = [ROOT / "tests/fixtures" / d for d in NEC2_DIRS]
    else:
        dirs = []
        for ln in (ROOT / "scripts/nightly/corpus.txt").read_text().splitlines():
            f = ln.split("#")[0].split()
            if len(f) == 2 and DIALECT in f[0].split(",") and f[1].startswith("tests/"):
                dirs.append(ROOT / f[1])
    for d in dirs:
        yield from sorted(p for p in d.iterdir() if p.suffix in (".nec", ".deck"))


FL = re.compile(r"[-+]?\d*\.\d+E[-+]\d\d")


def zs(text):
    out = []
    L = text.splitlines()
    for i, ln in enumerate(L):
        if "ANTENNA INPUT PARAMETERS" in ln:
            for j in range(i + 1, min(i + 40, len(L))):
                f = FL.findall(L[j])
                if len(f) >= 8:
                    out.append([float(f[4]), float(f[5])])
                elif out and not L[j].strip() and j > i + 4:
                    break
    return out


def ports(s):
    """(kind, h/a, k a, medium, driven) for each port of one solver."""
    w = 2 * math.pi * _point_gap.C0 / float(s.wavelength)
    sites = _point_gap._port_sites(s, ("feeds", "node_gaps", "junction_ports"))
    kinds = (
        ["feed"] * len(s.feeds or [])
        + ["node_gap"] * len(s.node_gaps or [])
        + ["junction_port"] * len(s.junction_ports or [])
    )
    volts = [f[2] for f in s.feeds or []] + [g[2] for g in s.node_gaps or []]
    volts += [1.0] * len(s.junction_ports or [])
    g = _point_gap._solver_ground(s, w)
    out = []
    for kind, site, v in zip(kinds, sites, volts, strict=True):
        if site is None:
            out.append([kind, None, None, "", bool(v)])
            continue
        _, i, where = site
        i = int(i)
        a = float(np.max(np.atleast_1d(s._radius_per_wire[i])))
        p, h = _point_gap._wire_point(
            s.wires_polylines[i], s.n_per_edge_per_wire[i], where
        )
        z = None if s.ground_z is None else float(p[2]) - float(s.ground_z)
        med, _eps = _point_gap.situation(z, h, g)
        out.append([kind, h / a, 2 * math.pi / float(s.wavelength) * a, med, bool(v)])
    return out


def render(text):
    if DIALECT == "nec2":
        with _portal.engine_scope():
            out, _err = _portal.render_deck(text)
        return "\n".join(out)
    return _shell.render(
        text, basis="bs2", dialect="nec4" if DIALECT == "nec42" else "nec5"
    )


t0 = time.time()
n = 0
with open(f"corpus_{DIALECT}_{ARM}.jsonl", "w") as fh:
    for p in decks():
        name = str(p.relative_to(ROOT))
        if ONLY is not None and name not in ONLY:
            continue
        text = p.read_text(encoding="latin-1")
        BUILT.clear()
        t = time.time()
        rec = dict(deck=name)
        try:
            rec["z"] = zs(render(text))
        except Exception as ex:  # noqa: BLE001 - recorded: a refusal is data
            rec["refused"] = f"{type(ex).__name__}: {str(ex)[:120]}"
            rec["z"] = []
        rec["ran"] = []
        for s in BUILT[:4]:
            try:
                br = sum(
                    len(v) for v in s._feed_break_sites(s._build_geometry()).values()
                )
                rec["ran"].append(
                    dict(
                        breaks=br, ports=ports(s), corrected=len(s._feed_gap_offsets())
                    )
                )
            except Exception as ex:  # noqa: BLE001 - recorded
                rec["ran"].append(dict(error=f"{type(ex).__name__}: {str(ex)[:80]}"))
        rec["t"] = round(time.time() - t, 2)
        fh.write(json.dumps(rec) + "\n")
        fh.flush()
        n += 1
print(DIALECT, ARM, n, "decks", round(time.time() - t0, 1), "s")
