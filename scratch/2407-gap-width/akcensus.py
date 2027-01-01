# ruff: noqa: B023, BLE001, E402, E731, F401, F403, F405, F841 - study script, kept as it ran
"""Part 1 and 4 for antennaknobs' in-process engine (the hosted app's route).

Every catalog design at its defaults, bs2, through the web adapter's own
`_make_momwire_engine`, today, feed_break, feed_gap (2 radii), and the drawn reference for
the designs named in argv 4. Records Z and
what each BSplineSolver was handed and did. Read-only use of the antennaknobs
checkout on PYTHONPATH; momwire is THIS clone's (asserted).
akcensus.py PART NPARTS [START [REFLIST]]"""

import functools
import json
import math
import sys
import warnings


import numpy as np

import momwire
from momwire import _point_gap, bspline

assert "sh-20" in momwire.__file__, momwire.__file__
warnings.simplefilter("ignore")
BUILT = []
_init = bspline.BSplineSolver.__init__


@functools.wraps(_init)
def spy(self, *a, **k):
    _init(self, *a, **k)
    BUILT.append(self)


bspline.BSplineSolver.__init__ = spy

import antennaknobs.web.examples  # noqa: E402, F401 - registration order
from antennaknobs.web import adapter  # noqa: E402 - after the spy

import importlib  # noqa: E402

part, nparts = int(sys.argv[1]), int(sys.argv[2])
start = int(sys.argv[3]) if len(sys.argv) > 3 else 0  # resume past a slow design


def ports(s):
    out = []
    sites = _point_gap._port_sites(s, ("feeds", "node_gaps", "junction_ports"))
    kinds = ["feed"] * len(s.feeds or []) + ["node_gap"] * len(s.node_gaps or [])
    kinds += ["junction_port"] * len(s.junction_ports or [])
    for kind, site in zip(kinds, sites, strict=True):
        if site is None:
            out.append([kind, None, None, None])
            continue
        _, w, where = site
        w = int(w)
        a = float(np.max(np.atleast_1d(s._radius_per_wire[w])))
        _, h = _point_gap._wire_point(
            s.wires_polylines[w], s.n_per_edge_per_wire[w], where
        )
        u = None
        if kind == "feed":
            u = bspline._feed_half_position(
                s.wires_polylines[w], s.n_per_edge_per_wire[w], where
            )[0]
        site_kind = "" if u is None else ("centre" if u % 2 else "knot")
        out.append([kind, h / a, 2 * math.pi / float(s.wavelength) * a, site_kind])
    return out


with open(f"ak_{part}.jsonl", "w") as fh:
    for i, name in enumerate(adapter.list_designs()):
        if i % nparts != part or i < start:
            continue
        rec = dict(design=name)
        try:
            cls = importlib.import_module(f"{adapter.DESIGNS_PKG}.{name}").Builder
            for on in ("off", "on", "gap"):
                BUILT.clear()
                eng = adapter._make_momwire_engine(
                    {
                        "momwire_model": "bs2",
                        "model_options": {
                            "feed_break": on != "off",
                            "feed_gap": on == "gap",
                        },
                    },
                    cls(),
                )
                z = [complex(v) for v in np.atleast_1d(eng.impedance())]
                ran = []
                for s in BUILT[-1:]:
                    geo = s._build_geometry()
                    br = sum(len(v) for v in s._feed_break_sites(geo).values())
                    ran.append(
                        dict(
                            breaks=br,
                            ports=ports(s),
                            flag=bool(s._feed_break),
                            corrected=len(s._feed_gap_offsets()),
                        )
                    )
                rec[on] = dict(z=[[v.real, v.imag] for v in z], ran=ran)
        except Exception as ex:  # noqa: BLE001 - recorded
            rec["error"] = f"{type(ex).__name__}: {str(ex)[:160]}"
        fh.write(json.dumps(rec) + "\n")
        fh.flush()
print("done", part)
