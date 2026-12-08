"""momwire#2289 stage 2, gate 2: every census a fixture deck's bs2 fill asks
for, planned by the C++ census and by the Python one, compared bit for bit
(planes, heights, depths, windows, cones, fold) with `_SHEET_STATS`' moves.

    python probe_plans.py [max_segments]

The runs `probe_fixtures.py` walks (tests/fixtures/**/*.nec read by the C++
front, Sommerfeld bs2 runs up to max_segments). Each fill records the census
inputs it asks, with the two levers the census reads as they were at the
call; each input is then planned both ways under those levers. One JSON line
per run with a census, then a summary."""

import json
import sys
import warnings
from pathlib import Path

import numpy as np

from momwire import BSplineSolver, _accel
from momwire import _near_interface as ni

ROOT = Path(__file__).resolve().parents[2]
MAX_SEGS = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
ORIG = ni.sheet_plan
ASKED = []


def spy(eps_t, k2, specs, wire_radius):
    specs = [(np.array(a), np.array(b)) for a, b in specs]
    levers = (bool(ni._HEIGHT_SHEET_RECAL.get()), bool(ni._CROSSING_SHEET_RETUNE.get()))
    ASKED.append((eps_t, k2, specs, wire_radius, levers))
    return ORIG(eps_t, k2, specs, wire_radius)


def bits(x):
    return np.ascontiguousarray(np.asarray(x, dtype=float)).view(np.uint64).tolist()


def key(p):
    return (
        bits(p.planes),
        bits(p.heights),
        bits(p.depths),
        None if p.lo is None else bits(p.lo),
        None if p.hi is None else bits(p.hi),
        bits([p.fold]),
        [(bits(c[:4]), bits(c[4]), c[5]) for c in p.cones],
    )


def plan(cxx, inp):
    ni._PLAN_CXX = cxx
    eps_t, k2, specs, a, (recal, retune) = inp
    before = dict(ni._SHEET_STATS)
    with ni.height_sheet_recal_scope(recal), ni.crossing_sheet_retune_scope(retune):
        p = ni._sheet_plan_made(eps_t, k2, specs, a)
    moved = {k: v - before[k] for k, v in ni._SHEET_STATS.items() if v != before[k]}
    return key(p), moved, (p.planes.size, p.heights.size, len(p.cones))


def main():
    ni.sheet_plan = spy
    runs = censuses = same = 0
    kinds = [0, 0, 0]
    for path in sorted((ROOT / "tests" / "fixtures").rglob("*.nec")):
        try:
            entries = _accel.acc.bspline_front_geometry(path.read_bytes())
        except Exception:  # noqa: BLE001 — a deck the front does not read is not this gate's
            continue
        for k, e in enumerate(entries):
            kw = e.get("kwargs") if isinstance(e, dict) else None
            if not kw or kw.get("ground_model") != "sommerfeld":
                continue
            if sum(sum(x) for x in kw.get("n_per_edge_per_wire", [[0]])) > MAX_SEGS:
                continue
            ASKED.clear()
            ni._PLAN_CXX = True
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    s = BSplineSolver(**kw)
                    g = s._build_geometry()
                    supp, polys, *_ = s._build_basis_polynomials(g)
                    s._compute_Z_operator(g, supp, polys)
            except Exception:  # noqa: BLE001 — a refused run asks no census worth comparing
                continue
            if not ASKED:
                continue
            runs += 1
            ok = True
            for inp in list(ASKED):
                c, mc, took = plan(True, inp)
                p, mp, _ = plan(False, inp)
                censuses += 1
                eq = c == p and mc == mp
                same += eq
                ok &= eq
                for i in range(3):
                    kinds[i] += took[i] > 0
            print(
                json.dumps(
                    {
                        "deck": str(path.relative_to(ROOT)),
                        "run": k,
                        "censuses": len(ASKED),
                        "same": ok,
                    }
                ),
                flush=True,
            )
    print(
        json.dumps(
            {
                "summary": True,
                "runs": runs,
                "censuses": censuses,
                "bit_identical": same,
                "with_planes": kinds[0],
                "with_heights": kinds[1],
                "with_cones": kinds[2],
            }
        )
    )


if __name__ == "__main__":
    main()
