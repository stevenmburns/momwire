"""momwire#2318: the grazing probe against the full plan. Usage: plancheck.py DECK...
For every deck: the plan with the probe and without it (bytes compared), and
every pass the probe calls certain checked against the full serve_plan."""

import sys
import warnings

import numpy as np
import momwire
from momwire import bspline, _below_interface as bi
from momwire.deck import build_solver, parse

warnings.simplefilter("ignore")
print(momwire.__file__)
stats = {"certain": 0, "certain_confirmed": 0, "not_certain": 0}
real = bi.grazing_certain


def checked(pb, gz, k_m, pe):
    v = real(pb, gz, k_m, pe)
    stats["certain" if v else "not_certain"] += 1
    if v:
        # the full below/below verdict on the same cloud
        d_b = gz - pb[:, 2]
        import math

        floor = math.radians(bi._sommerfeld_below._SOMM_BELOW_TH_MIN_DEG)
        r1, th = bspline._pair_extents_below(
            pb[:, 0],
            pb[:, 1],
            d_b,
            r1_cap=bi.plan_r1_cap(bi._sommerfeld_below.below_r1_cap(k_m)),
            floor=floor,
        )
        assert th < floor, (th, floor)
        stats["certain_confirmed"] += 1
    return v


bi.grazing_certain = checked


def plan(s, probe):
    kw = dict(pair_extents=bspline._plan_pair_extents) if probe else {}
    return bi.plan_buried(
        s._build_geometry(),
        nodes=s._buried_nodes,
        below_segments=s._below_segments,
        buried_medium=s._buried_medium,
        refuse_out_of_scope_fn=s._refuse_buried_out_of_scope,
        crossing_junctions_fn=s._crossing_junctions,
        serve_plan_fn=s._buried_serve_plan,
        below_pairs_fn=s._below_remainder_pairs,
        ground_z=s.ground_z,
        remainder_nodes=s._buried_remainder_nodes,
        **kw,
    )


def same(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (tuple, list)):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if isinstance(a, np.ndarray):
        return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()
    return (
        a == b
        or (a is None and b is None)
        or (isinstance(a, float) and np.isnan(a) and np.isnan(b))
    )


for path in sys.argv[1:]:
    s = build_solver(parse(open(path).read()), basis="bs2").solver
    for k in stats:
        stats[k] = 0
    p0 = plan(s, False)
    p1 = plan(s, True)
    print(path, "identical" if same(tuple(p0), tuple(p1)) else "DIFFER", dict(stats))
