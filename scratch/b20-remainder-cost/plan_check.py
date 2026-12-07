"""B20: the remainder plan's decision with the sample (cost rule on) and
without (off), per invented deck: declined reason, census bytes, plan
build time (cache cleared each time, median of 5)."""

import statistics
import sys
import time

import numpy as np

import rem_study as rs
from momwire.bspline import BSplineSolver

acc = rs.acc
acc.bspline_reuse_set_small_deck_segs(0)


def plan(geom, n):
    acc.bspline_reuse_cache_clear()
    t0 = time.perf_counter()
    h = acc.bspline_reuse_remainder_plan(
        np.ascontiguousarray(geom["seg_l"], dtype=np.float64),
        np.ascontiguousarray(geom["seg_r"], dtype=np.float64),
        np.ascontiguousarray(geom["h_per_seg"], dtype=np.float64),
        0.0,
        np.zeros(0, dtype=np.int64),
        2,
    )
    return time.perf_counter() - t0, h


for name in sys.argv[1:] or list(rs.DECKS):
    s = BSplineSolver(
        **rs.DECKS[name],
        wavelength=rs.LAM,
        wire_radius=0.002,
        **rs.SOMM,
        pair_reuse=True,
    )
    geom = s._build_geometry()
    n = int(geom["seg_l"].shape[0])
    out = {}
    for rule in (True, False):
        acc.bspline_reuse_set_cost_rule(rule)
        ts, h = [], None
        for _ in range(5):
            t, h = plan(geom, n)
            ts.append(t)
        out[rule] = (1e3 * statistics.median(ts), h.declined, int(h.census_peak_bytes))
    acc.bspline_reuse_set_cost_rule(True)
    same = out[True][1] == out[False][1]
    print(
        f"{name:10s} n {n:5d} sample {out[True][0]:7.2f} ms census {out[False][0]:7.2f} ms "
        f"same_decision {same} sampled_census_bytes {out[True][2]} declined {out[True][1]!r}"
    )
