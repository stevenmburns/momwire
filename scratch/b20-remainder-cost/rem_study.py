"""B20 study: the bs2 Sommerfeld remainder kernel with its class map on vs
forced off, per invented deck, and the counts a cost rule would read.

    python rem_study.py [REPEATS]

Times the outermost remainder fill call (`_Z_sommerfeld_remainder_into` /
`_Z_sommerfeld_remainder`), per fresh solver, interleaved on/off, medians.
Every deck is invented.
"""

import functools
import json
import math
import statistics
import sys
import time
import warnings

import numpy as np

from momwire import _accel
from momwire.bspline import BSplineSolver

acc = _accel.acc
LAM = 20.0
SOMM = {"ground_z": 0.0, "ground_eps": (13.0, 0.005), "ground_model": "sommerfeld"}


def deck_dipole(n=61, h=3.0, L=10.0):
    return {
        "wires": [np.array([[0.0, -L / 2, h], [0.0, L / 2, h]])],
        "n_per_edge_per_wire": [[n]],
        "feed_wire_index": 0,
    }


def deck_radial(nr=4, nv=21, nrad=15, base=0.5, top=5.5, rl=5.0, drop=0.3):
    wires = [np.array([[0.0, 0.0, base], [0.0, 0.0, top]])]
    for i in range(nr):
        a = 2 * math.pi * i / nr
        wires.append(
            np.array(
                [[0.0, 0.0, base], [rl * math.cos(a), rl * math.sin(a), base - drop]]
            )
        )
    return {
        "wires": wires,
        "n_per_edge_per_wire": [[nv]] + [[nrad]] * nr,
        "feed_wire_index": 0,
    }


def deck_row(n_el=4, n=21, h=6.0, L=10.0, dx=3.7):
    return {
        "wires": [
            np.array([[i * dx, -L / 2, h], [i * dx, L / 2, h]]) for i in range(n_el)
        ],
        "n_per_edge_per_wire": [[n]] * n_el,
        "feed_wire_index": 0,
    }


def deck_mixed(n_sl=4, n=21, seed=1, n_level=None):
    """One level wire plus sloped wires at varied tilts: little to share."""
    rng = np.random.default_rng(seed)
    wires = [np.array([[0.0, -5.0, 4.0], [0.0, 5.0, 4.0]])]
    nl = n if n_level is None else n_level
    for i in range(n_sl):
        x0 = 3.0 + 2.5 * i
        z0, z1 = rng.uniform(1.0, 3.0), rng.uniform(4.0, 8.0)
        wires.append(np.array([[x0, -4.0, z0], [x0 + rng.uniform(-1, 1), 4.0, z1]]))
    return {
        "wires": wires,
        "n_per_edge_per_wire": [[nl]] + [[n]] * n_sl,
        "feed_wire_index": 0,
    }


DECKS = {
    "dipole61": deck_dipole(61),
    "dipole201": deck_dipole(201),
    "radial4": deck_radial(4),
    "radial8": deck_radial(8),
    "row4": deck_row(4),
    "mixed4": deck_mixed(4),
    "mixed8": deck_mixed(8, n=31),
    "marg121": deck_mixed(4, n=21, n_level=121),
    "marg201": deck_mixed(6, n=31, n_level=201),
    "marg301": deck_mixed(8, n=31, n_level=301),
    "radial16": deck_radial(16, nv=41, nrad=31),
    "slopes12": deck_mixed(12, n=61, n_level=21),
    "slopes20": deck_mixed(20, n=61, n_level=21),
    "slopes40": deck_mixed(40, n=61, n_level=21),
    "dipole701": deck_dipole(701),
    "dipole1501": deck_dipole(1501),
    "margA": deck_mixed(6, n=31, n_level=241),
    "margB": deck_mixed(6, n=31, n_level=261),
    "margC": deck_mixed(8, n=31, n_level=341),
    "margD": deck_mixed(10, n=25, n_level=321),
    "margE": deck_mixed(4, n=41, n_level=241),
}

T = {"t": 0.0, "d": 0}


def timed(fn):
    @functools.wraps(fn)
    def w(*a, **k):
        if T["d"]:
            return fn(*a, **k)
        T["d"] += 1
        t0 = time.perf_counter()
        try:
            return fn(*a, **k)
        finally:
            T["t"] += time.perf_counter() - t0
            T["d"] -= 1

    return w


for m in ("_Z_sommerfeld_remainder_into", "_Z_sommerfeld_remainder"):
    setattr(BSplineSolver, m, timed(getattr(BSplineSolver, m)))
_orig_map = BSplineSolver._remainder_reuse_map
STATE = {"off": False, "info": None}


def patched_map(self, geom, gz):
    if STATE["off"]:
        self._reuse_remainder_declined = None
        return {}, None
    out, h = _orig_map(self, geom, gz)
    if h is not None:
        st = h.stats()
        STATE["info"] = {k: (int(v) if np.isscalar(v) else None) for k, v in st.items()}
        STATE["n"] = int(geom["seg_l"].shape[0])
    else:
        STATE["info"] = {"declined": self._reuse_remainder_declined}
    return out, h


BSplineSolver._remainder_reuse_map = patched_map


def run(spec, off):
    STATE["off"] = off
    T["t"] = 0.0
    s = BSplineSolver(
        **spec, wavelength=LAM, wire_radius=0.002, **SOMM, pair_reuse=True
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        t0 = time.perf_counter()
        s.compute_impedance()
        tot = time.perf_counter() - t0
    rep = s.fill_report()["reuse"]["families"].get("remainder")
    return T["t"], tot, rep, s


def main():
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    acc.bspline_reuse_set_small_deck_segs(0)
    only = sys.argv[2:] or list(DECKS)
    for name in only:
        spec = DECKS[name]
        run(spec, False)  # warm: grid, plan
        run(spec, True)
        on, off = [], []
        for _ in range(reps):
            on.append(run(spec, False)[0])
            off.append(run(spec, True)[0])
        _, _, rep, s = run(spec, False)
        print(
            json.dumps(
                {
                    "deck": name,
                    "n": STATE.get("n"),
                    "orders": s._last_remainder_orders,
                    "on_ms": 1e3 * statistics.median(on),
                    "off_ms": 1e3 * statistics.median(off),
                    "family": rep,
                    "plan": STATE["info"],
                }
            ),
            flush=True,
        )


def census(names):
    """The remainder census alone (plan cache cleared before each), against
    the remainder fill with reuse off: what one frequency pays for a plan."""
    acc.bspline_reuse_set_small_deck_segs(0)
    for name in names:
        spec = DECKS[name]
        run(spec, True)
        off = statistics.median(run(spec, True)[0] for _ in range(3))
        ts = []
        for _ in range(3):
            s = BSplineSolver(
                **spec, wavelength=LAM, wire_radius=0.002, **SOMM, pair_reuse=True
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                s.compute_impedance()
            geom = s._remainder_reuse_cache[0]
            acc.bspline_reuse_cache_clear()
            s._reuse_plan(geom)  # the direct plan, rebuilt outside the timing
            t0 = time.perf_counter()
            _orig_map(s, geom, 0.0)
            ts.append(time.perf_counter() - t0)
        s = BSplineSolver(
            **spec, wavelength=LAM, wire_radius=0.002, **SOMM, pair_reuse=True
        )
        t0 = time.perf_counter()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            s.compute_impedance()
        solve = time.perf_counter() - t0
        print(
            json.dumps(
                {
                    "deck": name,
                    "census_ms": 1e3 * statistics.median(ts),
                    "solve_ms": 1e3 * solve,
                    "fill_off_ms": 1e3 * off,
                    "plan": STATE["info"],
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    if sys.argv[1:2] == ["census"]:
        census(sys.argv[2:] or list(DECKS))
    else:
        main()
