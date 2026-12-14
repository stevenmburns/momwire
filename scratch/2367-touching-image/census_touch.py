"""momwire#2367: the touching IMAGE pairs #2296's census leaves out, per deck:
which segments, which medium, the wedge at the node, the ladder tier.

    python census_touch.py DECK [DECK ...]
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "2366-buried-orders"))

import probe_orders as po  # noqa: E402

from momwire import _bspline_close_pairs as cp  # noqa: E402
from momwire import bspline as bs  # noqa: E402
from momwire.dropin.nec5 import _serve  # noqa: E402

GRAB = []
_inner = po._spy


def _grab(solver, shared):
    GRAB.append(solver)
    return _inner(solver, shared)


_serve._port_solution = _grab


def census(deck):
    GRAB.clear()
    if deck.startswith("py:"):
        s = bs.BSplineSolver(**po.built(deck))
        s.compute_port_solution()
        GRAB.append(s)
    else:
        po.run(deck)
    s = GRAB[-1]
    g = s._build_geometry()
    sl, sr = g["seg_l"], g["seg_r"]
    a = s._seg_radius(g)
    gz = float(s.ground_z)
    skip = np.full(sl.shape[0], -1, np.int64)
    I0, J0 = cp.close_pair_census_image_numpy(
        sl, sr, a, gz, skip, coaxial=True, touching=False
    )
    I1, J1 = cp.close_pair_census_image_numpy(
        sl, sr, a, gz, skip, coaxial=True, touching=True
    )
    old = set(zip(I0.tolist(), J0.tolist()))
    new = [(i, j) for i, j in zip(I1.tolist(), J1.tolist()) if (i, j) not in old]
    try:
        below = np.asarray(s._below_segments(g), bool)
    except Exception:  # noqa: BLE001 — an above-ground deck has no below mask
        below = np.zeros(sl.shape[0], bool)
    ml, mr = cp.mirror(sl, gz), cp.mirror(sr, gz)
    L = np.linalg.norm(sr - sl, axis=1)
    print(
        f"{Path(deck).name}: n_segs {sl.shape[0]}, image census {len(old)}, "
        f"touching left out {len(new)}"
    )
    for i, j in new:
        ti = (sr[i] - sl[i]) / L[i]
        tj = (mr[j] - ml[j]) / L[j]
        ci = 0.5 * (sl[i] + sr[i])
        cj = 0.5 * (ml[j] + mr[j])
        ratio = np.linalg.norm(ci - cj) / max(L[i], L[j])
        # the wedge at the shared node: angle between the two segments
        # pointing away from it
        ends_i = (sl[i], sr[i])
        ends_j = (ml[j], mr[j])
        best = min(
            ((p, q) for p in range(2) for q in range(2)),
            key=lambda pq: np.linalg.norm(ends_i[pq[0]] - ends_j[pq[1]]),
        )
        di = ti if best[0] == 0 else -ti
        dj = tj if best[1] == 0 else -tj
        wedge = np.degrees(np.arccos(np.clip(di @ dj, -1, 1)))
        med = {(True, True): "below", (False, False): "above"}.get(
            (bool(below[i]), bool(below[j])), "cross"
        )
        print(
            f"  ({i:4d},{j:4d}) {med:5s} self={i == j!s:5s} wedge {wedge:7.2f} deg "
            f"ratio {ratio:.4f} L {L[i]:.4g}/{L[j]:.4g} a {a[i]:.3g}/{a[j]:.3g}"
        )


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    for d in sys.argv[1:]:
        census(d)
