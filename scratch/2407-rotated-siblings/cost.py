"""momwire#2407: the cost of `_congruent_elements.symmetry_actions` (the
deck's symmetry group for the images), cold and memoised, per deck."""

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import measure  # noqa: E402

from momwire import _congruent_elements as ce  # noqa: E402


def radials(n):
    d = measure.elevated("load", n_rad=n)
    return d["wires"], d["n_per_edge_per_wire"], [d["wire_radius"]] * len(d["wires"])


def grid(n_side):
    """An n_side x n_side square lattice of wires in a plane (2 n (n+1)
    wires), symmetric C4v about its centre."""
    wires = []
    for i in range(n_side + 1):
        for j in range(n_side):
            wires.append(np.array([(i, j, 0.5), (i, j + 1, 0.5)], float))
            wires.append(np.array([(j, i, 0.5), (j + 1, i, 0.5)], float))
    return wires, [[3]] * len(wires), [1e-3] * len(wires)


def asymmetric(n):
    rng = np.random.default_rng(1)
    wires = [np.array([rng.uniform(-5, 5, 3), rng.uniform(-5, 5, 3)]) for _ in range(n)]
    return wires, [[5]] * n, [1e-3] * n


def bench(name, deck):
    pl, npe, rad = deck
    t = []
    for _ in range(3):
        ce._ACTIONS_CACHE.clear()
        t0 = time.perf_counter()
        acts = ce.symmetry_actions(pl, npe, rad)
        t.append(time.perf_counter() - t0)
    t0 = time.perf_counter()
    ce.symmetry_actions(pl, npe, rad)
    warm = time.perf_counter() - t0
    print(
        f"{name:42s} wires {len(pl):4d}  elements {len(acts):3d}  cold {1e3 * min(t):8.2f} ms  memoised {1e3 * warm:6.3f} ms"
    )


bench("8 radials + mast", radials(8))
bench("16 radials + mast", radials(16))
bench("399 radials + mast (400 wires)", radials(399))
bench("400 radials + mast", radials(400))
bench("14x14 lattice (420 wires, C4v)", grid(14))
bench("400 random wires (no symmetry)", asymmetric(400))
