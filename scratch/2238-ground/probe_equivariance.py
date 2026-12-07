"""momwire#2238 step 3: how far the DENSE bs2 matrix is from commuting with
the deck's group -- the floor at which any symmetry route can meet the dense
solve.

    python probe_equivariance.py [over|buried] [N]

The headed measuring deck (`decks.measuring`, fine = 0.5) is filled densely
and, for every element g of its C2v group, max |s Z(g i, g j) s - Z(i, j)| is
printed relative to max |Z|, split by the medium of the two bases
(aa: both in the air, ab: one each side, bb: both buried), with the worst
entry relative to itself. Then the same deck is filled again with its two
head arms listed in the other order, and the (buried radial, arm) blocks of
the two fills are compared: a fill whose values follow the wire ORDER, not
only the geometry, moves there.

Measured (Rocketlake, N = 8, `equivariance.txt`): over Sommerfeld every
element commutes to 2e-15 of max |Z|. Buried, the above/below blocks break
it at 1.05e-12 of max |Z| (9e-6 relative to the entry), and relisting the
arms moves the same blocks 9.3e-8: the crossing fill's far blocks go through
a 1e-7 ACA pass (`_crossing_fill._ACA_TOL`) whose pivots follow the order.
With MOMWIRE_CROSSING_FORCE_DENSE=1 (read at import) every element commutes
to 2e-16, relisting moves nothing, and the route meets dense at 1e-13
(`agree_force_dense.jsonl`)."""

import os
import sys
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

import decks  # noqa: E402
from momwire import BSplineSolver  # noqa: E402
from momwire import _mirror_symmetry as ms  # noqa: E402


def fill(kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s = BSplineSolver(rotational_symmetry=False, **kw)
    geom = s._build_geometry()
    supp, polys, _kcl, _wk, wbg = s._build_basis_polynomials(geom)
    Z = s._compute_Z_operator(geom, supp, polys)
    wire_dofs = [np.array([int(l2g[i]) for i in range(len(kept))]) for kept, l2g in wbg]
    below = np.zeros(supp.shape[0], dtype=bool)
    if s.ground_z is not None and s._has_buried_wires():
        seg_below = np.asarray(s._below_segments(geom), dtype=bool)
        for b in range(supp.shape[0]):
            live = polys[b].any(axis=1)
            below[b] = bool(seg_below[supp[b][live]].all())
    return s, Z, wire_dofs, below


def main():
    ground = sys.argv[1] if len(sys.argv) > 1 else "buried"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    kw, _ = decks.measuring(n, ground=ground, fine=0.5)
    s, Z, wire_dofs, below = fill(kw)
    polylines = [np.asarray(p, dtype=float) for p in s.wires_polylines]
    extent = max(float(np.max(np.abs(p))) for p in polylines)
    group = ms.find_group(polylines, 1e-12 * extent)
    act = ms.dof_action(group, wire_dofs, Z.shape[0])
    scale = float(np.max(np.abs(Z)))
    print(
        f"{ground} N={n} group {group.name} unknowns {Z.shape[0]} "
        f"force_dense={bool(os.environ.get('MOMWIRE_CROSSING_FORCE_DENSE'))}"
    )
    for gi, element in enumerate(group.elements):
        p, sg = act.perm[gi], act.sign[gi]
        D = np.abs(Z[np.ix_(p, p)] * sg[:, None] * sg[None, :] - Z)
        parts = [f"element {element}: {D.max() / scale:.2e} of max|Z|"]
        for name, a, b in (
            ("aa", ~below, ~below),
            ("ab", ~below, below),
            ("bb", below, below),
        ):
            if a.any() and b.any():
                parts.append(f"{name} {D[np.ix_(a, b)].max() / scale:.2e}")
        k = int(np.argmax(D))
        i, j = divmod(k, Z.shape[0])
        if D[i, j] > 0:
            parts.append(f"worst entry {D[i, j] / abs(Z[i, j]):.2e} of itself")
        print("  " + ", ".join(parts))
    if ground != "buried":
        return
    # the head arms relisted: right = wire 1 + 2n, left = 2 + 2n
    right, left = 1 + 2 * n, 2 + 2 * n
    order = list(range(len(kw["wires"])))
    order[right], order[left] = left, right
    kw2 = dict(kw)
    kw2["wires"] = [kw["wires"][i] for i in order]
    kw2["n_per_edge_per_wire"] = [kw["n_per_edge_per_wire"][i] for i in order]
    _s2, Z2, wd2, _b2 = fill(kw2)
    pos = {w: k for k, w in enumerate(order)}
    worst = 0.0
    for w in range(1 + n, 1 + 2 * n):  # the buried radials
        for arm in (right, left):
            a = Z[np.ix_(wire_dofs[w], wire_dofs[arm])]
            b = Z2[np.ix_(wd2[pos[w]], wd2[pos[arm]])]
            worst = max(worst, float(np.max(np.abs(a - b)) / np.max(np.abs(a))))
    print(f"  arms relisted: (buried radial, arm) blocks move {worst:.2e}")


if __name__ == "__main__":
    main()
