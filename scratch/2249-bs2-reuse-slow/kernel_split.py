"""Where the reuse fill's off-edge kernel time goes on one deck: the same
`_seg_seg_full_moments_offedge` the two fills call, timed as each calls it.

    OMP_NUM_THREADS=n python kernel_split.py DECK [REPEATS]

  whole   the fill without reuse: every pair in one call (35 edges is past
          the per-edge split), the same-edge blocks included
  groups  the reuse fill's class values: each group's observer rows against
          the union of its representatives' sources (`_reuse_values`)
  same    the reuse fill's same-edge classes (`_same_edge_class_values`)
  swept   the fill without reuse's same-edge blocks (static table + reg
          moments, `_same_edge_prep` once and the reg block per k)
"""

import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np

os.environ["MOMWIRE_X_PAIR_REUSE"] = "1"
from momwire import bspline
from momwire.dropin.nec5 import _shell

deck = Path(sys.argv[1]).read_text()
reps = int(sys.argv[2]) if len(sys.argv) > 2 else 7
deck = "\n".join(
    ln if not ln.startswith("FR ") else ln.replace(ln.split()[2], "1", 1)
    for ln in deck.splitlines()
)
seen = {}
_orig = bspline.BSplineSolver._tensor_reuse_Z


def _grab(self, geom, k, *a, **kw):
    seen.setdefault("s", (self, geom, k))
    return _orig(self, geom, k, *a, **kw)


bspline.BSplineSolver._tensor_reuse_Z = _grab
_shell.render(deck, basis="bs2")
self, geom, k = seen["s"]
seg_l, seg_r = geom["seg_l"], geom["seg_r"]
ek = self._ek_spec(geom) if self.extended_kernel else None
ladder = self._fill_ladder(k, seg_l, seg_r, ek)
a_row = self._seg_radius(geom)
d = self.degree
plan = self._reuse_plan(geom)
groups = plan.groups()
off = bspline._seg_seg_full_moments_offedge


def whole():
    off(seg_l, seg_r, seg_l, seg_r, a_row, k, d, self.n_qp_pair, ek=ek, ladder=ladder)


def grouped():
    for obs, src, _cls, _at in groups:
        off(
            seg_l[obs],
            seg_r[obs],
            seg_l[src],
            seg_r[src],
            a_row[obs],
            k,
            d,
            self.n_qp_pair,
            ek=bspline._ek_slice(ek, rows=obs, cols=src),
            ladder=ladder,
        )


vals = np.empty((plan.classes, d + 1, d + 1), dtype=np.complex128)


def same():
    self._same_edge_class_values(plan, geom, k, vals)


def full_values():
    self._held_reuse_values = None
    self._reuse_values(plan, geom, k, ladder, ek)


def t(fn):
    fn()
    xs = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        xs.append(time.perf_counter() - t0)
    return statistics.median(xs) * 1e3


print(
    f"OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS', '-')}, ms (median of {reps})"
)
for name, fn in (
    ("whole (no reuse)", whole),
    ("groups (reuse)", grouped),
    ("same-edge classes (reuse)", same),
    ("_reuse_values total", full_values),
):
    print(f"  {name:28s} {t(fn):8.2f}")
sizes = [(len(o), len(s)) for o, s, _c, _a in groups]
print("group (rows, sources):", sizes)
