"""The bs2 plan's census of a deck, weighted by what the off-edge kernel
costs a pair: its quadrature tier (the fill's ladder, centre distance over
the longer length) costs n_qp^2 node pairs.

    python census_cost.py DECK [DECK ...]

Per deck, one JSON line: the mesh's pairs, the off-edge pairs and their
node-pair cost (what the fill without reuse evaluates), the class
representatives' and the groups' rectangles' (what an ideal and the shipped
reuse fill evaluate), and the same-edge (apart) classes, by the plan of the
deck's first frequency.
"""

import json
import os
import sys
from pathlib import Path

import numpy as np

os.environ["MOMWIRE_X_PAIR_REUSE"] = "1"
from momwire import _bspline_kernels as K
from momwire import bspline
from momwire.dropin.nec5 import _shell


def one_step(text):
    return "\n".join(
        " ".join([*ln.split()[:2], "1", *ln.split()[3:]])
        if ln.startswith("FR ")
        else ln
        for ln in text.splitlines()
    )


def census(path):
    seen = {}
    orig = bspline.BSplineSolver._reuse_plan

    def grab(self, geom):
        plan = orig(self, geom)
        if plan is not None:
            seen.setdefault("s", (self, geom, plan))
        return plan

    bspline.BSplineSolver._reuse_plan = grab
    try:
        _shell.render(one_step(Path(path).read_text()), basis="bs2")
    finally:
        bspline.BSplineSolver._reuse_plan = orig
    if "s" not in seen:
        return {"deck": Path(path).stem, "plan": None}
    self, geom, plan = seen["s"]
    k = self.k
    seg_l, seg_r = geom["seg_l"], geom["seg_r"]
    n = seg_l.shape[0]
    ek = self._ek_spec(geom) if self.extended_kernel else None
    ladder = K._normalize_ladder(self._fill_ladder(k, seg_l, seg_r, ek), self.n_qp_pair)
    ladder = K._ladder_for_block(ladder, k, seg_l, seg_r, seg_l, seg_r)
    edge = np.full(n, -1)
    for e, (_w, sl, _arc, _a) in enumerate(self._edge_ingredients(geom)):
        edge[sl] = e

    def order(rows, cols):
        ratio = K._pair_ratio(seg_l[rows], seg_r[rows], seg_l[cols], seg_r[cols])
        o = np.full(ratio.shape, self.n_qp_pair, dtype=np.int64)
        for r, q in ladder:
            o[ratio >= r] = q
        return o

    off_cost = 0
    off_pairs = 0
    all_cost = 0
    step = 256
    for r0 in range(0, n, step):
        rows = np.arange(r0, min(n, r0 + step))
        o = order(rows, np.arange(n))
        mask = edge[rows][:, None] != edge[None, :]
        off_cost += int((o[mask] ** 2).sum())
        all_cost += int((o**2).sum())
        off_pairs += int(mask.sum())
    rect_cost = 0
    rect_pairs = 0
    rep_cost = 0
    for obs, src, _cls, at in plan.groups():
        o = order(np.asarray(obs), np.asarray(src))
        rect_cost += int((o**2).sum())
        rect_pairs += o.size
        rep_cost += int((o.ravel()[np.asarray(at)] ** 2).sum())
    st = plan.stats()
    kinds = set()
    for _w, _sl, arc, a_w in self._edge_ingredients(geom):
        kinds.add((np.asarray(arc).tobytes(), float(a_w)))
    return {
        "deck": Path(path).stem,
        "n": n,
        "edges": int(edge.max()) + 1,
        "ladder": [self.n_qp_pair, *ladder],
        "pairs": n * n,
        "classes": int(st["classes"]),
        "near": int(st["near_pairs"]),
        "same_edge_pairs": int(st["same_edge_pairs"]),
        "same_edge_classes": int(st["same_edge_classes"]),
        "off_pairs": off_pairs,
        "off_cost": off_cost,
        "all_cost": all_cost,
        "unique_edges": len(kinds),
        "tensor": bool(self._dense_tensor_fits_budget(n)),
        "rect_pairs": rect_pairs,
        "rect_cost": rect_cost,
        "rep_cost": rep_cost,
        "groups": int(st["groups"]),
        "image": bool(plan.image),
        "census_s": float(st["census_seconds"]),
    }


for p in sys.argv[1:]:
    print(json.dumps(census(p)), flush=True)
