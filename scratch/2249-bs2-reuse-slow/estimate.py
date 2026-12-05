"""THE COST RULE's estimate of each deck's plan (momwire#2249), from the
plan's counts: served and declined node pairs on the deck's route.

    python estimate.py DECK [DECK ...]
"""

import os
import sys
from pathlib import Path

os.environ["MOMWIRE_X_PAIR_REUSE"] = "1"
from momwire import _accel, bspline
from momwire.dropin.nec5 import _shell

acc = _accel.acc
COPY, EDGE = acc.bspline_reuse_copy_node_pairs, acc.bspline_reuse_edge_node_pairs


def one_step(text):
    return "\n".join(
        " ".join([*ln.split()[:2], "1", *ln.split()[3:]])
        if ln.startswith("FR ")
        else ln
        for ln in text.splitlines()
    )


def plan_of(path):
    """{"s": (solver, plan handle, geometry)} of the deck's first fill, or {}."""
    seen = {}
    orig = bspline.BSplineSolver._reuse_cost_refusal

    def grab(self, handle, geom):
        seen["s"] = (self, handle, geom)
        return orig(self, handle, geom)

    bspline.BSplineSolver._reuse_cost_refusal = grab
    try:
        _shell.render(one_step(Path(path).read_text()), basis="bs2")
    finally:
        bspline.BSplineSolver._reuse_cost_refusal = orig
    return seen


for path in sys.argv[1:]:
    seen = plan_of(path)
    if "s" not in seen:
        print(f"{Path(path).stem:12s} no plan reached the rule")
        continue
    self, h, geom = seen["s"]
    c = h.fill_cost()
    tensor = bool(self._dense_tensor_fits_budget(geom["n_segs_total"]))
    split = len(self._same_edge_slices(geom)) <= bspline._OFFEDGE_SPLIT_MAX_EDGES
    served = c["kernel_reps"] + COPY * c["pairs"] + EDGE * c["edges"]
    k = c["kernel_off"] if tensor and split else c["kernel_all"]
    declined = k + EDGE * (c["edge_kinds"] if tensor else c["edges"])
    print(
        f"{Path(path).stem:12s} N {int(c['pairs'] ** 0.5):5d} {'tensor' if tensor else 'chunked'}"
        f" edges {c['edges']:3d} ({c['edge_kinds']} kinds)  K {k / 1e6:7.3f}M  R {c['kernel_reps'] / 1e6:7.3f}M"
        f"  served {served / 1e6:7.3f}M  declined {declined / 1e6:7.3f}M  est {served / declined:.3f}"
    )
