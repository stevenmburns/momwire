"""Z capture for momwire#2336: the Z after every `_accumulate_Z_subset_chunked`
call and the buried operator's returned Z, saved (save) or compared as bytes
(cmp) against a saved run.

Usage: python zcap.py DECK CFG save|cmp DIR
CFG: dense / rot / partial.  One JSON line per deck.
"""

import json
import os
import sys
import warnings

import numpy as np

deck, cfg, mode, outdir = sys.argv[1:5]
for v in (
    "MOMWIRE_X_ROTATIONAL_SYMMETRY",
    "MOMWIRE_X_PARTIAL_ROTATIONAL_SYMMETRY",
    "MOMWIRE_X_PAIR_REUSE",
):
    os.environ.pop(v, None)
if cfg == "rot":
    os.environ["MOMWIRE_X_ROTATIONAL_SYMMETRY"] = "1"
if cfg == "partial":
    os.environ["MOMWIRE_X_PARTIAL_ROTATIONAL_SYMMETRY"] = "1"

from momwire import bspline  # noqa: E402
from momwire.dropin.nec5._shell import render  # noqa: E402

warnings.simplefilter("ignore")
tag = os.path.basename(deck).removesuffix(".nec") + "." + cfg
os.makedirs(outdir, exist_ok=True)
seq = {"n": 0}
rec = {
    "deck": tag,
    "mode": mode,
    "calls": 0,
    "finals": 0,
    "kernel_calls": 0,
    "equal": True,
    "max_dz": 0.0,
    "max_z": 0.0,
    "diff_entries": 0,
}


def _check(arr, name):
    path = os.path.join(outdir, f"{tag}.{name}.npy")
    if mode == "save":
        np.save(path, arr)
        return
    ref = np.load(path)
    if ref.shape != arr.shape:
        rec["equal"] = False
        rec["shape_mismatch"] = [list(ref.shape), list(arr.shape)]
        return
    a = np.ascontiguousarray(arr)
    r = np.ascontiguousarray(ref)
    same = a.tobytes() == r.tobytes()
    if not same:
        rec["equal"] = False
        d = np.abs(a - r)
        rec["max_dz"] = max(rec["max_dz"], float(d.max()))
        rec["diff_entries"] += int((a.view(np.uint64) != r.view(np.uint64)).sum())
    rec["max_z"] = max(rec["max_z"], float(np.abs(r).max()))


_orig_acc = bspline.BSplineSolver._accumulate_Z_subset_chunked


def _acc(self, Z, *a, **k):
    out = _orig_acc(self, Z, *a, **k)
    seq["n"] += 1
    rec["calls"] += 1
    _check(np.array(Z, copy=True), f"acc{seq['n']:03d}")
    return out


bspline.BSplineSolver._accumulate_Z_subset_chunked = _acc

_orig_op = bspline.BSplineSolver._compute_Z_operator_buried_scoped


def _op(self, *a, **k):
    out = _orig_op(self, *a, **k)
    Z = out[0] if isinstance(out, tuple) else out
    rec["finals"] += 1
    _check(np.array(Z, copy=True), f"final{rec['finals']:03d}")
    return out


bspline.BSplineSolver._compute_Z_operator_buried_scoped = _op

_orig_k = bspline._seg_seg_full_moments_offedge


def _k(*a, **k):
    rec["kernel_calls"] += 1
    return _orig_k(*a, **k)


bspline._seg_seg_full_moments_offedge = _k

text = open(deck).read()
out = render(text, basis="bs2")
rec["refused"] = "REFUS" in out.upper()[:4000]
print(json.dumps(rec), flush=True)
