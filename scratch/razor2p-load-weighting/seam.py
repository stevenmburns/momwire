"""A scratch seam over razor2p's series-loading stencil, independent of which
weights the tree ships: every entry's "same end?" bit is rebuilt from the
geometry (the construction `RazorSolver._loading_stencil` uses), and the
values are written from scratch.  Forces the Python route.

  use(a, b)                  same-end pairs a*h, opposite-end pairs b*h
  use(a, b, special=(c, d))  ... but (c, d) on every entry whose row or
                             column is a non-interior tent (junction,
                             grounded or crossing tent: basis index >=
                             n_basis_interior)
  use(a, b, grounded_diag=c) ... plus c*h on each grounded tent's diagonal
                             (its real wing's segment)
  restore()
"""

from __future__ import annotations

import os

os.environ.setdefault("MOMWIRE_RAZOR_CXX", "0")
os.environ.setdefault("MOMWIRE_RAZOR_FORCE_NUMPY", "1")

import numpy as np  # noqa: E402

from momwire import razor  # noqa: E402

_ORIG = razor.RazorSolver._loading_stencil
SEEN = {"special_entries": 0}


def _entries(geom):
    wing_seg, wing_rise = geom["wing_seg"], geom["wing_rise"]
    wing_sigma = geom["wing_sigma"]
    n_basis, n_seg = wing_seg.shape[0], geom["n_segs_total"]
    basis = np.repeat(np.arange(n_basis, dtype=np.int64), 2)
    seg, rise, sigma = (
        wing_seg.reshape(-1),
        wing_rise.reshape(-1),
        wing_sigma.reshape(-1),
    )
    keep = sigma != 0.0
    basis, seg, rise, sigma = basis[keep], seg[keep], rise[keep], sigma[keep]
    order = np.argsort(seg, kind="stable")
    basis, seg, rise, sigma = basis[order], seg[order], rise[order], sigma[order]
    starts = np.searchsorted(seg, np.arange(n_seg + 1))
    counts = np.diff(starts)
    nnz = int(starts[-1])
    seg_of = np.repeat(np.arange(n_seg, dtype=np.int64), counts)
    reps = counts[seg_of]
    left = np.repeat(np.arange(nnz, dtype=np.int64), reps)
    ramp = np.arange(int(reps.sum()), dtype=np.int64) - np.repeat(
        np.cumsum(reps) - reps, reps
    )
    right = np.repeat(starts[seg_of], reps) + ramp
    s = seg_of[left]
    h = np.asarray(geom["seg_h"], dtype=np.float64)[s]
    return (
        basis[left],
        basis[right],
        s,
        h,
        rise[left] == rise[right],
        sigma[left] * sigma[right],
    )


def use(a, b, special=None, grounded_diag=0.0):
    def stencil(self, geom):
        rows, cols, seg, h, same, sig = _entries(geom)
        vals = np.where(same, a, b) * h * sig
        if special is not None:
            nint = geom["n_basis_interior"]
            sp = (rows >= nint) | (cols >= nint)
            SEEN["special_entries"] += int(sp.sum())
            vals = np.where(sp, np.where(same, special[0], special[1]) * h * sig, vals)
        g = np.asarray(geom["grounded_bases"], dtype=np.int64)
        if grounded_diag and g.size:
            ws, wg = geom["wing_seg"], geom["wing_sigma"]
            gs = np.array([ws[b, int(np.flatnonzero(wg[b] != 0.0)[0])] for b in g])
            hs = np.asarray(geom["seg_h"], dtype=np.float64)[gs]
            rows = np.concatenate([rows, g])
            cols = np.concatenate([cols, g])
            seg = np.concatenate([seg, gs])
            vals = np.concatenate([vals, grounded_diag * hs])
        return {"rows": rows, "cols": cols, "seg": seg, "vals": vals}

    razor.RazorSolver._loading_stencil = stencil


def restore():
    razor.RazorSolver._loading_stencil = _ORIG
