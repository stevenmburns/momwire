"""A scratch seam over razor2p's series-loading stencil.

`RazorSolver._loading_stencil` returns, for every ordered pair of wing
entries that share a segment of length h, `vals = (A if the two wings rise at
the same end else B) * h * sigma_l * sigma_r`, with (A, B) = (3/8, 1/8): the
testing-path (razor blade) integral of the per-length impedance against the
tent.  `patch(A, B)` replaces those two numbers in THIS process only (the
source tree is untouched), so any other weighting is one call.  The solver is
forced onto its Python route (the C++ front reads the same two constants from
its own table; the control in probe2 shows the two routes agree).
"""

from __future__ import annotations

import os

os.environ.setdefault("MOMWIRE_RAZOR_CXX", "0")
os.environ.setdefault("MOMWIRE_RAZOR_FORCE_NUMPY", "1")

import numpy as np  # noqa: E402

from momwire import razor  # noqa: E402

_ORIG = razor.RazorSolver._loading_stencil
CALLS = {"n": 0}


def patch(a: float, b: float) -> None:
    """Weight a same-end pair by a*h and an opposite-end pair by b*h."""

    def stencil(self, geom):
        CALLS["n"] += 1
        st = _ORIG(self, geom)
        wing_seg, wing_rise = geom["wing_seg"], geom["wing_rise"]
        wing_sigma = geom["wing_sigma"]
        ent_rise = wing_rise.reshape(-1)
        ent_sigma = wing_sigma.reshape(-1)
        keep = ent_sigma != 0.0
        ent_seg = wing_seg.reshape(-1)[keep]
        ent_rise = ent_rise[keep]
        ent_sigma = ent_sigma[keep]
        order = np.argsort(ent_seg, kind="stable")
        ent_rise, ent_sigma = ent_rise[order], ent_sigma[order]
        n_seg = geom["n_segs_total"]
        starts = np.searchsorted(ent_seg[order], np.arange(n_seg + 1))
        counts = np.diff(starts)
        nnz = int(starts[-1])
        seg_of_entry = np.repeat(np.arange(n_seg, dtype=np.int64), counts)
        reps = counts[seg_of_entry]
        left = np.repeat(np.arange(nnz, dtype=np.int64), reps)
        ramp = np.arange(int(reps.sum()), dtype=np.int64) - np.repeat(
            np.cumsum(reps) - reps, reps
        )
        right = np.repeat(starts[seg_of_entry], reps) + ramp
        h = np.asarray(geom["seg_h"], dtype=np.float64)[st["seg"]]
        same = ent_rise[left] == ent_rise[right]
        vals = np.where(same, a, b) * h * ent_sigma[left] * ent_sigma[right]
        return {**st, "vals": vals}

    razor.RazorSolver._loading_stencil = stencil


def unpatch() -> None:
    razor.RazorSolver._loading_stencil = _ORIG
