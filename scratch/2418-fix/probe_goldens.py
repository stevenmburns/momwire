"""momwire#2418 fix, P2: what the exact kernel would move on every golden bs2
printout, and the auto estimate's inputs at each deck's node gaps.

For each bs2 case of both golden corpora (nec5 and stable): render as shipped,
and again with "auto" forced on wherever the route serves the kernel; report
the largest |dZ|/|Z| over the ANTENNA INPUT rows, and for each solver built
the node-gap sites (h/a, the medium, the kernel the fill uses, w|eps|a) with
|Z| from the shipped printout.

Usage: probe_goldens.py [nec5|stable|both]
"""

import json
import os
import re
import sys

os.environ["MOMWIRE_SOMM_CACHE"] = "0"
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "scripts"))

import golden_printouts as GP  # noqa: E402
import numpy as np  # noqa: E402

from momwire import BSplineSolver  # noqa: E402
from momwire import _exact_kernel_seam as SEAM  # noqa: E402

NUM = r"-?\d\.\d{4}E[+-]\d\d"


def inputs(text):
    out = []
    lines = text.split("\n")
    for i, line in enumerate(lines):
        if "ANTENNA INPUT PARAMETERS" in line:
            for row in lines[i + 4 : i + 40]:
                f = re.findall(NUM, row)
                if len(f) < 9:
                    break
                out.append(complex(float(f[4]), float(f[5])))
    return out


SITES = []


def capture_sites(self):
    geom = self._build_geometry()
    h = geom["h_per_seg"]
    below = (
        np.asarray(self._below_segments(geom), dtype=bool)
        if self._exact_kernel_buried()
        else np.zeros(h.size, dtype=bool)
    )
    off = geom["seg_offsets"]
    rows = []
    for w, end, _v in getattr(self, "node_gaps", None) or []:
        s = int(off[w]) if end == "start" else int(off[w + 1]) - 1
        a = float(self._radius_per_wire[w])
        if below[s]:
            eps_m = self._buried_medium()[1]
            eps_abs, kern = abs(eps_m), "reduced"
        else:
            eps_abs = float(self.eps)
            kern = "extended" if self.extended_kernel else "reduced"
        rows.append(
            {
                "h_over_a": float(h[s] / a),
                "below": bool(below[s]),
                "kernel": kern,
                "weps_a": float(self.omega) * eps_abs * a,
            }
        )
    SITES.append(rows)


def main(which):
    orig_resolve = SEAM.ExactKernelOption._resolve_exact_kernel_auto

    def spy(self):
        if isinstance(self, BSplineSolver):
            capture_sites(self)
        return orig_resolve(self)

    def forced(self):
        return bool(self._exact_kernel_servable())

    cases = []
    if which in ("nec5", "both"):
        cases += [(d, "nec5") for d, b in GP.CASES if b == "bs2"]
    if which in ("stable", "both"):
        cases += [(d, dia) for d, dia, b in GP.STABLE_CASES if b == "bs2"]
    for deck, dialect in cases:
        SITES.clear()
        SEAM.ExactKernelOption._resolve_exact_kernel_auto = spy
        try:
            base = GP.render_raw(deck, "bs2", dialect)
        finally:
            SEAM.ExactKernelOption._resolve_exact_kernel_auto = orig_resolve
        sites = list(SITES)
        SEAM.ExactKernelOption._resolve_exact_kernel_auto = forced
        try:
            on = GP.render_raw(deck, "bs2", dialect)
        finally:
            SEAM.ExactKernelOption._resolve_exact_kernel_auto = orig_resolve
        zb, zo = inputs(base), inputs(on)
        rel = (
            max(abs(a - b) / abs(a) for a, b in zip(zb, zo))
            if zb and len(zb) == len(zo)
            else None
        )
        print(
            json.dumps(
                {
                    "deck": deck,
                    "dialect": dialect,
                    "identical": base == on,
                    "rel_dZ": rel,
                    "absZ": [abs(z) for z in zb][:8],
                    "sites": sites[:4],
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "both")
