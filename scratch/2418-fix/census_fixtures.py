"""momwire#2418 fix: which fixture decks move for users, and by how much.

Every NEC deck under tests/fixtures through the NEC-5 seam on bs2 (what
`momwire-nec5` and the deck seam serve), twice in one process:

  before  this branch with its two changes undone: "auto" on the 3-radii rule
          over the above-ground segments only, and the buried pairs never
          corrected (main's behaviour)
  after   this branch

Reports each deck whose printout differs: the auto decision before and after,
the gap estimate, and the largest |dZ|/|Z| over its ANTENNA INPUT rows.

Usage: census_fixtures.py [GLOB]
"""

import json
import os
import re
import sys
import warnings
from pathlib import Path

os.environ["MOMWIRE_SOMM_CACHE"] = "0"
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np  # noqa: E402
from threadpoolctl import threadpool_limits  # noqa: E402

from momwire import BSplineSolver  # noqa: E402
from momwire import _exact_kernel_seam as SEAM  # noqa: E402
from momwire.dropin.nec5 import _shell  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
NUM = r"-?\d\.\d{4,5}E[+-]\d\d"
DECIDED = []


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


def old_resolve(self):
    if not self._exact_kernel_servable():
        return False
    h, a, wire = self._exact_kernel_h_and_a()
    short = h < self.EXACT_KERNEL_AUTO_H_OVER_A * a
    if self.exact_kernel_auto_skip:
        short &= ~np.isin(wire, self.exact_kernel_auto_skip)
    return bool(np.any(short))


NEW_RESOLVE = SEAM.ExactKernelOption._resolve_exact_kernel_auto


def spy_new(self):
    out = NEW_RESOLVE(self)
    if isinstance(self, BSplineSolver):
        DECIDED.append((out, getattr(self, "exact_kernel_gap_estimate", 0.0)))
    return out


def spy_old(self):
    out = old_resolve(self)
    if isinstance(self, BSplineSolver):
        DECIDED.append((out, 0.0))
    return out


def render(text, old):
    below = sys.modules.get("momwire._sommerfeld_below")
    if below is not None:
        below.reset_sweep_state()
    DECIDED.clear()
    SEAM.ExactKernelOption._resolve_exact_kernel_auto = spy_old if old else spy_new
    BSplineSolver._serves_exact_kernel_below_buried = not old
    try:
        with warnings.catch_warnings(), threadpool_limits(limits=1):
            warnings.simplefilter("ignore")
            return _shell.render(text, basis="bs2"), list(DECIDED)
    finally:
        SEAM.ExactKernelOption._resolve_exact_kernel_auto = NEW_RESOLVE
        BSplineSolver._serves_exact_kernel_below_buried = True


def main(glob):
    decks = sorted(
        p
        for p in (ROOT / "tests" / "fixtures").rglob(glob)
        if p.is_file() and p.suffix in (".nec", ".deck")
    )
    for p in decks:
        text = _shell.read_deck(p)
        if text is None:
            continue
        try:
            a, da = render(text, True)
            b, db = render(text, False)
        except Exception as e:  # noqa: BLE001 — a census records a failure and moves on
            print(json.dumps({"deck": str(p.relative_to(ROOT)), "err": repr(e)[:200]}))
            continue
        if a == b:
            continue
        za, zb = inputs(a), inputs(b)
        rel = (
            max(abs(x - y) / abs(x) for x, y in zip(za, zb))
            if za and len(za) == len(zb)
            else None
        )
        print(
            json.dumps(
                {
                    "deck": str(p.relative_to(ROOT)),
                    "before": [d for d, _e in da],
                    "after": [d for d, _e in db],
                    "estimate": [e for _d, e in db],
                    "rel_dZ": rel,
                    "Z_before": [[z.real, z.imag] for z in za[:3]],
                    "Z_after": [[z.real, z.imag] for z in zb[:3]],
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "*")
