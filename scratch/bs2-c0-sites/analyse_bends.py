"""Tables for Q4 from bends.json and the witnesses' printouts.

python analyse_bends.py OUTDIR ORACLEDIR
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

from common import input_z, richardson

NS = (3, 6, 12, 24, 48, 96, 192)
SP = ("junc", "poly", "bs1", "razor2p", "sin")


def main(argv):
    d = json.loads((Path(argv[1]) / "bends.json").read_text())
    for kind in ("bent", "vee"):
        z = {sp: {int(n): complex(*v) for n, v in d[kind][sp].items()} for sp in SP}
        for prefix, label in (("n5", "NEC-5"), ("n42", "NEC-4.2")):
            z[label] = {}
            for n in NS:
                p = Path(argv[2]) / f"{prefix}_{kind}_{n}.out"
                if p.exists():
                    rows = input_z(p.read_text(errors="replace"))
                    if rows:
                        z[label][n] = rows[0][2]
        ests = {}
        for sp in ("junc", "poly", "bs1", "razor2p"):
            r = richardson([z[sp][n].real for n in NS])
            if r:
                ests[sp] = r
        vals = [v[0] for v in ests.values()]
        print(f"\n### {kind}\n")
        if vals:
            lim = float(np.median(vals))
            spread = max(abs(v - lim) for v in vals)
            print(
                f"R limit {lim:.4f} ± {spread:.4f}: "
                + ", ".join(f"{k} {v[0]:.4f} (p={v[1]:.2f})" for k, v in ests.items())
            )
        else:
            # no ladder is in its asymptotic regime; errors below are against
            # the finest junc rung, as a reference only
            lim = z["junc"][NS[-1]].real
            print(
                f"R: no Richardson limit (no ladder converging); reference junc n={NS[-1]}"
            )
        cols = (*SP, "NEC-5", "NEC-4.2")
        print("\n| n | " + " | ".join(cols) + " |")
        print("|---" * (len(cols) + 1) + "|")
        for n in NS:
            cells = []
            for sp in cols:
                v = z[sp].get(n)
                cells.append(f"{v.real:.4f}{v.imag:+.3f}j" if v is not None else "—")
            print(f"| {n} | " + " | ".join(cells) + " |")
        print("\n| spelling | R err n=48 | n=96 | n=192 | order |")
        print("|---|---|---|---|---|")
        for sp in cols:
            e = [(z[sp][n].real - lim) / lim for n in (48, 96, 192) if n in z[sp]]
            if len(e) < 3:
                continue
            p = math.log(abs(e[1] / e[2])) / math.log(2.0) if e[2] else float("nan")
            print(f"| {sp} | {e[0]:+.1e} | {e[1]:+.1e} | {e[2]:+.1e} | {p:.2f} |")
        dx = [abs(z["poly"][n] - z["junc"][n]) / abs(z["junc"][n]) for n in NS]
        print("\npoly vs junc |dZ|/|Z|: " + ", ".join(f"{x:.1e}" for x in dx))


if __name__ == "__main__":
    main(sys.argv)
