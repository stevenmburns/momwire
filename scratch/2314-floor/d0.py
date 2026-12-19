"""momwire#2314 D0 (PLAN.md Amendment 2): A3-R (razor2p non-reciprocity,
m = 1..16) at d = 0.02 m exactly, every (a <= 4 mm, Delta) cell, both f.

    python d0.py --out F.json
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "2209-many-radials"))
sys.path.insert(0, str(HERE))

import cells  # noqa: E402
import engines  # noqa: E402
import sweep  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--f", type=float, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    warnings.simplefilter("ignore")
    rows = []
    for a in (0.00025, 0.001, 0.004):
        for delta in (0.0125, 0.025, 0.05, 0.1):
            nr = []
            for m in (1, 2, 4, 8, 16):
                with engines.floor(0.0):
                    Y = np.asarray(
                        sweep.razor(
                            cells.two(a, delta, args.f, 0.02, m)
                        ).compute_y_matrix()
                    )
                nr.append(float(abs(Y[0, 1] - Y[1, 0]) / abs(Y[0, 1])))
            rat = [x / y for x, y in zip(nr, nr[1:])]
            rows.append(dict(a=a, delta=delta, f=args.f, d=0.02, nonrec=nr, ratios=rat))
            print(
                f"D0 a={a * 1e3:g}mm D={delta:g} f={args.f:g} d=0.02 ratios "
                f"{np.round(rat, 2).tolist()} {'HOLD' if rat[-1] >= 3.0 else 'MISS'}",
                flush=True,
            )
    args.out.write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
