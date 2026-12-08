"""A3's razor2p reciprocity reading extended to m = 8, 16 (Amendment 1).

python recip.py --out F.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "2209-many-radials"))

import engines  # noqa: E402
import pb4  # noqa: E402, F401  (puts tests/ on sys.path)
from test_razor_multi_node_1149 import razor, two  # noqa: E402

RUNGS = (1.0, 0.25, 0.15, 0.1, 0.05, 0.02, 0.01, 0.005)
MS = (1, 2, 4, 8, 16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    warnings.simplefilter("ignore")
    rows = []
    for d in RUNGS:
        nonrec = []
        for m in MS:
            t0 = time.time()
            with engines.floor(0.0):
                Y = np.asarray(razor(two(m, d)).compute_y_matrix())
            nonrec.append(float(abs(Y[0, 1] - Y[1, 0]) / abs(Y[0, 1])))
            print(
                f"R d={d:<6g} m={m:<2d} nonrec={nonrec[-1]:.3e} ({time.time() - t0:.1f}s)",
                flush=True,
            )
        ratios = [a / b for a, b in zip(nonrec, nonrec[1:])]
        rows.append(dict(d=d, ms=list(MS), nonrec=nonrec, ratios=ratios))
        print(f"R d={d:<6g} ratios {np.round(ratios, 2).tolist()}", flush=True)
    args.out.write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
