"""momwire#2314 H (PLAN.md Amendment 4, diagnostic): the far mesh along the
parallel run refined by s, the node edges held at Delta.

    python far.py --part recip|pair --s 2 --out F.json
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
import oracle  # noqa: E402
import oracle_pair  # noqa: E402
import sweep  # noqa: E402

S = 1
_grade = cells.grade


def grade_far(delta):
    (bz, nb), (az, na) = _grade(delta)
    return (bz, [nb[0] * S, nb[1] * S, nb[2]]), (az, [na[0], na[1] * S, na[2] * S])


def main():
    global S
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=("recip", "pair"), required=True)
    ap.add_argument("--s", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    warnings.simplefilter("ignore")
    S = args.s
    cells.grade = grade_far
    if args.part == "pair":
        oracle.deck = oracle_pair.deck
        sys.argv = [
            "oracle",
            "--a",
            "0.00025",
            "--delta",
            "0.05",
            "--f",
            "7",
            "--d",
            *(str(d) for d in (0.5, 0.004, 0.003, 0.002, 0.0015, 0.00125, 0.001)),
            "--out",
            str(args.out),
        ]
        oracle.main()
        return
    rows = []
    for d in (1 / 16, 1 / 32, 0.02, 1 / 64, 1 / 128, 1 / 256):
        nr = []
        for m in (1, 2, 4, 8, 16):
            with engines.floor(0.0):
                Y = np.asarray(
                    sweep.razor(cells.two(0.001, 0.05, 7.0, d, m)).compute_y_matrix()
                )
            nr.append(float(abs(Y[0, 1] - Y[1, 0]) / abs(Y[0, 1])))
        rat = [x / y for x, y in zip(nr, nr[1:])]
        rows.append(dict(s=S, d=d, nonrec=nr, ratios=rat))
        print(
            f"H s={S} d={d:<9.5g} ratios {np.round(rat, 2).tolist()} "
            f"{'HOLD' if rat[-1] >= 3.0 else 'MISS'}",
            flush=True,
        )
    args.out.write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
