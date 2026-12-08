"""Side probe: the A1 TRUTH decks (free space, two parallel 12 m lines d apart,
each one polyline) through bs2, sg and razor2p, at refine 1 and 4, so the
crossing-free close-wire behaviour of each basis is read on its own.

    python freespace.py --out F.json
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

import pb4  # noqa: E402
from momwire.bspline import BSplineSolver  # noqa: E402
from momwire.razor import RazorSolver  # noqa: E402
from momwire.sinusoidal_galerkin import SinusoidalGalerkinSolver  # noqa: E402

RUNGS = (0.25, 0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    warnings.simplefilter("ignore")
    rows = []
    for d in RUNGS:
        for m in (1, 4):
            _cross, truth = pb4.pair_decks(d, "A")
            truth["n_per_edge_per_wire"] = [
                [n * m for n in e] for e in truth["n_per_edge_per_wire"]
            ]
            out = {}
            for name, make in (
                ("bs2", lambda kw: BSplineSolver(**kw)),
                (
                    "sg",
                    lambda kw: SinusoidalGalerkinSolver(
                        **{k: v for k, v in kw.items() if k != "n_qp_pair"}
                    ),
                ),
                ("razor2p", lambda kw: RazorSolver(**pb4.razor_kw(kw))),
            ):
                z = pb4.zport(make(dict(truth)))
                out[name] = z
            rows.append(
                dict(d=d, m=m, **{k: pb4.enc(v) for k, v in out.items()})
            )
            print(
                f"FS d={d:<6g} m={m} "
                + " ".join(
                    f"{k}: Z11={v[0, 0]:.3f} Z12={v[0, 1]:.3f}" for k, v in out.items()
                ),
                flush=True,
            )
    args.out.write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
