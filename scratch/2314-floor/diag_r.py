"""momwire#2314 R (PLAN.md Amendment 1, diagnostic): what sets the onset of
razor2p's A3-R rate. Cell (1 mm, 0.05 m, 7 MHz).

    python diag_r.py --out F.json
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
from momwire.razor import RazorSolver, derive_n_qp_path  # noqa: E402

RUNGS = (1 / 16, 1 / 32, 1 / 64, 1 / 128)


def kw_of(d, m, variant):
    kw = cells.two(0.001, 0.05, 7.0, d, m)
    if variant == "edge2x4":
        # the 0.1-0.5 m edge each side of each node: 2 -> 8 segments (x m)
        npe = [list(e) for e in kw["n_per_edge_per_wire"]]
        for w in (0, 2):  # below: edges (-2,-0.5), (-0.5,-0.1), (-0.1,0)
            npe[w][1] *= 4
        for w in (1, 3):  # above: edges (0,0.1), (0.1,0.5), (0.5,10)
            npe[w][1] *= 4
        kw["n_per_edge_per_wire"] = npe
    return kw


def nonrec(kw, variant):
    extra = {}
    if variant == "qp2x":
        extra["n_qp_path"] = 2 * derive_n_qp_path(
            2 * np.pi / kw["wavelength"],
            [np.asarray(w, dtype=float) for w in kw["wires"]],
            kw["n_per_edge_per_wire"],
        )
    if variant == "qp32":
        extra["n_qp_path"] = 32
    with engines.floor(0.0):
        s = RazorSolver(
            **{k: v for k, v in kw.items() if k != "junctions"},
            nec5_quadrature=True,
            **extra,
        )
        Y = np.asarray(s.compute_y_matrix())
    return float(abs(Y[0, 1] - Y[1, 0]) / abs(Y[0, 1])), s.n_qp_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    warnings.simplefilter("ignore")
    rows = []
    for variant in ("default", "qp2x", "qp32", "edge2x4"):
        for d in RUNGS:
            nr, qps = [], []
            for m in (1, 2, 4, 8, 16):
                x, q = nonrec(kw_of(d, m, variant), variant)
                nr.append(x)
                qps.append(q)
            rat = [a / b for a, b in zip(nr, nr[1:])]
            rows.append(
                dict(variant=variant, d=d, nonrec=nr, ratios=rat, n_qp_path=qps)
            )
            print(
                f"R {variant:8s} d={d:<9.5g} nonrec {[f'{x:.2e}' for x in nr]} "
                f"ratios {np.round(rat, 2).tolist()} n_qp_path {qps}",
                flush=True,
            )
    args.out.write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
