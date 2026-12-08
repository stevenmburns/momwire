"""The crossing-node separation floor below 0.25 m (PLAN.md in this directory).

Reuses `scratch/2209-many-radials/`'s instruments verbatim: `pb4.pair_decks`
(A1), `test_razor_multi_node_1149.two` (A3), `decks.radial_field` (O), and
`engines.floor` (P1). Every rung is run unpatched first (the refusal is
recorded) and then under P1 at 0.0.

    python floor.py --part a1|a1sg|a3|o --out F.json [--rungs gate|near|all]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "2209-many-radials"))

import decks  # noqa: E402
import engines  # noqa: E402
import pb4  # noqa: E402  (puts tests/ on sys.path)
from momwire.bspline import BSplineSolver  # noqa: E402
from momwire.sinusoidal_galerkin import SinusoidalGalerkinSolver  # noqa: E402
from test_razor_multi_node_1149 import razor, two  # noqa: E402

import momwire  # noqa: E402

GATE = (0.25, 0.15, 0.10, 0.05, 0.02, 0.01)
NEAR = (5e-3, 2e-3, 1e-3, 5e-4, 1e-4, 1e-6, 1e-8, 1e-10)
ORACLE = (0.25, 0.10, 0.05, 0.02)
PB4S_BS2 = 1.1 * 2.0243e-4


def refused_unpatched(build):
    """The production verdict (no patch): the refusal's text, or None."""
    try:
        build()
    except NotImplementedError as e:
        return str(e)
    return None


def a1(rows, rungs, basis):
    def make(kw):
        if basis == "bs2":
            return BSplineSolver(**kw)
        return SinusoidalGalerkinSolver(
            **{k: v for k, v in kw.items() if k != "n_qp_pair"}
        )

    for d in rungs:
        for sp in ("A", "B"):
            cross, truth = pb4.pair_decks(d, sp)
            why = refused_unpatched(lambda c=cross: make(c).compute_port_solution())
            t0 = time.time()
            try:
                with engines.floor(0.0):
                    z = pb4.zport(make(cross))
            except Exception as e:  # noqa: BLE001 — a refusal is a recorded outcome
                rows.append(
                    dict(part="a1", basis=basis, d=d, spelling=sp, error=repr(e))
                )
                print(f"A1 {basis} d={d:<7g} {sp} FAILED: {e!r}"[:300], flush=True)
                continue
            zt = pb4.zport(make(truth))
            dz = np.abs(z - zt)
            r = dict(
                part="a1",
                basis=basis,
                d=d,
                spelling=sp,
                unpatched=why,
                worst=float(dz.max()),
                dz11=float(dz[0, 0]),
                dz22=float(dz[1, 1]),
                dz12=float(dz[0, 1]),
                z=pb4.enc(z),
                z_truth=pb4.enc(zt),
                secs=time.time() - t0,
            )
            rows.append(r)
            print(
                f"A1 {basis} d={d:<7g} {sp} worst={r['worst']:.4e} "
                f"dZ11={r['dz11']:.3e} dZ12={r['dz12']:.3e} Z12={z[0, 1]:.5f} "
                f"Z11={z[0, 0]:.5f} unpatched={'REFUSED' if why else 'served'} "
                f"({r['secs']:.1f}s)",
                flush=True,
            )


def a3(rows, rungs):
    def sg(kw):
        return SinusoidalGalerkinSolver(
            **{k: v for k, v in kw.items() if k != "n_qp_pair"}
        )

    for d in rungs:
        why = refused_unpatched(
            lambda d=d: BSplineSolver(**two(1, d)).compute_y_matrix()
        )
        nonrec, gaps, sggaps = [], [], []
        zr_all = []
        for m in (1, 2, 4):
            t0 = time.time()
            with engines.floor(0.0):
                Yr = np.asarray(razor(two(m, d)).compute_y_matrix())
                Yb = np.asarray(BSplineSolver(**two(m, d)).compute_y_matrix())
                try:
                    Ys = np.asarray(sg(two(m, d)).compute_y_matrix())
                except Exception as e:  # noqa: BLE001 — a refusal is a recorded outcome
                    Ys, sgwhy = None, repr(e)
                else:
                    sgwhy = None
            Zr = np.linalg.inv(Yr)
            zr_all.append(Zr)
            nonrec.append(float(abs(Yr[0, 1] - Yr[1, 0]) / abs(Yr[0, 1])))
            gaps.append(np.abs(Zr - np.linalg.inv(Yb)))
            sggaps.append(None if Ys is None else np.abs(Zr - np.linalg.inv(Ys)))
            print(
                f"A3 d={d:<7g} m={m} razor2p nonrec={nonrec[-1]:.3e} "
                f"Zr11={Zr[0, 0]:.4f} Zr12={Zr[0, 1]:.4f} "
                f"|Zr-Zbs2|={np.array2string(gaps[-1], precision=4)} "
                f"|Zr-Zsg|={'refused ' + sgwhy[:80] if Ys is None else np.array2string(sggaps[-1], precision=4)} "
                f"({time.time() - t0:.1f}s)",
                flush=True,
            )
        rec = [a / b for a, b in zip(nonrec, nonrec[1:])]

        def ratios(gs):
            if any(g is None for g in gs):
                return None
            return {
                f"{i}{j}": [float(b[i, j] / a[i, j]) for a, b in zip(gs, gs[1:])]
                for i, j in ((0, 0), (1, 1), (0, 1))
            }

        gr, sgr = ratios(gaps), ratios(sggaps)
        ok_rec = all(x >= 3.0 for x in rec)
        ok_gap = all(x <= 0.65 for v in gr.values() for x in v)
        rows.append(
            dict(
                part="a3",
                d=d,
                unpatched=why,
                razor2p_nonrec=nonrec,
                rec_ratios=rec,
                gaps=[g.tolist() for g in gaps],
                gap_ratios=gr,
                sg_gap_ratios=sgr,
                z_razor=[pb4.enc(z) for z in zr_all],
                ok_rec=ok_rec,
                ok_gap=ok_gap,
            )
        )
        print(
            f"A3 d={d:<7g} rec ratios {np.round(rec, 2)} ({'HIT' if ok_rec else 'MISS'}); "
            f"bs2 gap ratios { {k: np.round(v, 3).tolist() for k, v in gr.items()} } "
            f"({'HIT' if ok_gap else 'MISS'}); sg gap ratios "
            f"{None if sgr is None else {k: np.round(v, 3).tolist() for k, v in sgr.items()}} "
            f"unpatched={'REFUSED' if why else 'served'}",
            flush=True,
        )


def oracle(rows, rungs, ms=(1, 2), bases=("razor2p", "bs2", "sg")):
    for d in rungs:
        r_cross = d / (2.0 * math.sin(math.pi / 32))
        for basis in bases:
            for m in ms:
                text = decks.radial_field(32, r_cross=r_cross, soil="issue", refine=m)
                try:
                    engines.z_momwire(text, basis=basis)
                    why = None
                except Exception as e:  # noqa: BLE001 — a refusal is a recorded outcome
                    why = repr(e)
                t0 = time.time()
                try:
                    z = engines.z_momwire(text, basis=basis, sep=0.0)
                    err = None
                except Exception as e:  # noqa: BLE001 — a refusal is a recorded outcome
                    z, err = None, repr(e)
                rows.append(
                    dict(
                        part="o",
                        d=d,
                        basis=basis,
                        m=m,
                        z=repr(z),
                        error=err,
                        unpatched=why,
                        secs=time.time() - t0,
                    )
                )
                print(
                    f"O d={d:<5g} {basis:8s} m={m} Z={z if z is None else f'{z:.3f}'} "
                    f"{err or ''} unpatched={'REFUSED' if why else 'served'} "
                    f"({time.time() - t0:.1f}s)",
                    flush=True,
                )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=("a1", "a1sg", "a3", "o"))
    ap.add_argument("--rungs", default="all", choices=("gate", "near", "all"))
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    warnings.simplefilter("ignore")
    rungs = {"gate": GATE, "near": NEAR, "all": GATE + NEAR}[args.rungs]
    meta = dict(momwire_file=momwire.__file__, rungs=list(rungs))
    print(meta, flush=True)
    rows = []
    if args.part == "a1":
        a1(rows, rungs, "bs2")
    elif args.part == "a1sg":
        a1(rows, (2.0, *rungs), "sg")
    elif args.part == "a3":
        for d in rungs:
            try:
                a3(rows, (d,))
            except NotImplementedError as e:
                rows.append(dict(part="a3", d=d, refused=str(e)))
                print(f"A3 d={d:<7g} REFUSED (patched): {e}", flush=True)
    else:
        oracle(rows, ORACLE)
    args.out.write_text(json.dumps(dict(meta=meta, rows=rows), indent=1))
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
