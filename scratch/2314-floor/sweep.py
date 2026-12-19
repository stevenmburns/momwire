"""momwire#2314 sweep (PLAN.md in this directory): #2209's gates over one
(a, Delta, f) cell, down the doubling ladder d = 2**-k m.

    python sweep.py --a 0.001 --delta 0.05 --f 7 --out F.json

Per rung: the production verdict (unpatched), then under the floor patched to
0 (#2209's P1): A1 bs2 and A1 sg (spellings A and B), A3 (razor2p m = 1..16,
bs2 and sg m = 1, 2, 4). A rung whose wires overlap (d <= 2a) is not run.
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
sys.path.insert(0, str(HERE))

import cells  # noqa: E402
import engines  # noqa: E402
from momwire.bspline import BSplineSolver  # noqa: E402
from momwire.razor import RazorSolver  # noqa: E402
from momwire.sinusoidal_galerkin import SinusoidalGalerkinSolver  # noqa: E402

LADDER = tuple(2.0**-k for k in range(0, 11))  # 1 m ... 0.98 mm
REF = {"bs2": 8.0, "sg": 2.0}


def sg(kw):
    return SinusoidalGalerkinSolver(**{k: v for k, v in kw.items() if k != "n_qp_pair"})


def razor(kw):
    return RazorSolver(
        **{k: v for k, v in kw.items() if k not in ("junctions", "n_qp_pair")},
        nec5_quadrature=True,
    )


MAKE = {"bs2": lambda kw: BSplineSolver(**kw), "sg": sg}


def zport(s):
    return np.linalg.inv(np.asarray(s.compute_port_solution().y, dtype=complex))


def verdict(build):
    try:
        build()
    except NotImplementedError as e:
        return str(e)
    return None


def a1(cell, d, basis):
    out = {}
    for sp in ("A", "B"):
        cross, truth = cells.pair_decks(*cell, d, sp)
        try:
            with engines.floor(0.0):
                z = zport(MAKE[basis](cross))
            zt = zport(MAKE[basis](truth))
        except Exception as e:  # noqa: BLE001 — a refusal is a recorded outcome
            out[sp] = dict(error=repr(e)[:400])
            continue
        dz = np.abs(z - zt)
        out[sp] = dict(
            worst=float(dz.max()),
            dz12=float(dz[0, 1]),
            z12=repr(complex(z[0, 1])),
            z11=repr(complex(z[0, 0])),
            zt12=repr(complex(zt[0, 1])),
        )
    return out


def a3(cell, d):
    nonrec, zr, zb, zs, err = [], {}, {}, {}, {}
    for m in (1, 2, 4, 8, 16):
        kw = cells.two(*cell, d, m)
        with engines.floor(0.0):
            try:
                Y = np.asarray(razor(kw).compute_y_matrix())
            except Exception as e:  # noqa: BLE001 — a refusal is a recorded outcome
                err[f"razor{m}"] = repr(e)[:400]
                break
            nonrec.append(float(abs(Y[0, 1] - Y[1, 0]) / abs(Y[0, 1])))
            zr[m] = np.linalg.inv(Y)
            if m <= 4:
                for name, make, store in (
                    ("bs2", MAKE["bs2"], zb),
                    ("sg", MAKE["sg"], zs),
                ):
                    try:
                        store[m] = np.linalg.inv(
                            np.asarray(make(kw).compute_y_matrix())
                        )
                    except Exception as e:  # noqa: BLE001 — a refusal is a recorded outcome
                        err[f"{name}{m}"] = repr(e)[:400]
    rec = [a / b for a, b in zip(nonrec, nonrec[1:])]

    def gap_ratios(other):
        if any(m not in other or m not in zr for m in (1, 2, 4)):
            return None
        g = [np.abs(zr[m] - other[m]) for m in (1, 2, 4)]
        return {
            f"{i}{j}": [float(b[i, j] / a[i, j]) for a, b in zip(g, g[1:])]
            for i, j in ((0, 0), (1, 1), (0, 1))
        }

    return dict(
        nonrec=nonrec,
        rec_ratios=rec,
        gap_bs2=gap_ratios(zb),
        gap_sg=gap_ratios(zs),
        z_razor={m: repr(complex(z[0, 1])) for m, z in zr.items()},
        errors=err,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", type=float, required=True)
    ap.add_argument("--delta", type=float, required=True)
    ap.add_argument("--f", type=float, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    warnings.simplefilter("ignore")
    cell = (args.a, args.delta, args.f)
    tag = f"a={args.a * 1e3:g}mm D={args.delta:g} f={args.f:g}"
    rows = []
    for basis, dref in REF.items():
        r = a1(cell, dref, basis)
        rows.append(dict(part="ref", basis=basis, d=dref, a1=r))
        print(f"{tag} REF {basis} d={dref} {r}", flush=True)
    for d in LADDER:
        if d <= 2.0 * args.a:
            rows.append(dict(part="rung", d=d, skipped="d <= 2a: the wires overlap"))
            continue
        t0 = time.time()
        why = verdict(
            lambda d=d: BSplineSolver(**cells.two(*cell, d, 1))._crossing_junctions()
        )
        row = dict(part="rung", d=d, unpatched=why)
        row["a1_bs2"] = a1(cell, d, "bs2")
        row["a1_sg"] = a1(cell, d, "sg")
        row["a3"] = a3(cell, d)
        row["secs"] = time.time() - t0
        rows.append(row)

        def gmax(g):
            return "-" if g is None else f"{max(max(v) for v in g.values()):.3f}"

        print(
            f"{tag} d={d:<10.6g} unpatched={'REFUSED' if why else 'served'} "
            f"A1bs2={row['a1_bs2'].get('A', {}).get('worst')} "
            f"A1sg={row['a1_sg'].get('A', {}).get('worst')} "
            f"rec={np.round(row['a3']['rec_ratios'], 2).tolist()} "
            f"gapbs2max={gmax(row['a3']['gap_bs2'])} "
            f"gapsgmax={gmax(row['a3']['gap_sg'])} "
            f"err={list(row['a3']['errors'])} ({row['secs']:.0f}s)",
            flush=True,
        )
    args.out.write_text(
        json.dumps(
            dict(cell=dict(a=args.a, delta=args.delta, f=args.f), rows=rows), indent=1
        )
    )
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
