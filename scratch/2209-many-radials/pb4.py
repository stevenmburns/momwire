"""momwire#2209 (a): the crossing-node separation floor (PLAN.md A1-A3).

A1  bs2, `test_g524_8_two_node_eps1_collapse`'s solve with the separation
    as a parameter: two `crossing_deck(1)` pairs d apart at eps~ = 1, the 2x2
    port Z against the free-space two-wire truth (each pair ONE polyline),
    spellings A and B.
A2  razor2p on the same decks: the Z matrix against razor's own free-space
    fill of the same wires, the port Z against razor's one-polyline truth, and
    the node term's size at eps~ = 1.
A1sg the same as A1 through SinusoidalGalerkinSolver (sg) on both sides,
    reported (not a registered gate: sg was not in the plan's floor rule).
A3  soil A, reference-free: razor2p reciprocity decay with asymmetric ports,
    and the bs2-vs-razor2p 2-port Z gap per doubling, m = 1, 2, 4.

    python pb4.py --part a1|a2|a3 --out F.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests"))

import momwire  # noqa: E402
from momwire.bspline import BSplineSolver  # noqa: E402
from momwire.razor import RazorSolver  # noqa: E402
from test_crossing_serve_524 import _COLLAPSE_N_QP, _GRADES, A_WIRE, WL7  # noqa: E402
from test_razor_multi_node_1149 import node_term, two  # noqa: E402

import engines  # noqa: E402

A1_RUNGS = (8.0, 2.0, 1.0, 0.75, 0.5, 0.35, 0.25, 0.15, 0.10)
A3_RUNGS = (1.0, 0.5, 0.35, 0.25)


def pair_decks(d, spelling):
    """(crossing kwargs, truth kwargs) — test_g524_8's construction."""
    g = _GRADES[1]
    below = np.array([(0.0, 0.0, z) for z in g["below"][0] + [0.0]])
    above = np.array([(0.0, 0.0, z) for z in [0.0] + g["above"][0]])
    nb, na = list(g["below"][1]), list(g["above"][1])
    shift = np.array([d, 0.0, 0.0])
    feed, top = 4.3333333333, 10.0
    line = np.vstack([below, above[1:]])
    if spelling == "A":
        rod2, mono2, nb2, na2 = below + shift, above + shift, nb, na
        j2, f2 = [(2, "end"), (3, "start")], feed
        truth2, n2, tf2 = line + shift, nb + na, 2.0 + feed
    else:
        rod2, mono2 = below[::-1] + shift, above[::-1] + shift
        nb2, na2 = nb[::-1], na[::-1]
        j2, f2 = [(2, "start"), (3, "end")], top - feed
        truth2, n2, tf2 = line[::-1] + shift, (nb + na)[::-1], top - feed
    common = dict(wavelength=WL7, wire_radius=A_WIRE, n_qp_pair=_COLLAPSE_N_QP)
    cross = dict(
        wires=[below, above, rod2, mono2],
        n_per_edge_per_wire=[nb, na, nb2, na2],
        junctions=[[(0, "end"), (1, "start")], j2],
        feeds=[(1, feed, 1 + 0j), (3, f2, 1 + 0j)],
        ground_z=0.0,
        ground_eps=(1.0, 0.0),
        ground_model="sommerfeld",
        **common,
    )
    truth = dict(
        wires=[line, truth2],
        n_per_edge_per_wire=[nb + na, n2],
        feeds=[(0, 2.0 + feed, 1 + 0j), (1, tf2, 1 + 0j)],
        **common,
    )
    return cross, truth


def zport(solver):
    return np.linalg.inv(np.asarray(solver.compute_port_solution().y, dtype=complex))


def enc(z):
    return [[repr(complex(v)) for v in row] for row in np.atleast_2d(z)]


def razor_kw(d):
    out = {k: v for k, v in d.items() if k not in ("junctions", "n_qp_pair")}
    out["nec5_quadrature"] = True
    return out


def a1(rows, basis="bs2"):
    from momwire.sinusoidal_galerkin import SinusoidalGalerkinSolver

    def make(kw):
        if basis == "bs2":
            return BSplineSolver(**kw)
        return SinusoidalGalerkinSolver(
            **{k: v for k, v in kw.items() if k != "n_qp_pair"}
        )

    for d in A1_RUNGS:
        for sp in ("A", "B"):
            cross, truth = pair_decks(d, sp)
            t0 = time.time()
            try:
                with engines.floor(min(d, 1.0)):
                    z = zport(make(cross))
            except ValueError as e:
                rows.append(dict(part="a1", basis=basis, d=d, spelling=sp, why=str(e)))
                print(f"A1 {basis} d={d:<5g} {sp} refused: {str(e)[:120]}", flush=True)
                continue
            zt = zport(make(truth))
            dz = np.abs(z - zt)
            r = dict(
                part="a1",
                basis=basis,
                d=d,
                spelling=sp,
                worst=float(dz.max()),
                dz11=float(dz[0, 0]),
                dz22=float(dz[1, 1]),
                dz12=float(dz[0, 1]),
                z=enc(z),
                z_truth=enc(zt),
                secs=time.time() - t0,
            )
            rows.append(r)
            print(
                f"A1 {basis} d={d:<5g} {sp} worst={r['worst']:.4e} dZ11={r['dz11']:.3e} "
                f"dZ22={r['dz22']:.3e} dZ12={r['dz12']:.3e} "
                f"Z12={z[0, 1]:.5f} ({r['secs']:.1f}s)",
                flush=True,
            )


def a2(rows):
    for d in A1_RUNGS:
        for sp in ("A", "B"):
            cross, truth = pair_decks(d, sp)
            with engines.floor(min(d, 1.0)):
                s1 = RazorSolver(**razor_kw(cross))
                sf = RazorSolver(
                    **{
                        k: v
                        for k, v in razor_kw(cross).items()
                        if k not in ("ground_z", "ground_eps", "ground_model")
                    }
                )
                g1, gf = s1._build_geometry(), sf._build_geometry()
                assert s1._crossing
                Z1, Zf = s1._assemble_Z(g1, s1.k), sf._assemble_Z(gf, sf.k)
                rel = float(np.max(np.abs(Z1 - Zf)) / np.max(np.abs(Zf)))
                _g, tents, q = node_term(s1)
                z = zport(RazorSolver(**razor_kw(cross)))
            zt = zport(RazorSolver(**razor_kw(truth)))
            dz = np.abs(z - zt)
            r = dict(
                part="a2",
                basis="razor2p",
                d=d,
                spelling=sp,
                zmat_rel=rel,
                n_tents=len(tents),
                node_term_max=float(np.max(np.abs(q))),
                worst=float(dz.max()),
                dz12=float(dz[0, 1]),
                z=enc(z),
                z_truth=enc(zt),
            )
            rows.append(r)
            print(
                f"A2 razor2p d={d:<5g} {sp} Zmat rel={rel:.2e} node_term|max|="
                f"{r['node_term_max']:.2e} ({len(tents)} tents) | port worst="
                f"{r['worst']:.4e} dZ12={r['dz12']:.3e}",
                flush=True,
            )


def a3(rows):
    from test_razor_multi_node_1149 import razor

    for d in A3_RUNGS:
        nonrec, gaps = [], []
        for m in (1, 2, 4):
            t0 = time.time()
            with engines.floor(min(d, 1.0)):
                Yr = np.asarray(razor(two(m, d)).compute_y_matrix())
                Yb = np.asarray(BSplineSolver(**two(m, d)).compute_y_matrix())
            nonrec.append(float(abs(Yr[0, 1] - Yr[1, 0]) / abs(Yr[0, 1])))
            gaps.append(np.abs(np.linalg.inv(Yr) - np.linalg.inv(Yb)))
            print(
                f"A3 d={d:<5g} m={m} razor2p nonrec={nonrec[-1]:.3e} "
                f"|Z_razor2p - Z_bs2| = {np.array2string(gaps[-1], precision=4)} "
                f"({time.time() - t0:.1f}s)",
                flush=True,
            )
        rec_ratios = [a / b for a, b in zip(nonrec, nonrec[1:])]
        gap_ratios = {
            f"{i}{j}": [float(b[i, j] / a[i, j]) for a, b in zip(gaps, gaps[1:])]
            for i, j in ((0, 0), (1, 1), (0, 1))
        }
        ok_rec = all(x >= 3.0 for x in rec_ratios)
        ok_gap = all(x <= 0.65 for v in gap_ratios.values() for x in v)
        rows.append(
            dict(
                part="a3",
                d=d,
                razor2p_nonrec=nonrec,
                rec_ratios=rec_ratios,
                gaps=[g.tolist() for g in gaps],
                gap_ratios=gap_ratios,
                ok_rec=ok_rec,
                ok_gap=ok_gap,
            )
        )
        print(
            f"A3 d={d:<5g} razor2p reciprocity ratios {np.round(rec_ratios, 2)} "
            f"({'HIT' if ok_rec else 'MISS'}); bs2-razor2p gap ratios "
            f"{ {k: np.round(v, 3).tolist() for k, v in gap_ratios.items()} } "
            f"({'HIT' if ok_gap else 'MISS'})",
            flush=True,
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=("a1", "a1sg", "a2", "a3"))
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    warnings.simplefilter("ignore")
    meta = dict(momwire_file=momwire.__file__)
    print(meta, flush=True)
    rows = []
    if args.part == "a1sg":
        a1(rows, basis="sg")
    else:
        {"a1": a1, "a2": a2, "a3": a3}[args.part](rows)
    args.out.write_text(json.dumps(dict(meta=meta, rows=rows), indent=1))
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
