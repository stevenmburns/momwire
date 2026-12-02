"""momwire#2209 (b), the momwire half of B1 (PLAN.md): #1140's differential on
`a_above`, with several crossing nodes. Runs on Haswell; `combine.py` joins
it with `nec5_table.py`'s numbers on each deck's sha256.

Per deck (P2 on, the node floor untouched: every B deck's nodes stand >= 1.15 m
apart):
  bs2      z_prod (P2's rule), z_node (P3 a_above = a_n), z_far (P3 a_above =
           the mast's radius); asserts z_prod == z_node and that the
           two-radius fill ran.
  razor2p  z (razor has no node-radius knob: its cross blocks are partitioned
           by source radius; its differential residual is reported as is).
The sweep: bs2 z over a_above in geomspace(a_n/8, 8 a_n, 13) plus a_n and
the mast's radius, on n=4, poor soil.

    python differential.py --out F.json [--sweep-only]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

import momwire

import engines
import specs


def solve(text, basis, **kw):
    engines.COUNT["two_radius_blocks"] = 0
    z = engines.z_momwire(text, basis=basis, members=True, **kw)
    return z, engines.COUNT["two_radius_blocks"]


def ladder(rows, fam):
    make, tag, ns, soils, fars, refines = fam
    for n in ns:
        for soil in soils:
            for m in refines:
                t0 = time.time()
                ctrl = make(n, soil, specs.A_N, m)
                zc, kc = solve(ctrl, "bs2")
                zc_r, _ = solve(ctrl, "razor2p")
                assert kc > 0, "control did not take the two-radius fill"
                rows.append(
                    dict(
                        part="ladder",
                        name=f"{tag} n={n} soil={soil} far=control m={m}",
                        sha=specs.sha(ctrl),
                        bs2=repr(zc),
                        razor2p=repr(zc_r),
                        two_radius_calls=kc,
                    )
                )
                for key, a in fars.items():
                    sp = make(n, soil, a, m)
                    zp, kp = solve(sp, "bs2")
                    zn, _ = solve(sp, "bs2", a_above=specs.A_N)
                    zf, _ = solve(sp, "bs2", a_above=a)
                    zr, _ = solve(sp, "razor2p")
                    assert kp > 0, "spread did not take the two-radius fill"
                    assert zp == zn, (zp, zn)
                    rows.append(
                        dict(
                            part="ladder",
                            name=f"{tag} n={n} soil={soil} far={key} m={m}",
                            sha=specs.sha(sp),
                            bs2=repr(zp),
                            bs2_node=repr(zn),
                            bs2_far=repr(zf),
                            razor2p=repr(zr),
                            two_radius_calls=kp,
                        )
                    )
                    print(
                        f"n={n} soil={soil:<4s} far={key:<4s} m={m} bs2 node "
                        f"{zn:.4f} far {zf:.4f} S={abs(zn - zf):.4f} | control "
                        f"{zc:.4f} | razor2p {zr:.4f} ctrl {zc_r:.4f} "
                        f"({time.time() - t0:.0f}s)",
                        flush=True,
                    )


def sweep(rows, fam):
    make, tag, _ns, _soils, fars, _refines = fam
    sweep_far = specs.SWEEP_FAR if tag == "B" else fars
    for key, a in sweep_far.items():
        sp = make(4, "poor", a, 1)
        xs = sorted(
            set(np.geomspace(specs.A_N / 8, specs.A_N * 8, 13).tolist())
            | {specs.A_N, a}
        )
        zs = []
        for x in xs:
            z, _ = solve(sp, "bs2", a_above=float(x))
            zs.append(repr(z))
        rows.append(
            dict(
                part="sweep",
                name=f"{tag} n=4 soil=poor far={key} m=1",
                sha=specs.sha(sp),
                a_far=a,
                xs=xs,
                bs2=zs,
            )
        )
        print(f"sweep far={key} done ({len(xs)} points)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sweep-only", action="store_true")
    ap.add_argument("--family", choices=("B", "R"), default="B")
    args = ap.parse_args()
    meta = dict(momwire_file=momwire.__file__)
    print(meta, flush=True)
    rows = []
    fam = (
        (specs.b_deck, "B", specs.B_NS, specs.B_SOILS, specs.B_FAR, specs.B_REFINE)
        if args.family == "B"
        else (specs.r_deck, "R", specs.R_NS, specs.R_SOILS, specs.R_FAR, specs.R_REFINE)
    )
    if not args.sweep_only:
        ladder(rows, fam)
    sweep(rows, fam)
    args.out.write_text(json.dumps(dict(meta=meta, rows=rows), indent=1))
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
