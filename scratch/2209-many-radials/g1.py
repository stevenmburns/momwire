"""momwire#2209 G1 (PLAN.md Amendment 4): the below/below grazing floor on a
crossing deck. Probe patches, scratch only:

  P4 clamp  the plan's below/below th_min is raised to the floor
            (`bspline._pair_extents_below`), and the grid's domain check
            clips theta to the floor (`SommerfeldGridBelow._refuse_out_of_
            domain`), so a sub-floor pair is served at the floor's angle (the
            C++ projection kernel already clamps theta into the table).
  P5 zero   P4, and every sub-floor pair's projected remainder set to zero
            afterwards: |Z_P4 - Z_P5| bounds what those pairs carry at all.

Counters prove each patch engaged (clamps taken, sub-floor pairs zeroed).

    python g1.py --out g1.json
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import time
import warnings
from contextlib import contextmanager
from pathlib import Path

import numpy as np

import momwire
import specs

COUNT = {"plan_clamps": 0, "domain_clips": 0, "zeroed_pairs": 0}
# --production (Amendment 5): the src rule is landed; "zero" is P5 alone on
# top of production, and no P4 patch is applied.
PRODUCTION = False


@contextmanager
def clamp():
    from momwire import _sommerfeld_below as sb
    from momwire import bspline

    orig_pe = bspline._pair_extents_below
    orig_dom = sb.SommerfeldGridBelow._refuse_out_of_domain

    def pe(x, y, d_b, *a, floor=None, **k):
        r1, th = orig_pe(x, y, d_b, *a, floor=floor, **k)
        if floor is not None and th < floor:
            COUNT["plan_clamps"] += 1
            th = floor
        return r1, th

    def dom(self, R1, theta):
        theta = np.asarray(theta, dtype=float)
        if theta.size and float(np.min(theta)) < self.th_min:
            COUNT["domain_clips"] += 1
            theta = np.maximum(theta, self.th_min)
        return orig_dom(self, R1, theta)

    bspline._pair_extents_below = pe
    sb.SommerfeldGridBelow._refuse_out_of_domain = dom
    try:
        yield
    finally:
        bspline._pair_extents_below = orig_pe
        sb.SommerfeldGridBelow._refuse_out_of_domain = orig_dom


@contextmanager
def zero_sub_floor():
    from momwire import _sommerfeld_below as sb

    orig = sb.remainder_field_proj_below
    floor = math.radians(sb._SOMM_BELOW_TH_MIN_DEG)

    def proj(obs, t_obs, src, t_src, ground_z, k_p, k_m, grid, *a, **k):
        out = orig(obs, t_obs, src, t_src, ground_z, k_p, k_m, grid, *a, **k)
        o, s = np.asarray(obs), np.asarray(src)
        out = np.asarray(out)
        if out.shape == (o.shape[0], s.shape[0]):
            rho = np.hypot(o[:, None, 0] - s[None, :, 0], o[:, None, 1] - s[None, :, 1])
            hh = (ground_z - o[:, 2])[:, None] + (ground_z - s[:, 2])[None, :]
        elif out.shape == (o.shape[0],) and o.shape[0] == s.shape[0]:
            rho = np.hypot(o[:, 0] - s[:, 0], o[:, 1] - s[:, 1])
            hh = (ground_z - o[:, 2]) + (ground_z - s[:, 2])
        else:
            raise AssertionError(f"P5: unread projection shape {out.shape}")
        th = np.arctan2(hh, rho)
        COUNT["min_theta_deg"] = min(
            COUNT.get("min_theta_deg", 90.0), float(np.degrees(th.min()))
        )
        mask = th < floor
        if mask.any():
            out = np.array(out, copy=True)
            out[mask] = 0.0
            COUNT["zeroed_pairs"] += int(mask.sum())
        return out

    sb.remainder_field_proj_below = proj
    try:
        yield
    finally:
        sb.remainder_field_proj_below = orig


def z_of(text, basis, mode):
    from momwire.deck._nec5 import parse_nec5
    from momwire.dropin.nec5 import _serve

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with contextlib.ExitStack() as st:
            if mode == "clamp" or (mode == "zero" and not PRODUCTION):
                st.enter_context(clamp())
            if mode == "zero":
                st.enter_context(zero_sub_floor())
            run = _serve.serve(parse_nec5(text), basis=basis)
    return complex(run.sources[0].impedance)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--family", choices=("G", "H"), default="G")
    ap.add_argument("--production", action="store_true")
    ap.add_argument("--ns", default=None)
    ap.add_argument("--slopes", default=None)
    ap.add_argument("--ms", default="1,2")
    args = ap.parse_args()
    global PRODUCTION
    PRODUCTION = args.production
    meta = dict(momwire_file=momwire.__file__, production=args.production)
    print(meta, flush=True)
    rows = []
    make, ns, slopes = (
        (specs.g_deck, specs.G_NS, specs.G_SLOPES)
        if args.family == "G"
        else (specs.h_deck, specs.H_NS, specs.H_SLOPES)
    )
    if args.ns:
        ns = tuple(int(x) for x in args.ns.split(","))
    if args.slopes:
        slopes = tuple(float(x) for x in args.slopes.split(","))
    modes = (
        (("bs2", "plain"), ("bs2", "zero"), ("razor2p", "plain"), ("razor2p", "zero"))
        if args.production
        else (
            ("bs2", "plain"),
            ("bs2", "clamp"),
            ("bs2", "zero"),
            ("razor2p", "plain"),
        )
    )
    for n in ns:
        for sl in slopes:
            for m in (int(x) for x in args.ms.split(",")):
                text = make(n, sl, m)
                rec = dict(
                    name=f"{args.family} n={n} slope={sl:g} m={m}", sha=specs.sha(text)
                )
                line = f"n={n:<3d} slope={sl:<3g} m={m}"
                for basis, mode in modes:
                    COUNT.clear()
                    COUNT.update(plan_clamps=0, domain_clips=0, zeroed_pairs=0)
                    t0 = time.time()
                    try:
                        z, why = z_of(text, basis, mode), None
                    except Exception as e:  # noqa: BLE001 — a refusal is a recorded outcome
                        z, why = None, f"{type(e).__name__}: {str(e)[:100]}"
                    key = f"{basis}_{mode}"
                    rec[key] = repr(z)
                    rec[key + "_why"] = why
                    rec[key + "_count"] = dict(COUNT)
                    line += (
                        f" | {key} "
                        + (
                            f"{z.real:.3f}{z.imag:+.3f}j"
                            if z is not None
                            else "REFUSED"
                        )
                        + f" {dict(COUNT) if mode != 'plain' else ''}"
                        + f" ({time.time() - t0:.0f}s)"
                    )
                rows.append(rec)
                print(line, flush=True)
                args.out.write_text(json.dumps(dict(meta=meta, rows=rows), indent=1))
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
