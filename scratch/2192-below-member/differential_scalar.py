"""The same differential (differential.py) on the knob that is STRONG: the
one-scalar spelling, in which `a_below` is the radius of every below term in
the crossing fill — the node member's line tests included, which is where
the rule actually bites (a line test beside the node sees the node's charge
at rho ~ a). Candidates: a_below = the stub's radius ("node") or the
radials' ("far"); plus the continuous sweep and its argmin per ratio.

    python differential_scalar.py --out F.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import engines
from differential import CONFIGS, RATIOS, pair


def measure(soil, a_s, freq, ratio):
    spread, control = pair(soil, a_s, freq, ratio)
    a_r = a_s / ratio
    z5_s, z5_c = engines.z_nec5(spread), engines.z_nec5(control)
    gap = engines.z_momwire(control) - z5_c
    z_prod = engines.z_momwire(spread)
    z_node = engines.z_momwire(spread, a_below=a_s, scalar=True)
    z_far = engines.z_momwire(spread, a_below=a_r, scalar=True)
    out = dict(soil=soil, a_s=a_s, freq=freq, ratio=ratio, S=abs(z_node - z_far))
    for name, z in (("prod", z_prod), ("node", z_node), ("far", z_far)):
        out[f"z_{name}"] = repr(z)
        out[f"E_{name}"] = abs((z - z5_s) - gap)
    out["SE"] = out["S"] / out["E_prod"]
    out["gap_control"] = abs(gap)
    out["nec5_response"] = abs(z5_s - z5_c)
    return out


def sweep(soil, a_s, freq, ratio, lo=1 / 32, hi=8.0, n=33):
    spread, control = pair(soil, a_s, freq, ratio)
    z5_s = engines.z_nec5(spread)
    gap = engines.z_momwire(control) - engines.z_nec5(control)
    xs = np.geomspace(a_s * lo, a_s * hi, n)
    es = [
        abs((engines.z_momwire(spread, a_below=float(x), scalar=True) - z5_s) - gap)
        for x in xs
    ]
    i = int(np.argmin(es))
    return dict(
        soil=soil,
        a_s=a_s,
        freq=freq,
        ratio=ratio,
        xs_over_a_s=[float(x / a_s) for x in xs],
        es=[float(e) for e in es],
        argmin_over_a_s=float(xs[i] / a_s),
        E_min=float(es[i]),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--no-sweep", action="store_true")
    ap.add_argument("--no-ladder", action="store_true")
    args = ap.parse_args()
    rows = []
    print(
        "== one-scalar differential: a_below = node member vs far radials ==",
        flush=True,
    )
    for soil, a_s, freq in [] if args.no_ladder else CONFIGS:
        for ratio in RATIOS:
            m = measure(soil, a_s, freq, ratio)
            rows.append(dict(part="ladder", **m))
            v = "node" if m["E_node"] < m["E_far"] else "far"
            print(
                f"soil={soil:<4s} a_s={a_s:<5g} f={freq:<4g} a_r=a_s/{ratio:<2d} "
                f"S={m['S']:.3f} gap_ctrl={m['gap_control']:.3f} nec5_resp={m['nec5_response']:.3f}"
                f" | E_prod={m['E_prod']:.4f} E_node={m['E_node']:.4f} E_far={m['E_far']:.3f}"
                f" S/E_prod={m['SE']:.1f} -> {v}",
                flush=True,
            )
    if not args.no_sweep:
        print("== |E| swept over the one scalar a_below ==", flush=True)
        for soil, a_s, freq in CONFIGS:
            for ratio in RATIOS:
                s = sweep(soil, a_s, freq, ratio)
                rows.append(dict(part="sweep", **s))
                print(
                    f"soil={soil:<4s} a_s={a_s:<5g} f={freq:<4g} a_r=a_s/{ratio:<2d} "
                    f"argmin a_below = {s['argmin_over_a_s']:.4f} a_s (|E|={s['E_min']:.4f})",
                    flush=True,
                )
    args.out.write_text(json.dumps(dict(rows=rows), indent=1))
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
