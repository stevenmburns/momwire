"""momwire#2192: the differential that decides `a_below`, as momwire#1140's
`d_verdict_ladder.py` decided `a_above`.

Two decks differing ONLY in the far radials' radius — every card at and above
the crossing node (the vertical, the stub through the surface, the soil, the
source) byte-identical:

    SPREAD   stub a_s, radials a_s / ratio
    CONTROL  stub a_s, radials a_s * (1 - 1e-9)

The control's radials are a hair off the stub so that it takes the SAME code
path as the spread deck (`below_line_groups` decomposes both; #1140's control
trick, for the same reason: the one-radius and two-radius spellings differ by
more than the quantity measured). For each candidate rule c,

    E(c) = [Z_mw(c, SPREAD) - Z_nec5(SPREAD)] - [Z_mw(CONTROL) - Z_nec5(CONTROL)]

The node gap (momwire's node convention against NEC-5's) cancels for a rule
that holds `a_below` across the pair, and does not for one that lets it follow
the radials. Candidates: `node` (a_below = the stub's radius, the shipped
rule) and `far` (a_below = the radials'). `--sweep` moves a_below
continuously and reports where |E| is least, per ratio: if a_below had any
business depending on the far wires, the argmin would track them.

    NEC5 is ~/bin/nec5-licensed (black box: numbers read off its printout).
    python differential.py [--ladder] [--sweep] --out F.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

import decks
import engines

CONFIGS = [
    # (soil, a_s, freq)
    ("A", 0.02, 14.0),
    ("poor", 0.02, 14.0),
    ("A", 0.04, 14.0),
    ("poor", 0.04, 14.0),
    ("A", 0.04, 7.0),
    ("poor", 0.04, 7.0),
]
RATIOS = (4, 8, 16)


def pair(soil, a_s, freq, ratio, **kw):
    base = dict(a_v=a_s, a_s=a_s, n_stub=1, depth=0.1, soil=soil, freq=freq, **kw)
    spread = decks.deck(a_r=a_s / ratio, **base)
    control = decks.deck(a_r=a_s * (1 - 1e-9), **base)
    return spread, control


def measure(soil, a_s, freq, ratio):
    spread, control = pair(soil, a_s, freq, ratio)
    a_r = a_s / ratio
    z5_s, z5_c = engines.z_nec5(spread), engines.z_nec5(control)
    z_prod = engines.z_momwire(spread)
    z_node = engines.z_momwire(spread, a_below=a_s)
    z_far = engines.z_momwire(spread, a_below=a_r)
    z_ctrl = engines.z_momwire(control)
    gap = z_ctrl - z5_c
    assert z_prod == z_node, (z_prod, z_node)  # production IS the node rule
    s = abs(z_node - z_far)
    e_node = abs((z_node - z5_s) - gap)
    e_far = abs((z_far - z5_s) - gap)
    return dict(
        soil=soil,
        a_s=a_s,
        freq=freq,
        ratio=ratio,
        z_nec5_spread=repr(z5_s),
        z_nec5_control=repr(z5_c),
        z_node=repr(z_node),
        z_far=repr(z_far),
        z_control=repr(z_ctrl),
        S=s,
        D=abs(z_node - z5_s),
        gap_control=abs(gap),
        nec5_response=abs(z5_s - z5_c),
        E_node=e_node,
        E_far=e_far,
        SE=s / e_node if e_node else float("inf"),
        verdict="node" if e_node < e_far else "far",
    )


def sweep(soil, a_s, freq, ratio, lo=1 / 32, hi=2.0, n=21):
    spread, control = pair(soil, a_s, freq, ratio)
    z5_s = engines.z_nec5(spread)
    gap = engines.z_momwire(control) - engines.z_nec5(control)
    xs = np.geomspace(a_s * lo, a_s * hi, n)
    es = [abs((engines.z_momwire(spread, a_below=float(x)) - z5_s) - gap) for x in xs]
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
    ap.add_argument("--ladder", action="store_true")
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    # ~/bin/nec5-licensed is a wrapper script; the engine is the binary it runs
    exe = Path.home() / "antennas/NEC5-downloads/nec5-linux/nec5cl"
    meta = dict(
        nec5_sha256=hashlib.sha256(exe.read_bytes()).hexdigest()
        if exe.exists()
        else None
    )
    rows = []
    if args.ladder:
        print("== differential: node member vs far radials ==", flush=True)
        for soil, a_s, freq in CONFIGS:
            for ratio in RATIOS:
                m = measure(soil, a_s, freq, ratio)
                rows.append(dict(part="ladder", **m))
                print(
                    f"soil={soil:<4s} a_s={a_s:<5g} f={freq:<4g} a_r=a_s/{ratio:<2d} "
                    f"S={m['S']:.4f} D={m['D']:.3f} gap_ctrl={m['gap_control']:.3f} "
                    f"nec5_resp={m['nec5_response']:.3f} | E_node={m['E_node']:.4f} "
                    f"E_far={m['E_far']:.4f} S/E={m['SE']:.1f} -> {m['verdict']}",
                    flush=True,
                )
    if args.sweep:
        print(
            "== |E| swept over a_below; does the argmin track the radials? ==",
            flush=True,
        )
        for soil, a_s, freq in CONFIGS[:2]:
            for ratio in RATIOS:
                s = sweep(soil, a_s, freq, ratio)
                rows.append(dict(part="sweep", **s))
                print(
                    f"soil={soil:<4s} a_s={a_s:<5g} f={freq:<4g} a_r = a_s/{ratio:<2d} "
                    f"argmin a_below = {s['argmin_over_a_s']:.4f} a_s "
                    f"(|E|={s['E_min']:.4f}); |E| at a_s/ratio "
                    f"{s['es'][int(np.argmin(np.abs(np.log(np.array(s['xs_over_a_s']) * ratio))))]:.4f}",
                    flush=True,
                )
    args.out.write_text(json.dumps(dict(meta=meta, rows=rows), indent=1))
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
