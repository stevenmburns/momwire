"""Tables for the README from the probes' JSON and the witnesses' printouts.

python analyse.py OUTDIR ORACLEDIR q1|q2 [y|faults]
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

from common import input_z, parallel_rlc, port_z, richardson, series_rlc, tl_y

F = 14e6
EVEN = (12, 24, 48, 96, 192, 384, 768)
ODD = (9, 27, 81, 243, 729)
LOADS = {
    "short": 1e-9,
    "R50": series_rlc(F, r=50.0),
    "L2u": series_rlc(F, l=2e-6),
    "trap": parallel_rlc(F, l=1e-6, c=5.7438e-11),
}
NETS = {
    "TL": tl_y(300.0, 3.0, F),
    "NT": np.array([[-0.004j, 0.002j], [0.002j, -0.004j]]),
}
EVEN_SP = ("one_off", "one_on", "split", "hyb", "bs1", "razor2p")
ODD_SP = ("odd_off", "odd_on", "sin")
# Estimates of the limit: independent C0 bases, and both bs2 C0 spellings.
LIMIT_FROM = {
    "split": 2.0,
    "bs1": 2.0,
    "razor2p": 2.0,
    "odd_on": 3.0,
    "sin": 3.0,
}


def _y(d, sp, m):
    re, im = d[sp][str(m)][0]
    y = np.array(re) + 1j * np.array(im)
    if sp == "hyb":
        # hyb's feed is a node gap, which drives against +y where its point
        # gaps drive along it: flip the feed's row and column so every
        # spelling's Y is in the one wire's orientation (Z is unchanged).
        s = np.ones(y.shape[0])
        s[0] = -1.0
        y = y * np.outer(s, s)
    return y


def zs_for(d, case, kind):
    out = {}
    for sp in (*EVEN_SP, *ODD_SP):
        for m in EVEN if sp in EVEN_SP else ODD:
            y = _y(d, sp, m)
            if case == "q1":
                z = port_z(y, 0, loads=[(1, LOADS[kind])])
            else:
                z = port_z(y, 0, networks=[((1, 2), NETS[kind])])
            out.setdefault(sp, {})[m] = z
    return out


def witness(ordir, prefix, kind, ladder):
    out = {}
    for m in ladder:
        p = Path(ordir) / f"{prefix}_{kind}_{m}.out"
        if p.exists():
            rows = input_z(p.read_text(errors="replace"))
            if rows:
                out[m] = rows[0][2]
    return out


def limit(zs, part=lambda z: z.real):
    ests = {}
    for sp, ratio in LIMIT_FROM.items():
        ladder = EVEN if ratio == 2.0 else ODD
        r = richardson([part(zs[sp][m]) for m in ladder], ratio)
        if r is not None:
            ests[sp] = r
    vals = [v[0] for v in ests.values()]
    centre = float(np.median(vals))
    spread = max(abs(v - centre) for v in vals)
    return centre, spread, ests


def order_of(errs, ratio):
    """Observed order from the last two error ratios (signed errors)."""
    e = [abs(x) for x in errs]
    if len(e) < 2 or e[-1] == 0 or e[-2] == 0:
        return float("nan")
    return math.log(e[-2] / e[-1]) / math.log(ratio)


def table(zs, wit5, wit42, lim):
    rows = []
    rows.append("| M | " + " | ".join(EVEN_SP) + " | NEC-5 |")
    rows.append("|---" * (len(EVEN_SP) + 2) + "|")
    for m in EVEN:
        cells = [f"{zs[sp][m].real:.4f}" for sp in EVEN_SP]
        w = wit5.get(m)
        cells.append(f"{w.real:.4f}" if w is not None else "—")
        rows.append(f"| {m} | " + " | ".join(cells) + " |")
    rows.append("")
    rows.append("| M | " + " | ".join(ODD_SP) + " | NEC-4.2 |")
    rows.append("|---" * (len(ODD_SP) + 2) + "|")
    for m in ODD:
        cells = [f"{zs[sp][m].real:.4f}" for sp in ODD_SP]
        w = wit42.get(m)
        cells.append(f"{w.real:.4f}" if w is not None else "—")
        rows.append(f"| {m} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def err_table(zs, wit5, wit42, lim):
    rows = ["| spelling | error at the 2nd-finest | error at the finest | order |"]
    rows.append("|---|---|---|---|")
    series = [(sp, EVEN, 2.0, zs[sp]) for sp in EVEN_SP]
    series += [(sp, ODD, 3.0, zs[sp]) for sp in ODD_SP]
    series += [("NEC-5", EVEN, 2.0, wit5), ("NEC-4.2", ODD, 3.0, wit42)]
    for sp, ladder, ratio, z in series:
        ms = [m for m in ladder if m in z]
        if len(ms) < 2:
            continue
        errs = [(z[m].real - lim) / lim for m in ms]
        rows.append(
            f"| {sp} | {errs[-2]:+.1e} (M={ms[-2]}) | {errs[-1]:+.1e} (M={ms[-1]}) "
            f"| {order_of(errs, ratio):.2f} |"
        )
    return "\n".join(rows)


def main(argv):
    outdir, ordir, case = argv[1], argv[2], argv[3]
    d = json.loads((Path(outdir) / f"{case}.json").read_text())
    if argv[4:] == ["faults"]:
        fault_table(d, case)
        return
    if argv[4:] == ["y"]:
        re_, im_ = (lambda v: v.real), (lambda v: v.imag)
        entries = [
            ((0, 0), re_, "R11, the feed"),
            ((0, 0), im_, "X11, the feed"),
            ((1, 1), re_, "R22, the load port"),
            ((1, 1), im_, "X22, the load port"),
            ((0, 1), re_, "Re Z12"),
            ((0, 1), im_, "Im Z12"),
        ]
        if case == "q2":
            entries += [((1, 2), re_, "Re Z23"), ((1, 2), im_, "Im Z23")]
        y_report(d, entries)
        return
    kinds = LOADS if case == "q1" else NETS
    for kind in kinds:
        zs = zs_for(d, case, kind)
        wit5 = witness(ordir, "n5", kind, EVEN)
        wit42 = witness(ordir, "n42", kind, ODD)
        centre, spread, ests = limit(zs)
        xc, xs, xests = limit(zs, part=lambda z: z.imag)
        print(f"\n### {case} {kind}: Z_L = {LOADS.get(kind, '')}\n")
        print(
            f"R limit {centre:.5f} ± {spread:.5f}; estimates "
            + ", ".join(f"{k} {v[0]:.5f} (p={v[1]:.2f})" for k, v in ests.items())
        )
        print(
            f"X limit {xc:.4f} ± {xs:.4f}; estimates "
            + ", ".join(f"{k} {v[0]:.4f} (p={v[1]:.2f})" for k, v in xests.items())
        )
        print()
        print(table(zs, wit5, wit42, centre))
        print()
        print(err_table(zs, wit5, wit42, centre))
        on_split = max(
            abs(zs["one_on"][m] - zs["split"][m]) / abs(zs["split"][m]) for m in EVEN
        )
        print(f"\none_on vs split, max |dZ|/|Z| over the ladder: {on_split:.1e}")
        fin = EVEN[-1]
        print(
            f"finest Z: split {zs['split'][fin]:.5f}, one_off {zs['one_off'][fin]:.5f}, "
            f"hyb {zs['hyb'][fin]:.5f}"
        )


def y_report(d, entries):
    """For each open-circuit impedance entry (i, j) of Z = Y^-1 and part:
    the limit across the C0 estimates, then each spelling's error and order.
    A gap's walk (its capacitance, which no gap-fed method converges) sits
    in the imaginary part of its own diagonal entry; the rest converge."""
    for (i, j), part, label in entries:
        zs = {}
        for sp in (*EVEN_SP, *ODD_SP):
            for m in EVEN if sp in EVEN_SP else ODD:
                v = np.linalg.inv(_y(d, sp, m))[i, j]
                zs.setdefault(sp, {})[m] = complex(part(v), 0.0)
        centre, spread, ests = limit(zs)
        print(
            f"\n**{label}** limit {centre:.5f} ohm ± {spread:.5f}; "
            + ", ".join(f"{k} {v[0]:.5f} (p={v[1]:.2f})" for k, v in ests.items())
        )
        print()
        print(err_table(zs, {}, {}, centre))


def fault_table(d, case):
    """The C1 fault at each kind of site, at one mesh: the feed's alone is
    one_off - hyb (both C1 at the other ports), the other ports' alone is
    hyb - split (both C0 at the feed). Relative to |Z_split| in brackets."""
    kinds = LOADS if case == "q1" else NETS
    print("| case | M | feed fault: one_off − hyb | port fault: hyb − split |")
    print("|---|---|---|---|")
    for kind in kinds:
        zs = zs_for(d, case, kind)
        for m in (12, 48, 192, 768):
            sp = zs["split"][m]
            f_feed = zs["one_off"][m] - zs["hyb"][m]
            f_port = zs["hyb"][m] - sp
            print(
                f"| {kind} | {m} | {f_feed.real:+.4f}{f_feed.imag:+.4f}j "
                f"({abs(f_feed) / abs(sp):.1e}) | {f_port.real:+.4f}{f_port.imag:+.4f}j "
                f"({abs(f_port) / abs(sp):.1e}) |"
            )


if __name__ == "__main__":
    main(sys.argv)
