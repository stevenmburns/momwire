"""Tables from ladders_*.jsonl: Z per rung per solver config, plus an Aitken
limit from the last three rungs (each component separately) where the three
are monotone."""

import json
import sys
from collections import defaultdict


def label(r):
    ex = ",".join(f"{k}={v}" for k, v in r["extra"].items())
    lab = r["solver"] + ("" if r["ek"] else " (EK off)")
    return lab + (f" [{ex.replace('n_qp_pair_same_edge', 'qse')}]" if ex else "")


def aitken(x):
    a, b, c = x[-3:]
    d = (c - b) - (b - a)
    if d == 0 or (c - b) * (b - a) <= 0:
        return None
    return c - (c - b) ** 2 / d


rows = []
for f in sys.argv[1:]:
    rows += [json.loads(l) for l in open(f)]
groups = defaultdict(list)
for r in rows:
    groups[(r["geom"], r["a_mm"])].append(r)
for (geom, a), rs in sorted(groups.items()):
    ns = sorted({r["n"] for r in rs})
    hoa = {r["n"]: r["h_over_a"] for r in rs}
    print(f"\n### {geom}, a = {a:g} mm")
    print(
        "| solver | "
        + " | ".join(f"{n} (h/a {hoa[n]:.3g})" for n in ns)
        + " | Aitken limit |"
    )
    print("|---" * (len(ns) + 2) + "|")
    by = defaultdict(dict)
    for r in rs:
        by[label(r)][r["n"]] = r
    for lab in by:
        z = [complex(by[lab][n]["re"], by[lab][n]["im"]) for n in ns]
        cells = []
        for n in ns:
            r = by[lab][n]
            mark = "*" if r["exact_ran"] and r["solver"] in ("bs2", "razor2p") else ""
            cells.append(f"{r['re']:.4f}{r['im']:+.4f}j{mark}")
        lr, li = aitken([w.real for w in z]), aitken([w.imag for w in z])
        lim = "—" if lr is None or li is None else f"{lr:.3f}{li:+.3f}j"
        print(f"| {lab} | " + " | ".join(cells) + f" | {lim} |")
