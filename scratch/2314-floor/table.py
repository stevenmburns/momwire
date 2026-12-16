"""momwire#2314: per cell and gate, the boundary d* (PLAN.md's rule).

python table.py out/   -> prints the tables, writes out/boundary.json
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

PB4S = 1.1
GAP_BAR, GAP_REPORT, REC_BAR = 0.65, 0.55, 3.0
GATES = ("a1_bs2", "a1_sg", "gap_bs2", "gap_sg", "recip")


def holds(row, gate, refs, bar_gap=GAP_BAR):
    if gate in ("a1_bs2", "a1_sg"):
        basis = gate[3:]
        r = row[gate]
        return all(
            "worst" in r[sp] and r[sp]["worst"] <= PB4S * refs[basis][sp]
            for sp in ("A", "B")
        )
    a3 = row["a3"]
    if gate == "recip":
        rr = a3["rec_ratios"]
        return len(rr) == 4 and rr[-1] >= REC_BAR
    g = a3[gate]
    return g is not None and all(x <= bar_gap for v in g.values() for x in v)


def boundary(rows, gate, refs, **kw):
    run = sorted((r for r in rows if "a3" in r), key=lambda r: -r["d"])
    if not run:
        return None, "no rung"
    ok = [holds(r, gate, refs, **kw) for r in run]
    if not ok[0]:
        return None, "fails at 1 m"
    dstar = run[0]["d"]
    for r, h in zip(run, ok):
        if not h:
            return dstar, "failed below"
        dstar = r["d"]
    return dstar, "held to the last rung (d > 2a)"


def main():
    out = Path(sys.argv[1])
    prefix = sys.argv[2] if len(sys.argv) > 2 else "c"
    cells = []
    for p in sorted(out.glob(f"{prefix}_*.json")):
        j = json.loads(p.read_text())
        c = j["cell"]
        refs = {
            r["basis"]: {sp: r["a1"][sp].get("worst", math.inf) for sp in ("A", "B")}
            for r in j["rows"]
            if r["part"] == "ref"
        }
        rows = [r for r in j["rows"] if r["part"] == "rung"]
        res = {}
        for g in GATES:
            d, why = boundary(rows, g, refs)
            res[g] = dict(d=d, why=why)
        for g in ("gap_bs2", "gap_sg"):
            d, why = boundary(rows, g, refs, bar_gap=GAP_REPORT)
            res[g + "_055"] = dict(d=d, why=why)
        served_old = [r["d"] for r in rows if "a3" in r and not r.get("unpatched")]
        cells.append(dict(cell=c, boundary=res, old_served_min=min(served_old)))
    hdr = "a(mm)  Delta  f  | " + " | ".join(f"{g:>9s}" for g in GATES)
    print(hdr)
    for c in sorted(
        cells, key=lambda c: (c["cell"]["f"], c["cell"]["a"], c["cell"]["delta"])
    ):
        cc = c["cell"]
        cols = []
        for g in GATES:
            b = c["boundary"][g]
            if b["d"] is None:
                cols.append(f"{'FAIL@top':>9s}")
            else:
                mark = "+" if b["why"].startswith("held") else " "
                cols.append(
                    f"{b['d']:>8.4g}{mark}"
                    if prefix == "c"
                    else f"{b['d'] / cc['a']:>7.3g}a{mark}"
                )
        cc = c["cell"]
        print(f"{cc['a'] * 1e3:5g} {cc['delta']:6g} {cc['f']:3g} | " + " | ".join(cols))
    (out / f"boundary_{prefix}.json").write_text(json.dumps(cells, indent=1))


if __name__ == "__main__":
    main()
