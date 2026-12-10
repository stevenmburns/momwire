"""Per-rung detail of one or more cells: A1 worst / ref, recip ratios, gap max.

python detail.py out/c_0.001_0.05_7.json ...
"""

from __future__ import annotations

import json
import sys


def main():
    for p in sys.argv[1:]:
        j = json.loads(open(p).read())
        c = j["cell"]
        refs = {
            r["basis"]: {sp: r["a1"][sp].get("worst") for sp in ("A", "B")}
            for r in j["rows"]
            if r["part"] == "ref"
        }
        print(
            f"== a={c['a'] * 1e3:g} mm Delta={c['delta']:g} f={c['f']:g}  refs {refs}"
        )
        for r in j["rows"]:
            if r["part"] != "rung" or "a3" not in r:
                continue
            a3 = r["a3"]

            def a1(b, r=r, refs=refs):
                x = r[f"a1_{b}"]
                if "worst" not in x["A"] or "worst" not in x["B"]:
                    return "ERR " + str(x)[:60]
                w = max(x["A"]["worst"], x["B"]["worst"])
                ref = max(refs[b]["A"], refs[b]["B"])
                return f"{w:.3e}({w / ref:5.2f}x)"

            def gmax(g):
                if g is None:
                    return "  -  "
                return f"{max(max(v) for v in g.values()):.3f}"

            print(
                f"d={r['d']:<10.5g} {'REF' if r.get('unpatched') else 'srv'} "
                f"A1bs2 {a1('bs2')} A1sg {a1('sg')} "
                f"nonrec {[f'{x:.2e}' for x in a3['nonrec']]} rec {[round(x, 2) for x in a3['rec_ratios']]} "
                f"gap bs2 {gmax(a3['gap_bs2'])} sg {gmax(a3['gap_sg'])} {a3['errors'] or ''}"
            )


if __name__ == "__main__":
    main()
