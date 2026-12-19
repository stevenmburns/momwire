"""momwire#2314: the O-pair / O-radial verdicts per engine (PLAN.md bars).

python otable.py out/op_*.json out/or_*.json
"""

from __future__ import annotations

import json
import sys

BAR = {"razor2p": 1.6e-4, "bs2": 7e-3, "sg": 7e-3}


def main():
    for p in sys.argv[1:]:
        rows = json.loads(open(p).read())
        if not rows:
            continue
        r0 = rows[0]
        anchor = next((r for r in rows if r["d"] == 0.5), None)
        print(f"== {p}  a={r0['a'] * 1e3:g} mm Delta={r0['delta']:g} f={r0['f']:g}")
        for r in rows:
            cols = []
            for b in ("razor2p", "bs2", "sg"):
                x = r.get(b, {})
                rel = x.get("rel")
                if rel is None:
                    cols.append(f"{b} ERR {str(x.get('err'))[:40]}")
                    continue
                bar = max(BAR[b], 1.5 * anchor[b]["rel"]) if anchor else BAR[b]
                ok = rel <= bar
                cols.append(f"{b} {rel:7.2e} {'ok' if ok else 'MISS'}")
            served = "REF" if r.get("razor2p", {}).get("unpatched") else "srv"
            print(
                f"  d={r['d']:<9.5g} d/a={r['d'] / r0['a']:7.3g} {served} | "
                + " | ".join(cols)
            )


if __name__ == "__main__":
    main()
