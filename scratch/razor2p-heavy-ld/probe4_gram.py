"""The Galerkin-Gram weighting (A, B) = (1/3, 1/6) against licensed NEC-5:
the whole 80-deck grid, the copper controls, a finer (A, B) scan around it,
and a lone wire.  Scratch seam only (variants.py)."""

from __future__ import annotations

import json
from pathlib import Path

import variants as v
from common import deck, ld3, solve

HERE = Path(__file__).resolve().parent
NEC5 = json.loads((HERE / "nec5.json").read_text())
OURS = json.loads((HERE / "ours.json").read_text())

# Licensed NEC-5 printouts quoted in tests/fixtures/ld_dialect_2416/README.txt
COPPER = {11: 80.043 + 64.127j, 21: 83.181 + 71.687j, 41: 84.840 + 75.185j}
LONE_11 = 3374.4 - 2186.9j


def gaps(rows: list[dict]) -> list[float]:
    out = []
    for r in rows:
        z = solve(deck(r["n"], ld3(r["rprime"])))
        n5 = complex(*NEC5[r["name"]])
        out.append(abs(z - n5) / abs(n5) * 100)
    return out


def main() -> None:
    v.patch(1 / 3, 1 / 6)
    g = gaps(OURS)
    print(
        f"Gram on all {len(g)} decks: worst {max(g):.4f} %, mean {sum(g) / len(g):.4f} %"
    )
    for grid in ("sweep", "collapse"):
        rows = [r for r in OURS if r["grid"] == grid]
        gg = gaps(rows)
        print(f"  {grid}: worst {max(gg):.4f} % over {len(gg)}")
    print("copper controls (LD 5, 5.8e7), Gram vs shipped vs NEC-5:")
    for n, n5 in COPPER.items():
        text = deck(n, "LD 5,1,0,0,5.8e7,0.")
        zg = solve(text)
        v.patch(3 / 8, 1 / 8)
        zs = solve(text)
        v.patch(1 / 3, 1 / 6)
        print(f"  n={n}: NEC-5 {n5:.3f}  Gram {zg:.3f}  shipped {zs:.3f}")
    lone = (
        "CM lone\nCE\nGW 1,11,0.,-.25,0.,0.,.25,0.,.0005\nGE 0,-1\n"
        "LD 3,1,0,0,1.e5,0.,0.\nGN -1\nFR 0,1,0,0,299.7925\nEX 4,1,6,0,1.,0.\nXQ\nEN\n"
    )
    print(f"lone wire n=11 LD 3: NEC-5 {LONE_11}  Gram {solve(lone):.1f}")
    heavy = [
        r for r in OURS if r["grid"] == "sweep" and r["n"] == 11 and r["rprime"] >= 1e4
    ]
    print("fine scan at n=11, R' >= 1e4: worst gap (%) over (A, B)")
    print("| A \\ B | 0.150 | 0.160 | 0.1667 | 0.175 | 0.185 |")
    print("|---|---|---|---|---|---|")
    for a in (0.31, 0.325, 1 / 3, 0.34, 0.355):
        cells = []
        for b in (0.15, 0.16, 1 / 6, 0.175, 0.185):
            v.patch(a, b)
            gg = gaps(heavy)
            cells.append(f"{max(gg):.2f}")
        print(f"| {a:.4f} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
