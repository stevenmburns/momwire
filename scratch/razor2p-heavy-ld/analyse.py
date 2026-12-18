"""Merge ours.json (razor2p, bs2) and nec5.json (licensed NEC-5) and print
the tables of the README: the R' sweep and the x collapse."""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def z(v: list[float]) -> complex:
    return complex(v[0], v[1])


def fmt(v: complex) -> str:
    return f"{v.real:.5g}{v.imag:+.5g}j"


def gap(a: complex, b: complex) -> float:
    return abs(a - b) / abs(b) * 100


def main() -> None:
    ours = json.loads((HERE / "ours.json").read_text())
    nec5 = json.loads((HERE / "nec5.json").read_text())
    for r in ours:
        r["n5"] = z(nec5[r["name"]])
        r["r2"] = z(r["razor2p"])
        r["b2"] = z(r["bs2"])
        r["gap"] = gap(r["r2"], r["n5"])
        r["regap"] = (r["r2"].real - r["n5"].real) / r["n5"].real * 100
        r["bgap"] = gap(r["b2"], r["n5"])

    print("### sweep: drive Z (ohm), razor2p against licensed NEC-5\n")
    print(
        "| n | R' (ohm/m) | x | NEC-5 | razor2p | gap |dZ|/|Z| | gap in Re | bs2 gap |"
    )
    print("|---|---|---|---|---|---|---|---|")
    for r in ours:
        if r["grid"] != "sweep":
            continue
        print(
            f"| {r['n']} | {r['rprime']:g} | {r['xmeas']:.3g} | {fmt(r['n5'])} |"
            f" {fmt(r['r2'])} | {r['gap']:.2f} % | {r['regap']:+.2f} % |"
            f" {r['bgap']:.2f} % |"
        )

    print("\n### collapse: razor2p vs NEC-5 gap |dZ|/|Z|, by x = R_seg/|Z_self|\n")
    ns = sorted({r["n"] for r in ours})
    print("| x | " + " | ".join(f"n={n} (R')" for n in ns) + " |")
    print("|---|" + "---|" * len(ns))
    for x in sorted({r["x"] for r in ours if r["grid"] == "collapse"}):
        cells = []
        for n in ns:
            r = next(
                q
                for q in ours
                if q["grid"] == "collapse" and q["n"] == n and q["x"] == x
            )
            cells.append(f"{r['gap']:.2f} % ({r['rprime']:.3g})")
        print(f"| {x:g} | " + " | ".join(cells) + " |")

    print("\n### collapse: signed gap in Re (razor2p - NEC-5)/NEC-5\n")
    print("| x | " + " | ".join(f"n={n}" for n in ns) + " |")
    print("|---|" + "---|" * len(ns))
    for x in sorted({r["x"] for r in ours if r["grid"] == "collapse"}):
        cells = []
        for n in ns:
            r = next(
                q
                for q in ours
                if q["grid"] == "collapse" and q["n"] == n and q["x"] == x
            )
            cells.append(f"{r['regap']:+.2f} %")
        print(f"| {x:g} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
