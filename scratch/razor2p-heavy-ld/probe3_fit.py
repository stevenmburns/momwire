"""Which (A, B) of the stencil reproduces licensed NEC-5 at the heavy decks?

First the one-parameter family A + B = 1/2 (a row sums to R' h, the exact
integral of a constant current), B from -0.05 to 0.25, scored on the five
heaviest n = 11 decks; then the named weightings on the whole grid."""

from __future__ import annotations

import json
from pathlib import Path

import variants as v
from common import deck, ld3, solve

HERE = Path(__file__).resolve().parent
NEC5 = json.loads((HERE / "nec5.json").read_text())
OURS = json.loads((HERE / "ours.json").read_text())


def score(a: float, b: float, rows: list[dict]) -> tuple[float, float]:
    """(worst, mean) of |dZ|/|Z| in percent against NEC-5 over `rows`."""
    v.patch(a, b)
    gaps = []
    for r in rows:
        z = solve(deck(r["n"], ld3(r["rprime"])))
        n5 = complex(*NEC5[r["name"]])
        gaps.append(abs(z - n5) / abs(n5) * 100)
    return max(gaps), sum(gaps) / len(gaps)


def main() -> None:
    heavy11 = [
        r for r in OURS if r["grid"] == "sweep" and r["n"] == 11 and r["rprime"] >= 1e4
    ]
    print("one-parameter family A + B = 1/2, n = 11, R' >= 1e4 (5 decks)")
    print("| B | A | worst gap | mean gap |")
    print("|---|---|---|---|")
    for b in (-0.05, -0.025, 0.0, 0.025, 0.05, 0.075, 0.1, 0.125, 1 / 6, 0.2, 0.25):
        w, m = score(0.5 - b, b, heavy11)
        print(f"| {b:.4f} | {0.5 - b:.4f} | {w:.2f} % | {m:.2f} % |")
    sweep = [r for r in OURS if r["grid"] == "sweep"]
    print("\nnamed weightings, whole sweep grid (48 decks): worst and mean gap")
    for name, a, b in (
        ("razor blade (shipped)", 3 / 8, 1 / 8),
        ("Galerkin Gram", 1 / 3, 1 / 6),
        ("nodal lumped", 1 / 2, 0.0),
    ):
        w, m = score(a, b, sweep)
        print(f"- {name} A={a:.4f} B={b:.4f}: worst {w:.2f} %, mean {m:.2f} %")


if __name__ == "__main__":
    main()
