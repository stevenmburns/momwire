"""Refinement ladder at fixed R' (1e4 and 1e5 ohm/m), n = 11 .. 321: licensed
NEC-5, razor2p as shipped, and the scratch Gram weighting.  Does the shipped
razor2p's gap close with n, and do the three settle on one limit?"""

from __future__ import annotations

from pathlib import Path

import variants as v
from common import drive_z, solve

HERE = Path(__file__).resolve().parent


def main() -> None:
    for rp in ("10000", "100000"):
        print(f"\nR' = {rp} ohm/m (dl = 0.5/n m; the last rows are past ~3 radii)\n")
        print("| n | NEC-5 | razor2p shipped | gap | Gram | gap |")
        print("|---|---|---|---|---|---|")
        for n in (11, 21, 41, 81, 161, 321):
            p = HERE / "decks_ladder" / f"ladder_{n}_{int(rp):g}.nec"
            if not p.exists():
                p = HERE / "decks_ladder" / f"ladder_{n}_{float(rp):g}.nec"
            text = p.read_text()
            n5 = drive_z((HERE / "nec5_outs_ladder" / f"{p.stem}.out").read_text())
            v.patch(3 / 8, 1 / 8)
            zs = solve(text)
            v.patch(1 / 3, 1 / 6)
            zg = solve(text)
            print(
                f"| {n} | {n5:.5g} | {zs:.5g} | {abs(zs - n5) / abs(n5) * 100:.3f} % |"
                f" {zg:.5g} | {abs(zg - n5) / abs(n5) * 100:.3f} % |"
            )


if __name__ == "__main__":
    main()
