"""Does the Gram weighting also read an inductive / mixed per-length load the
way licensed NEC-5 does?  LD 2 series R + jwL per metre (decks_rl/), the
shipped stencil against the Gram one, both against NEC-5 (nec5_outs_rl/)."""

from __future__ import annotations

from pathlib import Path

import variants as v
from common import drive_z, solve

HERE = Path(__file__).resolve().parent


def main() -> None:
    print("| deck | card | NEC-5 | shipped | gap | Gram | gap |")
    print("|---|---|---|---|---|---|---|")
    for p in sorted((HERE / "decks_rl").glob("*.nec")):
        text = p.read_text()
        card = next(ln for ln in text.splitlines() if ln.startswith("LD"))
        n5 = drive_z((HERE / "nec5_outs_rl" / f"{p.stem}.out").read_text())
        v.patch(3 / 8, 1 / 8)
        zs = solve(text)
        v.patch(1 / 3, 1 / 6)
        zg = solve(text)
        print(
            f"| {p.stem} | {card} | {n5:.5g} | {zs:.5g} | {abs(zs - n5) / abs(n5) * 100:.3f} % |"
            f" {zg:.5g} | {abs(zg - n5) / abs(n5) * 100:.3f} % |"
        )


if __name__ == "__main__":
    main()
