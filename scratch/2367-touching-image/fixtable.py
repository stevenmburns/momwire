"""momwire#2367: per deck, the error against the graded reference today
(touching image pairs left out, base 128) and with them graded, at base 128
and at the new base 8; and how far base 8 sits from base 128, both graded.

    python fixtable.py DIR > fix.md
"""

from __future__ import annotations

import sys

import numpy as np

from analyze import load, ref_of


def main():
    rows = load(sys.argv[1:])
    print(
        "| deck | err today (ohm) | err graded @128 | err graded @8 | max\\|b8 - b128\\| / max\\|Z\\| (graded) |"
    )
    print("|---|---|---|---|---|")
    worst = (0.0, "")
    for deck in sorted(rows):
        d = rows[deck]
        rb = ref_of(d, "buried")
        if rb is None or "b8@buried" not in d:
            continue
        R = d[rb][0]
        mx = float(np.max(np.abs(R)))
        e = {
            k: float(np.max(np.abs(d[k][0] - R)))
            for k in ("today@off", "today@buried", "b8@buried")
        }
        mv = float(np.max(np.abs(d["b8@buried"][0] - d["today@buried"][0]))) / mx
        worst = max(worst, (mv, deck))
        print(
            f"| {deck} | {e['today@off']:.2e} | {e['today@buried']:.2e} | {e['b8@buried']:.2e} | {mv:.1e} |"
        )
    print(
        f"\nworst base-8 move from base 128 (both graded): {worst[0]:.1e} of max|Z| ({worst[1]})"
    )


if __name__ == "__main__":
    main()
