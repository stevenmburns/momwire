"""The localisation probe's table (N = 4): Z with one part of the deck refined
at a time, (mast, above leg, buried leg) multipliers, and each row's distance
to the bs2-on full-mesh limit.

    python parts_table.py parts.jsonl > parts_table.log
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

# bs2-on's extrapolated limit at N = 4 (table.log, Aitken on m = 4, 8, 16).
Z_LIM = complex(85.014, 27.908)
ENGINES = ("bs2-on", "bs2-off", "sg", "razor2p")


def main():
    rows = {}
    for line in Path(sys.argv[1]).read_text().splitlines():
        r = json.loads(line)
        rows[(r["engine"], r["parts"])] = complex(r["re"], r["im"])
    parts = sorted({p for _, p in rows}, key=lambda p: tuple(map(int, p.split(","))))
    print("| mast, above, buried | " + " | ".join(ENGINES) + " |")
    print("|---|" + "---|" * len(ENGINES))
    for p in parts:
        cells = []
        for e in ENGINES:
            z = rows.get((e, p))
            cells.append(
                "—"
                if z is None
                else f"{z.real:.3f} {z.imag:+.3f}j ({100 * abs(z - Z_LIM) / abs(Z_LIM):.2f} %)"
            )
        print(f"| {p} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
