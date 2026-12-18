"""momwire#2410 part 3: (a) the collapse test.  Pick R' so the per-segment load
over the segment's free-space self impedance, x = R' dl / |Zself(dl)|, takes
fixed values at N = 11, 21, 41 and 81, and read the bs2 vs sinusoidal gap
there.  (b) a deeper ladder on the issue's LD 3 deck, N = 321 and 641, on bs2
and sinusoidal, to see where each is heading.  Writes collapse.json and
deep.json and the decks for nec2c (run_nec2c.py on Haswell)."""

from __future__ import annotations

import json
from pathlib import Path

from common_2410 import lone, solve, two_wire
from probe2_sweep import LEN, segment_self

HERE = Path(__file__).resolve().parent
XS = [0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0]
NS = [11, 21, 41, 81]
DEEP = [321, 641]


def main() -> None:
    (HERE / "decks").mkdir(exist_ok=True)
    rows = []
    for n in NS:
        dl = LEN / n
        zs = abs(segment_self(dl))
        for x in XS:
            rp = x * zs / dl
            deck = lone(n, f"LD 2,0,0,0,{rp:.6g},0.,0.")
            (HERE / "decks" / f"collapse_{n}_{x:g}.nec").write_text(deck)
            row = {"n": n, "x": x, "rprime": rp}
            for b in ("bs2", "sinusoidal"):
                z = solve(deck, b)
                row[b] = [z.real, z.imag]
            rows.append(row)
            print(row, flush=True)
    (HERE / "collapse.json").write_text(json.dumps(rows, indent=1))
    deep = []
    for n in DEEP:
        deck = two_wire(n, "LD 3,1,0,0,1.e5,0.,0.")
        (HERE / "decks" / f"deep_ld3_r_{n}.nec").write_text(deck)
        row = {"n": n}
        for b in ("bs2", "sinusoidal"):
            z = solve(deck, b)
            row[b] = [z.real, z.imag]
        deep.append(row)
        print(row, flush=True)
    (HERE / "deep.json").write_text(json.dumps(deep, indent=1))


if __name__ == "__main__":
    main()
