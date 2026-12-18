"""momwire#2410: one more doubling of the deep ladder, N = 1281, ld3_r."""

from __future__ import annotations

import json
from pathlib import Path

from common_2410 import solve, two_wire

HERE = Path(__file__).resolve().parent


def main() -> None:
    n = 1281
    deck = two_wire(n, "LD 3,1,0,0,1.e5,0.,0.")
    (HERE / "decks" / f"deep_ld3_r_{n}.nec").write_text(deck)
    row = {"n": n}
    for b in ("bs2", "sinusoidal"):
        z = solve(deck, b)
        row[b] = [z.real, z.imag]
        print(b, z, flush=True)
    (HERE / "deeper.json").write_text(json.dumps(row))


if __name__ == "__main__":
    main()
