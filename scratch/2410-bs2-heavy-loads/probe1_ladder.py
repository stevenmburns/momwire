"""momwire#2410 part 1: the refinement ladder.  Writes the decks to ./decks and
the momwire answers to ladder_ours.json; run_nec2c.py then answers the same
decks on nec2c (Haswell)."""

from __future__ import annotations

import json
from pathlib import Path

from common_2410 import lone, solve, solve_nec5, two_wire

HERE = Path(__file__).resolve().parent
NS = [11, 21, 41, 81, 161]
# (dialect, basis): razor2p is refused by the nec2 dialect, so its column
# comes from the NEC-5 dialect, beside that dialect's own bs2.
ENGINES = [
    ("nec2", "bs2"),
    ("nec2", "bs1"),
    ("nec2", "sinusoidal"),
    ("nec5", "bs2"),
    ("nec5", "razor2p"),
]
CASES = {
    "ld3_r": lambda n: two_wire(n, "LD 3,1,0,0,1.e5,0.,0."),
    "ld3_rlc": lambda n: two_wire(n, "LD 3,1,0,0,2.e3,1.e-6,1.e-11"),
    "ld5_s30": lambda n: lone(n, "LD 5,0,0,0,30.,0."),
    "ld5_cu": lambda n: lone(n, "LD 5,0,0,0,5.8e7,0."),
}


def main() -> None:
    (HERE / "decks").mkdir(exist_ok=True)
    rows = []
    for name, mk in CASES.items():
        for n in NS:
            deck = mk(n)
            (HERE / "decks" / f"ladder_{name}_{n}.nec").write_text(deck)
            for dialect, b in ENGINES:
                z = (solve if dialect == "nec2" else solve_nec5)(deck, b)
                key = b if dialect == "nec2" else f"{dialect}-{b}"
                rows.append(
                    {"case": name, "n": n, "basis": key, "re": z.real, "im": z.imag}
                )
                print(name, n, key, z, flush=True)
    (HERE / "ladder_ours.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
