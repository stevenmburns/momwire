"""momwire#2314 F (PLAN.md Amendment 3): O-pair's deck in FREE SPACE (no
ground card), through the licensed NEC-5 (black box) and the drop-in.

    python oracle_free.py --a 0.001 --delta 0.05 --f 7 --d ... --out F.json
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import oracle  # noqa: E402
import oracle_pair  # noqa: E402


def deck(a, delta, f, d):
    text = oracle_pair.deck(a, delta, f, d)
    lines = [ln for ln in text.splitlines() if not ln.startswith("GN ")]
    lines = ["GE 0" if ln.startswith("GE ") else ln for ln in lines]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    oracle.deck = deck
    oracle.main()
