"""The copper (LD 5) rows of the evidence table: the heavy-LD study's
two-wire deck (../razor2p-heavy-ld/common.py) at n = 11, 21, 41, 81.
Writes decks_cu/."""

from __future__ import annotations

import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "razor2p-heavy-ld"))
from common import deck  # noqa: E402


def main() -> None:
    (HERE / "decks_cu").mkdir(exist_ok=True)
    for n in (11, 21, 41, 81):
        (HERE / "decks_cu" / f"cu_{n}.nec").write_text(deck(n, "LD 5,1,0,0,5.8e7,0."))


if __name__ == "__main__":
    main()
