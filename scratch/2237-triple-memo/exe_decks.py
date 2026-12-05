"""momwire#2237 step 6 in C++: the 10 decks of `decks.txt` written as NEC-5
`.nec` files, as `run.py` builds them (invented decks only).

usage: exe_decks.py OUT_DIR
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import run  # noqa: E402


def decks():
    """(name, text) for each line of decks.txt."""
    out = []
    for line in (HERE / "decks.txt").read_text().splitlines():
        args = line.split()
        if not args:
            continue
        kind, n = args[0], int(args[1])
        digits, r_soil = 17, 0.001
        if "--digits" in args:
            digits = int(args[args.index("--digits") + 1])
        if "--r-soil" in args:
            r_soil = float(args[args.index("--r-soil") + 1])
        run.DIGITS = digits
        name = f"{kind}{n}" + ("" if digits == 17 else f"_d{digits}")
        name += "" if r_soil == 0.001 else f"_r{r_soil}"
        out.append((name, run.make(kind, n, r_soil)))
    return out


def main():
    dest = Path(sys.argv[1])
    dest.mkdir(parents=True, exist_ok=True)
    for name, text in decks():
        (dest / f"{name}.nec").write_text(text, encoding="latin-1")
        print(name)


if __name__ == "__main__":
    main()
