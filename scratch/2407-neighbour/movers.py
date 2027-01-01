"""The flag-on moves of the corpora (moves.txt) against a refined mesh.

movers.py DECK MULTS [TAG]: every GW count times m, every addressed segment k to
m (k - 1) + (m + 1) / 2 (the same place), a load range written out card by
card, through the NEC-4.2 slot with feed_break on and off. TAG is
a wire left as it is, EZNEC's far-off network wire. Prints every source
impedance per rung. The x1 answer on main is corpus.py's."""

import os
import re
import sys
import warnings
from pathlib import Path

from corpus_z import impedances
from momwire.dropin.nec5 import _shell

warnings.simplefilter("ignore")
# card -> the field indices that hold a segment number, after the tag
SEGS = {"EX": [2], "TL": [1, 3], "NT": [1, 3]}


def refine(text, m, keep=-1):
    out, counts = [], {}

    def at(k, tag):
        if int(tag) == keep:
            return str(k)
        return str(m * (int(float(k)) - 1) + (m + 1) // 2)

    for ln in text.splitlines():
        card = ln[:2]
        f = [x for x in re.split(r"[,\s]+", ln[2:].strip()) if x]
        if card == "GW":
            counts[int(f[0])] = int(f[1])
            f[1] = str(int(f[1]) * (1 if int(f[0]) == keep else m))
        elif card in ("RP", "PQ", "PT"):
            if card != "RP":
                continue
            out.append("XQ 0")
            continue
        elif card in SEGS:
            for i in SEGS[card]:
                f[i] = at(f[i], f[i - 1])
        elif card == "LD" and int(f[0]) in (0, 1, 4):
            tag, lo, hi = int(f[1]), int(f[2]), int(f[3])
            if lo == 0:
                lo, hi = 1, counts[tag]
            for k in range(lo, max(lo, hi) + 1):
                out.append(
                    ",".join([f"LD {f[0]}", f[1], at(k, tag), at(k, tag), *f[4:]])
                )
            continue
        elif card == "LD" and int(f[0]) == 5 and int(f[1]) == 0:
            f[2] = f[3] = "0"  # every wire, as these decks' ranges all mean
        elif card in ("CM", "CE"):
            out.append(ln)
            continue
        out.append(f"{card} " + ",".join(f))
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    text = Path(sys.argv[1]).read_text(encoding="latin-1")
    print(Path(sys.argv[1]).name)
    keep = int(sys.argv[3]) if len(sys.argv) > 3 else -1
    for m in map(int, sys.argv[2].split(",")):
        for on in ("1", "0"):
            os.environ["MOMWIRE_X_FEED_BREAK"] = on
            r = _shell.render(refine(text, m, keep), basis="bs2", dialect="nec4")
            print(
                f"  x{m:<3d} {'on ' if on == '1' else 'off'} ",
                *(f"{a:.5g}{b:+.5g}j" for a, b in impedances(r)),
                flush=True,
            )
