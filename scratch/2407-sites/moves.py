"""Each moved stable-corpus deck: the first source's Zin with feed_break at
its default (on) against MOMWIRE_X_FEED_BREAK=0, through the NEC-4.2 slot."""

import os
import re
import sys
from pathlib import Path
from momwire.dropin.nec5 import _shell

FL = re.compile(r"[-+]?\d*\.\d+E[-+]\d\d")
ROOT = Path("tests/fixtures")


def zs(text):
    out = []
    L = text.splitlines()
    for i, ln in enumerate(L):
        if "ANTENNA INPUT PARAMETERS" in ln:
            for j in range(i + 1, i + 12):
                f = FL.findall(L[j])
                if len(f) >= 8:
                    out.append(complex(float(f[4]), float(f[5])))
                elif out and not f and L[j].strip() == "" and j > i + 4:
                    break
    return out


for deck in sys.argv[1:]:
    t = (ROOT / deck).read_text(encoding="latin-1")
    os.environ.pop("MOMWIRE_X_FEED_BREAK", None)
    on = zs(_shell.render(t, basis="bs2", dialect="nec4"))
    os.environ["MOMWIRE_X_FEED_BREAK"] = "0"
    off = zs(_shell.render(t, basis="bs2", dialect="nec4"))
    os.environ.pop("MOMWIRE_X_FEED_BREAK")
    worst = max((abs(a - b) / abs(b) for a, b in zip(on, off) if b), default=0.0)
    print(
        f"{deck}\t{len(on)} src\toff {off[0]:.4f}\ton {on[0]:.4f}\tworst |dZ|/|Z| {worst:.2e}",
        flush=True,
    )
