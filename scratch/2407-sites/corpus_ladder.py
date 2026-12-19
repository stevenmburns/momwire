"""Sample stable-corpus decks laddered x1/x3/x9/x27 through the NEC-4.2 slot,
feed_break on (default) and off (=0): every GW count times m, every addressed
segment k -> m(k-1) + (m+1)/2 (the same centre)."""

import os
import re
import sys
from pathlib import Path
from momwire.dropin.nec5 import _shell

FL = re.compile(r"[-+]?\d*\.\d+E[-+]\d\d")


def refine(text, m):
    out = []
    for ln in text.splitlines():
        f = ln.split(",")
        card = ln[:2]
        if card == "GW":
            f[1] = str(int(f[1]) * m)
        elif card in ("EX", "LD"):
            k = int(f[2])
            if k > 0:
                f[2] = str(m * (k - 1) + (m + 1) // 2)
            if card == "LD" and int(f[3] or 0) > 0:
                f[3] = str(m * (int(f[3]) - 1) + (m + 1) // 2)
        elif card == "TL":
            f[1] = str(m * (int(f[1]) - 1) + (m + 1) // 2)
            f[3] = str(m * (int(f[3]) - 1) + (m + 1) // 2)
        out.append(",".join(f))
    return "\n".join(out) + "\n"


def z(text):
    L = text.splitlines()
    i = next(k for k, ln in enumerate(L) if "ANTENNA INPUT PARAMETERS" in ln)
    for j in range(i + 1, i + 12):
        f = FL.findall(L[j])
        if len(f) >= 8:
            return complex(float(f[4]), float(f[5]))


deck = Path(sys.argv[1])
mults = [int(x) for x in sys.argv[2].split(",")]
t = deck.read_text(encoding="latin-1")
rows = []
for m in mults:
    r = refine(t, m)
    os.environ.pop("MOMWIRE_X_FEED_BREAK", None)
    zon = z(_shell.render(r, basis="bs2", dialect="nec4"))
    os.environ["MOMWIRE_X_FEED_BREAK"] = "0"
    zoff = z(_shell.render(r, basis="bs2", dialect="nec4"))
    rows.append((m, zoff, zon))
ro, rn = rows[-1][1], rows[-1][2]
print(f"== {deck.name}: reference rung x{mults[-1]} off {ro:.3f} on {rn:.3f}")
for m, zo, zn in rows:
    print(
        f"  x{m:<3d} off {zo:.3f}  on {zn:.3f}  |on-off| {abs(zn - zo) / abs(zo):.2e}"
        f"  vs off-ref: off {abs(zo - ro) / abs(ro):.2e} on {abs(zn - ro) / abs(ro):.2e}"
        f"  vs on-ref: off {abs(zo - rn) / abs(rn):.2e} on {abs(zn - rn) / abs(rn):.2e}",
        flush=True,
    )
