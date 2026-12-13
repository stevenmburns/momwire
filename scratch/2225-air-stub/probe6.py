"""momwire#2225 probe 6: the other doors (nec2c portal, NEC-4.2 slot) across z_end."""

import sys
import re
import warnings

sys.path.insert(0, "scratch/2222-free-end")
from decks import deck
from momwire.dropin.nec2c._portal import run_deck
from momwire.dropin.nec5 import _nec4


def z_of(out):
    i = out.find("ANTENNA INPUT PARAMETERS")
    for line in out[i:].splitlines()[1:12]:
        f = line.split()
        try:
            nums = [
                float(x) for x in f if re.match(r"^-?\d", x) and ("E" in x or "e" in x)
            ]
        except ValueError:
            continue
        if len(nums) >= 6:
            return complex(nums[4], nums[5])
    return out[i : i + 300] if i >= 0 else out[-300:]


for n in sys.argv[1].split(","):
    for ze in [float(v) for v in sys.argv[2].split(",")]:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            p, _ = run_deck(deck(n, ze))
            q = _nec4.render(deck(n, ze), basis="bs2")
        i = q.find("ANTENNA INPUT PARAMETERS")
        row = [l for l in q[i:].splitlines()[1:8] if l.strip()[:1].isdigit()]
        print(
            n,
            f"{ze:+.0e}",
            "nec2c-bs2",
            z_of(p),
            " nec42-bs2 row:",
            row[0] if row else q[-300:],
            flush=True,
        )
