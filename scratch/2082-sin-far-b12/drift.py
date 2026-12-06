"""nec2_far_approx's measured drift, |dZin| / |Zin| far on against off.

usage: python drift.py -> one line per deck and range, then the worst.
The fingerprint decks (free, PEC, Fresnel, Sommerfeld; both kernels) and the
480-segment array, at nec2c's default range (1 wavelength, no KH card) and at
KH 0.3; the whip decks at the default range, at 14 and 28 MHz.
"""

import os
import sys
from pathlib import Path

import numpy as np

from momwire.deck import build_solver, parse_nec2

HERE = Path(__file__).resolve().parent
sys.argv = [sys.argv[0], os.devnull]
src = (HERE / "fingerprint.py").read_text().split("cases = []")[0]
ns: dict = {}
exec(compile(src, "fingerprint.py", "exec"), ns)


def zin(text, far, mhz=None):
    os.environ["MOMWIRE_X_NEC2_FAR_APPROX"] = "1" if far else "0"
    kw = {} if mhz is None else {"frequency_mhz": mhz}
    s = build_solver(parse_nec2(text), basis="sinusoidal", **kw).solver
    return complex(np.atleast_1d(s.compute_impedance()[0])[0])


rows = []
decks = [(g, ge, w, 30.0) for g, (ge, w) in ns["GROUNDS"].items()]
decks += [(f"array-{g}", ge, w, 60.0) for g, (ge, w) in ns["ARRAY_G"].items()]
for name, ge, w, f in decks:
    for ek in (False, True):
        for kh in (None, 0.3):
            off = zin(ns["deck"](ge, w, ek, freq=f), False)
            on = zin(ns["deck"](ge, w, ek, kh=kh, freq=f), True)
            rows.append(
                (
                    abs(on - off) / abs(off),
                    f"{name} {'ek' if ek else 'rk'} KH {kh or 'default'}",
                )
            )
for d in ("whip.nec", "whip_free.nec", "whip_fresnel.nec"):
    text = (HERE / d).read_text()
    for mhz in (14.0, 28.0):
        off, on = zin(text, False, mhz), zin(text, True, mhz)
        rows.append((abs(on - off) / abs(off), f"{d} {mhz} MHz KH default"))
for r, name in rows:
    print(f"{r:.3e}  {name}")
print("worst:", max(rows))
