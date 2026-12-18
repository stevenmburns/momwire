"""Part 1: write the sweep decks and answer them on razor2p (and bs2 for
company).  Two grids, both `LD 3` series R per metre on wire 1:

* `sweep`: R' from near copper to 1e6 ohm/m at n = 11, 21, 41, 81;
* `collapse`: R' chosen so x = R_seg/|Z_self(dl)| takes fixed values at each n.

Writes decks/*.nec and ours.json; run_nec5.sh answers the same decks on
licensed NEC-5 (Haswell), and analyse.py merges them."""

from __future__ import annotations

import cmath
import json
import math
from pathlib import Path

from common import NS, RPRIMES, deck, ld3, solve

HERE = Path(__file__).resolve().parent
XS = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0)
LEN, RAD, FREQ_MHZ = 0.5, 0.0005, 299.7925
C0, MU0 = 299792458.0, 4e-7 * math.pi
EPS0 = 1.0 / (MU0 * C0**2)
BASES = ("razor2p", "bs2")


def segment_self(dl: float) -> complex:
    """Free-space self impedance of one segment of length dl (the #2410
    measure): a uniform pulse on the thin wire, reduced kernel
    exp(-jkR)/R, R = sqrt(z^2 + a^2), tested by the same pulse."""
    w = 2 * math.pi * FREQ_MHZ * 1e6
    k = w / C0

    def g(z: float) -> complex:
        r = math.sqrt(z * z + RAD * RAD)
        return cmath.exp(-1j * k * r) / r

    m = 400
    xs = [(i + 0.5) * dl / m for i in range(m)]
    dbl = 2 * sum((dl - u) * g(u) for u in xs) * dl / m
    gavg = sum(g(u) for u in xs) / m
    vec = 1j * w * MU0 / (4 * math.pi) * dbl
    sca = 2 / (4 * math.pi * 1j * w * EPS0) * (gavg - g(dl))
    return vec + sca


def cases() -> list[dict]:
    out: list[dict] = []
    for n in NS:
        dl = LEN / n
        zs = segment_self(dl)
        for rp in RPRIMES:
            out.append({"grid": "sweep", "n": n, "rprime": rp})
        for x in XS:
            out.append(
                {
                    "grid": "collapse",
                    "n": n,
                    "rprime": float(f"{x * abs(zs) / dl:.6g}"),
                    "x": x,
                }
            )
        for c in out:
            if c["n"] == n:
                c["zself"] = [zs.real, zs.imag]
                c["rseg"] = c["rprime"] * dl
                c["xmeas"] = c["rseg"] / abs(zs)
    return out


def main() -> None:
    (HERE / "decks").mkdir(exist_ok=True)
    rows = []
    for c in cases():
        name = f"{c['grid']}_{c['n']}_{c['rprime']:.6g}"
        c["name"] = name
        text = deck(c["n"], ld3(float(f"{c['rprime']:.6g}")))
        (HERE / "decks" / f"{name}.nec").write_text(text)
        for b in BASES:
            z = solve(text, b)
            c[b] = [z.real, z.imag]
        rows.append(c)
        print(name, c["razor2p"], flush=True)
    (HERE / "ours.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
