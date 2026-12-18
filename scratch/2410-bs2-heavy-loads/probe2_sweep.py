"""momwire#2410 part 2: sweep the per-metre load R' from copper to 1e6 ohm/m
on the lone free-space dipole at 11, 21 and 41 segments (LD 2, series R, per
metre on every segment) and tabulate the bs2 vs sinusoidal gap against
dimensionless measures.  Writes the decks and sweep_ours.json; run_nec2c.py
answers the same decks on nec2c."""

from __future__ import annotations

import cmath
import json
import math
from pathlib import Path

from common_2410 import FREQ_MHZ, LEN, RAD, lone, solve

HERE = Path(__file__).resolve().parent
NS = [11, 21, 41]
RS = [0.0, 1.0, 10.0, 30.0, 100.0, 300.0, 1e3, 3e3, 1e4, 3e4, 1e5, 3e5, 1e6]
BASES = ["bs2", "sinusoidal"]
C0, MU0, EPS0 = 299792458.0, 4e-7 * math.pi, 1.0 / (4e-7 * math.pi * 299792458.0**2)


def segment_self(dl: float) -> complex:
    """The free-space self impedance of one segment of length dl: a uniform
    (pulse) current on a thin wire, the reduced kernel exp(-jkR)/R with
    R = sqrt(z^2 + a^2), tested by the same pulse (Galerkin).  Vector term
    jw mu/(4 pi) int int G, scalar term 2/(4 pi j w eps) (<G>self - G(dl)),
    <G>self the segment-averaged kernel at the end charge."""
    w = 2 * math.pi * FREQ_MHZ * 1e6
    k = w / C0

    def g(z: float) -> complex:
        r = math.sqrt(z * z + RAD * RAD)
        return cmath.exp(-1j * k * r) / r

    m = 400
    xs = [(i + 0.5) * dl / m for i in range(m)]
    # int_0^dl int_0^dl G(z - z') = 2 int_0^dl (dl - u) G(u) du
    dbl = 2 * sum((dl - u) * g(u) for u in xs) * dl / m
    gavg = sum(g(u) for u in xs) / m
    vec = 1j * w * MU0 / (4 * math.pi) * dbl
    sca = 2 / (4 * math.pi * 1j * w * EPS0) * (gavg - g(dl))
    return vec + sca


def main() -> None:
    (HERE / "decks").mkdir(exist_ok=True)
    rows = []
    for n in NS:
        dl = LEN / n
        zs = segment_self(dl)
        for rp in RS:
            card = f"LD 2,0,0,0,{rp:g},0.,0." if rp else "LD 2,0,0,0,1.e-6,0.,0."
            deck = lone(n, card)
            (HERE / "decks" / f"sweep_{n}_{rp:g}.nec").write_text(deck)
            row = {"n": n, "rprime": rp, "zself": [zs.real, zs.imag], "rseg": rp * dl}
            for b in BASES:
                z = solve(deck, b)
                row[b] = [z.real, z.imag]
            rows.append(row)
            print(n, rp, row, flush=True)
    (HERE / "sweep_ours.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
