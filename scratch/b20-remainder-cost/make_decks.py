"""Invented Sommerfeld decks for B20's gates and timing (momwire#2159).

    python make_decks.py OUTDIR

Coordinates at full precision so rotated radials key together. GN 2 over
an average soil; one frequency (the gates), or FR_STEPS (the timing).
"""

import math
import sys
from pathlib import Path

GN = "GN 2 0 0 0 13 0.005"


def deck(title, wires, ex, fr=14.2, steps=1):
    lines = [f"CM invented: {title}", "CE"]
    for tag, (n, a, b, r) in enumerate(wires, start=1):
        lines.append(
            f"GW {tag} {n} {a[0]!r} {a[1]!r} {a[2]!r} {b[0]!r} {b[1]!r} {b[2]!r} {r}"
        )
    lines += ["GE 0", GN, f"FR 0 {steps} 0 0 {fr} 0.05", f"EX 0 {ex[0]} {ex[1]} 0 1 0"]
    lines += ["RP 0 1 7 1000 90 0 0 30", "EN"]
    return "\n".join(lines) + "\n"


def radial(n_rad, nv, nr, base=2.0, top=7.0, length=5.2, drop=1.0):
    w = [(nv, (0.0, 0.0, base), (0.0, 0.0, top), 0.002)]
    for i in range(n_rad):
        a = 2 * math.pi * i / n_rad
        w.append(
            (
                nr,
                (0.0, 0.0, base),
                (length * math.cos(a), length * math.sin(a), base - drop),
                0.001,
            )
        )
    return w


def dipole(n, h=3.0, half=5.2):
    return [(n, (0.0, -half, h), (0.0, half, h), 0.001)]


def yagi(n, h=8.0):
    els = ((-2.1, 5.45), (0.0, 5.2), (2.6, 4.9))
    return [(n, (x, -l, h), (x, l, h), 0.006) for x, l in els]


def sloped(n_wires=12, segs=61):
    """A level wire and sloped wires at assorted tilts (a fixed table, no
    random draw): little but reciprocity repeats in the remainder."""
    w = [(21, (0.0, -5.0, 4.0), (0.0, 5.0, 4.0), 0.001)]
    for i in range(n_wires):
        x0 = 3.0 + 2.5 * i
        z0 = 1.0 + 0.17 * ((7 * i) % 12)
        z1 = 4.0 + 0.33 * ((5 * i) % 12)
        w.append(
            (segs, (x0, -4.0, z0), (x0 + 0.1 * ((3 * i) % 7) - 0.3, 4.0, z1), 0.001)
        )
    return w


DECKS = {
    "radial8": (radial(8, 25, 25), (1, 1)),  # 225 segments
    "radial16": (radial(16, 41, 41), (1, 1)),  # 697: past the sample's floor, served
    "dipole201": (dipole(201), (1, 101)),
    "dipole701": (dipole(701), (1, 351)),  # past the sample's floor, served
    "yagi3": (yagi(121), (2, 61)),  # 363
    "sloped12": (sloped(), (1, 11)),  # 753: the sample declines it
    "sloped20": (sloped(20), (1, 11)),  # 1241: the sample declines it
}

if __name__ == "__main__":
    out = Path(sys.argv[1])
    steps = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    out.mkdir(parents=True, exist_ok=True)
    for name, (w, ex) in DECKS.items():
        (out / f"{name}.nec").write_text(deck(name, w, ex, steps=steps))
    print(sorted(p.name for p in out.glob("*.nec")))
