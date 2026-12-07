"""Invented decks for the B13 study (momwire#2047 / #2061 / #2144).

    python make_decks.py OUTDIR

Each deck is written in both dialects: NAME.nec (NEC-2, sinusoidal) and
NAME5.nec (NEC-5, razor2p). Free space, one frequency unless named.
- lpda: a log-periodic dipole array, every element its own length and
  spacing (tau 0.93), 31 segments each: few congruent pairs.
- yagi: 10 equal elements, equal spacing, 41 segments each: many.
- radials: a vertical with 24 radials at pseudo-random azimuth and droop,
  40 segments each.
"""

import math
import random
import sys
from pathlib import Path

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)


def gw(tag, n, a, b, r):
    return f"GW {tag} {n} " + " ".join(f"{v:.6E}" for v in (*a, *b, r))


def write(name, wires, ex_tag, ex_seg, freq, nfreq=1):
    n2 = [
        "CM invented B13 deck",
        "CE",
        *[gw(*w) for w in wires],
        "GE 0",
        f"EX 0 {ex_tag} {ex_seg} 0 1 0",
        f"FR 0 {nfreq} 0 0 {freq} 1",
        "XQ",
        "EN",
    ]
    (out / f"{name}.nec").write_text("\n".join(n2) + "\n")
    n5 = [
        "CM invented B13 deck",
        "CE",
        *[gw(*w) for w in wires],
        "GE 0 0",
        f"EX 0 {ex_tag} {ex_seg} 1 1.000000E+00 0.000000E+00",
        f"FR 0 {nfreq} 0 0 {freq:.6E} 1.000000E+00",
        "XQ",
        "EN",
    ]
    (out / f"{name}5.nec").write_text("\n".join(n5) + "\n")


# lpda: 30 elements, tau 0.93, sigma 0.06
wires, L, x = [], 1.5, 0.0
for i in range(30):
    wires.append((i + 1, 31, (x, -L / 2, 0.0), (x, L / 2, 0.0), 0.003))
    x += 2 * 0.06 * L
    L *= 0.93
write("lpda", wires, 30, 16, 150.0, 3)

# yagi: 10 equal elements
wires = [
    (i + 1, 41, (0.4 * i, -0.7, 0.0), (0.4 * i, 0.7, 0.0), 0.003) for i in range(10)
]
write("yagi", wires, 1, 21, 100.0, 3)

# radials: a 40-segment vertical and 24 radials
rng = random.Random(2061)
wires = [(1, 40, (0.0, 0.0, 0.0), (0.0, 0.0, 2.5), 0.001)]
for i in range(24):
    az = rng.uniform(0.0, 2 * math.pi)
    dr = rng.uniform(0.0, 0.6)
    end = (
        2.5 * math.cos(az) * math.cos(dr),
        2.5 * math.sin(az) * math.cos(dr),
        -2.5 * math.sin(dr),
    )
    wires.append((i + 2, 40, (0.0, 0.0, 0.0), end, 0.001))
write("radials", wires, 1, 2, 28.0, 3)
print("written", sorted(p.name for p in out.iterdir()))

# radial variants for razor2p's decline: flat (no droop), and 12 radials
for name, count, droop in (("radflat", 24, 0.0), ("rad12", 12, 0.6), ("rad8", 8, 0.6)):
    rng = random.Random(2061)
    wires = [(1, 40, (0.0, 0.0, 0.0), (0.0, 0.0, 2.5), 0.001)]
    for i in range(count):
        az = rng.uniform(0.0, 2 * math.pi)
        dr = rng.uniform(0.0, droop)
        end = (
            2.5 * math.cos(az) * math.cos(dr),
            2.5 * math.sin(az) * math.cos(dr),
            -2.5 * math.sin(dr),
        )
        wires.append((i + 2, 40, (0.0, 0.0, 0.0), end, 0.001))
    write(name, wires, 1, 2, 28.0, 3)

# crossed log-periodic arrays: every element its own length, a pattern of
# orientations along the boom (y or z), so pairs across orientations repeat
# little; between the class cap and the cost rule's line on razor2p.
for name, pattern in (("xlp3", "yyz"), ("xlp4", "yyyz"), ("xlp5", "yyyyz")):
    wires, L, x = [], 1.5, 0.0
    for i in range(30):
        if pattern[i % len(pattern)] == "y":
            a, b = (x, -L / 2, 0.0), (x, L / 2, 0.0)
        else:
            a, b = (x, 0.0, -L / 2), (x, 0.0, L / 2)
        wires.append((i + 1, 31, a, b, 0.003))
        x += 2 * 0.06 * L
        L *= 0.93
    write(name, wires, 30, 16, 150.0, 3)

# a log-periodic array with k of its elements turned to pseudo-random
# directions about their centres: the turned ones repeat almost nothing.
for k in (8, 12, 16, 20):
    rng = random.Random(2061 + k)
    turned = set(rng.sample(range(30), k))
    wires, L, x = [], 1.5, 0.0
    for i in range(30):
        if i in turned:
            th, ph = rng.uniform(0.2, 1.4), rng.uniform(0.0, 2 * math.pi)
            d = (math.sin(th) * math.cos(ph), math.sin(th) * math.sin(ph), math.cos(th))
        else:
            d = (0.0, 1.0, 0.0)
        a = tuple(c - 0.5 * L * u for c, u in zip((x, 0.0, 0.0), d))
        b = tuple(c + 0.5 * L * u for c, u in zip((x, 0.0, 0.0), d))
        wires.append((i + 1, 31, a, b, 0.003))
        x += 2 * 0.06 * L
        L *= 0.93
    write(f"tlp{k}", wires, 30 if 29 not in turned else 1, 16, 150.0, 3)

# PEC variants (NEC-2 only): the lpda and the yagi 3 m over a perfect ground.
for name in ("lpda", "yagi"):
    lines = (out / f"{name}.nec").read_text().splitlines()
    pec = []
    for ln in lines:
        if ln.startswith("GW "):
            w = ln.split()
            for i in (5, 8):
                w[i] = f"{float(w[i]) + 3.0:.6E}"
            ln = " ".join(w)
        elif ln.startswith("GE "):
            ln = "GE 1"
        elif ln.startswith("EX "):
            pec.append("GN 1")
        pec.append(ln)
    (out / f"{name}_pec.nec").write_text("\n".join(pec) + "\n")
