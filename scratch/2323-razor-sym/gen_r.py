"""Invented radial field as r8.nec writes it (momwire#2323 cost rule): an 8 m
vertical from 0.2 m over N radials, each 1.5 m down to the soil surface, then
sloping to 0.2 m deep at 10 m; 7 MHz, Sommerfeld ground.

Usage: python gen_r.py N > deck.nec
"""

import math
import sys

n = int(sys.argv[1])
L = [
    f"CM invented: 8 m vertical over {n} radials sloping 0.2 m into the soil, 7 MHz",
    "CE",
    "GW 1,24,0,0,0.2,0,0,8.0,0.0125",
]
t = 2
for i in range(n):
    a = 2 * math.pi * i / n
    c, s = math.cos(a), math.sin(a)
    L.append(f"GW {t},4,0,0,0.2,{1.5 * c:.8f},{1.5 * s:.8f},0,0.001")
    L.append(
        f"GW {t + 1},14,{1.5 * c:.8f},{1.5 * s:.8f},0,{10 * c:.8f},{10 * s:.8f},-0.2,0.001"
    )
    t += 2
print("\n".join(L))
