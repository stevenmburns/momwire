"""Invented decks for momwire#2316: an 8 m vertical over N radials, each
1.5 m to the soil, then sloping to 0.2 m deep at 10 m; 7 MHz, GN 2 at
eps_r 13 and 5 mS/m. `head` adds a flat two-arm head (C2v).

Usage: python gen.py N head|nohead > deck.nec
"""

import math
import sys

n = int(sys.argv[1])
head = sys.argv[2] == "head"
L = [
    "CM invented: 8 m vertical over %d radials sloping 0.2 m into the soil, 7 MHz%s"
    % (n, ", flat two-arm head" if head else ""),
    "CE",
]
L.append("GW 1,24,0,0,0.2,0,0,8.0,0.0125")
t = 2
for i in range(n):
    a = 2 * math.pi * i / n
    c, s = math.cos(a), math.sin(a)
    L.append(f"GW {t},4,0,0,0.2,{1.5 * c:.8f},{1.5 * s:.8f},0,0.001")
    t += 1
    L.append(
        f"GW {t},14,{1.5 * c:.8f},{1.5 * s:.8f},0,{10 * c:.8f},{10 * s:.8f},-0.2,0.001"
    )
    t += 1
if head:
    L.append(f"GW {t},8,0,0,8.0,3.0,0,8.0,0.0025")
    t += 1
    L.append(f"GW {t},8,0,0,8.0,-3.0,0,8.0,0.0025")
    t += 1
L += ["GE -1", "FR 0,1,0,0,7", "GN 2,0,0,0,13,0.005", "EX 0,1,1,1,1.,0.", "XQ", "EN"]
print("\n".join(L))
