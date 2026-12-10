"""Invented elevated screen for momwire#2316: an 8 m vertical whose base sits
1 m over N horizontal 10 m radials, all above a finite ground (no wire in the
soil, so no crossing and no crossing table), 7 MHz.

Usage: python gen_elev.py N > deck.nec
"""

import math
import sys

n = int(sys.argv[1])
L = [
    "CM invented: 8 m vertical over %d elevated radials 1 m above the soil, 7 MHz" % n,
    "CE",
]
L.append("GW 1,24,0,0,1.0,0,0,9.0,0.0125")
t = 2
for i in range(n):
    a = 2 * math.pi * i / n
    c, s = math.cos(a), math.sin(a)
    L.append(f"GW {t},14,0,0,1.0,{10 * c:.8f},{10 * s:.8f},1.0,0.001")
    t += 1
L += ["GE 1", "FR 0,1,0,0,7", "GN 2,0,0,0,13,0.005", "EX 0,1,1,1,1.,0.", "XQ", "EN"]
print("\n".join(L))
