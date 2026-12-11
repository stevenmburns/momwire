"""Invented decks for momwire#2320's other crossing paths: gen.py's radial
field (an 8 m vertical over N radials, 1.5 m to the soil, then sloping to
0.2 m deep at 10 m; 7 MHz, GN 2 at eps_r 13 and 5 mS/m) with

  one   every wire 1 mm, so the crossing node has one radius
        (`CrossingContext.a_below` None);
  grp   each buried leg in two wires, the outer half 1.5 mm, so the below
        wires come in two radius groups (`below_line_groups`, momwire#2192).

Usage: python gen2.py N one|alt > deck.nec
"""

import math
import sys

n = int(sys.argv[1])
kind = sys.argv[2]
L = [f"CM invented: 8 m vertical over {n} radials, {kind} radii, 7 MHz", "CE"]
L.append(f"GW 1,24,0,0,0.2,0,0,8.0,{0.001 if kind == 'one' else 0.0125}")
t = 2
for i in range(n):
    a = 2 * math.pi * i / n
    c, s = math.cos(a), math.sin(a)
    L.append(f"GW {t},4,0,0,0.2,{1.5 * c:.8f},{1.5 * s:.8f},0,0.001")
    t += 1
    if kind == "grp":
        m = 5.75  # halfway along the leg, 0.1 m deep
        L.append(
            f"GW {t},7,{1.5 * c:.8f},{1.5 * s:.8f},0,{m * c:.8f},{m * s:.8f},-0.1,0.001"
        )
        t += 1
        L.append(
            f"GW {t},7,{m * c:.8f},{m * s:.8f},-0.1,{10 * c:.8f},{10 * s:.8f},-0.2,0.0015"
        )
    else:
        L.append(
            f"GW {t},14,{1.5 * c:.8f},{1.5 * s:.8f},0,{10 * c:.8f},{10 * s:.8f},-0.2,0.001"
        )
    t += 1
L += ["GE -1", "FR 0,1,0,0,7", "GN 2,0,0,0,13,0.005", "EX 0,1,1,1,1.,0.", "XQ", "EN"]
print("\n".join(L))
