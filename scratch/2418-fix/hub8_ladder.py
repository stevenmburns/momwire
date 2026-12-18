"""momwire#2418 fix: ab_hub8 (the stable-corpus deck that moved) on a mesh ladder.

The fixture tests/fixtures/bspline_printout_buried/ab_hub8.nec with every
radial at n = 10, 30, 90, 270 segments and the source kept at the same point
(the centre of segment 2 of 10 is the centre of segment 5 of 30, 14 of 90,
41 of 270), through the NEC-5 seam on bs2, before (main behaviour) and after.
Prints Z and Q = G - tan d * B, the gap-invariant admittance (gap_invariant.py).
"""

import math
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import census_fixtures as CF  # noqa: E402

DECK = (CF.ROOT / "tests/fixtures/bspline_printout_buried/ab_hub8.nec").read_text()
TAND = 0.005 / (2 * math.pi * 7.15e6 * 8.8541878128e-12 * 13.0)
for n, seg in ((10, 2), (30, 5), (90, 14), (270, 41)):
    text = re.sub(
        r"^GW (\d),10,", lambda m, n=n: f"GW {m.group(1)},{n},", DECK, flags=re.M
    )
    text = text.replace("EX 0,1,2,0", f"EX 0,1,{seg},0")
    out = []
    for old in (True, False):
        pr, dec = CF.render(text, old)
        z = CF.inputs(pr)[0]
        y = 1 / z
        out.append((z, y.real - TAND * y.imag, dec))
    (za, qa, da), (zb, qb, db) = out
    print(
        f"n={n:3d} before Z={za.real:.4f}{za.imag:+.4f}j Q={1e3 * qa:.6f} {da}"
        f" | after Z={zb.real:.4f}{zb.imag:+.4f}j Q={1e3 * qb:.6f} {[d for d, _e in db]}"
        f" est={db[-1][1]:.2e} |dZ|/|Z|={abs(zb - za) / abs(za):.2e}",
        flush=True,
    )
