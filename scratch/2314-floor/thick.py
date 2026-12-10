"""momwire#2314 T (PLAN.md Amendment 1): `sweep.py` at rungs d = k * a.

    python thick.py --a 0.01 --delta 0.05 --f 7 --out F.json
"""

from __future__ import annotations

import sys

import sweep

K = (16, 8, 6, 5, 4, 3.5, 3, 2.5, 2.25)

if __name__ == "__main__":
    a = float(sys.argv[sys.argv.index("--a") + 1])
    sweep.LADDER = tuple(k * a for k in K)
    sweep.main()
