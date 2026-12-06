"""One timed solve of a deck on the sinusoidal solver (b12 gate 4).

usage: python time_one.py DECK MHZ[,MHZ...] -> prints one JSON line:
{wall, per-frequency walls, zin, zhash}. Flags come from the environment
(MOMWIRE_X_NEC2_FAR_APPROX, MOMWIRE_X_PAIR_REUSE, MOMWIRE_THREADS).
"""

import hashlib
import os
import json
import sys
import time
import numpy as np
import momwire
from momwire.deck import build_solver, parse_nec2
from momwire.deck._nec4 import parse_nec4

deck = open(sys.argv[1]).read()
freqs = [float(x) for x in sys.argv[2].split(",")]
# B12_DIALECT=nec4 reads the deck as the NEC-4.2 slot does (its junction).
model = (parse_nec4 if os.environ.get("B12_DIALECT") == "nec4" else parse_nec2)(deck)
walls, zin, blob = [], [], []
t00 = time.perf_counter()
for f in freqs:
    t0 = time.perf_counter()
    s = build_solver(model, basis="sinusoidal", frequency_mhz=f).solver
    if os.environ.get("B12_FILL_ONLY") == "1":
        # The fill alone: Z assembled once, timed without the geometry
        # build or the solve.
        geom = s._build_geometry()
        t0 = time.perf_counter()
        z, _ = s._assemble_Z(geom, s.k)
    else:
        zin_, cur = s.compute_impedance()
        z = np.concatenate(
            [
                np.atleast_1d(np.asarray(zin_, dtype=complex)),
                np.asarray(cur, dtype=complex).ravel(),
            ]
        )
    walls.append(time.perf_counter() - t0)
    zin.append(str(complex(z.ravel()[0])))
    blob.append(np.ascontiguousarray(z).tobytes())
print(
    json.dumps(
        {
            "wall": time.perf_counter() - t00,
            "walls": walls,
            "zin": zin,
            "zhash": hashlib.sha256(b"".join(blob)).hexdigest()[:16],
            "mw": momwire.__file__,
            "declined": getattr(s, "pair_reuse_declined", None),
        }
    )
)
