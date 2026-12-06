"""The NEC-4 kernel's own time inside one fill (momwire#1905 3a).

usage: python nec4_kernel_time.py DECK MHZ -> one JSON line: the fill's wall
and the seconds spent in `_acc.sinusoidal_field_tensor_nec4`, and a hash of
Z. The deck is read as the NEC-4.2 slot reads it, so its junction (and the
NEC-4 kernel with it) is live.
"""

import hashlib
import json
import sys
import time

import numpy as np

from momwire import sinusoidal as sn
from momwire.deck import build_solver
from momwire.deck._nec4 import parse_nec4

spent = {"s": 0.0, "n": 0}
acc = sn._acc


class Spy:
    def __getattr__(self, name):
        f = getattr(acc, name)
        if name != "sinusoidal_field_tensor_nec4":
            return f

        def spy(*a, **kw):
            t0 = time.perf_counter()
            try:
                return f(*a, **kw)
            finally:
                spent["s"] += time.perf_counter() - t0
                spent["n"] += 1

        return spy


sn._acc = Spy()
s = build_solver(
    parse_nec4(open(sys.argv[1]).read()),
    basis="sinusoidal",
    frequency_mhz=float(sys.argv[2]),
).solver
geom = s._build_geometry()
assert s._nec4_live(geom)
t0 = time.perf_counter()
Z, _ = s._assemble_Z(geom, s.k)
fill = time.perf_counter() - t0
print(
    json.dumps(
        {
            "fill": fill,
            "kernel": spent["s"],
            "calls": spent["n"],
            "z": hashlib.sha256(np.ascontiguousarray(Z).tobytes()).hexdigest()[:16],
        }
    )
)
