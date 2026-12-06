"""momwire#2256 Z gate: the C++ free-space fill's J (build_J_blocks) and Z
(compute_Z_chunked) through the `bspline_front_geometry` test hook, one
line per deck: sha256 of each array's bytes. Run once per tree / variant /
thread count; identical lines = identical bits.

usage: zgate.py CHUNK_MB DECK...
"""

import hashlib
import sys
from pathlib import Path

import momwire
from momwire import _accel

acc = _accel.acc
chunk = float(sys.argv[1])
print(
    "#", momwire.__file__, acc.__name__ if hasattr(acc, "__name__") else acc, flush=True
)
for deck in sys.argv[2:]:
    raw = Path(deck).read_bytes()
    entries = acc.bspline_front_geometry(raw, chunk_mb=chunk)
    for k, e in enumerate(entries):
        parts = []
        for key in ("J", "Z_chunked"):
            if key in e:
                a = e[key]
                parts.append(
                    f"{key}={hashlib.sha256(a.tobytes()).hexdigest()[:16]}{a.shape}"
                )
        print(Path(deck).stem, k, " ".join(parts) or "NO-ARRAYS", flush=True)
