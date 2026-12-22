"""One cold SommerfeldGrid build (eager fill) in a fresh process.

usage: python grid_time.py eps_re eps_im k2 r1_max
Prints JSON {wall, cpu, file}; MOMWIRE_SOMM_CACHE=0, so the fill is cold.
"""

import json
import os
import sys
import time

os.environ["MOMWIRE_SOMM_CACHE"] = "0"

import momwire  # noqa: E402
from momwire import _sommerfeld as sm  # noqa: E402

eps_t = complex(float(sys.argv[1]), float(sys.argv[2]))
k2 = float(sys.argv[3])
r1_max = float(sys.argv[4])
w0, c0 = time.perf_counter(), time.process_time()
g = sm.SommerfeldGrid(eps_t, k2, r1_max)
print(
    json.dumps(
        {
            "wall": time.perf_counter() - w0,
            "cpu": time.process_time() - c0,
            "file": momwire.__file__,
        }
    )
)
