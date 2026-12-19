"""momwire#2215: Z and cold wall time of a deck through the NEC-5 drop-in's
own render (the seam EZNEC launches), one basis per process for a cold fill.
`FINE=k` multiplies both axes' subdivisions by k in-process (the
reference: momwire's own refinement of the same table).

    MOMWIRE_SOMM_CACHE=0 python z_run.py DECK BASIS
"""

import json
import os
import sys
import time
import warnings

warnings.simplefilter("ignore")
from momwire import _sommerfeld_transmitted as trans  # noqa: E402 - imported after the in-process patch above

fine = float(os.environ.get("FINE", "1"))
if fine != 1:
    _r, _t = trans.r_subdivision, trans.theta_subdivision
    trans.r_subdivision = lambda *a: int(fine) * _r(*a)
    trans.theta_subdivision = lambda *a: int(fine) * _t(*a)
from momwire.dropin.nec5._shell import render  # noqa: E402 - imported after the in-process patch above

path, basis = sys.argv[1], sys.argv[2]
t0 = time.perf_counter()
text = render(open(path).read(), basis=basis)
wall = time.perf_counter() - t0
lines = text.splitlines()
z = None
for i, line in enumerate(lines):
    if "ANTENNA INPUT PARAMETERS" in line:
        f = lines[i + 4].split()
        z = [float(f[7]), float(f[8])]
        break
print(
    json.dumps(
        {
            "deck": os.path.basename(path),
            "basis": basis,
            "fine": fine,
            "wall_s": round(wall, 2),
            "Z": z,
            "text_sha": __import__("hashlib").sha256(text.encode()).hexdigest()[:16],
        }
    )
)
open(os.environ.get("OUT_TXT", "/dev/null"), "w").write(text)
