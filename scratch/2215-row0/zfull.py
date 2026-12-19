"""momwire#2215: full-precision Zin (1/Y) of a deck on one basis, cold
caches; FINE=k multiplies both axes' subdivisions by k (the reference).
    MOMWIRE_SOMM_CACHE=0 python zfull.py DECK BASIS F_MHZ
"""

import json
import os
import sys
import warnings

warnings.simplefilter("ignore")
from momwire import _sommerfeld_transmitted as trans  # noqa: E402 - imported after the in-process patch above

fine = int(os.environ.get("FINE", "1"))
if fine != 1:
    _r, _t = trans.r_subdivision, trans.theta_subdivision
    trans.r_subdivision = lambda *a: fine * _r(*a)
    trans.theta_subdivision = lambda *a: fine * _t(*a)
from momwire.deck import build_solver, parse_nec2  # noqa: E402 - imported after the in-process patch above

path, basis, f = sys.argv[1], sys.argv[2], float(sys.argv[3])
s = build_solver(parse_nec2(open(path).read()), basis=basis, frequency_mhz=f).solver
z = 1.0 / complex(s.compute_port_solution().y.ravel()[0])
print(
    json.dumps(
        {
            "deck": os.path.basename(path),
            "basis": basis,
            "fine": fine,
            "side": os.environ.get("SIDE", "after"),
            "Z": [z.real, z.imag],
        }
    ),
    flush=True,
)
