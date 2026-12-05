"""Target 2's hard gate, one deck: run.py's deck through the bs2 drop-in,
printing the buried fill's Z hash, Zin, the keyed counters and a hash chain
of every representative block the memo is asked for (`designed_rows`'
`urep`, call by call: the representatives and their first-seen order).
usage: keygate.py KIND N [--digits D] [--r-soil R]   (S6_KNOBS as run.py)"""

import hashlib
import json
import os
import sys
import time
import warnings

import numpy as np

sys.path.insert(0, "scratch/2237-triple-memo")
import run as R  # noqa: E402

from momwire import _below_interface as bi  # noqa: E402
from momwire import _crossing_fill as cf  # noqa: E402
from momwire import _near_interface as ni  # noqa: E402
from momwire.deck._nec5 import parse_nec5  # noqa: E402
from momwire.dropin.nec5._serve import serve  # noqa: E402

warnings.simplefilter("ignore")
args = sys.argv[1:]
kind, N = args[0], int(args[1])
digits = int(args[args.index("--digits") + 1]) if "--digits" in args else 17
r_soil = float(args[args.index("--r-soil") + 1]) if "--r-soil" in args else 0.001
R.DIGITS = digits
for kv in filter(None, os.environ.get("S6_KNOBS", "").split(",")):
    name, val = kv.split("=")
    setattr(cf, name, val == "1")
chain = hashlib.sha1()
n_calls = [0]
designed = ni.designed_rows


def spy_designed(eps_t, k_p, rows, *a, **k):
    chain.update(np.ascontiguousarray(rows).tobytes())
    n_calls[0] += 1
    return designed(eps_t, k_p, rows, *a, **k)


ni.designed_rows = spy_designed
got = {}
fill = bi.compute_Z_operator_buried


def spy_fill(*a, **k):
    t = time.perf_counter()
    out = fill(*a, **k)
    got["fill_s"] = time.perf_counter() - t
    Z = out[0] if isinstance(out, tuple) else out
    got["Z"] = hashlib.sha1(np.ascontiguousarray(Z).tobytes()).hexdigest()
    return out


bi.compute_Z_operator_buried = spy_fill
rd = serve(parse_nec5(R.make(kind, N, r_soil)), basis="bspline")
print(
    json.dumps(
        dict(
            deck=f"{kind}{N}_d{digits}_r{r_soil}",
            knobs=os.environ.get("S6_KNOBS", ""),
            flag=os.environ.get("MOMWIRE_X_CROSS_TRIPLE_REUSE", ""),
            Z=got["Z"],
            zin=repr(complex(rd.sources[0].impedance)),
            fill_s=round(got["fill_s"], 3),
            stats=dict(cf._TRIPLE_KEY_STATS),
            routes={k: v for k, v in cf._ROUTES.items() if k.startswith("keyed")},
            urep_chain=chain.hexdigest(),
            designed_calls=n_calls[0],
        )
    )
)
