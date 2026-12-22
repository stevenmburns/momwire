"""crossing_cheb (default-on) vs exact, full precision, on the #1878 ladder."""

import os
import sys
import json
from pathlib import Path
import numpy as np

from momwire import _accel, _lapack
from momwire.dropin.nec5 import _shell

src = (
    Path(__file__)
    .with_name("ladder.py")
    .read_text()
    .split("deck, basis, m = sys.argv")[0]
)
ns = {"__file__": str(Path(__file__).with_name("ladder.py"))}
exec(src, ns)

deck, basis, m = sys.argv[1], sys.argv[2], int(sys.argv[3])
f0 = {"efhw": 3.6, "d3_hub": 7.0, "d4_slant": 7.0}[deck]
f = f0
text = (
    ns["efhw"](m).replace("{f}", str(f)) if deck == "efhw" else ns["scaled"](deck, m, f)
)
row = {"deck": deck, "basis": basis, "m": m}
Ys = {}
for arm in ("off", "on"):
    if arm == "off":
        os.environ["MOMWIRE_X_CROSSING_CHEB"] = "0"
    else:
        os.environ.pop("MOMWIRE_X_CROSSING_CHEB", None)
    Z = []
    real = _lapack.lu_factor

    def keep(a, *x, _z=Z, _real=real, **k):
        _z.append(np.array(a, copy=True))
        return _real(a, *x, **k)

    _lapack.lu_factor = keep
    c0 = _accel.acc.crossing_cheb_counts()
    out = _shell.render.__wrapped__(text, basis=basis, dialect="nec5")
    _lapack.lu_factor = real
    row[f"counts_{arm}"] = [str(c0), str(_accel.acc.crossing_cheb_counts())]
    Ys[arm] = np.linalg.inv(Z[0])
    row[f"zin_{arm}"] = str(ns["zin"](out))
ya, yb = np.diag(Ys["off"]), np.diag(Ys["on"])
row["maxrel_diagY"] = float(np.max(np.abs(yb - ya) / np.abs(ya)))
row["N"] = int(ya.size)
print(json.dumps(row), flush=True)
