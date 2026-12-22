"""momwire#1878 ladder: crossing_table (forced) vs the exact column twin,
over a mesh ladder; optional table spacing override (prototype of a
mesh-tied h). Usage: ladder.py deck basis m [D]"""

import os
import sys
import time
import json

os.environ["MOMWIRE_X_CROSSING_CHEB"] = "0"
import numpy as np
from pathlib import Path
from momwire import _near_interface as ni
from momwire.dropin.nec5 import _shell

FIX = Path(__file__).resolve().parents[2] / "tests/fixtures/near_buried_1653"


def efhw(m):
    nv, nr, nt, nc = 30 * m, 9 * m, 90 * m, 12 * m
    return f"""CM efhw x{m}
CE
GW 1 {nv} 0 0 0 0 0 10 0.001
GW 2 {nr} 0 0 0 0 0 -3 0.008
GW 3 {nt} 0 0 10 30 0 10 0.001
GW 4 {nc} -0.02 0 0.01 -4 0 0.01 0.001
GE -1
GN 2 0 0 0 13 0.005
FR 0 1 0 0 {{f}} 0
EX 0 1 1 0 1 0
XQ
EN
"""


def scaled(name, m, f):
    text = (FIX / f"{name}.nec5.nec").read_text()
    out = []
    for x in text.splitlines():
        if x.startswith(("NE", "NH", "EN")):
            continue
        if x.startswith("GW"):
            p = x.split()
            p[2] = str(int(p[2]) * m)
            x = " ".join(p)
        if x.startswith("EX"):
            p = x.split()
            s = int(p[3])
            p[3] = str(int(round((s - 0.5) * m + 0.5)))
            x = " ".join(p)
        if x.startswith("FR"):
            x = f"FR 0 1 0 0 {f} 0"
        out.append(x)
    return "\n".join(out + ["XQ", "EN"]) + "\n"


def zin(text):
    lines = text[text.index("ANTENNA INPUT PARAMETERS") :].splitlines()
    for line in lines:
        f = line.split()
        if len(f) >= 11 and f[0].isdigit() and f[1].isdigit():
            return complex(float(f[7]), float(f[8]))


deck, basis, m = sys.argv[1], sys.argv[2], int(sys.argv[3])
D = float(sys.argv[4]) if len(sys.argv) > 4 else None
f0 = {"efhw": 3.6, "d3_hub": 7.0, "d4_slant": 7.0}[deck]
res = []
for fs in (0.97, 1.0, 1.03):
    f = round(f0 * fs, 6)
    text = efhw(m).replace("{f}", str(f)) if deck == "efhw" else scaled(deck, m, f)
    row = {"deck": deck, "basis": basis, "m": m, "f": f, "D": D}
    for arm in ("off", "on"):
        if arm == "on":
            os.environ["MOMWIRE_X_CROSSING_TABLE"] = "1"
            ni._CROSSING_TABLE_SETUP = 0.0
            ni._CROSSING_TABLE_NODE = 0.0
            if D:
                ni._CROSSING_TABLE_D = D
        else:
            os.environ.pop("MOMWIRE_X_CROSSING_TABLE", None)
        ni._CROSSING_TABLE_STATS["table_rows"] = 0
        ni._CROSSING_TABLE_CACHE.clear()
        t = time.perf_counter()
        out = _shell.render.__wrapped__(text, basis=basis, dialect="nec5")
        row[f"t_{arm}"] = time.perf_counter() - t
        z = zin(out)
        row[arm] = [z.real, z.imag]
        row[f"rows_{arm}"] = ni._CROSSING_TABLE_STATS["table_rows"]
        if arm == "on":
            h, n = ni.crossing_table_grid(2 * np.pi * f * 1e6 / 299792458.0)
            row["nodes"] = int(np.prod(n))
            row["h"] = list(h)
    a, b = complex(*row["off"]), complex(*row["on"])
    row["rel"] = abs(b - a) / abs(a)
    res.append(row)
    print(json.dumps(row), flush=True)
