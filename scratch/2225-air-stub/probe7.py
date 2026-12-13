"""momwire#2225 probe 7: crossing decks the fix moves that are not air stubs.

Invented decks. E: a vertical through the plane (crossing inside a segment)
fed at an AIR node, with two buried radials. F: a buried radial pair joined
to a rising vertical at the plane, fed at a BURIED interior node, with a load
at an air node. Rows: bs2 before (the pre-fix seam replayed), bs2 after,
razor2p, licensed NEC-5 (black box, fresh temp dir per run).
"""

import re
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path

from momwire.deck._nec5 import parse_nec5
from momwire.dropin.nec5 import _serve as S

DECKS = {
    "E": """CE momwire#2225 E
GW 1 10 0. 0. -0.45 0. 0. 4.55 0.001
GW 2 8 0. 0. -0.45 4. 0. -0.45 0.001
GW 3 8 0. 0. -0.45 -4. 0. -0.45 0.001
GE -1
GN 2 0 0 0 13.0 0.005
FR 0 1 0 0 14.0 0.
EX 0 1 3 0 1. 0.
XQ 0
EN
""",
    "F": """CE momwire#2225 F
GW 1 9 -4. 0. -0.3 4. 0. -0.3 0.001
GW 2 2 0. 0. -0.3 0. 0. 0. 0.001
GW 3 10 0. 0. 0. 0. 0. 5. 0.001
GE -1
GN 2 0 0 0 13.0 0.005
FR 0 1 0 0 14.0 0.
EX 0 1 3 0 1. 0.
LD 0 3 5 0 0. 1.E-6 0.
XQ 0
EN
""",
}
DECKS["F1"] = DECKS["F"].replace("LD 0 3 5 0 0. 1.E-6 0.\n", "")
DECKS["F2"] = DECKS["F1"].replace("EX 0 1 3 0", "EX 0 3 5 0")
DECKS["F3"] = DECKS["F"].replace("LD 0 3 5 0 0. 1.E-6 0.", "LD 0 1 7 0 0. 1.E-6 0.")
EXE = "/tmp/n5bin/nec5cl-simd-d0c1383-static"


def nec5(text):
    with tempfile.TemporaryDirectory(prefix="n5_") as d:
        Path(d, "a.nec").write_text(text)
        subprocess.run([EXE, "a.nec", "a.out"], cwd=d, capture_output=True, timeout=600)
        out = Path(d, "a.out").read_text(errors="replace")
    i = out.find("ANTENNA INPUT PARAMETERS")
    for line in out[i:].splitlines()[1:12]:
        f = line.split()
        if len(f) >= 9 and re.match(r"^\d", f[0]):
            return complex(float(f[-5]), float(f[-4]))
    return None


def ours(text, basis, before=False):
    saved = S._CUT_SPELLING
    if before and S._crossing_nodes(parse_nec5(text)):
        S._CUT_SPELLING = ()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return S.serve(parse_nec5(text), basis=basis).sources[0].impedance
    except S.ServeRefusal as e:
        return f"refused: {str(e)[:120]}"
    finally:
        S._CUT_SPELLING = saved


for name in sys.argv[1].split(","):
    t = DECKS[name]
    rows = {
        "bs2 before": ours(t, "bs2", before=True),
        "bs2 after": ours(t, "bs2"),
        "razor2p": ours(t, "razor2p"),
        "NEC-5": nec5(t),
    }
    for k, v in rows.items():
        print(name, f"{k:11s}", v, flush=True)
