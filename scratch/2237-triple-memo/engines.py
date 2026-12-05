"""Byte gate across every engine/route that reaches `_row_weights`: the
solved currents and Zin hashed (a bit moved in Z moves them), plus the memo's
counters where the source has them. usage: engines.py ENGINE KIND N [r_soil]"""

import hashlib
import json
import os
import sys
import warnings

sys.path.insert(0, "scratch/2237-triple-memo")
import run as R  # noqa: E402
from momwire import _crossing_fill as cf  # noqa: E402
from momwire.deck._nec5 import parse_nec5  # noqa: E402
from momwire.dropin.nec5._serve import serve  # noqa: E402

warnings.simplefilter("ignore")
eng, kind, N = sys.argv[1], sys.argv[2], int(sys.argv[3])
r_soil = float(sys.argv[4]) if len(sys.argv) > 4 else 0.001
calls = [0]
orig = cf._row_weights


def spy(*a, **k):
    calls[0] += 1
    return orig(*a, **k)


cf._row_weights = spy
deck = R.make(kind, N, r_soil)
if os.environ.get("EX_MID"):
    deck = deck.replace("EX 0 1 1 0 1 0", "EX 0 1 10 0 1 0")
rd = serve(parse_nec5(deck), basis=eng)
h = hashlib.sha1(
    repr(rd.currents).encode()
    + repr([complex(s.impedance) for s in rd.sources]).encode()
).hexdigest()
print(
    json.dumps(
        dict(
            eng=eng,
            kind=kind,
            N=N,
            r_soil=r_soil,
            dense=os.environ.get("MOMWIRE_CROSSING_FORCE_DENSE", ""),
            flag=os.environ.get("MOMWIRE_X_CROSS_TRIPLE_REUSE", ""),
            sha=h,
            zin=repr(complex(rd.sources[0].impedance)),
            row_weights_calls=calls[0],
            stats=getattr(cf, "_ROW_WEIGHTS_STATS", None),
        )
    )
)
