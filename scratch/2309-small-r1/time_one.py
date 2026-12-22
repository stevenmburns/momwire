"""One cold render of one deck in a fresh process; prints JSON {wall, z, file}.

usage: python time_one.py deck.nec basis
Sommerfeld disk store off, so every Sommerfeld table is built cold here.
"""

import json
import os
import sys
import time

os.environ["MOMWIRE_SOMM_CACHE"] = "0"

import momwire  # noqa: E402
from momwire.dropin.nec5 import _shell  # noqa: E402

deck, basis = sys.argv[1], sys.argv[2]
text = _shell.read_deck(__import__("pathlib").Path(deck))
t0 = time.perf_counter()
out = _shell._answer(text, basis=basis)
wall = time.perf_counter() - t0
z = [[s.impedance.real, s.impedance.imag] for run in out[1] for s in run.sources]
print(json.dumps({"wall": wall, "z": z, "file": momwire.__file__}))
