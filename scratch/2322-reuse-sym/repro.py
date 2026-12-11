"""Run-to-run bit check: each config solved twice (momwire#2322).

Usage: python repro.py DECK...
"""

import json
import os
import sys
import warnings

import numpy as np

from probe import CFGS, solve

warnings.simplefilter("ignore")
for path in sys.argv[1:]:
    text = open(path).read()
    out = {"deck": os.path.basename(path)}
    for name in ("default", "reuse", "rot", "reuse+rot"):
        a = solve(text, CFGS[name])[1]
        b = solve(text, CFGS[name])[1]
        out[name + "_repeat_bits"] = bool(np.array_equal(a, b))
    print(json.dumps(out), flush=True)
