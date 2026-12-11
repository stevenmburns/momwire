"""Is the same-edge offset moments' reuse the whole of reuse+rot's
difference from rot? (momwire#2322)

Usage: python offset.py DECK...   reuse+rot with `_offset_reuse` off,
against rot alone.
"""

import json
import os
import sys
import warnings

import numpy as np

from momwire.deck import build_solver, parse
from probe import CFGS, solve

warnings.simplefilter("ignore")
for path in sys.argv[1:]:
    text = open(path).read()
    out = {"deck": os.path.basename(path)}
    z_rot = solve(text, CFGS["rot"])[1]
    os.environ.update(CFGS["reuse+rot"])
    s = build_solver(parse(text), basis="bs2").solver
    s._offset_reuse = False
    z = np.linalg.inv(np.atleast_2d(np.array(s.compute_port_solution().y)))
    out["no_offset_bits_vs_rot"] = bool(np.array_equal(z, z_rot))
    out["rel"] = float(np.max(np.abs(z - z_rot)) / np.max(np.abs(z_rot)))
    print(json.dumps(out), flush=True)
