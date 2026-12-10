"""Dump the route's compact Z (sector rows) and the dense Z for a deck (momwire#2318).

Usage: python zdump.py DECK OUTPREFIX   (crossing_cheb off; rotational_symmetry
on for the route rows, which are read off the solver's own map)."""

import os
import sys
import warnings

import numpy as np

os.environ["MOMWIRE_X_CROSSING_CHEB"] = "0"
os.environ["MOMWIRE_X_ROTATIONAL_SYMMETRY"] = "1"
from momwire import _rotational_symmetry  # noqa: E402
from momwire.deck import build_solver, parse  # noqa: E402

warnings.simplefilter("ignore")
text = open(sys.argv[1]).read()
cap = {}
orig = _rotational_symmetry.sector_fill


def grab(solver, geom, supp_seg, polys, *a, **k):
    Z, row_of = orig(solver, geom, supp_seg, polys, *a, **k)
    cap["Z"] = np.array(Z)
    cap["dense"] = solver._compute_Z_operator(geom, supp_seg, polys)
    cap["row_of"] = row_of
    return Z, row_of


_rotational_symmetry.sector_fill = grab
s = build_solver(parse(text), basis="bs2").solver
y = s.compute_port_solution().y
np.savez(
    sys.argv[2], Z=cap["Z"], dense=cap["dense"], row_of=cap["row_of"], y=np.ravel(y)
)
held = np.flatnonzero(cap["row_of"] >= 0)
d = cap["dense"][held]
rel = np.abs(cap["Z"] - d).max() / np.abs(d).max()
print(os.path.basename(sys.argv[1]), "route-vs-dense rows rel", rel)
