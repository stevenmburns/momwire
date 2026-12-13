"""momwire#2225 probe 5: the pre-fix seam (crossing deck -> uncut knot gap) replayed
on the branch by wrapping build_mesh, to print 'before' rows."""

import runpy
from momwire.dropin.nec5 import _serve as S

ob = S.build_mesh


def bm(deck, structure, *, solver_class=S.BSplineSolver):
    saved = S._CUT_SPELLING
    if S._crossing_nodes(deck):
        S._CUT_SPELLING = ()
    try:
        return ob(deck, structure, solver_class=solver_class)
    finally:
        S._CUT_SPELLING = saved


S.build_mesh = bm
runpy.run_path("scratch/2225-air-stub/probe1.py", run_name="__main__")
