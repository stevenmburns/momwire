"""momwire#2225 probe 2: variants switched by argv[4] (fresh process per variant).

kcl   : every crossing junction keeps its KCL row (as two-radius / node-gap decks do)

Run on main before the fix, with a third variant `cut` that passed
`crossing=False` to `build_mesh`; the fix removed that keyword, and `cut`
is now what the seam does unasked.
"""

import runpy
import sys

from momwire import bspline

variant = sys.argv[4] if len(sys.argv) > 4 else "none"

if variant == "kcl":
    orig = bspline.BSplineSolver._kcl_row_junctions

    def kcl(self):
        grounded = self._grounded_junctions()
        closed = set(self._crossing_junctions())
        return [
            j for j in range(len(self.junctions)) if j not in grounded or j in closed
        ]

    bspline.BSplineSolver._kcl_row_junctions = kcl
    o2 = bspline.BSplineSolver._build_basis_polynomials

    def bbp(self, geom):
        bspline._BASIS_POLY_CACHE.clear()
        return o2(self, geom)

    bspline.BSplineSolver._build_basis_polynomials = bbp
sys.argv = sys.argv[:4]
runpy.run_path("scratch/2225-air-stub/probe1.py", run_name="__main__")
