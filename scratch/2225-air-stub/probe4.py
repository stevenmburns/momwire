"""momwire#2225 probe 4: bs2 knot feed (uncut) vs node gap (cut) on a mesh ladder.

argv: deck(A|B) z_end mults spelling(seam|cut|uncut) basis
"""

import sys
import warnings
from momwire.deck._nec5 import parse_nec5
from momwire.dropin.nec5 import _serve as S


def deck(name, z, m):
    if name == "A":
        n1, n2, gn, fr, r, x, zz = (
            21 * m,
            3 * m,
            "GN 2 0 0 0 13.0 0.005",
            7.1,
            0.001,
            5.0,
            -0.3,
        )
    else:
        n1, n2, gn, fr, r, x, zz = (
            15 * m,
            5 * m,
            "GN 2 0 0 0 5.0 0.001",
            14.2,
            0.0015,
            3.0,
            -0.5,
        )
    return (
        "\n".join(
            [
                f"CE momwire#2225 ladder {name} x{m}",
                f"GW 1 {n1} {-x} 0. {zz} {x} 0. {zz} {r}",
                f"GW 2 {n2} {x} 0. {zz} {x} 0. {z!r} {r}",
                "GE -1",
                gn,
                f"FR 0 1 0 0 {fr} 0.",
                f"EX 0 1 {(n1 + 1) // 2} 0 1. 0.",
                "XQ 0",
                "EN",
            ]
        )
        + "\n"
    )


name, ze, mults, spelling, basis = (
    sys.argv[1],
    float(sys.argv[2]),
    [int(v) for v in sys.argv[3].split(",")],
    sys.argv[4],
    sys.argv[5],
)
if spelling != "seam":
    # "uncut": the knot delta gap the seam gave a crossing deck before the
    # fix (bs2 out of `_CUT_SPELLING`); "cut": the node gap on the cut card
    ob = S.build_mesh
    force = spelling == "uncut"

    def bm(deck, structure, *, solver_class=S.BSplineSolver):
        saved = S._CUT_SPELLING
        S._CUT_SPELLING = () if force else (S.BSplineSolver,)
        try:
            return ob(deck, structure, solver_class=solver_class)
        finally:
            S._CUT_SPELLING = saved

    S.build_mesh = bm
for m in mults:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        v = S.serve(parse_nec5(deck(name, ze, m)), basis=basis).sources[0].impedance
    print(
        f"{name} z={ze:+.0e} x{m:<3d} {spelling:6s} {basis:8s} {v.real:10.4f} {v.imag:+10.4f}j",
        flush=True,
    )
