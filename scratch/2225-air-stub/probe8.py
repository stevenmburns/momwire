"""momwire#2225 probe 8: ladders on crossing decks fed at an interior node.

G (buried feed): a buried radial pair (x -4..4 at z = -0.3, joined at its
middle node) under a vertical rising through the plane to z = 5, fed at a
buried node of the radial. H (air feed): the same, fed at an air node of the
vertical. Invented. Mesh x m; spelling as in probe 4 (seam | uncut).
argv: decks mults spelling basis
"""

import sys
import warnings

from momwire.deck._nec5 import parse_nec5
from momwire.dropin.nec5 import _serve as S


def deck(name, m):
    n1, n2, n3 = 8 * m, 2 * m, 10 * m
    if name == "F1":  # probe 7's F1: the riser lands MID-segment of the radial
        n1 = 9 * m
    ex = {"G": f"EX 0 1 {2 * m} 0 1. 0.", "H": f"EX 0 3 {4 * m} 0 1. 0."}.get(
        name, f"EX 0 1 {3 * m} 0 1. 0."
    )
    return (
        "\n".join(
            [
                f"CE momwire#2225 {name} x{m}",
                f"GW 1 {n1} -4. 0. -0.3 4. 0. -0.3 0.001",
                f"GW 2 {n2} 0. 0. -0.3 0. 0. 0. 0.001",
                f"GW 3 {n3} 0. 0. 0. 0. 0. 5. 0.001",
                "GE -1",
                "GN 2 0 0 0 13.0 0.005",
                "FR 0 1 0 0 14.0 0.",
                ex,
                "XQ 0",
                "EN",
            ]
        )
        + "\n"
    )


names, mults, spelling, basis = (
    sys.argv[1].split(","),
    [int(v) for v in sys.argv[2].split(",")],
    sys.argv[3],
    sys.argv[4],
)
if spelling == "uncut":
    ob = S.build_mesh

    def bm(deck, structure, *, solver_class=S.BSplineSolver):
        saved = S._CUT_SPELLING
        S._CUT_SPELLING = ()
        try:
            return ob(deck, structure, solver_class=solver_class)
        finally:
            S._CUT_SPELLING = saved

    S.build_mesh = bm
for name in names:
    for m in mults:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                v = S.serve(parse_nec5(deck(name, m)), basis=basis).sources[0].impedance
                s = f"{v.real:10.4f} {v.imag:+10.4f}j"
            except S.ServeRefusal as e:
                s = f"refused: {str(e)[:100]}"
        print(f"{name} x{m:<3d} {spelling:6s} {basis:8s} {s}", flush=True)
