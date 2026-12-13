"""momwire#2225 probe 9: the one stable-path golden the fix moves
(tests/fixtures/stable_path_b1_2298/rf8_crossing.nec, fed at node 1 of the
vertical above a hub joined to crossing radials) on a x1/x3 ladder.
argv: mults spelling(seam|uncut) basis
"""

import re
import sys
import warnings
from pathlib import Path

from momwire.deck._nec5 import parse_nec5
from momwire.dropin.nec5 import _serve as S

TEXT = Path("tests/fixtures/stable_path_b1_2298/rf8_crossing.nec").read_text()


def scaled(m):
    def gw(mo):
        return f"GW {mo.group(1)},{int(mo.group(2)) * m},"

    t = re.sub(r"^GW (\d+),(\d+),", gw, TEXT, flags=re.M)
    return t.replace("EX 0,1,1,2,", f"EX 0,1,{m},2,")


mults, spelling, basis = (
    [int(v) for v in sys.argv[1].split(",")],
    sys.argv[2],
    sys.argv[3],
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
for m in mults:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        v = S.serve(parse_nec5(scaled(m)), basis=basis).sources[0].impedance
    print(
        f"rf8 x{m} {spelling:6s} {basis:8s} {v.real:10.4f} {v.imag:+10.4f}j", flush=True
    )
