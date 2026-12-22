"""momwire#2182: SG through the EZNEC entry on the hairpin, by bridge segment
count and gap: where rcond falls between eps and the bar."""

import sys
import warnings

from momwire import _lapack
from momwire.dropin.nec5 import _shell

seen = []
real = _lapack._warn_ill


def spy(rcond, dtype, x, stacklevel=4):
    seen.append(float(rcond))
    return real(rcond, dtype, x, stacklevel=stacklevel + 1)


_lapack._warn_ill = spy


def deck(nb, gap, radius=0.001):
    return f"""CM invented hairpin
CE
GW 1,21,0.,-5.,8.,0.,5.,8.,{radius}
GW 2,{nb},0.,5.,8.,{gap},5.,8.,{radius}
GW 3,21,{gap},5.,8.,{gap},-5.,8.,{radius}
GE 0,-1
FR 0,1,0,0,14.9896229
GN -1
EX 4,1,11,0,1.,0.
XQ 0
EN
"""


for basis in sys.argv[1:] or ["sg"]:
    for gap in (0.002, 0.005, 0.02):
        for nb in (1, 2, 3, 5, 9):
            seen.clear()
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                out = _shell.render(deck(nb, gap), basis=basis)
            cats = sorted({w.category.__name__ for w in caught} - {"RazorFarMeshClass"})
            print(
                f"{basis} gap={gap} nb={nb} h/a={gap / nb / 0.001:.3g} rconds={[f'{r:.2e}' for r in seen]} warned={cats} err={'NEC ERROR' in out}",
                flush=True,
            )
