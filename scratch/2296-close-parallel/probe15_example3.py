"""momwire#2296: the 4nec2 EXAMPLE3 fixture (Sommerfeld ground) on bs2 through
the drop-in shell, the close-pair rule off at n_qp_pair 8 / 32 / 64 and on
at the default, to place the moved pin against its quadrature limit."""

import sys
import tempfile
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests"))

from test_eznec_4nec2_1488 import EXAMPLE3, _impedance  # noqa: E402

from momwire import _bspline_close_pairs as cp  # noqa: E402
from momwire import bspline  # noqa: E402
from momwire.dropin.nec5 import _shell  # noqa: E402

warnings.simplefilter("ignore")
_init = bspline.BSplineSolver.__init__
Q = [None]


def init(self, *a, **kw):
    if Q[0] is not None:
        kw["n_qp_pair"] = Q[0]
    _init(self, *a, **kw)


bspline.BSplineSolver.__init__ = init
deck = EXAMPLE3 / "EXAMPLE3.inp"


def z():
    out = Path(tempfile.mkdtemp()) / "x.out"
    _shell.run(deck, out, basis="bs2")
    return _impedance(out.read_bytes())


cp.ENABLED = False
off = {}
for q in (None, 32, 64):
    Q[0] = q
    off[q] = z()
    print(f"rule off q={q or 'default'}: {off[q]}", flush=True)
cp.ENABLED = True
Q[0] = None
print(f"rule on  q=default: {z()}", flush=True)
