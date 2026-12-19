"""momwire#2215: does a deck's fill read the transmitted table? Counts
`TransmittedGrid` constructions and `get_grid_below_above` calls while the
drop-in renders it (cache off)."""

import sys
import warnings
import collections

warnings.simplefilter("ignore")
from momwire import _sommerfeld_transmitted as trans  # noqa: E402 - imported after the in-process patch above

calls = collections.Counter()
orig_init = trans.TransmittedGrid.__init__


def init(self, *a, **k):
    calls["TransmittedGrid"] += 1
    orig_init(self, *a, **k)
    calls[
        f"lattice n_r={self.n_r} n_th={self.n_th} subdiv={getattr(self, 'r_subdiv', 1)}x{getattr(self, 'th_subdiv', 1)}"
    ] += 1


trans.TransmittedGrid.__init__ = init
og = trans.get_grid_below_above


def gg(*a, **k):
    calls["get_grid_below_above"] += 1
    return og(*a, **k)


trans.get_grid_below_above = gg
from momwire.dropin.nec5._shell import render  # noqa: E402 - imported after the in-process patch above

render(open(sys.argv[1]).read(), basis=sys.argv[2])
print(sys.argv[1], sys.argv[2], dict(calls))
