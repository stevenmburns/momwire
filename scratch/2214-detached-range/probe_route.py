"""momwire#2214 route cost on r12: bs2/sg cold (table filled) and warm (table
in memory) against razor2p's direct cross blocks; the table's own fill time
and node count; and the number of cross-medium point pairs bs2's quadrature
would hand a direct evaluator instead."""

import json
import time
import warnings

from momwire import _sommerfeld_transmitted as trans
from momwire._sommerfeld import _GRID_CACHE
from momwire.deck._nec5 import parse_nec5
from momwire.dropin.nec5._serve import serve

warnings.simplefilter("ignore")
text = open("decks/r12.nec").read()
calls = []
_orig = trans._six_integrals_transmitted_many


def counting(*a, **k):
    calls.append(len(a[2]))
    return _orig(*a, **k)


trans._six_integrals_transmitted_many = counting
fill_t = []
_init = trans.TransmittedGrid.__init__


def timed_init(self, *a, **k):
    t0 = time.perf_counter()
    _init(self, *a, **k)
    fill_t.append((time.perf_counter() - t0, self.nodes, self._vals.nbytes))


trans.TransmittedGrid.__init__ = timed_init
out = {}
for basis in ("bs2", "sg", "razor2p"):
    for run in ("cold", "warm"):
        if run == "cold":
            _GRID_CACHE.clear()
        calls.clear()
        fill_t.clear()
        t0 = time.perf_counter()
        serve(parse_nec5(text), basis=basis)
        out[f"{basis}_{run}"] = {
            "s": round(time.perf_counter() - t0, 3),
            "contour_points": sum(calls),
            "table": fill_t[:],
        }
print(json.dumps(out, indent=1))

# The pairs a direct evaluator would be handed: serve_plan's own cross-medium
# point sets (the union of every rule the fill queries).
from momwire import _below_interface as bi  # noqa: E402

sizes = []
_plan = bi.serve_plan


def spy(*a, **k):
    names = _plan.__code__.co_varnames[: _plan.__code__.co_argcount]
    args = dict(zip(names, a)) | k
    sizes.append((len(args["obs_a"]), len(args["obs_b"])))
    return _plan(*a, **k)


bi.serve_plan = spy
for basis in ("bs2", "sg"):
    sizes.clear()
    _GRID_CACHE.clear()
    serve(parse_nec5(text), basis=basis)
    print(basis, "cross point pairs", [(na, nb, na * nb) for na, nb in sizes])
