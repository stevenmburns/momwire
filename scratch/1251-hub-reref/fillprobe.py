"""Where the mast-last route fill spends its time (momwire#1251): the route
fill s row set and wall, mast first vs last, and the dense fill of each."""

import os
import sys
import time
import warnings

os.environ["MOMWIRE_X_ROTATIONAL_SYMMETRY"] = "1"
from momwire import _razor_sector  # noqa: E402
from momwire.dropin.nec5 import _serve  # noqa: E402
from momwire.dropin.nec5._shell import render  # noqa: E402

warnings.simplefilter("ignore")
for name in sys.argv[1:]:
    got = {}
    sf = _serve._solver_for

    def seen(*a, _sf=sf, _got=got, **k):
        _got["s"] = _sf(*a, **k)
        return _got["s"]

    _serve._solver_for = seen
    render(open(name).read(), basis="razor2p")
    _serve._solver_for = sf
    s = got["s"]
    geom = s._build_geometry()
    hubs = _razor_sector.Hubs(s, s._rotational_map, geom)
    r = _razor_sector.Harmonic(s._rotational_map, hubs.geom)
    rows = hubs.fill_rows(geom, r.seg_rows)
    for label, rr in (("route", rows), ("route-own", r.seg_rows)):
        t = []
        for _ in range(3):
            t0 = time.perf_counter()
            s._compute_Z_operator(geom, rows=rr, compact=True)
            t.append(time.perf_counter() - t0)
        print(name, label, rr.size, "segs", sorted(t)[1], flush=True)
    t0 = time.perf_counter()
    s._assemble_Z(geom, s.k)
    print(
        name,
        "dense",
        time.perf_counter() - t0,
        "ref wires",
        hubs.ref_wires,
        "sector0",
        s._rotational_map.sectors[0],
        flush=True,
    )
