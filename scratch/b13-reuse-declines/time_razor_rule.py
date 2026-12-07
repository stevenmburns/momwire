"""Warm razor fill per frequency, reuse off vs on with the cost rule lifted,
on turned LPDAs (momwire#2047): whether the rule's verdict matches the
measured gain. python time_razor_rule.py K NSEGS"""

import statistics
import sys
import time
import warnings


sys.path.insert(0, ".")
from probe_razor import turned  # noqa: E402

from momwire import razor  # noqa: E402
from momwire._accel import acc  # noqa: E402
from momwire.razor import RazorSolver  # noqa: E402

warnings.simplefilter("ignore")
k, nsegs = int(sys.argv[1]), int(sys.argv[2])
acc.razor_reuse_set_cost_rule(False)
fill = {}
orig = RazorSolver._assemble_Z_from_prepared


def timed(self, *a, **kw):
    t0 = time.perf_counter()
    out = orig(self, *a, **kw)
    fill.setdefault(self._pair_reuse, []).append(time.perf_counter() - t0)
    return out


RazorSolver._assemble_Z_from_prepared = timed
for rep in range(5):
    for mode in (False, True):
        for lam in (2.0, 2.02, 2.04):
            s = RazorSolver(
                wires=turned(k),
                nsegs=nsegs,
                wire_radius=0.003,
                wavelength=lam,
                nec5_quadrature=True,
                extended_kernel=True,
                pair_reuse=mode,
            )
            s.compute_port_solution()
off = statistics.median(fill[False][3:])
on = statistics.median(fill[True][3:])
st = razor._PAIR_REUSE_STATS[0]
P = (30 * nsegs) ** 2
pred = (1.25 * st["rep_evals"] + 1250 * st["groups"]) / P
print(
    f"k={k} nsegs={nsegs} off {off * 1e3:.2f} ms on {on * 1e3:.2f} ms on/off {on / off:.2f} (fill incl. assembly); rule {pred:.2f} (kernel share)"
)
