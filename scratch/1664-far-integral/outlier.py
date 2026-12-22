"""momwire#1664: resample-64 check of one outlier deck.

Run while the integral was briefly an opt-in switch on this branch (the
variable named below, squashed out of the history since). The integral is
the default now, so this script no longer runs as written. corpus.jsonl is its output and stays the record.
The default-path record is golden_deltas.py over the regenerated goldens.
"""

import os
import sys
from momwire import _element_currents as EC
import corpus as C

slot, basis, path = sys.argv[1], sys.argv[2], sys.argv[3]
text = open(path).read()
os.environ.pop("MOMWIRE_X_FAR_SEGMENT_INTEGRAL", None)
off = C.render(slot, basis, text)
os.environ["MOMWIRE_X_FAR_SEGMENT_INTEGRAL"] = "1"
on = C.render(slot, basis, text)
os.environ.pop("MOMWIRE_X_FAR_SEGMENT_INTEGRAL", None)
orig = EC._ElementCurrents.far_elements


def resampled(self, coeffs):
    m, mo, _n, _d = self.element_currents(coeffs, subdiv=64)
    return m, mo


EC._ElementCurrents.far_elements = resampled
fine = C.render(slot, basis, text)
ro, rn, rf = C.rows(off), C.rows(on), C.rows(fine)
good = [
    i for i in ro if ro[i] > -900 and rn.get(i, -999) > -900 and rf.get(i, -999) > -900
]
print(path.split("/")[-1], slot, basis)
print(" max|on - resample64|  =", max(abs(rn[i] - rf[i]) for i in good))
print(" max|off - resample64| =", max(abs(ro[i] - rf[i]) for i in good))
print(
    " gmax off/on/resample64:",
    max(ro[i] for i in good),
    max(rn[i] for i in good),
    max(rf[i] for i in good),
)
for out, name in ((off, "off"), (on, "on"), (fine, "fine")):
    for ln in out.splitlines():
        if "AVERAGE POWER GAIN" in ln:
            print(" ", name, ln.strip()[:40])
print(
    " ground:",
    [l.strip() for l in text.splitlines() if l.startswith(("GN", "GA", "GW", "GE"))][
        :6
    ],
)
