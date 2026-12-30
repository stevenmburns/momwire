"""Cold end-to-end wall time of one deck through the NEC-5 drop-in (momwire#2525 item 3).

python e2e.py BASIS DECK
"""

import sys
import time

t0 = time.perf_counter()
from momwire.dropin.nec5._shell import render  # noqa: E402

t1 = time.perf_counter()
out = render(open(sys.argv[2]).read(), basis=sys.argv[1])
t2 = time.perf_counter()
print(f"import {t1 - t0:.2f} s  render {t2 - t1:.2f} s  {sys.argv[1]} {sys.argv[2]}")
