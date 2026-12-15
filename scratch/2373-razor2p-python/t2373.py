"""momwire#2373: one Python-route answer through the drop-in's `render`, as the
issue's harness ran it. Prints the import and solve wall, the solve's CPU
time, and a hash of the printout with its timing and version lines dropped
(the byte-identity check). usage: t2373.py DECK BASIS"""

import hashlib
import io
import re
import sys
import time
from contextlib import redirect_stderr

t0 = time.perf_counter()
from momwire.dropin.nec5._shell import render  # noqa: E402

ti = time.perf_counter() - t0
deck, basis = sys.argv[1], sys.argv[2]
text = open(deck).read()
err = io.StringIO()
c0 = time.process_time()
t = time.perf_counter()
with redirect_stderr(err):
    out = render(text, basis=basis)
w = time.perf_counter() - t
cpu = time.process_time() - c0
# printout bytes without timing/date lines, for byte identity
body = "\n".join(
    ln
    for ln in out.splitlines()
    if not re.search(r"TIME|DATE|FILL=|RUN TIME|momwire \d", ln)
)
h = hashlib.sha256(body.encode()).hexdigest()[:12]
print(f"import={ti:.3f} solve={w:.3f} cpu={cpu:.3f} sha={h}")
