"""Cost of breaking a fully loaded wire: n segments, a load on each."""

import resource
import sys
import time

from rules import np, solve

n, rule = int(sys.argv[1]), sys.argv[2]
h = 10.0 / n
w = [np.array([(0, -5.0, 0.0), (0, 5.0, 0)])]
p = [(0, (k + 0.5) * h, 1.0 * (k == n // 2)) for k in range(n)]
t = time.time()
Y, nb, nu, _ = solve(
    rule, w, [[n]], p, 14.2e6, 1e-4, dict.fromkeys(range(n), 100.0), (n // 2,)
)
print(
    n,
    rule,
    "breaks",
    nb,
    "unknowns",
    nu,
    f"{time.time() - t:.2f} s",
    resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024,
    "MB",
)
