import time
import resource
import sys
import numpy as np
from momwire import _near_interface as ni, _ground_refl

D = float(sys.argv[1])
f = float(sys.argv[2]) * 1e6
k_p = 2 * np.pi * f / 299792458.0
soil = _ground_refl.eps_tilde((13.0, 0.005), 2 * np.pi * f, 8.8541878128e-12)
k_m = ni.k_medium(complex(soil), k_p)
ni._CROSSING_TABLE_D = D
h, n = ni.crossing_table_grid(k_p)
t = time.perf_counter()
v = np.asarray(
    ni._nia.crossing_table_build(
        k_p, k_m, h, n, ni._LAM_MULT, ni._COLUMN_P, ni._DETOUR, 2, ni._GX, ni._GW
    )
)
dt = time.perf_counter() - t
print(
    f"D={D} f={f / 1e6} n={list(n)} nodes={int(np.prod(n))} bytes={v.nbytes / 1e6:.1f}MB build={dt:.2f}s T2 maxrss={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e3:.0f}MB",
    flush=True,
)
