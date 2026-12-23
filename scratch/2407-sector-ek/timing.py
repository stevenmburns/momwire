"""momwire#2407: wall time of the sector route against the dense solve on
agree.py's deck A (16 buried radials, the riser fed with feed_break on, so
the buried break engages exact_kernel="auto"). Construction plus
compute_impedance, interleaved dense / sector, median of 3."""

import statistics
import sys
import time
import warnings

sys.path.insert(0, "scratch/2407-sector-ek")

import numpy as np  # noqa: E402

from agree import deck_a  # noqa: E402
from momwire import BSplineSolver  # noqa: E402


def once(n_rad_seg, rot):
    t = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s = BSplineSolver(
            **deck_a(16, n_rad_seg),
            feed_break=True,
            exact_kernel="auto",
            rotational_symmetry=rot,
        )
        z = complex(np.atleast_1d(s.compute_impedance()[0])[0])
    dt = time.perf_counter() - t
    assert s.exact_kernel is True
    assert (s._rotational_map is not None) == rot
    return dt, z


for n_rad_seg in [int(a) for a in sys.argv[1:]] or [12, 40]:
    once(n_rad_seg, False)  # warm the caches either route reads
    once(n_rad_seg, True)
    times = {False: [], True: []}
    zs = {}
    for _ in range(3):
        for rot in (False, True):
            dt, z = once(n_rad_seg, rot)
            times[rot].append(dt)
            zs[rot] = z
    md, ms_ = statistics.median(times[False]), statistics.median(times[True])
    print(
        f"16 radials x {n_rad_seg} segs ({16 * n_rad_seg + 23} segments): "
        f"dense {md:.3f} s {['%.3f' % t for t in times[False]]} | "
        f"sector {ms_:.3f} s {['%.3f' % t for t in times[True]]} | "
        f"x{md / ms_:.1f} | rel dZ {abs(zs[True] - zs[False]) / abs(zs[False]):.1e}",
        flush=True,
    )
