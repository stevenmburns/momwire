"""momwire#2253: the column twin's fresh head + mid entries held by one call
whose columns share cache keys (`FreshHold` in _near_interface_core.cpp).

    shared_keys_probe.py R L THREADS

One `near_interface_six_columns` call over R distinct rho, each repeated L
times (np.tile: the L copies are L consecutive runs, as a labelled end span
lays out its (label, rho) columns), one member per column at z = 0.05,
z' = -0.05, through a fresh 16 MiB `ColumnCache`. Prints the cache's
`fresh_peak` (the most fresh entry bytes the call held at once), how many it
dropped early, and the process peak RSS.
"""

from __future__ import annotations

import resource
import sys

import numpy as np

from momwire import _near_interface as ni


def main():
    R, L, nt = (int(x) for x in sys.argv[1:4])
    nia = ni._nia
    k_p, k_m = 0.148801, 0.587201 - 0.238666j  # 7.1 MHz over 13 / 5 mS/m
    rho = np.tile(np.linspace(0.01, 12.0, R), L)
    off = np.arange(rho.size + 1, dtype=np.intp)
    z = np.full(rho.size, 0.05)
    zp = np.full(rho.size, -0.05)
    cache = nia.ColumnCache(16 << 20)
    nia.near_interface_six_columns(
        k_p,
        k_m,
        rho,
        off,
        z,
        zp,
        8.0,
        0,
        float(ni._DETOUR),
        nt,
        ni._GX,
        ni._GW,
        cache=cache,
    )
    print(
        f"R {R} L {L} threads {nt} columns {rho.size} "
        f"fresh_peak {cache.fresh_peak / 2**20:.1f} MiB dropped {cache.dropped} "
        f"peak_rss {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss >> 10} MB"
    )


if __name__ == "__main__":
    main()
