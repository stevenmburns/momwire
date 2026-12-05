"""momwire#2253: process CPU time of the column twin, for paired base/head
runs on a box that is not quiet (CPU time moves less than wall under
contention). One thread.

    cpu_bench.py twin N      one twin call over N distinct-rho one-member
                             columns, every one a miss (the plan's worst case:
                             a count and a queue step per column)
    cpu_bench.py fill        the #2237 radial 16 deck through serve
"""

from __future__ import annotations

import json
import sys
import time
import warnings

import numpy as np


def main():
    from momwire import _near_interface as ni

    if sys.argv[1] == "twin":
        n = int(sys.argv[2])
        nia = ni._nia
        rho = np.linspace(0.01, 12.0, n)
        off = np.arange(n + 1, dtype=np.intp)
        z, zp = np.full(n, 0.05), np.full(n, -0.05)
        cache = nia.ColumnCache(16 << 20)
        t, c = time.perf_counter(), time.process_time()
        nia.near_interface_six_columns(
            0.148801,
            0.587201 - 0.238666j,
            rho,
            off,
            z,
            zp,
            8.0,
            0,
            float(ni._DETOUR),
            1,
            ni._GX,
            ni._GW,
            cache=cache,
        )
        print(
            json.dumps(
                dict(
                    case=f"twin{n}",
                    cpu_s=time.process_time() - c,
                    wall_s=time.perf_counter() - t,
                )
            )
        )
        return
    sys.path.insert(0, "scratch/2237-triple-memo")
    import run
    from momwire.deck._nec5 import parse_nec5
    from momwire.dropin.nec5._serve import serve

    warnings.simplefilter("ignore")
    text = run.make("radial", 16, 0.001)
    t, c = time.perf_counter(), time.process_time()
    serve(parse_nec5(text), basis="bspline")
    print(
        json.dumps(
            dict(
                case="radial16",
                cpu_s=time.process_time() - c,
                wall_s=time.perf_counter() - t,
            )
        )
    )


if __name__ == "__main__":
    main()
