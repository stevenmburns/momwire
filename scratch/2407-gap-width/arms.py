# ruff: noqa: B023, BLE001, E402, E731, F401, F403, F405, F841 - study script, kept as it ran
"""Every model on every cell with the shipped kernel choice ("auto").
Writes arms.csv. arms.py CASE ..."""

import csv
import sys
import time
from common import CASES, solve

RADII = (2e-5, 2e-4, 1e-3, 3e-3, 1e-2)
for case in sys.argv[1:]:
    with open(f"arms_{case}.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow("case a m spelling model h_over_a G B breaks node_gaps".split())
        t = time.time()
        for a in (1e-3, 1e-2) if case == "buried7" else RADII:
            for m in (1, 3, 9):
                for sp in ("centre", "knot", "split"):
                    for mo in ("smooth", "break", "gap1", "gap2", "gap5", "gap10"):
                        if CASES[case].get("pec") and sp == "split":
                            continue
                        try:
                            y, h, r = solve(case, a, sp, m, mo, exact_kernel="auto")
                        except Exception as ex:
                            print(
                                case,
                                a,
                                m,
                                sp,
                                mo,
                                type(ex).__name__,
                                str(ex)[:120],
                                flush=True,
                            )
                            continue
                        w.writerow(
                            [
                                case,
                                a,
                                m,
                                sp,
                                mo,
                                f"{h / a:.6g}",
                                f"{y.real:.10e}",
                                f"{y.imag:.10e}",
                                r["breaks"],
                                r["node_gaps"],
                            ]
                        )
                fh.flush()
        print(case, round(time.time() - t), flush=True)
