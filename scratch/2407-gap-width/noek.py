# ruff: noqa: B023, BLE001, E402, E731, F401, F403, F405, F841 - study script, kept as it ran
# no exact kernel: the guard leaves the port smooth under h/a 8; is the gap still the stated one?
from common import _run, line, solve, CASES
import csv

for c in ("dipole", "fullwave", "endfed"):
    R = {
        (float(r["a"]), int(r["g_over_a"])): 1 / complex(float(r["G"]), float(r["B"]))
        for r in csv.DictReader(open(f"ref_{c}.csv"))
    }
    for a, m in ((1e-3, 1), (1e-3, 3), (3e-3, 1), (1e-3, 9), (3e-3, 3), (1e-2, 1)):
        z = []
        for mo in ("smooth", "break", "gap2"):
            y, h, r = solve(c, a, "centre", m, mo, exact_kernel=False)
            z.append((1 / y, r["breaks"]))
        print(
            f"{c} h/a {h / a:5.2f} "
            + " ".join(
                f"{100 * abs(q - R[a, 2]) / abs(R[a, 2]):6.2f}({b})" for q, b in z
            )
        )
