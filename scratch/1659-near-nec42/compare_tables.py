"""Compare the NE/NH tables and the input impedance of two NEC printouts.

    python compare_tables.py A.out B.out          per-table medians
    python compare_tables.py --fit A.out B.out    one complex factor per table

Per table: the median over points of |F_a - F_b| / |F_b| (vector norm over
the three components) and the median magnitude ratio |F_a| / |F_b|. With
``--fit``, the complex factor alpha minimising |a - alpha b| over the table
and the residual left after it: a difference in the solved current moves
every table of a deck by about one factor, a difference in one reading
does not.
"""

import cmath
import math
import re
import sys

import numpy as np

_NUMBER = re.compile(r"-?\d\.\d+E[+-]\d\d")
# a NEC-4.2/NEC-5 row (E-format location) or a NEC-2 row (fixed-point)
_ROW = re.compile(
    r"^\s+(-?\d\.\d{4}E[+-]\d\d|-?\d+\.\d{4}\s+-?\d+\.\d{4}\s+-?\d+\.\d{4})\s"
)


def parse(path):
    lines = open(path, errors="replace").read().splitlines()
    tables, z, i = [], None, 0
    while i < len(lines):
        line = lines[i]
        if "ANTENNA INPUT PARAMETERS" in line and z is None:
            for row in lines[i + 1 : i + 8]:
                cells = _NUMBER.findall(row)
                if len(cells) >= 9 and row.split()[0].isdigit():
                    z = complex(float(cells[4]), float(cells[5]))
                    break
        if "NEAR ELECTRIC FIELDS" in line or "NEAR MAGNETIC FIELDS" in line:
            kind = "E" if "ELECTRIC" in line else "H"
            j = i + 1
            while j < len(lines) and not _ROW.match(lines[j]):
                j += 1
            rows = []
            while j < len(lines) and _ROW.match(lines[j]):
                v = [float(x) for x in lines[j].split()]
                field = [
                    v[3 + 2 * c] * cmath.exp(1j * math.radians(v[4 + 2 * c]))
                    for c in range(3)
                ]
                rows.append((v[:3], field))
                j += 1
            points = np.array([r[0] for r in rows])
            tables.append((kind, points, np.array([r[1] for r in rows])))
            i = j
            continue
        i += 1
    return z, tables


def main(argv):
    fit = "--fit" in argv
    a_path, b_path = [a for a in argv if a != "--fit"]
    za, ta = parse(a_path)
    zb, tb = parse(b_path)
    if za is not None and zb is not None:
        print(f"Z a={za}  b={zb}  rel={abs(za - zb) / abs(zb):.3g}")
    assert len(ta) == len(tb), (len(ta), len(tb))
    for (kind, pa, fa), (_, pb, fb) in zip(ta, tb, strict=True):
        assert np.allclose(pa, pb, atol=1e-3, rtol=1e-4)
        head = f"{kind} z0={pa[0][2]:+.3g} n={len(pa):3d}"
        if fit:
            a, b = fa.ravel(), fb.ravel()
            alpha = np.vdot(b, a) / np.vdot(b, b)
            resid = np.linalg.norm(a - alpha * b) / np.linalg.norm(a)
            arg = np.degrees(np.angle(alpha))
            print(f"{head} |alpha|={abs(alpha):.4f} arg={arg:+.2f} resid={resid:.2e}")
            continue
        rel = np.linalg.norm(fa - fb, axis=1) / np.linalg.norm(fb, axis=1)
        ratio = np.linalg.norm(fa, axis=1) / np.linalg.norm(fb, axis=1)
        print(
            f"{head} median={np.median(rel):.2e} max={rel.max():.2e} "
            f"|a|/|b| med={np.median(ratio):.4f}"
        )


if __name__ == "__main__":
    main(sys.argv[1:])
