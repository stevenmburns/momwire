"""momwire#2314 v2 re-run (2026-12-19): the study's sweep (`sweep.py`) and
thick-wire rungs (`thick.py`) on the re-cut branch, i.e. today's main plus
the radius term. P1 (`engines.floor(0.0)`) zeroes the metre term only, so
here it zeroes the radius term too; the `unpatched` column is the production
verdict with both terms in place.

    python rerun_v2.py sweep --a 0.001 --delta 0.05 --f 7 --out F.json
    python rerun_v2.py thick --a 0.004 --delta 0.05 --f 7 --out F.json
"""

from __future__ import annotations

import sys
from contextlib import contextmanager
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "2209-many-radials"))
sys.path.insert(0, str(HERE))

import engines  # noqa: E402

_floor = engines.floor


@contextmanager
def floor(sep):
    from momwire import _below_interface as bi

    orig = bi.MIN_CROSSING_NODE_SEPARATION_RADII
    bi.MIN_CROSSING_NODE_SEPARATION_RADII = 0.0
    try:
        with _floor(sep):
            yield
    finally:
        bi.MIN_CROSSING_NODE_SEPARATION_RADII = orig


engines.floor = floor

import sweep  # noqa: E402

if __name__ == "__main__":
    kind = sys.argv.pop(1)
    if kind == "thick":
        import thick

        a = float(sys.argv[sys.argv.index("--a") + 1])
        sweep.LADDER = tuple(k * a for k in thick.K)
    sweep.main()
