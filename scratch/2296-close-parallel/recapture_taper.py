"""momwire#2296: re-capture the momwire columns of tests/golden_taper_nec5.py
through scripts/capture_taper_nec5_lane.py's own builders and writer, with
the NEC-5 and nec2c columns read back from the current golden instead of
re-running the binaries (they are external oracles: the close-pair rule
cannot move them, and the licensed binary is not on this box).

    python scratch/2296-close-parallel/recapture_taper.py
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))

import capture_taper_nec5_lane as cap  # noqa: E402
import golden_taper_nec5 as old  # noqa: E402

_matched, _sin, _kern = cap.matched_rung, cap.sin_rung, cap.kernel_a_rung
_nsec_ward = cap.WARD_NSEC


def _oracle(value):
    def f(_deck):
        return value

    return f


def matched_rung(name, n_per_sec):
    ntot = n_per_sec * len(cap.GEOMS[name]["sections"])
    (row,) = [r for r in old.TAPER_LADDERS[name] if r[0] == ntot]
    cap.nec5_z = _oracle(row[1])
    return _matched(name, n_per_sec)


def sin_rung(name, n_per_sec):
    ntot = n_per_sec * len(cap.GEOMS[name]["sections"])
    (row,) = [r for r in old.SIN_NEC2C_LADDERS[name] if r[0] == ntot]
    cap.nec2c_z = _oracle(row[2])
    return _sin(name, n_per_sec)


def kernel_a_rung(n_per_sec):
    ntot = n_per_sec * _nsec_ward
    (row,) = [r for r in old.KERNEL_ID_PATH_A if r[0] == ntot]
    cap.nec5_z = _oracle(row[2])
    return _kern(n_per_sec)


cap.matched_rung = matched_rung
cap.sin_rung = sin_rung
cap.kernel_a_rung = kernel_a_rung
cap.main()
