"""exe_compare's python-against-launcher check at auto threads (momwire#2300).

`python` runs on every core; the launcher's resident server answers at
`cores // busy workers` threads, and BLAS's summation order follows that count.
So the two are one Python at different thread counts and differ, run to run,
only in the columns that sit at round-off. The gate holds them within
PRINTOUT_RTOL_AUTO_THREADS there; at a fixed count they stay byte for byte.

The bar is read out of exe_compare.py's source, not imported (importing it
pins this process's CPU environment and loads numpy), as
tests/test_standalone_nopython.py reads its platform bars.
"""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path

SPLIT = Path(__file__).resolve().parents[1] / "scripts" / "core_split"

# Line pairs (python, launcher) measured flipping on three fixture
# decks, whole lines as the printouts carry them.
FLIPS = {
    "ground_rod_efhw_wa7ark": (
        b"   7   209 1  7.1263E+01  2.4095E+00  7.1263E-09  2.4095E-10  1.0000E+10  0.0000E+00  1.0000E-10  0.0000E+00  2.5421E-07\n",
        b"   7   209 1  7.1263E+01  2.4095E+00  7.1263E-09  2.4095E-10  1.0000E+10 -6.2246E-08  1.0000E-10  7.2464E-28  2.5421E-07\n",
    ),
    "wl_ld5_tag0_nt_pins_free_0215": (
        b"  21   207 1  3.6248E-02 -7.2755E-01  3.6248E-12 -7.2755E-11  1.0000E+10  9.5137E-08  1.0000E-10 -5.5377E-28  2.6532E-11\n",
        b"  21   207 1  3.6248E-02 -7.2755E-01  3.6248E-12 -7.2755E-11  1.0000E+10 -0.0000E+00  1.0000E-10  5.5377E-28  2.6532E-11\n",
    ),
    "wl_ld5_tag0_nt_gyrator_free_0185": (
        b"   2    90 1  5.9929E+01 -2.7729E+01  7.0711E-01  6.9257E-10  8.4752E+01 -3.9214E+01  9.7185E-03  4.4967E-03  2.1188E+01\n",
        b"   2    90 1  5.9929E+01 -2.7729E+01  7.0711E-01  6.9253E-10  8.4752E+01 -3.9214E+01  9.7185E-03  4.4967E-03  2.1188E+01\n",
    ),
}


def _bar() -> float:
    for node in ast.parse((SPLIT / "exe_compare.py").read_text()).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "PRINTOUT_RTOL_AUTO_THREADS"
            for t in node.targets
        ):
            return float(ast.literal_eval(node.value))
    raise AssertionError("exe_compare.py no longer defines PRINTOUT_RTOL_AUTO_THREADS")


def _tolerance():
    spec = importlib.util.spec_from_file_location(
        "core_split_printout_tolerance_2300", SPLIT / "printout_tolerance.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_round_off_flips_are_inside_the_bar():
    pt, bar = _tolerance(), _bar()
    for name, (python, launcher) in FLIPS.items():
        q = pt.ratio(python, launcher)
        assert q is not None and 0.0 < q <= bar, (name, q, bar)


def test_the_bar_is_not_a_blanket():
    # a real difference, 0.2 % in a 1e10-ohm load's real part, is far outside
    pt, bar = _tolerance(), _bar()
    python, launcher = FLIPS["ground_rod_efhw_wa7ark"]
    wrong = launcher.replace(b"1.0000E+10", b"1.0020E+10")
    assert pt.ratio(python, wrong) > 1e3 * bar
    # and the bar sits many decades inside the printed digits
    assert bar <= 1e-12
