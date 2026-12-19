"""nec2c averages a two-dimensional pattern grid only (momwire#1611).

``RP``'s XNDA ``A`` digit asks for the AVERAGE POWER GAIN line (and with
``A = 2``, for it instead of the rows).  nec2c prints that line, and the two
blanks above it, only over a grid with at least two theta and two phi
values: a single cut prints its rows whatever the digit asks.  Measured on
the corpus's oracle (``5b4az.ae6ty.1.17``, 2026-12-19) with this module's
dipole; the portal averaged every grid until momwire#1611, whose two-RP deck
(``tests/fixtures/nec_portal/dipole_further_rp_rp``) asks for a single cut.
"""

from __future__ import annotations

import pytest

from momwire.dropin.nec2c import _portal as nec_portal
from momwire.dropin.nec2c import run_deck

_DIPOLE = "CE average gain\nGW 1 9 0. 0. -2.5 0. 0. 2.5 0.001\nGE 0\nEX 0 1 5 0 1.\n"


@pytest.fixture(autouse=True)
def _one_engine_per_test():
    with nec_portal.engine_scope():
        yield


@pytest.mark.parametrize(
    ("grid", "average", "rows"),
    [
        # measured on the oracle (1.17, 2026-12-19), this dipole at 30 MHz
        ("3 1 1001 0 0 45 0", False, 3),
        ("1 3 1001 90 0 0 45", False, 3),
        ("2 1 1001 0 0 90 10", False, 2),
        ("3 1 1002 0 0 45 0", False, 3),
        ("3 1 1000 0 0 45 0", False, 3),
        ("3 2 1001 0 0 45 45", True, 6),
        ("2 2 1002 0 0 45 45", True, 0),
    ],
)
def test_the_average_gain_line_needs_a_two_dimensional_grid(grid, average, rows):
    """A single theta or phi cut prints its rows and no AVERAGE POWER GAIN
    line, whatever XNDA's A digit asks (momwire#1465's two-RP deck asks for
    one); the portal averaged every grid until momwire#1611."""
    text = run_deck(_DIPOLE + "FR 0 1 0 0 30. 0\n" + f"RP 0 {grid} 1000\n")[0]
    assert ("AVERAGE POWER GAIN" in text) is average
    lines = text.splitlines()
    head = next(i for i, ln in enumerate(lines) if ln.startswith(" DEGREES   DEGREES"))
    end = next(i for i in range(head, len(lines)) if "Compute Time" in lines[i])
    printed = [ln for ln in lines[head + 1 : end] if ln.strip() and "AVERAGE" not in ln]
    assert len(printed) == rows
    # The two blanks belong to the two-dimensional table: a cut prints its
    # compute-time line straight under its last row, as nec2c does.
    if not average:
        assert lines[end - 1] == printed[-1]
