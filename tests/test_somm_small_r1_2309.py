"""momwire#2309: the above-ground Sommerfeld evaluator at small R1, against an
independent 40-digit reference.

Two defects lost digits there, and both are fixed by reformulation:

* the kernel pair D1, D2 was spelled as a difference of two ~1/lam terms
  whose difference is O(1/lam^3), so where the contour reaches lam ~ 1/R1 it
  lost (lam/k)^2 digits and D2 came out as noise. The Bessel form, which
  integrates out to lam ~ 1/h, took the noise into its answer and kept the
  adaptive bisection at full depth (hundreds of ms an evaluation instead of
  well under one). Each is now one quotient (`_sommerfeld._d12`).
* the Hankel form's right tail started ~1.6 % of |k1| from the k1 branch
  point with one 24-point rule 0.5 kmax long, the form's 1/R1 error floor at
  shallow angles. Its first step is now cut to the distance to the nearest
  singular point (`_sommerfeld._tail_first_step`).

The reference, tests/fixtures/somm_small_r1_2309/reference.json, is written
by `make_reference.py` beside it: mpmath, the two-term D-pair at 40 digits
(where its cancellation costs nothing), its own contour and quadrature, no
momwire import. Each point carries the agreement of a second contour at 48
digits (`check`), far below every bound here.

The metric is the issue's: max over the four surfaces of |dS| / |c1|, with
S / c1 = R1 e^{j k2 R1} k^2 (the integrals' combination, as
`_sommerfeld.iv_surfaces_direct` assembles it). The bounds' comment records
what main's evaluator measured on the same fixture.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import momwire._sommerfeld as sm
from momwire._accel import acc as _acc

REF = json.loads(
    (
        Path(__file__).parent / "fixtures" / "somm_small_r1_2309" / "reference.json"
    ).read_text()
)
K2 = REF["k2"]

needs_acc = pytest.mark.skipif(
    _acc is None or not hasattr(_acc, "somm_six_integrals_batch"),
    reason="C++ accelerator with somm_six_integrals_batch not available",
)

CASES = [
    pytest.param(g, row, id=f"{g['name']}-R1={row['r1']:g}-theta={row['theta']}")
    for g in REF["grounds"]
    for row in g["rows"]
]

# Every gate runs at rtol 1e-12 (the adaptive segments' qtol follows it), so
# what it measures is the evaluator's floor, not the tolerance asked for:
# after the fix the Hankel form's error tracks rtol (|dS|/|c1| ~ 1.2e-7 at
# rtol 1e-9 and 10 um, 1.3e-10 at 1e-12), while main's sat on an
# rtol-independent floor that grew as 1/R1 (7.7e-6 at 10 um, theta 0, the same
# at every rtol). Bounds: the fixed evaluator's measured worst case on this
# fixture (Rocketlake avx2, 2026-12-22) with 2-4x headroom.
RTOL = 1e-12
BOUND_AUTO = 5e-10  # measured worst 1.3e-10 (average ground, 10 um, Hankel)
BOUND_BESSEL = 1e-10  # measured worst 4.1e-11 (average ground, 10 um, theta 0.45)
# main, for the record (same fixture, same rtol): auto 2.5e-11 .. 7.6e-6, 16
# of 18 points over BOUND_AUTO on each walk; forced Bessel 2.5e-11 .. 2.3e-6,
# 10 of 12 over BOUND_BESSEL; the Python twin 16 of 18. 58 of this module's
# 67 cases fail there. At R1 <= 1 mm main's Bessel walk took 0.25-0.85 s an
# evaluation (the D2 noise held the bisection at full depth) against under
# 1 ms fixed, and the Python twin 10-21 s against 0.01-0.03 s.


def _six(row):
    return np.array([complex(a, b) for a, b in row["six"]])


def _surfaces(six, eps_t, r1):
    v_rr, v_zz, v_rz, v_r1, v, u = six
    k1s = K2 * K2 * eps_t
    k2s = K2 * K2
    ph = r1 * np.exp(1j * K2 * r1)
    return np.array(
        [
            ph * k1s * v_rz,
            ph * k1s * (v_zz + k2s * v),
            ph * k2s * (v_rr + u),
            -ph * k2s * (v_r1 + u),
        ]
    )


def _err(six, g, row):
    eps_t = complex(*g["eps_t"])
    r1 = float(np.hypot(row["rho"], row["h"]))
    return float(
        np.max(np.abs(_surfaces(six, eps_t, r1) - _surfaces(_six(row), eps_t, r1)))
    )


def _cpp(g, row, rtol, form=0, lanes=True):
    kw = {} if lanes else {"lanes": False}
    return _acc.somm_six_integrals_batch(
        complex(*g["eps_t"]),
        K2,
        np.array([row["rho"]]),
        np.array([row["h"]]),
        rtol,
        form,
        0,
        **kw,
    )[0]


def test_the_reference_is_its_own_witness():
    """Every point's second contour at 48 digits agrees with the first to far
    below any bound here: the reference's error is not in what is measured."""
    worst = max(row["check"] for g in REF["grounds"] for row in g["rows"])
    assert worst < 1e-20


@needs_acc
@pytest.mark.parametrize("lanes", [True, False], ids=["lanes", "scalar"])
@pytest.mark.parametrize(("g", "row"), CASES)
def test_cpp_evaluator_meets_the_reference(g, row, lanes):
    """The production route (form auto: Hankel at theta 0 and 0.45, Bessel at
    1.2), on the four-node lanes and on the scalar walk."""
    assert _err(_cpp(g, row, RTOL, lanes=lanes), g, row) <= BOUND_AUTO


@needs_acc
@pytest.mark.parametrize(("g", "row"), CASES)
def test_cpp_bessel_form_meets_the_reference_at_every_angle(g, row):
    """Forced Bessel form (form=1) where it converges (h > 0): it integrates
    out to lam ~ 1/h, the D-pair's worst cancellation, so this is the D1/D2
    fix's own gate (main: |dS|/|c1| up to 2.3e-6 at 10 um)."""
    if row["h"] == 0.0:
        pytest.skip("the Bessel form needs h > 0")
    assert _err(_cpp(g, row, RTOL, form=1), g, row) <= BOUND_BESSEL


@pytest.mark.parametrize(("g", "row"), CASES)
def test_python_twin_meets_the_reference(g, row):
    """The numpy evaluator `_six_integrals` carries the same two fixes."""
    six = sm._six_integrals(complex(*g["eps_t"]), K2, row["rho"], row["h"], RTOL)
    assert _err(six, g, row) <= BOUND_AUTO
