"""momwire#2477: the Hankel form delivers the tolerance it is asked for at
every R1, against an independent reference.

At small R1 the contour's head peaks at ~1/(k rho^2) and its two tails cancel
all but ~1/R1 of it. Tails that stop at rtol x the head's peak therefore leave
rtol/(k R1) of the answer behind: 3.0 digits at rtol 1e-6, R1 = 1e-5 lambda on
poor ground. `_sommerfeld._tail_pair` stops them on their joint sum instead.

The reference is tests/fixtures/somm_tail_tol_2477/reference.json: the
Hankel-form points of REF-I (five grounds, R1 1e-5 to 0.1 lambda, theta 0, 0.1
and 0.45), computed by `make_reference.py` beside it with no momwire import, no
Hankel form and none of the evaluator's contours.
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
        Path(__file__).parent / "fixtures" / "somm_tail_tol_2477" / "reference.json"
    ).read_text()
)["points"]
K2 = 2.0 * np.pi
GROUNDS = sorted({p["ground"] for p in REF})
KEYS = ("IrhoV", "IzV", "IrhoH", "IphiH")

# max_k |dS_k| / max_k |S_k| allowed, in units of rtol. Measured worst over the
# 135 points: 1.03 at rtol 1e-6, 1.07 at 1e-9. The head-relative stop measured
# 980 and 964.
HEADROOM = 1.5


def _worst(points, rtol):
    """(error / rtol, point) at the worst of `points`, one ground's."""
    got = sm.iv_surfaces_direct(
        complex(*points[0]["eps_t"]),
        K2,
        np.array([p["r1_wl"] for p in points]),
        np.array([p["theta"] for p in points]),
        rtol=rtol,
    )
    got = np.array([got[k] for k in KEYS])
    ref = np.array([[complex(*p["surf"][k]) for p in points] for k in KEYS])
    err = np.max(np.abs(got - ref), axis=0) / np.max(np.abs(ref), axis=0) / rtol
    i = int(np.argmax(err))
    return float(err[i]), (points[i]["r1_wl"], points[i]["theta"])


def test_the_reference_is_its_own_witness():
    assert len(REF) == 135
    assert max(p["check"] for p in REF) < 1e-18


@pytest.mark.parametrize("rtol", [1e-6, 1e-9])
@pytest.mark.parametrize("ground", GROUNDS)
@pytest.mark.parametrize("route", ["cpp", "python"])
def test_the_error_is_the_tolerance_at_every_r1(route, ground, rtol, monkeypatch):
    if route == "python":
        monkeypatch.setattr(sm, "_acc", None)
    elif _acc is None or not hasattr(_acc, "somm_six_integrals_batch"):
        pytest.skip("C++ accelerator with somm_six_integrals_batch not available")
    worst, where = _worst([p for p in REF if p["ground"] == ground], rtol)
    assert worst <= HEADROOM, f"worst at (R1, theta) = {where}"
