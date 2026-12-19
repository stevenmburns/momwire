"""momwire#2428: the far field's Fresnel branch collapses EXACTLY at eps_c = 1.

`_far_readout._image_coeffs` spelled `q = sqrt(eps_c - sin²θ)`, which at
eps_c = 1 left an image coefficient of ~1e-13, growing toward grazing (up
to 3.3e-9 at 0.006° elevation on the azimuths below). Spelled
`sqrt((eps_c - 1) + cos²θ)`, q is |cos θ| to the bit there and both
coefficients are 0 (antennaknobs#1545's twin). The
C++ printout core's `image_coeffs` carries the same radicand; the core-split
printout comparisons hold it to Python's bytes.

Elsewhere the two spellings are the same quantity, so they may differ only at
round-off; and the radicand keeps eps_c's own imaginary part, so a lossless
eps_r < 1 (the "cliff into vacuum" `GD`) stays on the branch it was on.
"""

from __future__ import annotations

from decimal import Decimal, localcontext

import numpy as np
import pytest

from momwire._far_readout import _eps_complex, _image_coeffs

FREQ = 14.2e6


def _directions():
    """(rx, ry, rz) the way `pattern_fields` builds them: theta from the
    zenith, down to 0.006° above the horizon, at several azimuths."""
    elev = np.concatenate(([0.006, 0.01, 0.1, 0.5], np.linspace(1.0, 90.0, 90)))
    theta = np.radians(90.0 - elev)
    phi = np.radians(np.array([0.0, 17.0, 45.0, 90.0, 133.0, 270.0]))
    st, ct = np.sin(theta), np.cos(theta)
    rx = st[:, None] * np.cos(phi)[None, :]
    ry = st[:, None] * np.sin(phi)[None, :]
    rz = np.broadcast_to(ct[:, None], rx.shape)
    return rx, ry, rz


def _old_spelling(eps_r, sigma, rx, ry, rz):
    eps_c = _eps_complex(eps_r, sigma, FREQ)
    q = np.sqrt(eps_c - rx * rx - ry * ry)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (rz - q) / (rz + q), (eps_c * rz - q) / (eps_c * rz + q)


def test_eps_one_collapses_exactly_including_grazing():
    rx, ry, rz = _directions()
    rho_h, rho_v = _image_coeffs(1.0, 0.0, FREQ, rx, ry, rz)
    assert np.all(rho_h == 0.0) and np.all(rho_v == 0.0)
    # the grazing row on its own, the case the old spelling was worst at
    g = _image_coeffs(1.0, 0.0, FREQ, rx[0], ry[0], rz[0])
    assert np.all(g[0] == 0.0) and np.all(g[1] == 0.0)


def test_the_old_spelling_did_not_collapse():
    """The gate has teeth: on the same directions the old radicand leaves a
    residual well above round-off of the coefficients' scale."""
    rx, ry, rz = _directions()
    rho_h, rho_v = _old_spelling(1.0, 0.0, rx, ry, rz)
    assert max(np.abs(rho_h).max(), np.abs(rho_v).max()) > 1e-14


@pytest.mark.parametrize(
    "eps_r, sigma",
    [
        (13.0, 0.005),  # average soil
        (5.0, 0.001),  # poor soil
        (80.0, 5.0),  # sea water
        (0.0, 0.0),  # a GD's empty second medium (lossless eps_r < 1)
    ],
)
def test_elsewhere_only_round_off_moves(eps_r, sigma):
    """Measured: at most 3 ulp on the soils, 18 ulp of 1 on the empty medium.
    Left out on purpose: a lossless 0 < eps_r < 1 has a branch point at its
    critical angle, where any radicand's round-off moves q by ~1e-8; and
    eps_r near 1, where the OLD spelling is the inaccurate one (below)."""
    rx, ry, rz = _directions()
    new = _image_coeffs(eps_r, sigma, FREQ, rx, ry, rz)
    old = _old_spelling(eps_r, sigma, rx, ry, rz)
    for n, o in zip(new, old, strict=True):
        ok = np.isfinite(o)
        # the same branch: a flipped csqrt sign would move |rho| by O(1)
        assert np.array_equal(np.isfinite(n), ok)
        assert np.all(np.abs(n[ok] - o[ok]) <= 1e-14 * np.maximum(np.abs(o[ok]), 1.0))


@pytest.mark.parametrize("eps_r", [1.0001, 1.01])
def test_near_one_the_new_spelling_is_the_accurate_one(eps_r):
    """Near eps_c = 1 the old radicand cancels (1 - sin² against cos²): it
    lands 1.7e-13 from a 40-digit reference at eps_r = 1.0001, the new one
    within an ulp. The reference takes each direction's float rz as exact."""
    rx, ry, rz = _directions()
    rho_h, _rho_v = _image_coeffs(eps_r, 0.0, FREQ, rx, ry, rz)
    worst = 0.0
    with localcontext() as ctx:
        ctx.prec = 40
        for r, z in zip(rho_h.ravel(), rz.ravel(), strict=True):
            Z = Decimal(float(z))
            Q = (Decimal(eps_r) - 1 + Z * Z).sqrt()
            worst = max(worst, abs(r - float((Z - Q) / (Z + Q))))
    assert worst <= 4e-16
