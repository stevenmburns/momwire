"""The near field over a lossy ground against a direct Sommerfeld integral (momwire#2525).

Every other near-field-over-``GN 0`` gate in this tree (``test_field_point``)
holds the composition ``direct + C2*image + remainder`` to captures from the
licensed engine. On 2026-12-29 that engine's own near-field ground term turned
out to be 23-28 % wrong in Ez once h = z + z' passed about 1.5 lambda, and
wrong in E_rho at every height (antennaknobs, loop-current-1228). A capture is
only as good as the engine that printed it. This file uses a reference that
needs no engine at all.

A KNOWN current (a vertical wire carrying a sinusoidal standing wave) is
resampled into fine elements and handed to
``_near_readout.near_field_at`` over the composed ground and over free space.
The difference is momwire's ground part, C2*image + remainder. The reference
is the reflected-field Sommerfeld integral by direct quadrature over the same
element moments, with h = z + z', g2 = sqrt(l^2 - k^2),
g1 = sqrt(l^2 - eps k^2) and the TM coefficient
R = (eps g2 - g1)/(eps g2 + g1):

    Ez^r   = p/(4 pi j w eps0) Int R l^3/g2 e^{-g2 h} J0(l rho) dl
    Erho^r = p/(4 pi j w eps0) Int R l^2    e^{-g2 h} J1(l rho) dl
    Hphi^r = p/(4 pi)          Int R l^2/g2 e^{-g2 h} J1(l rho) dl

These come from the reflected Hertz potential Pz^r = p/(4 pi j w eps0) Int
R l/g2 e^{-g2 h} J0 dl, through Ez = (k^2 + dz^2) Pz, Erho = dz drho Pz and
Hphi = -j w eps0 drho Pz, in the e^{+jwt} convention. With R = 1 the same
quadrature must reproduce the image elements at -z'. That is the reference's
own gate, asserted separately, so a broken integrator cannot pass as a
broken engine.

Measured when written (3ded6f80): the ground-part rel L2 is 5.1e-5 to 6.6e-4
over rho = 6 and 30 m and z up to 4 lambda, against a 1e-3 bar. Dropping the
remainder reads 0.55 to 1.65 and flipping its sign 1.10 to 3.30, in every component
(``test_the_gate_fails_without_the_remainder``), so the bar is not vacuous.

The bar is 1e-4 since momwire#2525's outer theta steps (Steve 12-30, option
1), and rho = 100 m joins the gate so the far grazing zone is held too. Rel L2
on the lattice before (10 / 2.5 / 10 deg in zones 4 / 5 / 6) and after
(2.5 / 1.25 / 5), worst component: rho 6 m 2.3e-4 -> 3.2e-6, 30 m 6.6e-4 ->
1.5e-5, 100 m 2.0e-4 -> 2.8e-5. Every rho failed 1e-4 before.
The study that produced the method is ``scratch/nearfield-sommerfeld-truth``
on the ``study/nearfield-sommerfeld-truth`` branch.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from numpy.polynomial.legendre import leggauss
from scipy.special import j0, j1

from momwire import _field_point
from momwire import _near_readout as nr
from momwire._constants import C_LIGHT
from momwire._far_readout import ETA0

FREQ = 28.57e6
K = 2.0 * math.pi * FREQ / C_LIGHT
OMEGA = 2.0 * math.pi * FREQ
LAM = C_LIGHT / FREQ
EPS0 = 1.0 / (ETA0 * C_LIGHT)
EPS_T = 13.0 - 1j * 0.005 / (OMEGA * EPS0)
RADIUS = 5e-4

# The wire: 7.0 to 9.65 m (a 0.25-lambda stub, centre 8.325 m), a centre-fed
# standing wave, 400 elements. The observers run up to z = 33 m, so h reaches
# 4 lambda and crosses the 1.5-lambda band the licensed engine got wrong.
WIRE = (7.0, 9.65)
N_ELEMENTS = 400
Z_OBS = np.arange(0.25, 33.0, 0.25)
RHOS = (6.0, 30.0, 100.0)
BAR = 1e-4

COMPONENTS = ("Ez", "Erho", "Hphi")


def _elements():
    """(mid, moment, nodes, delta) for ``near_field_at``, plus the z-moments."""
    zb, zt = WIRE
    nodes_z = np.linspace(zb, zt, N_ELEMENTS + 1)
    mid_z = 0.5 * (nodes_z[1:] + nodes_z[:-1])
    half = 0.5 * (zt - zb)
    current = np.sin(K * (half - np.abs(mid_z - 0.5 * (zb + zt)))) * (1 - 0.3j)
    p = current * np.diff(nodes_z)
    zeros = np.zeros(N_ELEMENTS)
    mid = np.c_[zeros, zeros, mid_z]
    moment = np.c_[zeros, zeros, p].astype(complex)
    nodes = np.c_[np.zeros(N_ELEMENTS + 1), np.zeros(N_ELEMENTS + 1), nodes_z]
    padded = np.r_[0.0, current, 0.0]
    delta = padded[:-1] - padded[1:]
    return (mid, moment, nodes, delta), mid_z, p


def _lambda_nodes(nt=600, nu=600, umax=9.0):
    """Nodes on [0, k] (l = k sin t) and [k, inf) (l = k cosh u), with dl and g2.

    The substitutions take out the branch point at l = k."""
    x, wt = leggauss(nt)
    t = 0.25 * np.pi * (x + 1)
    wt = 0.25 * np.pi * wt
    x, wu = leggauss(nu)
    u = 0.5 * umax * (x + 1)
    wu = 0.5 * umax * wu
    lam = np.r_[K * np.sin(t), K * np.cosh(u)]
    g2 = np.r_[1j * K * np.cos(t), K * np.sinh(u)]
    dl = np.r_[K * np.cos(t) * wt, K * np.sinh(u) * wu]
    return lam, g2, dl


def reflected_reference(z_obs, rho, z_src, p, *, unit_r=False):
    """(Ez, Erho, Hphi) of the reflected field, by direct quadrature."""
    lam, g2, dl = _lambda_nodes()
    if unit_r:
        refl = np.ones_like(lam)
    else:
        g1 = np.sqrt(lam**2 - EPS_T * K * K + 0j)
        refl = (EPS_T * g2 - g1) / (EPS_T * g2 + g1)
    base = refl * dl * (np.exp(-np.outer(z_src, g2)).T @ p)
    obs = np.exp(-np.outer(z_obs, g2))
    je = ETA0 / (4.0 * math.pi * 1j * K)  # 1/(4 pi j w eps0)
    ez = je * obs @ (base * lam**3 / g2 * j0(lam * rho))
    er = je * obs @ (base * lam**2 * j1(lam * rho))
    hp = obs @ (base * lam**2 / g2 * j1(lam * rho)) / (4.0 * math.pi)
    return ez, er, hp


def image_closed_form(z_obs, rho, z_src, p):
    """(Ez, Erho, Hphi) of point elements p at -z_src, in closed form."""
    dz = z_obs[:, None] + z_src[None, :]
    r = np.sqrt(dz**2 + rho**2)
    g = np.exp(-1j * K * r) / r
    g1 = -(1j * K + 1 / r) * g
    g2 = ((1j * K + 1 / r) ** 2 + 1 / r**2) * g
    dzz = g2 * (dz / r) ** 2 + g1 * (1 / r - dz**2 / r**3)
    drz = (rho * dz / r**2) * (g2 - g1 / r)
    je = ETA0 / (4.0 * math.pi * 1j * K)
    return (
        je * (K * K * g + dzz) @ p,
        je * drz @ p,
        (-(rho / r) * g1 / (4.0 * math.pi)) @ p,
    )


def momwire_ground_part(rho):
    """momwire's (Ez, Erho, Hphi) ground part on the line x = 0, y = rho."""
    elements, _, _ = _elements()
    ground = nr.NearGround("compose", 0.0, EPS_T, (EPS_T - 1) / (EPS_T + 1))
    free = nr.NearGround("free")
    pts = np.c_[np.zeros_like(Z_OBS), np.full_like(Z_OBS, rho), Z_OBS]
    out = []
    for magnetic in (False, True):
        g = nr.near_field_at(pts, elements, K, RADIUS, magnetic, ground, OMEGA)
        f = nr.near_field_at(pts, elements, K, RADIUS, magnetic, free, OMEGA)
        out.append(g - f)
    # On x = 0, y = rho: rho-hat is +y and phi-hat is -x.
    return out[0][:, 2], out[0][:, 1], -out[1][:, 0]


def rel_errors(rho):
    _, z_src, p = _elements()
    ref = reflected_reference(Z_OBS, rho, z_src, p)
    mw = momwire_ground_part(rho)
    return {
        name: float(np.linalg.norm(mw[i] - ref[i]) / np.linalg.norm(ref[i]))
        for i, name in enumerate(COMPONENTS)
    }


def test_the_observers_cross_the_band_the_licensed_engine_got_wrong():
    h = Z_OBS + 0.5 * sum(WIRE)
    assert h.min() < 1.0 * LAM
    assert h.max() > 3.5 * LAM


# The quadrature's own bar per rho. At 100 m the Bessel factor runs over
# three times as many periods on the same nodes: Ez 1.2e-10, Erho 2.4e-9,
# Hphi 1.6e-10 (6 and 30 m: 3.2e-13 at worst), still four decades under BAR.
REFERENCE_BAR = {6.0: 1e-10, 30.0: 1e-10, 100.0: 1e-8}


@pytest.mark.parametrize("rho", RHOS)
def test_the_reference_reproduces_the_image_at_unit_r(rho):
    _, z_src, p = _elements()
    unit = reflected_reference(Z_OBS, rho, z_src, p, unit_r=True)
    image = image_closed_form(Z_OBS, rho, z_src, p)
    for name, a, b in zip(COMPONENTS, unit, image, strict=True):
        err = np.max(np.abs(a - b)) / np.max(np.abs(b))
        assert err <= REFERENCE_BAR[rho], f"{name} at rho={rho}: {err:.2e}"


@pytest.mark.parametrize("rho", RHOS)
def test_the_ground_part_matches_the_direct_integral(rho):
    errors = rel_errors(rho)
    bad = {n: e for n, e in errors.items() if e > BAR}
    assert not bad, f"rho={rho}: rel L2 over {BAR:g}: {bad} (all: {errors})"


@pytest.mark.parametrize("mode", ["dropped", "sign-flipped"])
def test_the_gate_fails_without_the_remainder(monkeypatch, mode):
    """The bar is not vacuous: break the remainder and every component fails."""
    real_e = _field_point.reflected_field_at
    real_h = _field_point.reflected_h_field_at
    factor = 0.0 if mode == "dropped" else -1.0

    def broken(real):
        return lambda *a, **kw: factor * real(*a, **kw)

    monkeypatch.setattr(_field_point, "reflected_field_at", broken(real_e))
    monkeypatch.setattr(_field_point, "reflected_h_field_at", broken(real_h))
    for rho in RHOS:
        errors = rel_errors(rho)
        for name, err in errors.items():
            assert err > 10 * BAR, (
                f"{mode} remainder still passes {name} at rho={rho}: {err:.2e}"
            )
