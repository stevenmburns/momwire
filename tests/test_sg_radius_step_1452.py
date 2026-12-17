"""SG's direct fill at a radius step (momwire#1452).

The direct fill tests the total field along each test function and reads
every source's field at the observer's own radius. Its by-parts form keeps a
node term, sum_m s_m f_im(node) Phi_j(node; a_m), which KCL cancels only when
the node's members share one radius. At a step it survives: 125+j101 for
67+j21 on the issue's inverted L. The mixed-potential fill, bs2, razor2p and
NEC-5 have no such term. `_radius_step_face` builds it and the fill subtracts
it.

Every deck here is invented: a free-space dipole with a thin centre and fat
outer wires, a fat stub 0.3 m over PEC and Sommerfeld ground joined to a thin
wire, and a monopole whose thin base
wire stands in the PEC plane and joins a fat mast. A wire end in the plane is
a deck the mixed-potential fill does not serve, so there SG's own default is
the direct fill.

Each gate has a red control: the same check with the correction switched off
fails it by a wide margin.
"""

from __future__ import annotations

import re
import warnings

import numpy as np
import pytest

from momwire import SinusoidalGalerkinSolver
from momwire import _radius_step_face
from momwire import sinusoidal_galerkin as sgm
from momwire.dropin.nec5 import _shell

WL = 299.792458 / 14.0
A1 = 1e-3
_NUM = r"[-+]?\d\.\d+E[-+]\d+"


def _dipole(ratio, m=1):
    """Centre wire z in [-1, 1] at A1, outers to +-5 m at ratio * A1."""
    pts = [(0, 0, -5.0), (0, 0, -1.0), (0, 0, 1.0), (0, 0, 5.0)]
    return dict(
        wires=[np.array([pts[i], pts[i + 1]], dtype=float) for i in range(3)],
        n_per_edge_per_wire=[[18 * m], [8 * m + 1], [18 * m]],
        junctions=[[(0, "end"), (1, "start")], [(1, "end"), (2, "start")]],
        feeds=[(1, 1.0, 1 + 0j)],
        wavelength=WL,
        wire_radius=[ratio * A1, A1, ratio * A1],
    )


def _G(fill, **deck):
    s = SinusoidalGalerkinSolver(**deck, fill=fill)
    geom = s._build_geometry()
    with s._operating_medium(geom) as medium:
        G, _ = s._assemble_Z(geom, s.k, s._medium_eta(medium))
    return np.asarray(G)


def _rel(a, b):
    return np.linalg.norm(a - b) / np.linalg.norm(b)


@pytest.fixture
def no_fix(monkeypatch):
    monkeypatch.setattr(
        sgm.SinusoidalGalerkinSolver,
        "_radius_step_correction",
        lambda *a, **k: None,
    )


# ----------------------------------------------------------------------
# The two fills agree at a step once the node term is gone
# ----------------------------------------------------------------------

# Measured on Rocketlake: |G_direct - G_mp| / |G_mp| is 2.1e-8 on the
# uniform deck (the two fills' quadrature difference) and 1.6e-8 at 10:1
# with the correction. Without it the 10:1 deck reads 0.145.
FILLS_AGREE = 1e-6


@pytest.mark.parametrize("ratio", [2, 10])
def test_direct_fill_equals_the_mixed_potential_fill_at_a_step(ratio):
    deck = _dipole(ratio)
    assert _rel(_G("direct", **deck), _G("mixed-potential", **deck)) < FILLS_AGREE


def test_red_control_without_the_correction_the_fills_disagree(no_fix):
    deck = _dipole(10)
    assert _rel(_G("direct", **deck), _G("mixed-potential", **deck)) > 0.1


def _near_ground(ground):
    """A fat 10 mm stub from 0.1 m to 0.3 m joined to a thin 1 mm wire up to
    5.3 m: the step node is 0.3 m up, its image 0.6 m away."""
    return dict(
        wires=[
            np.array([(0, 0, 0.1), (0, 0, 0.3)]),
            np.array([(0, 0, 0.3), (0, 0, 5.3)]),
        ],
        n_per_edge_per_wire=[[2], [25]],
        junctions=[[(0, "end"), (1, "start")]],
        feeds=[(1, 2.5, 1 + 0j)],
        wavelength=WL,
        wire_radius=[10 * A1, A1],
        ground_z=0.0,
        **ground,
    )


GROUNDS = {
    "pec": {},
    "sommerfeld": {"ground_eps": (10.0, 0.002), "ground_model": "sommerfeld"},
}

# Measured on Rocketlake: 1.6e-8 on both grounds with the image term, 2.1e-7
# (PEC) and 1.8e-7 (Sommerfeld) without it. The image term is small, as its
# O((a/2h)^2) size says, but it is what closes the gap to the floor.
IMAGE_AGREE = 5e-8
IMAGE_DROPPED = 1e-7


@pytest.mark.parametrize("ground", sorted(GROUNDS))
def test_the_image_term(ground):
    deck = _near_ground(GROUNDS[ground])
    assert _rel(_G("direct", **deck), _G("mixed-potential", **deck)) < IMAGE_AGREE


@pytest.mark.parametrize("ground", sorted(GROUNDS))
def test_red_control_the_image_term_is_load_bearing(ground, monkeypatch):
    monkeypatch.setattr(
        sgm._field_ground.FieldGround, "plain_image", property(lambda self: False)
    )
    deck = _near_ground(GROUNDS[ground])
    assert _rel(_G("direct", **deck), _G("mixed-potential", **deck)) > IMAGE_DROPPED


# ----------------------------------------------------------------------
# A wire end in the plane: the direct fill is SG's default there
# ----------------------------------------------------------------------


def _monopole_deck(ratio):
    return "\n".join(
        [
            f"CM momwire#1452 invented stepped monopole, ratio {ratio}",
            "CE",
            "GW 1 4 0 0 0 0 0 4.000000E-01 2.000000E-03",
            f"GW 2 25 0 0 4.000000E-01 0 0 1.040000E+01 {ratio * 2e-3:.6E}",
            "GE 1",
            "GN 1",
            "EX 0 1 1 0 1.0 0.0",
            "FR 0 1 0 0 7.0 0.0",
            "XQ 0",
            "EN",
        ]
    )


def _z(text, basis):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = _shell.render(text, basis=basis)
    i = out.index("ANTENNA INPUT PARAMETERS")
    for line in out[i:].splitlines()[1:12]:
        nums = re.findall(_NUM, line)
        if len(nums) >= 6:
            return complex(float(nums[4]), float(nums[5]))
    raise AssertionError("no impedance row")


# Measured on Rocketlake (x1 mesh): SG 37.74+16.04j against bs2 37.74+15.89j,
# 3.7e-3; NEC-5 37.38+14.38j. Before #1452 SG read 60.09+13.27j, 0.55 off.
CONTACT_AGREE = 1e-2


def test_a_stepped_monopole_in_the_plane_agrees_with_bs2():
    text = _monopole_deck(10)
    z_sg, z_bs2 = _z(text, "sg"), _z(text, "bs2")
    assert abs(z_sg - z_bs2) / abs(z_bs2) < CONTACT_AGREE


def test_red_control_the_stepped_monopole_without_the_correction(no_fix):
    text = _monopole_deck(10)
    z_sg, z_bs2 = _z(text, "sg"), _z(text, "bs2")
    assert abs(z_sg - z_bs2) / abs(z_bs2) > 0.3


# ----------------------------------------------------------------------
# Scope: no step, no call, no change
# ----------------------------------------------------------------------


def test_no_step_never_builds_the_term(monkeypatch):
    """A uniform radius returns before looking. Mixed radii with no node
    joining two of them (a fat parasitic beside a thin driven wire) look and
    find nothing. Both fills are bit-identical to the fill without the
    correction."""
    calls = []
    real = _radius_step_face.step_nodes

    def spy(*a, **k):
        out = real(*a, **k)
        calls.append(len(out))
        return out

    monkeypatch.setattr(_radius_step_face, "step_nodes", spy)
    uniform = _dipole(1)
    uniform["wire_radius"] = A1
    parasitic = dict(
        wires=[
            np.array([(0, 0, -5.0), (0, 0, 5.0)]),
            np.array([(1.0, 0, -5.2), (1.0, 0, 5.2)]),
        ],
        n_per_edge_per_wire=[[21], [21]],
        feeds=[(0, 5.0, 1 + 0j)],
        wavelength=WL,
        wire_radius=[A1, 10 * A1],
    )
    got = [_G("direct", **uniform), _G("direct", **parasitic)]
    assert calls == [0]
    monkeypatch.setattr(
        sgm.SinusoidalGalerkinSolver, "_radius_step_correction", lambda *a, **k: None
    )
    want = [_G("direct", **uniform), _G("direct", **parasitic)]
    for g, w in zip(got, want, strict=True):
        assert np.array_equal(g, w)


def test_step_nodes_signs_and_kcl():
    """A three-member node (two thin, one fat) and a two-member step: each
    member's sign says which of its ends is at the node, and the basis values
    the fill weights by those signs sum to zero over the node (KCL), so only
    the radius difference survives."""
    s = SinusoidalGalerkinSolver(
        wires=[
            np.array([(0, 0, 0.0), (0, 0, 1.0)]),
            np.array([(0, 0, 1.0), (0, 0, 3.0)]),
            np.array([(0, 0, 1.0), (1.0, 0, 1.0)]),
        ],
        n_per_edge_per_wire=[[4], [6], [4]],
        junctions=[[(0, "end"), (1, "start"), (2, "start")]],
        feeds=[(0, 0.375, 1 + 0j)],
        wavelength=WL,
        wire_radius=[A1, 5 * A1, A1],
    )
    geom = s._build_geometry()
    nodes = _radius_step_face.step_nodes(geom, s._seg_radius(geom))
    assert len(nodes) == 1
    point, members = nodes[0]
    np.testing.assert_allclose(point, (0, 0, 1.0), atol=1e-12)
    # wire 0's last segment ends there (+1); wires 1 and 2 start there (-1)
    assert members == [(3, +1), (4, -1), (10, -1)]
    sv = s._basis_coefs(geom, s.k)
    hh = 0.5 * np.asarray(geom["seg_h"])
    total = {}
    for m, sgn in members:
        for q in range(sv["starts"][m], sv["starts"][m + 1]):
            sig = sv["sigma"][q]
            f = sgm._basis_value(
                sig * sv["AC"][q], sv["B"][q], sig * sv["C"][q], s.k, sgn * hh[m]
            )
            i = int(sv["jbasis"][q])
            total[i] = total.get(i, 0.0) + sgn * f
    assert max(abs(v) for v in total.values()) < 1e-12
