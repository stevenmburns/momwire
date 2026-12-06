"""momwire#1736 — `Autotransformer.core`: both sections on one ferrite.

The stamped L/M matrix scales by μ(f)/mu_ref, μ = μ′ − jμ″. Every answer here
is checked against a closed form written out below rather than against
another reducer run: the tapped winding as two coupled impedances

    −v_tap        = z1·i1 + zm·i2       (lower section, datum → tap)
    v_tap − v_top = zm·i1 + z2·i2       (upper section, tap → top)

with z = jω·L·μ(f)/mu_ref, the load at the top, and the tap fed. The antenna
Y is synthetic, so a failure names the stamp, not a design.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from momwire.networks import (
    C_LIGHT,
    Autotransformer,
    Driven,
    Network,
    NetworkReducer,
    PortOnWire,
    PortVirtual,
    Shunt,
)

L_LOWER, L_UPPER, K = 2.0e-6, 30.0e-6, 0.97
R_LOAD = 2450.0
MU_REF = 800.0
Y_ANT = np.array([[0.004 + 0.0015j]])


class Material:
    """Stand-in for a `ferrite.FerriteMaterial`: ``at(f_mhz)`` → μ′ − jμ″."""

    def __init__(self, mu):
        self.mu = mu
        self.asked = []

    def at(self, f_mhz):
        self.asked.append(f_mhz)
        return self.mu(f_mhz)


class Core:
    """Stand-in for a `ferrite.FerriteCore`: carries its material."""

    def __init__(self, material, c_stray=0.0):
        self.material = material
        self.turns = 14.0
        self.c_stray = c_stray


def flat(mu_p, mu_pp=0.0):
    return Material(lambda f: complex(mu_p, -mu_pp))


def lossy_mix():
    """An invented NiZn-like mix: μ′ falls and μ″ rises across HF, so the
    effective Q (μ′/μ″) runs from ~180 at 1.8 MHz to ~1 at 28 MHz."""

    def mu(f):
        x = f / 6.0
        mu_p = MU_REF / (1.0 + x * x)
        return complex(mu_p, -mu_p * (0.002 + 0.04 * x * x))

    return Material(mu)


def _net(**kw):
    return Network(
        ports={"f": PortOnWire("f"), "top": PortVirtual("top")},
        branches=[
            Autotransformer(
                a="f", b="top", l_lower=L_LOWER, l_upper=L_UPPER, k=K, **kw
            ),
            Shunt(port="top", r=R_LOAD, parallel=True),
        ],
        sources=[Driven(port="f")],
    )


def _reducer(net):
    return NetworkReducer(net, {"f": 0, "top": 1}, 2)


def _wl(f_mhz):
    return C_LIGHT / (f_mhz * 1e6)


def closed_form_z(f_mhz, scale):
    """Z at the tap from the coupled-section equations, fed with v_tap = 1."""
    w = 2.0 * math.pi * f_mhz * 1e6
    z1 = 1j * w * L_LOWER * scale
    z2 = 1j * w * L_UPPER * scale
    zm = 1j * w * K * math.sqrt(L_LOWER * L_UPPER) * scale
    i1, i2 = np.linalg.solve(np.array([[z1, zm], [zm, z2 + R_LOAD]]), [-1.0, 1.0])
    return 1.0 / (Y_ANT[0, 0] + (i2 - i1))


def _scale(material, f_mhz):
    return complex(material.mu(f_mhz)) / MU_REF


# One case per `core=` value the branch takes: none (the fixed-L model), a
# core carrying its material, the bare material, and a lossy core.
CASES = {
    "none": lambda: (None, None, lambda f: 1.0),
    "core-flat": lambda: (Core(flat(500.0, 4.0)), MU_REF, None),
    "material-flat": lambda: (flat(1200.0, 30.0), MU_REF, None),
    "core-lossy-mix": lambda: (Core(lossy_mix()), MU_REF, None),
}


@pytest.mark.parametrize("case", sorted(CASES))
@pytest.mark.parametrize("f_mhz", [1.8, 7.1, 28.4])
def test_each_core_value_against_the_closed_form(case, f_mhz):
    core, mu_ref, fixed = CASES[case]()
    net = _net(core=core, mu_ref=mu_ref)
    z = _reducer(net).driven_impedance(Y_ANT, _wl(f_mhz))[0]
    if fixed is not None:
        scale = fixed(f_mhz)
    else:
        material = getattr(core, "material", core)
        scale = _scale(material, f_mhz)
        assert material.asked and material.asked[-1] == pytest.approx(f_mhz, rel=1e-12)
    assert z == pytest.approx(closed_form_z(f_mhz, scale), rel=1e-10)


@pytest.mark.parametrize("f_mhz", [1.8, 7.1, 28.4])
def test_lossless_core_at_mu_ref_is_bit_identical_to_the_fixed_model(f_mhz):
    """Acceptance 1: μ′ = mu_ref and μ″ = 0 stamps the fixed-L, ql=None model
    to the bit — impedance and every budget row."""
    wl = _wl(f_mhz)
    fixed = _reducer(_net())
    cored = _reducer(_net(core=Core(flat(MU_REF)), mu_ref=MU_REF))
    assert cored.driven_impedance(Y_ANT, wl)[0] == fixed.driven_impedance(Y_ANT, wl)[0]
    v0, e0, p0, b0 = fixed.excited_state(Y_ANT, wl)
    v1, e1, p1, b1 = cored.excited_state(Y_ANT, wl)
    assert np.array_equal(v0, v1) and e0 == e1 and p0 == p1
    assert [tuple(r) for r in b0] == [tuple(r) for r in b1]


@pytest.mark.parametrize("f_mhz", [1.8, 7.1, 14.2, 28.4])
def test_core_loss_itemises_and_the_budget_balances(f_mhz):
    """Acceptance 2: the two section rows carry the core's loss as resistive
    dissipation, and input = network dissipation + what the antenna takes."""
    wl = _wl(f_mhz)
    red = _reducer(_net(core=Core(lossy_mix()), mu_ref=MU_REF))
    v, _eff, p_in, budget = red.excited_state(Y_ANT, wl)
    rows = dict(budget)
    lower = rows["Autotransformer f→top (lower)"]
    upper = rows["Autotransformer f→top (upper)"]
    assert lower + upper > 0.0
    p_ant = 0.5 * float(np.real(np.conj(v[:1]) @ Y_ANT @ v[:1]))
    p_net = sum(w for _label, w in budget)
    assert p_in == pytest.approx(p_net + p_ant, rel=1e-12)

    # The section rows sum to Re(Z)'s quadratic form in the section currents
    # — the independent figure, from the closed-form currents at v_tap = 1
    # scaled to the excited solve's tap voltage.
    w = 2.0 * math.pi * f_mhz * 1e6
    s = _scale(red.network.branches[0].core.material, f_mhz)
    z1, z2 = 1j * w * L_LOWER * s, 1j * w * L_UPPER * s
    zm = 1j * w * K * math.sqrt(L_LOWER * L_UPPER) * s
    zmat = np.array([[z1, zm], [zm, z2]])
    i = np.linalg.solve(np.array([[z1, zm], [zm, z2 + R_LOAD]]), [-1.0, 1.0]) * v[0]
    p_core = 0.5 * float(np.real(np.conj(i) @ zmat.real @ i))
    assert lower + upper == pytest.approx(p_core, rel=1e-10)


def test_a_lossy_mix_moves_the_upper_band_loss_against_a_fixed_ql():
    """Acceptance 3, the negative control: with a fixed ql matched to the
    mix's low-band Q, the two models nearly agree at 1.8 MHz and come far
    apart at 28 MHz, where the mix's μ″ has grown. Proves the core path ran."""

    def section_loss(f_mhz, **kw):
        _v, _e, p_in, budget = _reducer(_net(**kw)).excited_state(Y_ANT, _wl(f_mhz))
        return (
            sum(w for label, w in budget if label.startswith("Autotransformer")) / p_in
        )

    material = lossy_mix()
    q_low = material.mu(1.8).real / -material.mu(1.8).imag
    ql_low, core_low = (
        section_loss(1.8, ql=q_low),
        section_loss(1.8, core=Core(material), mu_ref=MU_REF),
    )
    ql_hi, core_hi = (
        section_loss(28.4, ql=q_low),
        section_loss(28.4, core=Core(material), mu_ref=MU_REF),
    )
    assert core_low == pytest.approx(ql_low, rel=0.25)
    assert core_hi > 5.0 * ql_hi
    assert material.asked == [pytest.approx(1.8), pytest.approx(28.4)]


def test_core_supersedes_ql():
    """`core` wins, as on `Transformer`: the ferrite is the loss, ql is unused."""
    wl = _wl(14.2)
    core = Core(lossy_mix())
    with_ql = _reducer(_net(core=core, mu_ref=MU_REF, ql=40.0)).driven_impedance(
        Y_ANT, wl
    )
    without = _reducer(_net(core=core, mu_ref=MU_REF)).driven_impedance(Y_ANT, wl)
    assert with_ql[0] == without[0]


def test_core_needs_mu_ref_and_mu_ref_needs_a_core():
    with pytest.raises(ValueError, match="needs mu_ref > 0"):
        Autotransformer(a="a", b="b", l_lower=1e-6, l_upper=4e-6, core=Core(flat(1.0)))
    with pytest.raises(ValueError, match="needs mu_ref > 0"):
        Autotransformer(
            a="a", b="b", l_lower=1e-6, l_upper=4e-6, core=Core(flat(1.0)), mu_ref=0.0
        )
    with pytest.raises(ValueError, match="without a core"):
        Autotransformer(a="a", b="b", l_lower=1e-6, l_upper=4e-6, mu_ref=800.0)


def test_a_core_with_stray_capacitance_is_refused_not_dropped():
    with pytest.raises(ValueError, match="c_stray"):
        Autotransformer(
            a="a",
            b="b",
            l_lower=1e-6,
            l_upper=4e-6,
            core=Core(flat(1.0), c_stray=3e-12),
            mu_ref=1.0,
        )


def test_a_core_without_a_permeability_is_refused():
    with pytest.raises(TypeError, match=r"material\.at"):
        Autotransformer(
            a="a", b="b", l_lower=1e-6, l_upper=4e-6, core=object(), mu_ref=1.0
        )
