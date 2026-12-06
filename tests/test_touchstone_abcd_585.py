"""momwire#585 — a `TouchstoneTwoPort` whose [Y] has a pole stamps its chain
matrix instead of refusing.

A measured .s2p of a matched half-wave coax has I + S = 0, so Y does not
exist there; its chain matrix is [[−1, 0], [0, −1]]. The same is true of any
two-port with B = 0, an ideal transformer among them. The reducer now converts
S → ABCD at stamp time for exactly those frequencies, and ONLY those: wherever
``y_at`` answers, Y is still the stamp.

Every two-port here is invented. The data class mimics a Touchstone reader's
contract — ``nports``, ``y_at`` (guarded the way antennaknobs' reader guards
it), ``s_at`` and ``z0`` — without parsing a file.
"""

from __future__ import annotations

import cmath
import math

import numpy as np
import pytest

from momwire.networks import (
    C_LIGHT,
    TL,
    Admittance,
    Driven,
    Network,
    NetworkReducer,
    PortOnWire,
    PortVirtual,
    Shunt,
    SingularNetworkError,
    TouchstoneTwoPort,
    Transformer,
    s_to_abcd,
    tl_abcd,
)

Z0 = 50.0
F_MHZ = 14.2
WL = C_LIGHT / (F_MHZ * 1e6)
OMEGA = 2.0 * math.pi * F_MHZ * 1e6
Y_ANT = np.array([[0.004 + 0.0015j]])


class SData:
    """An invented .s2p: S(f) from a function, Y by the reader's own
    conversion, refusing where I + S has no inverse (as antennaknobs'
    `Touchstone.y_at` does, at the same reciprocal-condition threshold)."""

    nports = 2

    def __init__(self, s_of_f, z0=Z0, error=SingularNetworkError, offer_s=True):
        self._s = s_of_f
        self.z0 = z0
        self._error = error
        self.y_calls, self.s_calls = [], []
        if not offer_s:
            self.s_at = None

    def s_at(self, f_hz):
        self.s_calls.append(f_hz)
        return np.asarray(self._s(f_hz), dtype=np.complex128)

    def y_at(self, f_hz):
        self.y_calls.append(f_hz)
        s = np.asarray(self._s(f_hz), dtype=np.complex128)
        m = np.eye(2) + s
        sv = np.linalg.svd(m, compute_uv=False)
        if not sv[-1] >= 1e-12 * max(sv[0], 1.0):  # I + S = 0 included
            raise self._error(f"I + S has no inverse at {f_hz / 1e6:.6g} MHz")
        return (1.0 / self.z0) * (np.eye(2) - s) @ np.linalg.inv(m)


def abcd_to_s(abcd, z0=Z0):
    """The textbook ABCD → S (Pozar table 4.2) — the inverse conversion, used
    only to INVENT .s2p data from a two-port whose ABCD is known by hand."""
    a, b, c, d = abcd
    den = a + b / z0 + c * z0 + d
    return np.array(
        [
            [(a + b / z0 - c * z0 - d) / den, 2.0 * (a * d - b * c) / den],
            [2.0 / den, (-a + b / z0 - c * z0 + d) / den],
        ]
    )


def half_wave_line(f_half_hz, zc=Z0):
    """Lossless line of characteristic impedance ``zc``, a half wave at
    ``f_half_hz``: ABCD = [[cos θ, j·zc·sin θ], [j·sin θ/zc, cos θ]]."""

    def s_of_f(f_hz):
        th = math.pi * f_hz / f_half_hz
        return abcd_to_s(
            (math.cos(th), 1j * zc * math.sin(th), 1j * math.sin(th) / zc, math.cos(th))
        )

    return s_of_f


def _net(branches, extra_ports=("b",)):
    ports = {"f": PortOnWire("f")}
    ports.update({p: PortVirtual(p) for p in extra_ports})
    return Network(ports=ports, branches=branches, sources=[Driven(port="f")])


def _reducer(net):
    names = list(net.ports)
    return NetworkReducer(net, {n: i for i, n in enumerate(names)}, len(names))


def _z(branches, extra_ports=("b",)):
    return _reducer(_net(branches, extra_ports)).driven_impedance(Y_ANT, WL)[0]


def _probe_kinds(branches, extra_ports=("b",)):
    system = _reducer(_net(branches, extra_ports)).apply_branches(Y_ANT, WL)
    return [p[1] for p in system.probes]


# ---------------------------------------------------------------------------
# The conversion itself
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("theta_deg", [10.0, 63.0, 90.0, 179.0, 180.0, 250.0])
@pytest.mark.parametrize("zc", [50.0, 75.0, 300.0])
def test_s_to_abcd_inverts_a_lossless_line(theta_deg, zc):
    th = math.radians(theta_deg)
    want = (math.cos(th), 1j * zc * math.sin(th), 1j * math.sin(th) / zc, math.cos(th))
    got = s_to_abcd(abcd_to_s(want), Z0)
    assert got == pytest.approx(want, rel=1e-12, abs=1e-12)


def test_s_to_abcd_matches_the_tl_chain_matrix_of_a_lossy_line():
    want = tl_abcd(75.0, 7.3, WL, vf=0.66, k1=0.3, k2=0.02)
    got = s_to_abcd(abcd_to_s(want), Z0)
    assert got == pytest.approx(tuple(want), rel=1e-12)


def test_s_to_abcd_refuses_a_network_that_transmits_nothing():
    with pytest.raises(SingularNetworkError, match="transmits nothing"):
        s_to_abcd(np.array([[0.3, 0.0], [0.0, -0.2]]), Z0)


# ---------------------------------------------------------------------------
# Raises today -> answers now, against an independent reference
# ---------------------------------------------------------------------------


def test_the_matched_half_wave_y_route_raises():
    """The premise: this data's Y route raises at the half-wave frequency."""
    data = SData(half_wave_line(F_MHZ * 1e6))
    with pytest.raises(SingularNetworkError):
        data.y_at(F_MHZ * 1e6)
    assert s_to_abcd(data.s_at(F_MHZ * 1e6), Z0) == pytest.approx(
        (-1, 0, 0, -1), abs=1e-13
    )


@pytest.mark.parametrize("zc", [50.0, 75.0, 450.0])
def test_a_half_wave_line_is_a_through_line_at_any_impedance(zc):
    """Reference by hand: a lossless half wave repeats its load, whatever its
    Zc, so the port sees the antenna in parallel with the load (2·Z0 + j·75)."""
    z_load = 2.0 * Z0 + 75j
    l_load = z_load.imag / OMEGA
    data = SData(half_wave_line(F_MHZ * 1e6, zc))
    z = _z(
        [TouchstoneTwoPort("f", "b", data), Shunt(port="b", r=z_load.real, l=l_load)]
    )
    want = 1.0 / (Y_ANT[0, 0] + 1.0 / z_load)
    assert z == pytest.approx(want, rel=1e-12)
    assert data.s_calls == [pytest.approx(F_MHZ * 1e6)]


def test_a_half_wave_line_matches_the_tl_branch_at_its_pole():
    """Second reference: the same line as a `TL` (its own chain-matrix stamp,
    from line constants rather than from S)."""
    vf = 0.66
    length = 0.5 * vf * WL
    data = SData(half_wave_line(F_MHZ * 1e6, 75.0))
    load = Shunt(port="b", r=87.0, c=120e-12)
    z_s2p = _z([TouchstoneTwoPort("f", "b", data), load])
    z_tl = _z([TL(a="f", b="b", z0=75.0, length=length, vf=vf), load])
    assert z_s2p == pytest.approx(z_tl, rel=1e-12)


@pytest.mark.parametrize("n", [0.5, 2.0, 3.0])
def test_an_ideal_transformer_s2p_matches_the_lumped_transformer(n):
    """A .s2p of an ideal n:1 transformer with a shunt C across its input:
    ABCD = [[n, 0], [jωC·n, 1/n]], B = 0, so it has no Y at ANY frequency.
    The equivalent lumped network — `Transformer` plus a `Shunt` — is stamped
    through Group-2 rows that share no code with the chain-matrix route."""
    c = 47e-12
    abcd = (n, 0.0, 1j * OMEGA * c * n, 1.0 / n)
    data = SData(lambda f: abcd_to_s(abcd))
    load = Shunt(port="b", r=410.0, l=1.1e-6)
    z_s2p = _z([TouchstoneTwoPort("f", "b", data), load])
    z_lumped = _z(
        [
            Transformer(a="f", b="b", n=n),
            Shunt(port="f", c=c, parallel=True),
            load,
        ]
    )
    assert z_s2p == pytest.approx(z_lumped, rel=1e-12)


def test_a_consumers_own_singular_error_class_takes_the_route_too():
    """antennaknobs' reader raises ITS OWN `SingularNetworkError` (it carries
    its own copy of the network core). The name is the contract."""

    class SingularNetworkError(ValueError):
        pass

    data = SData(half_wave_line(F_MHZ * 1e6), error=SingularNetworkError)
    z = _z([TouchstoneTwoPort("f", "b", data), Shunt(port="b", r=100.0)])
    assert z == pytest.approx(1.0 / (Y_ANT[0, 0] + 0.01), rel=1e-12)


def test_the_abcd_route_itemises_a_lossless_line_at_zero_watts():
    data = SData(half_wave_line(F_MHZ * 1e6))
    net = _net(
        [TouchstoneTwoPort("f", "b", data), Shunt(port="b", r=100.0, parallel=True)]
    )
    _v, _e, p_in, budget = _reducer(net).excited_state(Y_ANT, WL)
    rows = dict(budget)
    assert abs(rows["Touchstone f→b"]) <= 1e-12 * p_in
    assert rows["Shunt b"] > 0.0


# ---------------------------------------------------------------------------
# Wherever Y exists, Y stays the stamp
# ---------------------------------------------------------------------------


def test_a_finite_y_keeps_the_y_stamp_bit_for_bit():
    """Off the pole the route is the one it always was: S is never asked
    for, and the answer is bit-identical to the same Y stamped as a fixed
    `Admittance` block (which the change does not touch)."""
    data = SData(half_wave_line(1.37 * F_MHZ * 1e6, 75.0))
    load = Shunt(port="b", r=87.0, c=120e-12)
    z = _z([TouchstoneTwoPort("f", "b", data), load])
    y = data.y_at(F_MHZ * 1e6)
    z_ref = _z([Admittance(ports=("f", "b"), y=tuple(map(tuple, y))), load])
    assert z == z_ref
    assert data.s_calls == []
    assert _probe_kinds([TouchstoneTwoPort("f", "b", data), load])[0] == "group1"


def test_the_pole_takes_the_chain_stamp():
    data = SData(half_wave_line(F_MHZ * 1e6))
    kinds = _probe_kinds([TouchstoneTwoPort("f", "b", data), Shunt(port="b", r=100.0)])
    assert kinds[0] == "group2abcd"


def test_data_without_s_refuses_exactly_as_before():
    data = SData(half_wave_line(F_MHZ * 1e6), offer_s=False)
    with pytest.raises(SingularNetworkError, match=r"I \+ S has no inverse"):
        _z([TouchstoneTwoPort("f", "b", data), Shunt(port="b", r=100.0)])


def test_an_out_of_range_frequency_is_not_rerouted():
    """Only the pole is rerouted: any other y_at failure propagates as is."""

    class OutOfRange(SData):
        def y_at(self, f_hz):
            raise ValueError("solve frequency is outside the Touchstone data range")

    data = OutOfRange(half_wave_line(F_MHZ * 1e6))
    with pytest.raises(ValueError, match="outside the Touchstone data range"):
        _z([TouchstoneTwoPort("f", "b", data), Shunt(port="b", r=100.0)])
    assert data.s_calls == []


def test_neither_y_nor_abcd_refuses_naming_both():
    """S = −I: both ports shorted to the datum and nothing through, so
    I + S is singular AND S21 = 0 — no Y and no chain matrix either."""
    data = SData(lambda f: -np.eye(2))
    with pytest.raises(
        SingularNetworkError, match="neither an admittance matrix"
    ) as info:
        _z([TouchstoneTwoPort("f", "b", data), Shunt(port="b", r=100.0)])
    assert isinstance(info.value.__cause__, SingularNetworkError)


def test_a_sweep_through_the_pole_is_continuous():
    """Either side of the pole the Y route answers; at it, the chain route.
    The three answers sit on one smooth curve."""
    f_half = F_MHZ * 1e6
    data = SData(half_wave_line(f_half, 75.0))
    load = Shunt(port="b", r=87.0, c=120e-12)
    net = _net([TouchstoneTwoPort("f", "b", data), load])
    red = _reducer(net)
    zs = []
    for df in (-1e3, 0.0, 1e3):
        wl = C_LIGHT / (f_half + df)
        zs.append(red.driven_impedance(Y_ANT, wl)[0])
    assert abs(zs[1] - 0.5 * (zs[0] + zs[2])) < 1e-6 * abs(zs[1])
    assert cmath.isfinite(zs[1])
