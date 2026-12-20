"""One definition of a lumped load's power, every route (momwire#1340).

Before #1340 razor read a load's watts natively (`RazorSolver.lumped_load_power`,
the load on the fill's diagonal) and every other family through the port
algebra (the printout budgets' ``p_load``), each with its own copy of the
formula, and the native API gave bs2 no readout at all. Now every route reads
`momwire.lumped_load_power`:

    P = ½·Re(Z_L)·|I|²   (PEAK phasors, NEC's convention: P_in = ½·Re(V·I*))

handed razor's load-knot current, a terminated port's current
(`momwire.terminated_load_power`, the native readout for bs2 and every family
that serves a load as a port), or the printout's port current.

The gates here, and why each tolerance is what it is:

* **The two routes are one readout.** On razor, which serves a load both ways,
  the native diagonal stamp and the port termination are the same algebra
  (Sherman-Morrison on one diagonal entry), so their watts agree to rounding:
  measured ≤ 5e-14 relative over N = 20…160; the gate is 1e-11, the bound
  `test_razor_loading.py` already holds the single-load case to.
* **bs2 against razor2p, per load**, at the engines' known agreement: the
  UNLOADED input impedance's |ΔZ|/|Z| between the two on the same mesh, which
  is razor's first-order mesh error (`RazorFarMeshClass`). Measured, the
  per-load gap is 0.55–0.75 of it at N = 20, 40, 80, 160 (both loads); a
  readout error of a factor two, or a dropped ½, is two orders past it.
* **Power balance**, through the NEC-5 printout on an invented lossy-loaded
  dipole: input = radiated + loads, with RADIATED read INDEPENDENTLY off the
  full-sphere pattern (``POWER RADIATED ASSUMING RADIATION INTO 4*PI``,
  average power gain × input power), not the budget's subtraction. That
  far-field figure has a floor of its own, unloaded: bs2's reads 0.70 % under
  its input power at N = 21 and 0.22 % at N = 41 (it falls as N⁻²; razor2p's
  reads -0.004 % at N = 41). So the gate is not "the residual is zero" but
  "the loaded deck sits on the SAME floor": with r = far-field / (input −
  loads), r_loaded must equal r_unloaded. The tolerance is the printed
  digits' bound plus the floor's movement with the current shape: input and
  loss print 5 figures (± 5e-8 W each on ~4e-3 W, so r_loaded carries ≤ 4e-5
  and r_unloaded ≤ 1.2e-5), the far-field figure 6 (≤ 5e-6), together
  ≤ 6e-5; the floor moved ≤ 5e-5 between the loaded and unloaded decks at
  every mesh measured (N = 21, 41, 81, both engines). The gate is 2e-4,
  which resolves a load-power error of 4e-4 of the loads' watts on this deck
  (loads ≈ 0.48 of radiated).
* **The issue's gate**: the budget totals of bs2 and razor2p on the loaded
  deck agree to the unloaded decks' input-power agreement (3.1 % against
  5.1 % at N = 41).
"""

from __future__ import annotations

import re
import warnings

import numpy as np
import pytest

from momwire import (
    BSplineSolver,
    RazorSolver,
    lumped_load_power,
    terminated_load_power,
)
from momwire.dropin.nec5._shell import render

# ---------------------------------------------------------------- the definition


def test_the_definition_is_half_re_z_times_peak_current_squared():
    total, per = lumped_load_power([50.0, 30.0 + 40.0j, 7.0j], [1.0, 2.0j, 3.0])
    # 50 ohm at 1 A peak dissipates 25 W, not 50 W: the ½ of a peak phasor.
    assert per.tolist() == [25.0, 60.0, 0.0]
    assert total == 85.0


def test_an_active_load_reads_negative_and_none_is_structurally_absent():
    total, per = lumped_load_power([-10.0], [2.0])
    assert total == -20.0 and per.tolist() == [-20.0]
    total0, per0 = lumped_load_power([], [])
    assert total0 == 0.0 and per0.shape == (0,)


def test_one_excitation_only_and_one_current_per_load():
    with pytest.raises(ValueError, match="1-D"):
        lumped_load_power([50.0, 50.0], np.ones((2, 2)))
    with pytest.raises(ValueError, match="one current per load"):
        lumped_load_power([50.0, 50.0], [1.0])


def test_the_total_is_the_sum_of_the_shares_bit_for_bit():
    """Scaling by ½ is exact, so ``total`` (½ of the sum, the expression both
    printout budgets always wrote) and the shares' own sum are one number."""
    rng = np.random.default_rng(1340)
    z = rng.normal(size=37) * 100 + 1j * rng.normal(size=37) * 100
    i = rng.normal(size=37) * 1e-3 + 1j * rng.normal(size=37) * 1e-3
    total, per = lumped_load_power(z, i)
    assert total == float(per.sum())
    assert total == 0.5 * float(np.sum(np.real(z) * np.abs(i) ** 2))


# ---------------------------------------------------------------- the routes

L, WL, RAD = 0.5, 1.0, 1e-3
WIRES = [np.array([[0.0, 0.0, -L / 2], [0.0, 0.0, L / 2]])]
ZA, ZB = 25.0 + 15.0j, 40.0 - 10.0j


def _sites(n):
    """The feed at the centre knot and two loads a quarter-wire either side,
    on knots of an ``n``-segment mesh (razor snaps a load to a knot)."""
    h = L / n
    return L / 2, L / 2 - (n // 4) * h, L / 2 + (n // 4) * h


def _common(n):
    return dict(wires=WIRES, n_per_edge_per_wire=[[n]], wire_radius=RAD, wavelength=WL)


def _razor_native(n):
    feed, a1, a2 = _sites(n)
    sim = RazorSolver(
        **_common(n), feed_arclength=feed, lumped_loads=[(0, a1, ZA), (0, a2, ZB)]
    )
    _z, coeffs = sim.compute_impedance()
    return sim, coeffs


def _port_y(cls, n):
    feed, a1, a2 = _sites(n)
    ports = [(0, feed, 1.0), (0, a1, 0.0), (0, a2, 0.0)]
    return cls(**_common(n), feeds=ports).compute_y_matrix()


def test_razor_hands_its_knot_current_to_the_shared_definition():
    sim, coeffs = _razor_native(20)
    geom = sim._build_geometry()
    feed, a1, a2 = _sites(20)
    idx = [sim._lumped_site_index(geom, 0, 0, a) for a in (a1, a2)]
    total, per = sim.lumped_load_power(coeffs)
    ref_total, ref_per = lumped_load_power([ZA, ZB], np.asarray(coeffs)[idx])
    assert total == ref_total
    assert per.tolist() == ref_per.tolist()


@pytest.mark.parametrize("n", [20, 40])
def test_razor_native_and_its_port_termination_are_one_readout(n):
    sim, coeffs = _razor_native(n)
    total_n, per_n = sim.lumped_load_power(coeffs)
    total_p, per_p = terminated_load_power(
        _port_y(RazorSolver, n), {1: ZA, 2: ZB}, [1.0]
    )
    assert abs(total_p - total_n) / total_n < 1e-11
    np.testing.assert_allclose(per_p, per_n, rtol=1e-11)


@pytest.mark.parametrize("n", [20, 40])
def test_bs2_per_load_power_agrees_with_razor2p_to_their_known_agreement(n):
    sim, coeffs = _razor_native(n)
    _total_r, per_r = sim.lumped_load_power(coeffs)
    y_b = _port_y(BSplineSolver, n)
    y_r = _port_y(RazorSolver, n)
    _total_b, per_b = terminated_load_power(y_b, {1: ZA, 2: ZB}, [1.0])
    z_b, z_r = 1.0 / y_b[0, 0], 1.0 / y_r[0, 0]
    known = abs(z_b - z_r) / abs(z_b)
    gap = np.abs(per_b - per_r) / np.abs(per_r)
    assert np.all(gap <= known), (gap, known)
    # ...and a real comparison, not two zeros: both loads burn milliwatts.
    assert np.all(per_b > 1e-4) and np.all(per_r > 1e-4)


def test_terminated_load_power_refuses_what_terminate_ports_refuses():
    y = _port_y(BSplineSolver, 20)
    with pytest.raises(ValueError, match="outside"):
        terminated_load_power(y, {3: ZA}, [1.0])
    with pytest.raises(ValueError, match="every port is loaded"):
        terminated_load_power(y, {0: ZA, 1: ZA, 2: ZB}, [])
    with pytest.raises(ValueError, match="one voltage per"):
        terminated_load_power(y, {1: ZA}, [1.0])
    assert terminated_load_power(y, {}, [1.0, 0.0, 0.0])[1].shape == (0,)


# ---------------------------------------------------------------- the balance

_NUM = r"(-?\d\.\d+E[+-]\d\d)"


def _printout(basis: str, loaded: bool, n: int = 41) -> dict[str, float]:
    mid = n // 2 + 1
    loads = (
        f"LD 4,1,{mid - n // 4},1,25.,15.\nLD 4,1,{mid + n // 4},1,40.,-10.\n"
        if loaded
        else ""
    )
    deck = (
        "CM invented lossy-loaded dipole, momwire#1340\nCE\n"
        f"GW 1,{n},0.,0.,-.25,0.,0.,.25,.001\nGE 0,-1\n{loads}GN -1\n"
        f"FR 0,1,0,0,299.7925\nEX 0,1,{mid},0,1.,0.\n"
        "RP 0,91,181,1001,0.,0.,2.,2.\nEN\n"
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        text = render(deck, basis=basis)
    loss = re.search(r"WIRE LOSS     = " + _NUM, text)
    return {
        "input": float(re.search(r"INPUT POWER   = " + _NUM, text).group(1)),
        "loads": float(loss.group(1)) if loss else 0.0,
        "far": float(re.search(r"INTO 4\*PI STERADIANS = " + _NUM, text).group(1)),
    }


@pytest.mark.integration
@pytest.mark.parametrize("basis", ["bs2", "razor2p"])
def test_input_is_radiated_plus_loads_with_radiated_read_off_the_pattern(basis):
    bare = _printout(basis, loaded=False)
    lossy = _printout(basis, loaded=True)
    assert bare["loads"] == 0.0
    assert lossy["loads"] > 0.25 * lossy["input"]  # the loads are not dust
    r_bare = bare["far"] / bare["input"]
    r_lossy = lossy["far"] / (lossy["input"] - lossy["loads"])
    assert abs(r_lossy - r_bare) <= 2e-4, (basis, r_bare, r_lossy)


@pytest.mark.integration
def test_the_budget_totals_agree_on_bs2_and_razor2p_for_a_loaded_deck():
    """The issue's gate (Steve, 2026-10-05): one shared readout, so the two
    families' load totals differ only by their solutions' own agreement."""
    b, r = _printout("bs2", True), _printout("razor2p", True)
    b0, r0 = _printout("bs2", False), _printout("razor2p", False)
    known = abs(b0["input"] - r0["input"]) / b0["input"]
    assert abs(b["loads"] - r["loads"]) / b["loads"] <= known
