"""`pair_reuse` declines by cost on sinusoidal and razor2p (momwire#2047,
#2061; THE COST RULE in `_sin_pair_reuse_core.h` and
`_razor_pair_reuse_core.h`).

Every deck here is invented: log-periodic dipole arrays, every element its
own length, which compress about 2x (few congruent pairs), and the same
arrays meshed finer or a parallel curtain, which repay a plan.

Held:
- a free-space deck the rule prices past the fill declines with the rule's
  words, and its Z is the fill's with the reuse off, to the bit;
- a deck the rule serves is served (its census is the plan's);
- the sample declines a deck before its census, in its own words;
- the rule is free space only and steps aside for `verify`;
- the test hook serves what the rule declines, and plans are keyed on it;
- the reuse's worker pool is the solve's OpenMP width (momwire#2047 item 2);
- a wire map read twice for one plan is the same map (momwire#2144).

The executables make the same decision because the rule lives in the plan's
C++ (both routes call it); tests/test_sin_pair_reuse_cxx_1911.py holds the
NEC-4.2 slot's C++ fill to Python's decline on the LPDA.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from momwire import _sin_pair_reuse as pr
from momwire import deck as dk
from momwire import razor
from momwire._accel import acc
from momwire.razor import RazorSolver

pytestmark = [
    pytest.mark.skipif(
        acc is None
        or not getattr(acc, "sin_pair_reuse_cost_rule_2047", False)
        or not hasattr(acc, "razor_reuse_set_cost_rule"),
        reason="needs the reuse cost rule's C++",
    ),
    pytest.mark.filterwarnings("ignore"),
]

COST = "the plan would cost more than it saves (est. "
SAMPLED = "the plan would cost more than it saves (sampled: at least "


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv("MOMWIRE_X_PAIR_REUSE", raising=False)
    monkeypatch.setattr(razor, "_RAZOR_CXX", False)
    for hook in (acc.sin_pair_reuse_set_cost_rule, acc.razor_reuse_set_cost_rule):
        hook(True)
    pr.clear_shared_plans()
    acc.razor_reuse_cache_clear()
    yield
    for hook in (acc.sin_pair_reuse_set_cost_rule, acc.razor_reuse_set_cost_rule):
        hook(True)
    pr.clear_shared_plans()
    acc.razor_reuse_cache_clear()


def lpda(n=30, segs=31, tau=0.93, ground="free", sigma=0.06, length=1.5):
    """A log-periodic dipole array along x, its elements along y, fed at the
    shortest: NEC-2 dialect, one frequency."""
    lines, x, half = ["CM invented log-periodic array", "CE"], 0.0, length / 2
    z = 0.0 if ground == "free" else 3.0
    for i in range(n):
        lines.append(
            f"GW {i + 1} {segs} {x:.6f} {-half:.6f} {z} {x:.6f} {half:.6f} {z} 0.003"
        )
        x += 4 * sigma * half
        half *= tau
    lines += ["GE 0" if ground == "free" else "GE 1"]
    if ground == "pec":
        lines.append("GN 1")
    lines += [f"EX 0 {n} {segs // 2 + 1} 0 1 0", "FR 0 1 0 0 150 0", "XQ", "EN"]
    return "\n".join(lines) + "\n"


def curtain(n=10, segs=41):
    """Ten equal parallel wires: every pair repeats down the curtain."""
    lines = ["CM invented curtain", "CE"]
    lines += [
        f"GW {i + 1} {segs} {0.4 * i} -0.7 0 {0.4 * i} 0.7 0 0.003" for i in range(n)
    ]
    lines += ["GE 0", f"EX 0 1 {segs // 2 + 1} 0 1 0", "FR 0 1 0 0 100 0", "XQ", "EN"]
    return "\n".join(lines) + "\n"


def sin_fill(text, reuse, verify=False):
    """(Z, the solver) of one sinusoidal fill at the deck's frequency, the
    reuse asked for as a drop-in asks (MOMWIRE_X_PAIR_REUSE); `verify` as
    `pair_reuse="verify"` binds it."""
    model = dk.parse(text, "nec2")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("MOMWIRE_X_PAIR_REUSE", "1" if reuse else "0")
        s = dk.build_solver(model, basis="sinusoidal").solver
    s._pair_reuse_verify = verify
    geom = s._build_geometry()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        z = np.asarray(s._assemble_Z(geom, s.k)[0]).copy()
    return z, s


def test_a_poorly_repeating_deck_declines_and_fills_as_off():
    """The 930-segment LPDA: its census finds 0.49 classes a pair, which the
    rule prices at 1.39x the fill. The fill is the fill without the reuse."""
    z_on, s = sin_fill(lpda(), True)
    assert s.pair_reuse_declined is not None
    assert s.pair_reuse_declined.startswith(COST), s.pair_reuse_declined
    assert s.pair_reuse_census == {}
    report = s.fill_report(wires=False)["reuse"]
    assert report["state"] == "declined"
    assert report["declined"] == s.pair_reuse_declined
    z_off, _ = sin_fill(lpda(), False)
    assert z_on.tobytes() == z_off.tobytes()


def test_the_sample_declines_before_the_census():
    """An LPDA of 45 short elements: the sample's bound on its classes
    already prices the plan past the fill, so no census runs; the fill is
    the fill without the reuse."""
    deck = lpda(n=45, segs=11, tau=0.95)
    z_on, s = sin_fill(deck, True)
    assert s.pair_reuse_declined is not None
    assert s.pair_reuse_declined.startswith(SAMPLED), s.pair_reuse_declined
    z_off, _ = sin_fill(deck, False)
    assert z_on.tobytes() == z_off.tobytes()


def test_a_deck_that_repeats_is_served():
    """The curtain: 469 classes for 168,100 pairs, served."""
    _, s = sin_fill(curtain(), True)
    assert s.pair_reuse_declined is None
    pairs, classes, _near = s.pair_reuse_census["direct"]
    assert pairs == 410 * 410 and classes < pairs // 100


def test_the_rule_is_free_space_only():
    """Over a perfect ground the plan also serves the image block, which the
    rule does not count: the same LPDA is served there."""
    _, s = sin_fill(lpda(ground="pec"), True)
    assert s.pair_reuse_declined is None
    assert set(s.pair_reuse_census) == {"direct", "image"}


def test_verify_is_never_declined_by_cost():
    _, s = sin_fill(lpda(), True, verify=True)
    assert s.pair_reuse_declined is None
    assert s.pair_reuse_verify_max <= pr.VERIFY_TOL


def test_the_hook_serves_what_the_rule_declines():
    """Plans are keyed on the rule: the declined plan cached first is not
    the one the hook's fill finds."""
    _, s = sin_fill(lpda(), True)
    assert s.pair_reuse_declined.startswith(COST)
    acc.sin_pair_reuse_set_cost_rule(False)
    _, s = sin_fill(lpda(), True)
    assert s.pair_reuse_declined is None
    acc.sin_pair_reuse_set_cost_rule(True)
    _, s = sin_fill(lpda(), True)
    assert s.pair_reuse_declined.startswith(COST)


def test_the_constants_are_the_cores():
    assert (pr.COST_CLASS, pr.COST_NEAR_PAIR, pr.COST_NEAR_BLOCK, pr.COST_GATHER) == (
        2.0,
        0.4,
        2900.0,
        0.2,
    )
    assert acc.razor_reuse_costs == (1.25, 1250.0)


# --- razor2p ----------------------------------------------------------------


def razor_lpda(segs, n=30, tau=0.93):
    wires, half, x = [], 0.75, 0.0
    for _ in range(n):
        wires.append(np.array([[x, -half, 0.0], [x, half, 0.0]]))
        x += 0.24 * half
        half *= tau
    return wires


def razor_fill(wires, nsegs, mode):
    s = RazorSolver(
        wires=wires,
        nsegs=nsegs,
        wire_radius=0.003,
        wavelength=2.0,
        nec5_quadrature=True,
        extended_kernel=True,
        pair_reuse=mode,
    )
    y = s.compute_port_solution().y
    return np.asarray(y).copy(), s


def test_razor_declines_a_deck_that_would_not_repay():
    """The LPDA at 21 segments an element (630): its groups' rectangles and
    calls cost about 1.15x the kernel calls they replace. The answer is the
    fill's without the reuse."""
    y_on, s = razor_fill(razor_lpda(21), 21, True)
    assert s.pair_reuse_declined is not None
    assert s.pair_reuse_declined.startswith(COST), s.pair_reuse_declined
    report = s.fill_report(wires=False)["reuse"]
    assert report["state"] == "declined" and report["declined"] == s.pair_reuse_declined
    y_off, _ = razor_fill(razor_lpda(21), 21, False)
    assert y_on.tobytes() == y_off.tobytes()


def test_razor_serves_the_same_array_meshed_finer():
    """At 31 segments an element (930) the rectangles are 0.54 of the pairs,
    0.76 of the fill: served."""
    _, s = razor_fill(razor_lpda(31), 31, True)
    assert s.pair_reuse_declined is None
    st = razor._PAIR_REUSE_STATS[0]
    assert st["declined"] is None and st["classes"] < st["pairs"] // 1.8


def test_razor_verify_and_the_hook_are_never_declined_by_cost():
    _, s = razor_fill(razor_lpda(21), 21, "verify")
    assert s.pair_reuse_declined is None
    acc.razor_reuse_set_cost_rule(False)
    _, s = razor_fill(razor_lpda(21), 21, True)
    assert s.pair_reuse_declined is None


# --- the worker pool and the wire map ---------------------------------------


def test_the_pool_is_the_solves_openmp_width():
    """momwire#2047 item 2: the reuse's workers follow the OpenMP team the
    solve runs (the deck's thread rule sets it through threadpoolctl), not
    the affinity mask."""
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=3, user_api="openmp"):
        assert pr._workers() == 3
        assert pr._pool()._max_workers == 3
    with threadpool_limits(limits=2, user_api="openmp"):
        assert pr._workers() == 2


def test_a_wire_map_read_again_is_the_same_map():
    """momwire#2144: a second read of one plan's wires is answered from the
    memo and is the first read's map; another solver on the same deck reads
    the same plan, and the same map."""
    _, s = sin_fill(curtain(), True)
    first = s.fill_report()["reuse"]["wires"]
    assert s.fill_report()["reuse"]["wires"] == first
    _, t = sin_fill(curtain(), True)
    assert t.fill_report()["reuse"]["wires"] == first
    _, r = razor_fill(razor_lpda(31), 31, True)
    once = r.fill_report()["reuse"]["wires"]
    assert r.fill_report()["reuse"]["wires"] == once
