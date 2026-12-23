"""momwire#2249: bs2's `pair_reuse` declines a free-space deck whose plan
would not repay its fill, by THE COST RULE (`_bspline_pair_reuse_core.h`).

On a 5-element stepped-taper Yagi of about 4 in segments the plan copied a
third of the pairs and every step filled about 35 % slower (sse2 exe 17.4 ->
23.6 ms a step): its groups' calls saved 12 % of the kernel's node pairs,
less than the windowed copies and the per-edge same-edge routine cost. The
rule counts both sides in kernel node pairs and declines there, naming the
estimate; the decks where reuse pays keep their plans
(scratch/2249-bs2-reuse-slow has the timings).

Every printout here comes from `_shell.render`, the production seam.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from momwire import _accel, bspline
from momwire.dropin.nec5 import _shell

acc = _accel.acc
pytestmark = pytest.mark.skipif(
    acc is None or not hasattr(acc, "bspline_reuse_copy_node_pairs"),
    reason="needs the C++ reuse plan with THE COST RULE",
)
REUSE = "MOMWIRE_X_PAIR_REUSE"
RULE = "the plan would cost more than it saves"
# The estimate on the issue deck. 1.25 before momwire#2407: its taper
# steps' near pairs of two edges (the inner sections are alike in every
# element) were each step's own classes; THE NEAR KEY shares the congruent
# ones, so the groups evaluate fewer pairs. Still past 1, still declined.
EST = "1.22"

# The issue's invented deck: five elements, three tube sections a side and a
# tip, segments that do not divide the sections evenly (373 segments).
_ELEMENTS = [
    (0, 154.0, 15),
    (52, 148.5, 14),
    (118, 141.0, 12),
    (205, 139.25, 12),
    (301, 136.0, 11),
]
_RADII = (0.125, 0.15625, 0.1875, 0.21875, 0.1875, 0.15625, 0.125)


def yagi(ground: str = "GE 0", z: float = 0, steps: int = 1) -> str:
    gw, tag = [], 0
    for x, half, n_tip in _ELEMENTS:
        bounds = (-half, -92.0, -66.0, -36.0, 36.0, 66.0, 92.0, half)
        counts = (n_tip, 7, 8, 19, 8, 7, n_tip)
        for i in range(7):
            tag += 1
            gw.append(
                f"GW {tag} {counts[i]} {x} {bounds[i]} {z} {x} {bounds[i + 1]} {z} {_RADII[i]}"
            )
    return "\n".join(
        [
            "CM invented 5-el stepped-taper Yagi",
            "CE",
            *gw,
            "GS 0 0 0.0254",
            ground,
            "EX 0 11 10 0 1 0",
            f"FR 0 {steps} 0 0 20.5 0.01",
            "RP 0 1 9 1000 90 0 0 45",
            "EN",
            "",
        ]
    )


def lpda() -> str:
    """15 uniform elements, each its own length and spacing (315 segments):
    reuse pays here on both ISAs (0.78 / 0.81 of the fill)."""
    gw, x, half = [], 0.0, 3.9
    for i in range(15):
        gw.append(f"GW {i + 1} 21 {x:.5f} {-half:.5f} 0 {x:.5f} {half:.5f} 0 0.006")
        x += 0.24 * half
        half *= 0.92
    return "\n".join(
        [
            "CM invented log-periodic",
            "CE",
            *gw,
            "GE 0",
            "EX 0 15 11 0 1 0",
            "FR 0 1 0 0 14.0 0.1",
            "RP 0 1 9 1000 90 0 0 45",
            "EN",
            "",
        ]
    )


def note(deck: str, monkeypatch) -> str:
    monkeypatch.setenv(REUSE, "1")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return _shell.render(deck, basis="bs2").splitlines()[2].strip()


@pytest.fixture(autouse=True)
def _fresh_plans():
    acc.bspline_reuse_cache_clear()
    yield
    acc.bspline_reuse_cache_clear()


def test_the_issue_deck_declines_by_name(monkeypatch):
    assert note(yagi(), monkeypatch) == (
        f"momwire: pair_reuse not used - {RULE} (est. {EST}x the fill)"
    )


def test_a_deck_where_reuse_pays_keeps_its_plan(monkeypatch):
    assert note(lpda(), monkeypatch) == "momwire: pair_reuse used"


def test_over_a_ground_the_rule_steps_aside(monkeypatch):
    """The plan then serves the image block too, which the rule does not
    count: the same mesh 300 in over PEC keeps its plan."""
    assert (
        note(yagi(ground="GE 1\nGN 1", z=300), monkeypatch)
        == "momwire: pair_reuse used"
    )


def _plan_of(monkeypatch, deck):
    """The issue deck's census handle and the solver that asked for it."""
    seen = {}
    orig = bspline.BSplineSolver._reuse_cost_refusal

    def grab(self, handle, geom):
        seen["s"] = (self, handle, geom)
        return orig(self, handle, geom)

    monkeypatch.setattr(bspline.BSplineSolver, "_reuse_cost_refusal", grab)
    note(deck, monkeypatch)
    return seen["s"]


def test_the_counts_and_the_estimate_are_the_header_s(monkeypatch):
    """served = R + COPY N^2 + EDGE E, declined = K + EDGE E' on each route,
    K every pair past the per-edge split (36 edges here), E' the tensor
    route's distinct edges; the reason's estimate is their ratio."""
    solver, h, geom = _plan_of(monkeypatch, yagi())
    c = h.fill_cost()
    n = int(geom["n_segs_total"])
    assert n == 373 and c["pairs"] == n * n
    assert c["edges"] == len(solver._same_edge_slices(geom)) == 36
    assert c["edge_kinds"] == 10
    assert c["kernel_reps"] < c["kernel_off"] < c["kernel_all"]
    # every pair costs at least the far tier's 4^2, at most the base 8^2
    assert 16 * n * n <= c["kernel_all"] <= 64 * n * n
    copy, edge = acc.bspline_reuse_copy_node_pairs, acc.bspline_reuse_edge_node_pairs
    served = c["kernel_reps"] + copy * c["pairs"] + edge * c["edges"]
    for tensor, split in ((True, False), (True, True), (False, False)):
        k = c["kernel_off"] if tensor and split else c["kernel_all"]
        declined = k + edge * (c["edge_kinds"] if tensor else c["edges"])
        why = h.repay_reason(tensor, split)
        assert (why is None) == (served < declined)
        if why is not None:
            assert why == f"{RULE} (est. {served / declined:.2f}x the fill)"
    assert solver.pair_reuse_declined == f"{RULE} (est. {EST}x the fill)"
    assert solver.fill_report(wires=False)["reuse"]["state"] == "declined"


def test_the_kernel_counts_are_the_ladder_s(monkeypatch):
    """kernel_all is every pair at the order the fill's ladder gives it,
    recounted here from the centres and lengths."""
    solver, h, geom = _plan_of(monkeypatch, yagi())
    seg_l, seg_r = np.asarray(geom["seg_l"]), np.asarray(geom["seg_r"])
    mid = 0.5 * (seg_l + seg_r)
    ln = np.linalg.norm(seg_r - seg_l, axis=1)
    ratio = np.linalg.norm(mid[:, None] - mid[None], axis=2) / np.maximum(
        ln[:, None], ln[None]
    )
    ek = solver._ek_spec(geom) if solver.extended_kernel else None
    q = np.full(ratio.shape, solver.n_qp_pair)
    for r, o in solver._fill_ladder(solver.k, seg_l, seg_r, ek):
        q[ratio >= r] = o
    edge = np.concatenate(
        [
            np.full(sl.stop - sl.start, i)
            for i, sl in enumerate(solver._same_edge_slices(geom))
        ]
    )
    c = h.fill_cost()
    assert c["kernel_all"] == int((q**2).sum())
    assert c["kernel_off"] == int((q**2)[edge[:, None] != edge[None]].sum())


def test_a_plan_without_the_orders_counts_nothing():
    """Orders are the rule's input: a census asked without them (an older
    caller's) counts nothing and the rule serves it."""
    n = 250
    z = np.linspace(-2.5, 2.5, n + 1)
    seg_l = np.stack([np.zeros(n), np.zeros(n), z[:-1]], axis=1)
    seg_r = np.stack([np.zeros(n), np.zeros(n), z[1:]], axis=1)
    h = (z[1] - z[0]) * np.ones(n)
    plan = acc.bspline_reuse_plan(
        seg_l,
        seg_r,
        np.full(n, 1e-3),
        np.zeros(n, dtype=np.int32),
        None,
        None,
        None,
        [16.0],
        2,
        edge_h=h,
    )
    assert plan.declined is None and plan.fill_cost() is None
    assert plan.repay_reason(True, True) is None
    with pytest.raises(ValueError, match="orders"):
        acc.bspline_reuse_plan(
            seg_l,
            seg_r,
            np.full(n, 1e-3),
            np.zeros(n, dtype=np.int32),
            None,
            None,
            None,
            [16.0],
            2,
            edge_h=h,
            orders=[8],
        )


def test_the_rule_is_what_declines_the_issue_deck(monkeypatch):
    """With the rule off (its test hook) the same census serves the deck:
    nothing else in the plan declines it."""
    acc.bspline_reuse_set_cost_rule(False)
    try:
        assert note(yagi(), monkeypatch) == "momwire: pair_reuse used"
    finally:
        acc.bspline_reuse_set_cost_rule(True)
