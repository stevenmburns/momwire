"""momwire#2237 step 1: the two-radius crossing evaluates its main sandwich
once at one radius.

At `a_above == a_below`, with every below wire at that radius, the pair's
below block (`cross_complete_block_split(ctx_below)`) and its above block's
`_main_split(ctx_above)` were the same evaluation, ~40 % of the buried fill at
16 and 32 sloped radials. The above block now takes the below block's main and
the below memo restricted to its source ends' keys (`_shared_main_keys`).

Pinned here: the route counter says which branch ran (shared on the one-radius
deck, never on the two-radius one), `_main_split` runs once where it ran
twice, and the answer is the two evaluations' to the bit -- the served Z and
impedance, and the pair itself in every answer shape (whole, `rows=` with
either below half, `into=`), with and without ACA far blocks. Every check is
against the same build with `_SHARE_TWO_RADIUS_MAIN` off, so turning the
sharing off fails the counter checks.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from momwire import _below_interface as bi
from momwire import _crossing_fill as cf
from momwire.deck._nec5 import parse_nec5
from momwire.dropin.nec5._serve import serve


def _deck(n=4, r_soil=0.001):
    """An invented vertical over `n` radials sloping from 0.25 m into the soil
    at 6 m and on to 0.2 m deep at 12 m (coarse). The air and buried legs meet
    at the crossing node at 0.001 m, so the node is at ONE radius while the
    deck has two (the 0.02 m vertical): the two-radius route at one radius.
    `r_soil` != 0.001 puts the node at two radii."""
    lines = ["CM invented: vertical over sloped radials entering soil", "CE"]
    lines.append("GW 1 10 0 0 0.25 0 0 10 0.02")
    tag = 2
    for i in range(n):
        c, s = math.cos(2 * math.pi * i / n), math.sin(2 * math.pi * i / n)
        lines.append(f"GW {tag} 6 0 0 0.25 {6 * c:.6f} {6 * s:.6f} 0 0.001")
        lines.append(
            f"GW {tag + 1} 10 {6 * c:.6f} {6 * s:.6f} 0 "
            f"{12 * c:.6f} {12 * s:.6f} -0.2 {r_soil}"
        )
        tag += 2
    lines += ["GE -1", "GN 2 0 0 0 13 0.005", "FR 0 1 0 0 7.1 0", "EX 0 1 1 0 1 0"]
    return "\n".join([*lines, "XQ 0", "EN"]) + "\n"


def _bytes(a):
    return np.ascontiguousarray(a).view(np.uint8).tobytes()


def _serve(deck, monkeypatch, share=None):
    """Serve `deck` with the sharing as shipped (None) or off (False): (Z
    bytes, impedances, the two route counters, `_main_split` and
    `sheet_plan` calls, the pair's arguments)."""
    if share is not None:
        monkeypatch.setattr(cf, "_SHARE_TWO_RADIUS_MAIN", share)
    monkeypatch.setattr(cf, "_ROUTES", dict.fromkeys(cf._ROUTES, 0))
    got = {"Z": [], "main": 0, "plan": 0, "args": []}
    fill, pair, main, plan = (
        bi.compute_Z_operator_buried,
        cf.cross_complete_blocks_two_radius,
        cf._main_split,
        cf._near_interface.sheet_plan,
    )

    def fill_spy(*a, **k):
        out = fill(*a, **k)
        got["Z"].append(out)
        return out

    def pair_spy(*a, **k):
        got["args"].append(a)
        return pair(*a, **k)

    def main_spy(*a, **k):
        got["main"] += 1
        return main(*a, **k)

    def plan_spy(*a, **k):
        got["plan"] += 1
        return plan(*a, **k)

    monkeypatch.setattr(bi, "compute_Z_operator_buried", fill_spy)
    monkeypatch.setattr(cf, "cross_complete_blocks_two_radius", pair_spy)
    monkeypatch.setattr(cf, "_main_split", main_spy)
    monkeypatch.setattr(cf._near_interface, "sheet_plan", plan_spy)
    with warnings.catch_warnings():
        # The deck's advisories (extended kernel, coarse crossing node) are not
        # this test's subject.
        warnings.simplefilter("ignore")
        rd = serve(parse_nec5(deck), basis="bspline")
    monkeypatch.setattr(cf, "cross_complete_blocks_two_radius", pair)
    monkeypatch.setattr(cf, "_main_split", main)
    monkeypatch.setattr(cf._near_interface, "sheet_plan", plan)
    (Z,) = got["Z"]
    Zs = Z if isinstance(Z, tuple) else (Z,)
    return (
        [_bytes(z) for z in Zs if isinstance(z, np.ndarray)],
        [repr(complex(s.impedance)) for s in rd.sources],
        (cf._ROUTES["two_radius_main_shared"], cf._ROUTES["two_radius_main_twice"]),
        (got["main"], got["plan"]),
        got["args"],
    )


def test_one_radius_evaluates_the_main_once_to_the_bit(monkeypatch):
    deck = _deck()
    z1, imp1, routes1, main1, args1 = _serve(deck, monkeypatch)
    z2, imp2, routes2, main2, _args2 = _serve(deck, monkeypatch, False)
    assert len(args1) == 1, "the deck reaches the two-radius pair once"
    ctx = args1[0][0]
    assert ctx.a_above == ctx.a_below, "the node is at one radius"
    assert routes1 == (1, 0)
    assert routes2 == (0, 1)
    # one main sandwich, and one fill planning sheets (#2236 shared the plan
    # between the two fills; there is now one fill to plan)
    assert (main1, main2) == ((1, 1), (2, 2))
    assert z1 and z1 == z2
    assert imp1 == imp2


def test_two_radii_evaluate_twice_as_before(monkeypatch):
    deck = _deck(r_soil=0.002)
    z1, imp1, routes1, main1, args1 = _serve(deck, monkeypatch)
    z2, imp2, routes2, main2, _args2 = _serve(deck, monkeypatch, False)
    ctx = args1[0][0]
    assert ctx.a_above != ctx.a_below, "the node is at two radii"
    assert routes1 == routes2 == (0, 1)
    assert main1 == main2 == (2, 2)
    assert z1 and z1 == z2
    assert imp1 == imp2


@pytest.fixture(scope="module")
def pair_args():
    """The one-radius deck's pair arguments, as its serve passes them."""
    with pytest.MonkeyPatch.context() as m:
        return _serve(_deck(), m)[4][0]


def _source_end_decisions(monkeypatch):
    """Spy the above block's source-end loop (`_ends_and_corner` with
    `test_ends=False`): per call, how many rows it asked its memo, how many
    hit, and how many fresh rows it inserted: the same decisions are the same
    bits by `TripleMemo`'s contract.

    Measured, they hit NOTHING here (172 asked, 0 hits, per loop), and the
    restricted memo holds 0 rows at 8 and 16 radials as well (1,260 and 3,197
    asked of 114 k and 344 k held): a source end's z' is an end point, a main
    row's a quadrature node. So an empty above memo would pass this too; the
    restriction is what makes the hand-off exact by construction rather than
    by that observation, and `_memo_restricted`'s own test pins its content."""
    seen = []
    real = cf._ends_and_corner

    def spy(*a, **k):
        memo = k.get("memo")
        if k.get("test_ends") is not False or memo is None:
            return real(*a, **k)
        before = dict(memo.stats)
        out = real(*a, **k)
        seen.append(
            tuple(memo.stats[s] - before[s] for s in ("lookups", "hits", "inserts"))
        )
        return out

    monkeypatch.setattr(cf, "_ends_and_corner", spy)
    return seen


def _shapes(ctx, a_idx, b_idx, A, B):
    """The pair in every answer shape, as bytes."""
    out = []
    t_above, t_below = cf.cross_complete_blocks_two_radius(ctx, a_idx, b_idx, A, B)
    out += [_bytes(t_above), _bytes(t_below)]
    rows = cf._live_support(A, B).rows[::2]
    assert rows.size > 1
    for half in ("cols", "rows"):
        pair = cf.cross_complete_blocks_two_radius(
            ctx, a_idx, b_idx, A, B, rows=rows, below_half=half
        )
        out += [_bytes(t) for t in pair]
    n = A["n_basis"]
    rng = np.random.default_rng(2237)
    Z = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    assert cf.cross_complete_blocks_two_radius(ctx, a_idx, b_idx, A, B, into=Z) is None
    return [*out, _bytes(Z)]


@pytest.mark.parametrize(
    "aca_guard",
    # shipped: median 11.4 s on the PR lane at 0.111.0; aca-forced stays there
    [pytest.param(None, marks=pytest.mark.slow), 0.0],
    ids=["shipped", "aca-forced"],
)
def test_every_answer_shape_is_the_two_evaluations(pair_args, monkeypatch, aca_guard):
    if aca_guard is not None:
        # Far blocks through ACA: the main then retains every row (no
        # `later` promise), the case where the two memos differ most.
        monkeypatch.setattr(cf, "_ACA_COST_GUARD", aca_guard)
    got, decisions = {}, {}
    for share in (None, False):
        if share is False:
            monkeypatch.setattr(cf, "_SHARE_TWO_RADIUS_MAIN", share)
        monkeypatch.setattr(cf, "_ROUTES", dict.fromkeys(cf._ROUTES, 0))
        with pytest.MonkeyPatch.context() as m:
            decisions[share] = _source_end_decisions(m)
            got[share] = _shapes(*pair_args)
        assert cf._ROUTES["two_radius_main_shared"] == (0 if share is False else 4)
    assert got[None] == got[False]
    assert decisions[None] == decisions[False]
    # four source-end loops (one per answer shape), each asking its memo
    assert len(decisions[None]) == 4
    assert all(asked > 0 for asked, _hits, _fresh in decisions[None])


def test_the_restricted_memo_holds_what_the_memo_holds_among_its_rows():
    """`_memo_restricted`: the held keys among the rows, with their floats,
    nothing else, and the source memo's counters untouched."""
    memo = cf._near_interface.ProductMemo()
    rows = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]])
    vals = (np.arange(3 * cf._near_interface.N_KEYS) + 0.5j).reshape(3, -1)
    memo.insert(rows, vals)
    stats = dict(memo.stats)
    ask = np.array([[4.0, 5.0, 6.0], [0.0, 0.0, 1.0], [-0.0, 2.0, 3.0]])
    out = cf._memo_restricted(memo, ask)
    assert memo.stats == stats
    assert len(out) == 1
    hit, block = out.lookup(ask)
    assert hit.tolist() == [True, False, False]
    assert _bytes(block[0]) == _bytes(vals[1])


@pytest.fixture(autouse=True, scope="module")
def _shipped_crossing_route():
    """This module's subject is the crossing fill's own route: crossing_cheb,
    on by default since 2026-12-09 (momwire#1173) on a fill over its size
    scope, is held off, so every deck here still takes that route. Module
    scope, so the module's own module-scoped fills see it too."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("MOMWIRE_X_CROSSING_CHEB", "0")
        yield
