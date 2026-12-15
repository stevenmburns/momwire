"""momwire#2380: bs2's crossing serve bookkeeping, bit for bit.

Three levers in the C++ table route (`_bspline_crossing_core.cpp`), each of
which leaves every bit of Z where it was:

* the split plan: a `main_split`'s partition and its direct groups' memo
  claims depend on the geometry alone, so they are held per geometry,
  process-wide, and a later fill of the same geometry (the drop-in's next
  frequency) replays them and evaluates only the values;
* the key planes grow with the memo instead of being copied whole per group;
* the direct sandwiches split by output row, and the self completions' end
  sums by a team, each entry summed in the serial order.

Pinned here on invented decks (a vertical over radials that slope through the
interface; an inverted-L over a buried counterpoise, a two-radius node with
its below wires at two radii): the printout with every lever off (the shipped
serial code, `bspline_split_plans` / `bspline_serve_team`) is the printout
recording a plan and the printout replaying it, and the counters show that
each lever ran -- so the test fails if a lever silently stops running, not
only if it moves a bit. Team sizes 1, 2 and 4 write one printout; two threads
serving two geometries at once each write their own serial printout.
"""

from __future__ import annotations

import math
import threading
import warnings

import pytest

from momwire import _aca, _accel, bspline

acc = _accel.acc
# Every lever serves through the crossing table, which a numpy bundling no
# OpenBLAS (macOS, a source build) declines ("no-blas"), the executable with
# it; there the shipped serve runs and no counter moves.
pytestmark = [
    pytest.mark.skipif(
        acc is None or not hasattr(acc, "bspline_serve_bookkeeping"),
        reason="needs the extension's crossing serve bookkeeping hooks",
    ),
    pytest.mark.skipif(
        _aca.numpy_cblas(bspline._CROSSING_CHEB_BLAS) is None,
        reason="numpy bundles no OpenBLAS: the bs2 serve declines the table",
    ),
]

TAIL = "GE -1\nFR 0,1,0,0,7.15,0.05\nGN 2,0,0,0,15,0.003\nEX 0,1,1,0,1.,0.\nXQ\nEN\n"


def _gw(tag, ns, a, b, r):
    return "GW {},{},{:.6f},{:.6f},{:.6f},{:.6f},{:.6f},{:.6f},{}\n".format(
        tag, ns, *a, *b, r
    )


def _sloping(n_rad, rot=0.05):
    """A 10 m vertical over n_rad radials, each sloping through the interface
    at mid-length (one radius at every crossing node)."""
    s = "CM invented: vertical over sloping radials\nCE\n" + _gw(
        1, 20, (0, 0, 0.2), (0, 0, 10.0), 0.0125
    )
    for k in range(n_rad):
        a = 2 * math.pi * k / n_rad + rot
        c, sn = math.cos(a), math.sin(a)
        mid = (3.0 * c, 3.0 * sn, 0.0)
        s += _gw(2 + 2 * k, 8, (0, 0, 0.2), mid, 0.001)
        s += _gw(3 + 2 * k, 20, mid, (6.0 * c, 6.0 * sn, -0.2), 0.001)
    return s + TAIL


def _counterpoise(k_wires):
    """An inverted-L whose down-lead crosses into a buried counterpoise of
    k_wires parallel wires on a cross wire (a two-radius node, its below
    wires at two radii)."""
    s = "CM invented: inverted-L over a buried counterpoise\nCE\n"
    s += _gw(1, 18, (0, 0, 0), (0, 0, 9.0), 0.008) + _gw(
        2, 24, (0, 0, 9.0), (12.0, 0, 9.0), 0.008
    )
    s += _gw(3, 3, (0, 0, 0), (0, 0, -0.3), 0.008)
    tag = 4
    ys = [1.0 * (j - (k_wires - 1) / 2) for j in range(k_wires)]
    for y in ys:
        s += _gw(tag, 20, (-10.0, y, -0.3), (0, y, -0.3), 0.0015) + _gw(
            tag + 1, 20, (0, y, -0.3), (10.0, y, -0.3), 0.0015
        )
        tag += 2
    for y0, y1 in zip(ys[:-1], ys[1:], strict=True):
        s += _gw(tag, 2, (0, y0, -0.3), (0, y1, -0.3), 0.0015)
        tag += 1
    return s + TAIL


DECKS = {"sloping16": _sloping(16), "counterpoise11": _counterpoise(11)}


def _render(text):
    from momwire.dropin.nec5._shell import render

    with warnings.catch_warnings():
        # the decks' advisories (coarse crossing node, kernel defaults) are
        # not this test's subject
        warnings.simplefilter("ignore")
        return render(text, basis="bs2")


@pytest.fixture
def levers():
    """Every lever on, the plan store empty and the counters zeroed; the
    switches restored after."""
    plans, team = acc.bspline_split_plans(True), acc.bspline_serve_team(True)
    acc.bspline_clear_split_plans()
    acc.bspline_serve_bookkeeping(reset=True)
    yield
    acc.bspline_split_plans(plans)
    acc.bspline_serve_team(team)
    acc.bspline_clear_split_plans()
    acc.bspline_serve_bookkeeping(reset=True)


def _off(text):
    acc.bspline_split_plans(False)
    acc.bspline_serve_team(False)
    try:
        out = _render(text)
    finally:
        acc.bspline_split_plans(True)
        acc.bspline_serve_team(True)
    return out


@pytest.mark.parametrize("name", sorted(DECKS))
def test_plan_and_team_write_the_shipped_bits(name, levers):
    text = DECKS[name]
    ref = _off(text)
    off = acc.bspline_serve_bookkeeping(reset=True)
    # the shipped path ran: no plan asked for, no team
    assert (
        off["plan_recorded"]
        == off["plan_hits"]
        == off["team_groups"]
        == off["team_end_sums"]
        == 0
    ), off
    rec = _render(text)
    first = acc.bspline_serve_bookkeeping(reset=True)
    rep = _render(text)
    second = acc.bspline_serve_bookkeeping(reset=True)
    assert rec == ref
    assert rep == ref
    # the first fill recorded every main_split's plan and stored it; the
    # second took each one from the store and recorded none
    assert (
        first["plan_recorded"] > 0 and first["plan_stored"] == first["plan_recorded"]
    ), first
    assert first["plan_hits"] == 0, first
    assert (
        second["plan_hits"] == first["plan_recorded"] and second["plan_recorded"] == 0
    ), second
    assert second["plans_held"] == first["plan_recorded"], second
    assert 0 < second["plan_bytes"] <= second["plan_budget"] == 256 << 20, second
    for c in (first, second):
        assert c["plan_ineligible"] == 0, c
        assert c["team_groups"] > 0, c


def test_team_sizes_write_one_printout(levers, monkeypatch):
    text = DECKS["sloping16"]
    ref = _off(text)
    got = {}
    for t in ("1", "2", "4"):
        monkeypatch.setenv("MOMWIRE_THREADS", t)
        acc.bspline_clear_split_plans()
        acc.bspline_serve_bookkeeping(reset=True)
        got[t] = _render(text)
        c = acc.bspline_serve_bookkeeping(reset=True)
        assert c["team_groups"] > 0, (t, c)
        # the end sums take a team exactly when the serve has one
        assert (c["team_end_sums"] > 0) == (c["team"] > 1), (t, c)
        if t == "1":
            assert c["team"] == 1, c
    assert got["1"] == got["2"] == got["4"] == ref


def test_two_geometries_at_once(levers):
    """Two threads, two geometries, each recording then replaying its plans
    while the other does: the store is shared, the plans are not."""
    texts = [DECKS["sloping16"], _sloping(12, rot=0.3)]
    refs = [_off(t) for t in texts]
    acc.bspline_clear_split_plans()
    acc.bspline_serve_bookkeeping(reset=True)
    out = [[], []]
    errors = []
    gate = threading.Barrier(2)

    def run(i):
        try:
            gate.wait()
            for _ in range(3):
                out[i].append(_render(texts[i]))
        except BaseException as e:  # noqa: BLE001 -- handed to the main thread, which raises it
            errors.append(e)

    threads = [threading.Thread(target=run, args=(i,)) for i in range(2)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    if errors:
        raise errors[0]
    for i in range(2):
        assert out[i] == [refs[i]] * 3
    c = acc.bspline_serve_bookkeeping(reset=True)
    assert c["plans_held"] == 2 and c["plan_hits"] >= 4, c


def test_plans_off_records_nothing(levers):
    acc.bspline_split_plans(False)
    try:
        _render(DECKS["sloping16"])
    finally:
        acc.bspline_split_plans(True)
    c = acc.bspline_serve_bookkeeping(reset=True)
    assert c["plan_recorded"] == c["plan_hits"] == c["plans_held"] == 0, c
    assert c["team_groups"] > 0, c


def test_store_is_bounded(levers):
    """A plan is held within the budget, the oldest pushed out first; one
    larger than the budget is not held, and the fill is the same."""
    a, b = DECKS["sloping16"], _sloping(12, rot=0.3)
    ref_a = _off(a)
    _render(a)
    one = acc.bspline_serve_bookkeeping(reset=True)["plan_bytes"]
    prev = acc.bspline_split_plan_budget(one + 1)
    try:
        _render(b)
        c = acc.bspline_serve_bookkeeping(reset=True)
        assert (
            c["plan_stored"] == 1 and c["plan_evicted"] == 1 and c["plans_held"] == 1
        ), c
        assert c["plan_bytes"] <= c["plan_budget"], c
        acc.bspline_split_plan_budget(1024)
        acc.bspline_clear_split_plans()
        assert _render(a) == ref_a
        c = acc.bspline_serve_bookkeeping(reset=True)
        assert (
            c["plan_recorded"] == 1 and c["plan_oversize"] == 1 and c["plans_held"] == 0
        ), c
    finally:
        acc.bspline_split_plan_budget(prev)
