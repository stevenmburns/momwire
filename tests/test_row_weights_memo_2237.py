"""momwire#2237: `_crossing_fill._row_weights` is served from a memo on the
axis, default on and exact.

A main sandwich asks the same (axis, points, rows) weights many times; the
memo builds each answer once per axis and hands the same CSRs back. Pinned
here, on invented decks a few seconds each:

* a buried fill hits the memo (the counters say so), and with the memo off
  (`_ROW_WEIGHTS_MEMO`, the negative control) it counts nothing -- so the
  count fails if the memo is ever bypassed;
* the fill's Z is the memo-less fill's to the bit, with `pair_reuse` (and
  so the keyed cross family, momwire#2237 step 6) off and on;
* a hit is the miss's answer, keyed on the points and rows by content, with
  read-only buffers, and the memo lives on the axis, not in module state.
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

ENV = "MOMWIRE_X_PAIR_REUSE"


def _deck(n=4):
    """An invented vertical over `n` radials sloping from 0.25 m into the soil
    at 6 m and on to 0.2 m deep at 12 m, at full precision."""
    lines = ["CM invented: vertical over sloped radials entering soil", "CE"]
    lines.append("GW 1 10 0 0 0.25 0 0 10 0.02")
    tag = 2
    for i in range(n):
        c, s = math.cos(2 * math.pi * i / n), math.sin(2 * math.pi * i / n)
        x6, y6, x12, y12 = (repr(v) for v in (6 * c, 6 * s, 12 * c, 12 * s))
        lines.append(f"GW {tag} 6 0 0 0.25 {x6} {y6} 0 0.001")
        lines.append(f"GW {tag + 1} 10 {x6} {y6} 0 {x12} {y12} -0.2 0.001")
        tag += 2
    lines += ["GE -1", "GN 2 0 0 0 13 0.005", "FR 0 1 0 0 7.1 0", "EX 0 1 1 0 1 0"]
    return "\n".join([*lines, "XQ 0", "EN"]) + "\n"


def _fill(monkeypatch, *, memo, on):
    """The buried fill's Z of `_deck()`, the memo counters it left, and the
    crossing axes it built."""
    if on:
        monkeypatch.setenv(ENV, "1")
    else:
        monkeypatch.delenv(ENV, raising=False)
    monkeypatch.setattr(cf, "_ROW_WEIGHTS_MEMO", memo)
    monkeypatch.setattr(cf, "_ROW_WEIGHTS_STATS", {"hits": 0, "misses": 0})
    got, axes = [], []
    fill = bi.compute_Z_operator_buried
    axis_data = cf.axis_data

    def spy(*a, **k):
        out = fill(*a, **k)
        got.append(out)
        return out

    def axis_spy(*a, **k):
        ax = axis_data(*a, **k)
        axes.append((a, k, ax))
        return ax

    monkeypatch.setattr(bi, "compute_Z_operator_buried", spy)
    monkeypatch.setattr(cf, "axis_data", axis_spy)
    with warnings.catch_warnings():
        # The deck's advisories are not this test's subject.
        warnings.simplefilter("ignore")
        serve(parse_nec5(_deck()), basis="bspline")
    monkeypatch.setattr(bi, "compute_Z_operator_buried", fill)
    monkeypatch.setattr(cf, "axis_data", axis_data)
    (Z,) = got
    Z = Z[0] if isinstance(Z, tuple) else Z
    return np.array(Z), dict(cf._ROW_WEIGHTS_STATS), axes


@pytest.mark.parametrize("on", [False, True], ids=["switch_off", "switch_on"])
def test_the_memo_serves_the_fill_to_the_bit(monkeypatch, on):
    Z, st, _ = _fill(monkeypatch, memo=True, on=on)
    Z0, st0, _ = _fill(monkeypatch, memo=False, on=on)
    # The memo ran and saved builds: the hits outnumber the misses on a
    # radial field.
    assert st["misses"] > 0
    assert st["hits"] > st["misses"]
    # The negative control: memo off, nothing is counted -- so a bypassed
    # memo fails the line above.
    assert st0 == {"hits": 0, "misses": 0}
    assert Z.dtype == Z0.dtype and Z.shape == Z0.shape
    assert np.array_equal(Z, Z0)
    assert Z.tobytes() == Z0.tobytes()


def test_a_hit_is_the_miss_keyed_by_content(monkeypatch):
    _, _, axes = _fill(monkeypatch, memo=True, on=False)
    assert axes, "the buried fill built no crossing axis"
    a, k, _ax = axes[0]
    ax = cf.axis_data(*a, **k)  # a fresh axis: its memo starts empty
    assert "_row_weights_memo" not in ax
    monkeypatch.setattr(cf, "_ROW_WEIGHTS_STATS", {"hits": 0, "misses": 0})
    n = ax["nodes"].shape[0]
    ii = np.arange(0, n, 3)
    rows = cf._support_rows(ax, ii)
    first = cf._row_weights(ax, ii, rows)
    # Equal content in fresh arrays is the same key: the same objects back.
    again = cf._row_weights(ax, ii.copy(), rows.copy())
    assert all(x is y for x, y in zip(first, again))
    assert cf._ROW_WEIGHTS_STATS == {"hits": 1, "misses": 1}
    # Other rows, or none, are other keys.
    cf._row_weights(ax, ii)
    cf._row_weights(ax, ii, rows[:-1])
    assert cf._ROW_WEIGHTS_STATS == {"hits": 1, "misses": 3}
    assert len(ax["_row_weights_memo"]) == 3
    # The answer is the build's, entry for entry, and cannot be written.
    for M, R in zip(first, cf._row_weights_built(ax, ii, rows)):
        assert M.shape == R.shape
        assert np.array_equal(M.indptr, R.indptr)
        assert np.array_equal(M.indices, R.indices)
        assert M.data.tobytes() == R.data.tobytes()
        with pytest.raises(ValueError):
            M.data[:1] = 0.0


@pytest.fixture(autouse=True, scope="module")
def _shipped_crossing_route():
    """This module's subject is the crossing fill's own route: crossing_cheb,
    on by default since 2026-12-09 (momwire#1173) on a fill over its size
    scope, is held off, so every deck here still takes that route. Module
    scope, so the module's own module-scoped fills see it too."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("MOMWIRE_X_CROSSING_CHEB", "0")
        yield
