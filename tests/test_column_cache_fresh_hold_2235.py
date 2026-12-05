"""The column twin holds a miss's fresh head + mid entry only while it can
still be in the cache after the call (momwire#2235).

`six_columns` inserts the misses' new entries after its parallel regions, in
column order. It used to hold every one of them until then: on a crossing
fill over N sloped radials one call asks for 214,203 columns at N = 16,
nearly all misses, ~49 KB each, so 10.5 GB held for a 16 MiB cache that keeps
341 of them. `FreshHold` drops an entry as soon as the columns after it are
known to evict it, and the insert loop replays it as a phantom.

The gates:

* one call over many miss columns holds about a budget's worth of fresh
  entries, not all of them, and its values are the uncached twin's bits;
* the cache after a call is the reference FIFO's, entry for entry: the same
  byte count, entries, evictions and survivors as inserting every fresh
  entry in column order would leave, shared keys (a duplicate skipped while
  its twin is held) included;
* a call whose keys are ALL shared -- the (label, rho) columns of a labelled
  end span -- holds only what the cache keeps (momwire#2253: the #2235 rule
  held every such entry, 958 MiB for 20,000 columns over 10,000 rho).
"""

from __future__ import annotations

from collections import OrderedDict

import numpy as np
import pytest

from momwire import _near_interface as NI

nia = NI._nia

pytestmark = pytest.mark.skipif(
    nia is None or not hasattr(nia, "ColumnCache"),
    reason="needs the near-interface C++ twin with the column cache",
)

K_P = 2 * np.pi / (299792458.0 / 7e6)
K_M = NI.k_medium(complex(13.0, -12.84), K_P)
MEMBER = (0.3, -0.2)  # one member per column: every column's extents alike


def _bits(a):
    return np.ascontiguousarray(a).view(np.uint64)


def _call(rho, cache=None):
    rho = np.ascontiguousarray(rho, dtype=float)
    n = rho.size
    return nia.near_interface_six_columns(
        K_P,
        K_M,
        rho,
        np.arange(n + 1, dtype=np.intp),
        np.full(n, MEMBER[0]),
        np.full(n, MEMBER[1]),
        float(NI._LAM_MULT),
        int(NI._COLUMN_P),
        float(NI._DETOUR),
        4,
        NI._GX,
        NI._GW,
        cache=cache,
    )


def _entry_bytes(rho):
    """Each distinct rho's head + mid entry size, one column at a time."""
    out = {}
    for r in dict.fromkeys(rho.tolist()):
        c = nia.ColumnCache(1 << 30)
        _call([r], c)
        out[r] = c.bytes
    return out


def _reference_fifo(rho, size, budget):
    """`ColumnCacheImpl::insert` over every column in order, from empty."""
    q, held, evictions, skipped = OrderedDict(), 0, 0, 0
    for r in rho.tolist():
        b = size[r]
        if b == 0 or b > budget:  # 0: a far column, never cached
            continue
        if r in q:
            skipped += 1
            continue
        while held + b > budget and q:
            held -= q.popitem(last=False)[1]
            evictions += 1
        q[r] = b
        held += b
    return q, held, evictions, skipped


def _rho(seed, n, n_shared):
    rng = np.random.default_rng(seed)
    rho = rng.uniform(0.05, 12.0, n)
    # Shared keys: some columns repeat an earlier column's rho, at varied
    # distances, so a duplicate is skipped while its twin is held and
    # inserted again once its twin is evicted.
    src = rng.integers(0, n, n_shared)
    dst = rng.integers(0, n, n_shared)
    rho[dst] = rho[src]
    return rho


def test_one_call_holds_a_budget_of_fresh_entries_not_every_miss():
    rho = _rho(0, 600, 0)
    size = _entry_bytes(rho)
    budget = 256 << 10
    cache = nia.ColumnCache(budget)
    got = _call(rho, cache)
    assert np.array_equal(_bits(got), _bits(_call(rho)))
    every = sum(size[r] for r in rho.tolist())
    assert every > 40 * budget  # retaining them all would read ~40x the budget
    # 2 x budget between sweeps, one entry in flight per thread, slack.
    assert cache.fresh_peak <= 2 * budget + 8 * max(size.values())
    assert cache.dropped > 0 and cache.phantoms_left == 0


@pytest.mark.parametrize("seed", [1, 2])
def test_the_cache_after_a_call_is_the_reference_fifo(seed):
    rho = _rho(seed, 500, 120)
    size = _entry_bytes(rho)
    budget = 30 * int(np.median(list(size.values()))) + 1
    cache = nia.ColumnCache(budget)
    got = _call(rho, cache)
    assert np.array_equal(_bits(got), _bits(_call(rho)))
    want, held, evictions, skipped = _reference_fifo(rho, size, budget)
    assert skipped > 0  # the shared-key path is exercised
    assert cache.phantoms_left == 0 and cache.dropped > 0
    assert (cache.entries, cache.bytes, cache.evictions) == (len(want), held, evictions)
    assert cache.misses == sum(size[r] > 0 for r in rho.tolist()) and cache.hits == 0
    # The survivors: an all-hit call inserts nothing, so it can be asked
    # first; then every other rho, all misses.
    keep = np.array(list(want))
    _call(keep, cache)
    assert cache.hits == keep.size
    rest = np.array(
        [r for r in dict.fromkeys(rho.tolist()) if r not in want and size[r]]
    )
    _call(rest, cache)
    assert cache.hits == keep.size


def test_a_call_of_shared_keys_holds_only_what_the_cache_keeps():
    base = _rho(3, 300, 0)
    rho = np.tile(base, 3)  # every key shared three ways, as L labels lay them
    size = _entry_bytes(base)
    budget = 30 * int(np.median(list(size.values()))) + 1
    cache = nia.ColumnCache(budget)
    got = _call(rho, cache)
    assert np.array_equal(_bits(got), _bits(_call(rho)))
    every = sum(size[r] for r in rho.tolist())
    assert every > 25 * budget
    # the survivors (under the budget) and one entry in flight per thread
    assert cache.fresh_peak <= budget + 4 * max(size.values())
    want, held, evictions, skipped = _reference_fifo(rho, size, budget)
    assert skipped == 0  # each copy comes back after its twin was evicted
    assert cache.phantoms_left == 0
    assert (cache.entries, cache.bytes, cache.evictions) == (len(want), held, evictions)
    assert cache.misses == rho.size and cache.hits == 0
