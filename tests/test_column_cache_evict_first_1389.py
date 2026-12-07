"""momwire#1389 (#1173 U5): a column-twin call releases the cache entries it
evicts BEFORE it builds their replacements.

The cache is a FIFO with a byte budget, and what a call leaves in it depends
on the misses' keys and byte counts alone, which are known before any column
is built (momwire#2253). So `six_columns` runs the insert loop up front, every
miss as a phantom, and the survivors' phantoms take their factors after the
build. Before that, a call that turned the cache over held the old entries
(up to the budget) and the fresh survivors (up to the budget again) at once:
the fixed ~2 x 16 MiB the issue measured whenever the cache was on.

Held here:
* the values are the uncached call's, bit for bit;
* the cache after each call is the reference FIFO's, entry for entry, with
  the same counters, as when the loop ran after the build;
* a call that turns the cache over has at most the budget plus one entry in
  flight per thread alive at once (`resident_peak`), not twice the budget;
* a call cancelled after its loop leaves no phantom behind.
"""

from __future__ import annotations

import threading

import numpy as np
import pytest

from momwire import _near_interface as NI
from momwire._cancel import SolveAborted

nia = NI._nia

pytestmark = pytest.mark.skipif(
    nia is None
    or not hasattr(nia, "ColumnCache")
    or not hasattr(nia.ColumnCache, "resident_peak"),
    reason="needs the near-interface C++ twin with the column cache",
)

K_P = 2 * np.pi / (299792458.0 / 7e6)
K_M = NI.k_medium(complex(13.0, -12.84), K_P)
MEMBER = (0.3, -0.2)
THREADS = 4


def _bits(a):
    return np.ascontiguousarray(a).view(np.uint64)


def _call(rho, cache=None, cancel=None):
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
        THREADS,
        NI._GX,
        NI._GW,
        cancel_flag=0 if cancel is None else cancel.ctypes.data,
        cache=cache,
    )


def _entry_bytes(rho):
    out = {}
    for r in dict.fromkeys(rho.tolist()):
        c = nia.ColumnCache(1 << 30)
        _call([r], c)
        out[r] = c.bytes
    return out


def _fifo(calls, size, budget):
    """`insert` over every miss of every call in order: (entries, bytes,
    evictions, misses, hits). A call's hits are its keys already held when
    it starts (every find precedes its inserts)."""
    q, held, ev, misses, hits = {}, 0, 0, 0, 0
    for rho in calls:
        present = set(q)
        new = []
        for r in rho.tolist():
            if r in present:
                hits += 1
            else:
                misses += 1
                new.append(r)
        for r in new:
            b = size[r]
            if b > budget or r in q:
                continue
            while held + b > budget and q:
                k = next(iter(q))
                held -= q.pop(k)
                ev += 1
            q[r] = b
            held += b
    return len(q), held, ev, misses, hits


def test_a_turnover_call_never_holds_old_and_new_entries_together():
    rng = np.random.default_rng(1389)
    a = rng.uniform(0.05, 12.0, 400)
    b = rng.uniform(12.5, 24.0, 400)  # no rho of `a`: every column a miss
    size = _entry_bytes(np.concatenate([a, b]))
    budget = 60 * int(np.median(list(size.values())))
    assert sum(size[r] for r in a.tolist()) > 3 * budget
    assert sum(size[r] for r in b.tolist()) > 3 * budget
    cache = nia.ColumnCache(budget)
    got_a = _call(a, cache)
    full = cache.bytes
    assert full > budget - 2 * max(size.values())  # the cache is full
    got_b = _call(b, cache)
    assert np.array_equal(_bits(got_a), _bits(_call(a)))
    assert np.array_equal(_bits(got_b), _bits(_call(b)))
    # The budget and the entries in flight, never the old cache beside the
    # new one (the loop after the build read ~2 x the budget here).
    assert cache.resident_peak <= budget + THREADS * max(size.values())
    assert cache.phantoms_left == 0
    want = _fifo([a, b], size, budget)
    assert (
        cache.entries,
        cache.bytes,
        cache.evictions,
        cache.misses,
        cache.hits,
    ) == want


@pytest.mark.parametrize("seed", [3, 4])
def test_the_cache_is_the_reference_fifo_call_after_call(seed):
    """Calls that hit, miss and share keys: every counter is the one the
    loop-after-the-build FIFO gives, and every value the uncached one."""
    rng = np.random.default_rng(seed)
    pool = rng.uniform(0.05, 12.0, 300)
    calls = [rng.choice(pool, 180) for _ in range(5)]  # repeats within and across
    size = _entry_bytes(pool)
    budget = 40 * int(np.median(list(size.values()))) + 1
    cache = nia.ColumnCache(budget)
    for rho in calls:
        got = _call(rho, cache)
        assert np.array_equal(_bits(got), _bits(_call(rho)))
    assert cache.hits > 0 and cache.evictions > 0
    assert cache.phantoms_left == 0
    want = _fifo(calls, size, budget)
    assert (
        cache.entries,
        cache.bytes,
        cache.evictions,
        cache.misses,
        cache.hits,
    ) == want


def test_a_cancelled_call_leaves_no_phantom():
    """The loop now runs before the build, so a call that stops after it
    (here a cancellation, raised once the parallel region has polled it) must
    not leave its phantoms behind: a later call would read them as present
    and skip inserting those keys for good."""
    rng = np.random.default_rng(7)
    rho = rng.uniform(0.05, 12.0, 50)
    other = rng.uniform(13.0, 20.0, 50)
    cache = nia.ColumnCache(1 << 30)  # nothing is ever evicted
    _call(rho, cache)
    before = (cache.entries, cache.bytes)
    flag = np.ones(1, dtype=np.int32)
    with pytest.raises(SolveAborted):
        _call(other, cache, cancel=flag)
    assert (cache.entries, cache.bytes) == before
    got = _call(other, cache)  # every column of it now goes in
    assert np.array_equal(_bits(got), _bits(_call(other)))
    assert cache.entries == before[0] + other.size
    assert cache.phantoms_left == 0


def test_two_threads_sharing_one_cache_serve_exactly():
    """Nothing in the tree shares one cache between concurrent calls (each
    fill owns its plan's cache, and every caller drives it from one thread),
    but the binding releases the GIL and takes any cache, so two threads can.
    The calls must then not see each other's phantoms: every value is the
    uncached one, nothing is refused, and no phantom is left."""
    rng = np.random.default_rng(2026)
    pool = rng.uniform(0.05, 12.0, 400)
    jobs = [rng.choice(pool, 150) for _ in range(16)]
    want = [_bits(_call(r)) for r in jobs]
    size = _entry_bytes(pool)
    cache = nia.ColumnCache(30 * int(np.median(list(size.values()))))
    got, errors = [None] * len(jobs), []

    def worker(ids):
        try:
            for i in ids:
                got[i] = _bits(_call(jobs[i], cache))
        except Exception as e:  # noqa: BLE001 - reported by the assert below
            errors.append(repr(e))

    threads = [
        threading.Thread(target=worker, args=(range(k, len(jobs), 2),)) for k in (0, 1)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    assert all(np.array_equal(g, w) for g, w in zip(got, want))
    assert cache.phantoms_left == 0
    assert cache.misses + cache.hits == sum(r.size for r in jobs)
