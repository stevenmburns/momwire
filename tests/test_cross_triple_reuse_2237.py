"""momwire#2237 step 6: `pair_reuse` keys the bs2 buried fill's cross family
on its node-pair triples (its own opt-in switch, `cross_triple_reuse`, until
Steve's 2026-12-05 "Fold cross triple into pair reuse").

The crossing fill's main sandwich asks the designed tables for (rho_eff, z,
z') triples. A radial field's rotated twins ask triples that differ only in
their last bits, which the exact-triple memo cannot see. Under `pair_reuse`,
each triple is asked by its class representative: the first triple of the
fill whose key -- the triple rounded on bs2's pair_reuse quantum, 2^-40 of
its largest magnitude -- it shares (`_crossing_fill._TripleKeys`).

Pinned here, on invented decks a few seconds each:

* the key is bs2's (the binding's KEY_BITS) and rounds on one step a triple;
* off, nothing keyed runs (the stable-path tripwire holds the bytes);
* on, a sloped-radial field merges triples and evaluates fewer, with the
  route counter and the class counters saying the keyed path ran, and Z
  within the declared drift of the all-exact fill (`pair_reuse` on with the
  keyed family held off, `_KEYED_CROSS`, the test-only escape); with the
  merge disabled (`_KEYED_MERGE`, the negative control) the same counters
  fail;
* an asymmetric field (each radial 1 % longer than the last) merges nothing,
  and a fill whose sample would merge too little declines to the exact
  bytes;
* the dense-or-ACA choice counts keyed rho, so a ring scattered in its last
  bits is one rho;
* the solver hands the crossing fill `pair_reuse` as `cross_keyed`, from its
  keyword, its variable and a deck's pragma, and nothing else turns it on:
  MOMWIRE_X_CROSS_TRIPLE_REUSE is a removed variable, named in a warning and
  ignored;
* the printout's served note and the fill report say the cross family was
  keyed, or why it was not.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from momwire import _accel
from momwire import _below_interface as bi
from momwire import _crossing_fill as cf
from momwire import _features as F
from momwire import _near_interface as ni
from momwire import bspline as bspline_mod
from momwire.bspline import BSplineSolver
from momwire.deck._nec5 import parse_nec5
from momwire.dropin.nec5 import _shell
from momwire.dropin.nec5._serve import serve

ENV = "MOMWIRE_X_PAIR_REUSE"
REMOVED = "MOMWIRE_X_CROSS_TRIPLE_REUSE"


def _deck(n=4, r_soil=0.001, stretch=0.0):
    """An invented vertical over `n` radials sloping from 0.25 m into the soil
    at 6 m and on to 0.2 m deep at 12 m (coarse), coordinates written at full
    precision so rotated radials are congruent to their last bits. Radial i
    is stretched by (1 + stretch * i): the asymmetric control."""
    lines = ["CM invented: vertical over sloped radials entering soil", "CE"]
    lines.append("GW 1 10 0 0 0.25 0 0 10 0.02")
    tag = 2
    for i in range(n):
        f = 1.0 + stretch * i
        c, s = math.cos(2 * math.pi * i / n), math.sin(2 * math.pi * i / n)
        x6, y6, x12, y12 = (
            repr(v) for v in (6 * f * c, 6 * f * s, 12 * f * c, 12 * f * s)
        )
        lines.append(f"GW {tag} 6 0 0 0.25 {x6} {y6} 0 0.001")
        lines.append(f"GW {tag + 1} 10 {x6} {y6} 0 {x12} {y12} -0.2 {r_soil}")
        tag += 2
    lines += ["GE -1", "GN 2 0 0 0 13 0.005", "FR 0 1 0 0 7.1 0", "EX 0 1 1 0 1 0"]
    return "\n".join([*lines, "XQ 0", "EN"]) + "\n"


def _serve(deck, monkeypatch, on, *, sheets=True, keyed=True):
    """Serve `deck` with `pair_reuse` `on` or off: (Z, impedance, routes,
    keyed counters). `sheets=False` is MOMWIRE_NEAR_INTERFACE_SHEET=0, and
    `keyed=False` the test-only escape (`_KEYED_CROSS`): `pair_reuse` on with
    the cross family exact. Both together are the all-exact reference."""
    if on:
        monkeypatch.setenv(ENV, "1")
    else:
        monkeypatch.delenv(ENV, raising=False)
    monkeypatch.delenv(REMOVED, raising=False)
    monkeypatch.setattr(ni, "_SHEET", sheets)
    monkeypatch.setattr(cf, "_KEYED_CROSS", keyed)
    monkeypatch.setattr(cf, "_ROUTES", dict.fromkeys(cf._ROUTES, 0))
    monkeypatch.setattr(cf, "_TRIPLE_KEY_STATS", dict.fromkeys(cf._TRIPLE_KEY_STATS, 0))
    got = []
    fill = bi.compute_Z_operator_buried

    def spy(*a, **k):
        out = fill(*a, **k)
        got.append(out)
        return out

    monkeypatch.setattr(bi, "compute_Z_operator_buried", spy)
    with warnings.catch_warnings():
        # The deck's advisories are not this test's subject.
        warnings.simplefilter("ignore")
        rd = serve(parse_nec5(deck), basis="bspline")
    monkeypatch.setattr(bi, "compute_Z_operator_buried", fill)
    (Z,) = got
    Z = Z[0] if isinstance(Z, tuple) else Z
    return (
        np.array(Z),
        complex(rd.sources[0].impedance),
        dict(cf._ROUTES),
        dict(cf._TRIPLE_KEY_STATS),
    )


def test_the_key_is_bs2s_pair_reuse_key():
    acc = getattr(_accel, "acc", None)
    if acc is None or not hasattr(acc, "bspline_reuse_key_bits"):
        pytest.skip("no accelerator binding")
    assert cf._triple_key_bits() == int(acc.bspline_reuse_key_bits) == 40


def test_a_triple_rounds_on_one_step():
    bits = 40
    rows = np.array(
        [
            [1.0, 0.25, -0.1],
            [1.0 + 2.0**-50, 0.25, -0.1 - 2.0**-55],  # inside the step of 1.0
            [1.0 + 2.0**-30, 0.25, -0.1],  # a step and more away
            [3.0, 0.25, -0.1],  # scale 2: the heights' step doubles
        ]
    )
    key = cf._key_round(rows, np.max(np.abs(rows), axis=1)[:, None], bits)
    assert (key[0] == key[1]).all()
    assert not (key[0] == key[2]).all()
    q = np.array([2.0**-bits, 2.0**-bits, 2.0**-bits, 2.0 ** (1 - bits)])
    # every key is a whole number of its row's steps, within half a step
    assert (np.abs(key - rows) <= 0.5 * q[:, None]).all()
    assert (np.mod(key / q[:, None], 1.0) == 0.0).all()


def test_representatives_are_first_seen_and_exact():
    keys = cf._TripleKeys()
    a = np.array([[2.0, 0.5, -0.25], [2.0 + 2.0**-48, 0.5, -0.25]])
    reps = keys.representatives(a)
    assert (reps == a[0]).all() and len(keys) == 1
    # a later call: its twin takes the first representative, a NaN keys alone
    b = np.array([[2.0 - 2.0**-49, 0.5, -0.25], [np.nan, 0.5, -0.25]])
    reps = keys.representatives(b)
    assert (reps[0] == a[0]).all()
    assert np.isnan(reps[1, 0]) and len(keys) == 2


def test_off_runs_nothing_keyed(monkeypatch):
    _Z, _zin, routes, stats = _serve(_deck(), monkeypatch, False)
    assert routes["keyed_main_splits"] == 0
    assert not any(stats.values())


def _drift(Z, Zref, zin, zin_ref):
    return (
        float(np.max(np.abs(Z - Zref)) / np.max(np.abs(Zref))),
        abs(zin - zin_ref) / abs(zin_ref),
    )


def test_a_radial_field_merges_twins_within_the_drift(monkeypatch):
    """On: the keyed path ran (one class map per `_main_split`), rotated
    twins merged, and the memo evaluated one row per class -- fewer than the
    distinct triples asked. Against the all-exact fill (no sheets, the
    family exact) Z moves within the census's risk-1 drift."""
    deck = _deck(n=8)
    Z0, zin0, r0, _s0 = _serve(deck, monkeypatch, True, sheets=False, keyed=False)
    assert r0["keyed_main_splits"] == r0["keyed_declined"] == 0
    Z1, zin1, routes, st = _serve(deck, monkeypatch, True)
    assert routes["keyed_main_splits"] >= 1
    assert st["merged"] > 0
    assert st["classes"] < st["distinct"]
    assert st["evaluated"] <= st["classes"]
    dz, dzin = _drift(Z1, Z0, zin1, zin0)
    assert dz <= 5e-12, dz
    assert dzin <= 1e-10, dzin


@pytest.mark.slow  # median 5.0 s on the PR lane at 0.111.0
def test_the_merge_is_what_saves(monkeypatch):
    """The negative control: with every triple its own representative the
    keyed plumbing still runs, but nothing merges, and the memo evaluates
    every distinct exact triple, as the exact fill does -- the assertions the
    test above makes then fail."""
    monkeypatch.setattr(cf, "_KEYED_MERGE", False)
    _Z, _zin, routes, st = _serve(_deck(n=8), monkeypatch, True)
    assert routes["keyed_main_splits"] >= 1
    assert st["merged"] == 0
    assert st["evaluated"] > st["classes"]


@pytest.mark.slow  # median 6.8 s on the PR lane at 0.111.0
def test_the_asymmetric_control_merges_nothing(monkeypatch):
    """Each radial 1 % longer than the last: no two triples are congruent.
    Keyed regardless (the decline off), the key merges none of them."""
    monkeypatch.setattr(cf, "_KEYED_MAX_CLASS_FRACTION", 1.01)
    _Z, _zin, routes, st = _serve(_deck(n=4, stretch=0.01), monkeypatch, True)
    assert routes["keyed_main_splits"] >= 1
    assert st["distinct"] > 0
    assert st["merged"] == 0


@pytest.mark.slow  # median 12.9 s on the PR lane at 0.111.0
def test_a_fill_with_nothing_to_merge_declines_to_the_exact_bytes(monkeypatch):
    """With the decline as shipped, the same deck's sample finds no class
    smaller than its distinct triples, so every `_main_split` declines and
    the fill is `pair_reuse`'s with the family exact, byte for byte."""
    deck = _deck(n=4, stretch=0.01)
    Z0, zin0, _r0, _s0 = _serve(deck, monkeypatch, True, keyed=False)
    Z1, zin1, routes, st = _serve(deck, monkeypatch, True)
    assert routes["keyed_declined"] >= 1
    assert routes["keyed_main_splits"] == 0
    assert st["sample_rows"] > 0 and st["sample_classes"] == st["sample_rows"]
    assert Z1.tobytes() == Z0.tobytes()
    assert zin1 == zin0


@pytest.mark.slow  # median 14.2 s on the PR lane at 0.111.0
def test_two_radii_and_the_buried_side_key_too(monkeypatch):
    """r_soil 0.002: the two-radius pair evaluates its main per radius, each
    `_main_split` with its own class map."""
    deck = _deck(n=8, r_soil=0.002)
    Z0, zin0, _r0, _s0 = _serve(deck, monkeypatch, True, sheets=False, keyed=False)
    Z1, zin1, routes, st = _serve(deck, monkeypatch, True)
    assert routes["two_radius_main_twice"] == 1
    assert routes["keyed_main_splits"] == 2
    assert st["merged"] > 0
    dz, dzin = _drift(Z1, Z0, zin1, zin0)
    assert dz <= 5e-12, dz
    assert dzin <= 1e-10, dzin


def test_keyed_rho_counts_a_scattered_ring_once():
    """`_dense_beats_aca(keyed=True)`: an above column over a ring of below
    nodes whose radius is scattered in its last bits, as rotated twins'
    world-frame rho are (~5e-13 relative, the census's risk 5). The exact
    count sees 40 rho, a rule each, so dense wins; keyed it is one rho (two
    at most, should the scatter straddle a step), so ACA does."""
    m = n = 200
    pa = np.column_stack([np.zeros(m), np.zeros(m), np.linspace(0.1, 5.0, m)])
    th = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    r = 6.0 * (1.0 + (np.arange(n) % 40) * 2.0**-50)
    pb = np.column_stack([r * np.cos(th), r * np.sin(th), np.full(n, -0.1)])
    A, B = {"nodes": pa}, {"nodes": pb}
    iA, iB = np.arange(m), np.arange(n)
    assert cf._dense_beats_aca(A, B, iA, iB, 0.001)
    assert not cf._dense_beats_aca(A, B, iA, iB, 0.001, keyed=True)
    # The same block turned about the vertical: the keyed choice holds.
    c, s = math.cos(0.3), math.sin(0.3)
    pb2 = pb @ np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])
    assert not cf._dense_beats_aca(A, {"nodes": pb2}, iA, iB, 0.001, keyed=True)


def _keyed_contexts(monkeypatch, deck, **env):
    """`cross_keyed` of every `_main_split` a buried serve of `deck` ran,
    with exactly the `MOMWIRE_X_` variables `env` set, under the deck's
    pragmas (`_features.pragma_scope`, as the drop-ins' entries take them)."""
    import os

    for key in list(os.environ):
        if key.startswith(F.ENV_PREFIX):
            monkeypatch.delenv(key)
    monkeypatch.setenv("MOMWIRE_X_CROSSING_CHEB", "0")  # `_shipped_crossing_route`
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    seen = []
    orig = cf._main_split

    def spy(ctx, *a, **k):
        seen.append(ctx.cross_keyed)
        return orig(ctx, *a, **k)

    monkeypatch.setattr(cf, "_main_split", spy)
    with warnings.catch_warnings(), F.pragma_scope(deck):
        warnings.simplefilter("ignore")
        serve(parse_nec5(deck), basis="bspline")
    monkeypatch.setattr(cf, "_main_split", orig)
    assert seen
    return seen


def test_pair_reuse_is_the_switch(monkeypatch):
    """The keyed cross family is `pair_reuse`'s: the variable, a deck's
    pragma and the keyword turn it on, and there is no switch of its own --
    no registry row, no lever, no keyword."""
    assert "cross_triple_reuse" not in F.FEATURES
    assert "cross_triple_reuse" not in ni.LEVERS
    assert not hasattr(ni, "_CROSS_TRIPLE_REUSE")
    assert F.honours("pair_reuse", "bspline")
    deck = _deck(n=4)
    assert not any(_keyed_contexts(monkeypatch, deck))
    assert all(_keyed_contexts(monkeypatch, deck, **{ENV: "1"}))
    pragma = deck.replace("CE\n", "CM momwire: pair_reuse\nCE\n", 1)
    assert all(_keyed_contexts(monkeypatch, pragma))
    assert not any(_keyed_contexts(monkeypatch, pragma, **{ENV: "0"}))

    def make(**kw):
        wire = [[[0.0, -2.5, 10.0], [0.0, 2.5, 10.0]]]
        return BSplineSolver(
            wires=wire, n_per_edge_per_wire=[[21]], wire_radius=1e-3, **kw
        )

    assert make(pair_reuse=True)._reuse_on
    assert not make(pair_reuse=False)._reuse_on
    with pytest.raises(TypeError):
        make(cross_triple_reuse=True)


@pytest.mark.slow  # median 16.3 s on the PR lane at 0.111.0
def test_the_removed_variable_warns_and_does_nothing(monkeypatch):
    """MOMWIRE_X_CROSS_TRIPLE_REUSE set: a FutureWarning naming
    MOMWIRE_X_PAIR_REUSE, once per process, and the fill is the one with
    every feature off -- nothing keyed, the same bytes."""
    monkeypatch.setattr(F, "_removed_env_warned", False)
    monkeypatch.setenv(REMOVED, "1")
    with pytest.warns(FutureWarning, match=REMOVED + " was never released") as rec:
        assert F.active() == []
    assert any(ENV in str(w.message) for w in rec)
    assert F.REMOVED_ENV[REMOVED] == (ENV, "")
    assert not any(_keyed_contexts(monkeypatch, _deck(n=6), **{REMOVED: "1"}))
    Z0, zin0, _r0, _s0 = _serve(_deck(n=6), monkeypatch, False)
    monkeypatch.setenv(REMOVED, "1")
    monkeypatch.setattr(ni, "_SHEET", True)
    monkeypatch.setattr(cf, "_ROUTES", dict.fromkeys(cf._ROUTES, 0))
    monkeypatch.setattr(cf, "_TRIPLE_KEY_STATS", dict.fromkeys(cf._TRIPLE_KEY_STATS, 0))
    got = []
    fill = bi.compute_Z_operator_buried

    def spy(*a, **k):
        out = fill(*a, **k)
        got.append(out)
        return out

    monkeypatch.setattr(bi, "compute_Z_operator_buried", spy)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        serve(parse_nec5(_deck(n=6)), basis="bspline")
    (Z1,) = got
    Z1 = Z1[0] if isinstance(Z1, tuple) else Z1
    assert cf._ROUTES["keyed_main_splits"] == cf._ROUTES["keyed_declined"] == 0
    assert np.asarray(Z1).tobytes() == Z0.tobytes()


@pytest.mark.parametrize(
    "dialect",
    # nec4: median 14.0 s on the PR lane at 0.111.0; nec5 stays there
    ["nec5", pytest.param("nec4", marks=pytest.mark.slow)],
)
def test_the_served_note_says_the_cross_family_was_keyed(monkeypatch, dialect):
    """Line 3 of the printout (momwire#2186): keyed, `pair_reuse` was used,
    and the note says which reuse inside its one line; declined, it names
    the decline. The line count and every byte from line 4 on are the
    printout without the switch's."""
    import os

    for key in list(os.environ):
        if key.startswith(F.ENV_PREFIX):
            monkeypatch.delenv(key)
    monkeypatch.setenv("MOMWIRE_X_CROSSING_CHEB", "0")  # `_shipped_crossing_route`
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        off = _shell.render(_deck(n=6), basis="bs2", dialect=dialect)
        monkeypatch.setenv(ENV, "1")
        on = _shell.render(_deck(n=6), basis="bs2", dialect=dialect)
        asym = _shell.render(_deck(n=4, stretch=0.01), basis="bs2", dialect=dialect)
    lon, loff = on.split("\n"), off.split("\n")
    assert lon[1].rstrip().endswith("+pair_reuse"), lon[1]
    assert lon[2] == " momwire: pair_reuse used (buried cross family keyed)"
    assert loff[2] == ""
    assert len(lon) == len(loff)
    assert asym.split("\n")[2] == (
        " momwire: pair_reuse not used - the buried cross family repeats too"
        " little to key"
    )


def test_the_fill_report_counts_the_keyed_triples(monkeypatch):
    """`fill_report()` of a keyed buried fill: served, one family, `cross`,
    in its own unit (distinct exact triples asked, evaluated, the rest
    reused), and no wire map; the decline advisory stays quiet."""
    import os

    for key in list(os.environ):
        if key.startswith(F.ENV_PREFIX):
            monkeypatch.delenv(key)
    monkeypatch.setenv("MOMWIRE_X_CROSSING_CHEB", "0")  # `_shipped_crossing_route`
    monkeypatch.setattr(cf, "_TRIPLE_KEY_STATS", dict.fromkeys(cf._TRIPLE_KEY_STATS, 0))
    from momwire._fill_report import PairReuseDeclined

    solvers = []
    orig = BSplineSolver._compute_Z_operator_buried

    def spy(self, *a, **k):
        solvers.append(self)
        return orig(self, *a, **k)

    monkeypatch.setattr(BSplineSolver, "_compute_Z_operator_buried", spy)
    monkeypatch.setenv(ENV, "1")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        warnings.simplefilter("error", PairReuseDeclined)
        serve(parse_nec5(_deck(n=6)), basis="bspline")
    rep = solvers[-1].fill_report()["reuse"]
    assert rep["state"] == "served" and rep["declined"] is None
    assert list(rep["families"]) == ["cross"]
    cross = rep["families"]["cross"]
    assert cross["pairs"] == cf._TRIPLE_KEY_STATS["distinct"] > 0
    assert cross["computed"] == cf._TRIPLE_KEY_STATS["evaluated"]
    assert cross["reused"] > 0 and cross["near"] == 0
    assert rep["wires"] == {"unavailable": bspline_mod.BURIED_CROSS_NO_WIRE_MAP}
    assert solvers[-1].pair_reuse_declined is None


# ---- momwire#2237 target 2: `TripleKeyMap`, the class map in one C++ pass.


def _twin_calls(seed=7):
    """Calls of distinct triples that exercise every branch of the keyed
    classification: rotated twins a few ulps apart (merge), exact repeats
    across calls (a hit read back from the map), signed zeros (which the
    numpy map's complex packing does not keep), NaN and infinite rows, an
    all-zero row, and magnitudes far apart (the quantum follows the scale)."""
    rng = np.random.default_rng(seed)
    base = rng.uniform(-3.0, 3.0, size=(400, 3))
    base[:, 0] = np.abs(base[:, 0]) + 1e-3
    base[::7] *= 1e-6
    base[::11] *= 1e5
    calls = []
    for c in range(5):
        rows = base.copy()
        jitter = rng.integers(-3, 4, size=rows.shape)
        rows = rows + jitter * np.spacing(rows) * (c % 2)
        rows = rows[rng.permutation(rows.shape[0])][: 300 + 20 * c]
        calls.append(rows)
    special = np.array(
        [
            [1.0, -0.0, 0.5],
            [1.0, 0.0, 0.5],
            [-0.0, 2.0, 0.25],
            [0.0, -0.0, -0.0],
            [np.nan, 0.5, 0.25],
            [np.nan, 0.5, 0.25],
            [1.0, np.inf, 0.5],
            [np.inf, 1.0, 0.5],
            [2.0, -np.inf, -1.0],
            [3.0, 0.5, np.nan],
        ]
    )
    calls.append(special)
    calls.append(special[[1, 0, 2, 3, 6, 7, 8, 4]])
    calls.append(np.concatenate([special, calls[0][:50]]))
    out = []
    for rows in calls:
        u, _ = ni._unique_tri(np.ascontiguousarray(rows))
        out.append(u)
    return out


def _run_twin(monkeypatch, accel, merge=True):
    monkeypatch.setattr(cf, "_TRIPLE_KEYS_ACCEL", accel)
    monkeypatch.setattr(cf, "_KEYED_MERGE", merge)
    monkeypatch.setattr(cf, "_ROUTES", dict.fromkeys(cf._ROUTES, 0))
    monkeypatch.setattr(cf, "_TRIPLE_KEY_STATS", dict.fromkeys(cf._TRIPLE_KEY_STATS, 0))
    keys = cf._TripleKeys()
    assert (keys._fast is not None) == accel
    got = []
    for rows in _twin_calls():
        reps, urep, rinv = keys.classify(rows)
        got.append(
            (reps.tobytes(), urep.tobytes(), np.asarray(rinv, np.int64).tobytes())
        )
    return got, len(keys), dict(cf._TRIPLE_KEY_STATS)


@pytest.mark.parametrize("merge", [True, False], ids=["merge", "no_merge"])
def test_the_triple_key_map_is_the_numpy_route_to_the_bit(monkeypatch, merge):
    acc = getattr(_accel, "acc", None)
    if acc is None or not hasattr(acc, "TripleKeyMap"):
        pytest.skip("no accelerator binding")
    fast, n_fast, st_fast = _run_twin(monkeypatch, True, merge)
    slow, n_slow, st_slow = _run_twin(monkeypatch, False, merge)
    assert n_fast == n_slow
    assert st_fast == st_slow
    # Every call's representatives, their distinct rows and inverse, raw
    # bytes: signed zeros and NaN rows included.
    for f, s in zip(fast, slow):
        assert f == s
    # The calls really do merge, read back across calls, and see the edges.
    if merge:
        assert st_fast["merged"] > 0
    assert st_fast["classes"] == n_fast > 0


@pytest.mark.slow  # median 5.1 s on the PR lane at 0.111.0
def test_the_keyed_fill_takes_the_triple_key_map(monkeypatch):
    acc = getattr(_accel, "acc", None)
    if acc is None or not hasattr(acc, "TripleKeyMap"):
        pytest.skip("no accelerator binding")
    seen = []
    orig = acc.TripleKeyMap

    class Spy:
        def __init__(self, bits):
            self._m = orig(bits)
            self.calls = 0
            seen.append(self)

        def assign(self, rows):
            self.calls += 1
            return self._m.assign(rows)

        def assign_asked(self, *cols):
            self.calls += 1
            return self._m.assign_asked(*cols)

        def __len__(self):
            return len(self._m)

    monkeypatch.setattr(acc, "TripleKeyMap", Spy, raising=False)
    Z, _zin, _routes, stats = _serve(_deck(8), monkeypatch, True)
    assert seen and sum(s.calls for s in seen) == stats["calls"] > 0
    monkeypatch.setattr(acc, "TripleKeyMap", orig, raising=False)
    monkeypatch.setattr(cf, "_TRIPLE_KEYS_ACCEL", False)
    Z0, _zin0, _routes0, stats0 = _serve(_deck(8), monkeypatch, True)
    assert stats == stats0
    assert Z.tobytes() == Z0.tobytes()


def test_the_fused_asked_pass_is_the_dedup_then_the_map(monkeypatch):
    """`classify_asked` (`TripleKeyMap.assign_asked`) is `_unique_rows`
    then `classify` then `rinv[inverse]`, to the bit, over asked points that
    repeat -- signed zeros and NaN rows included."""
    acc = getattr(_accel, "acc", None)
    if acc is None or not hasattr(acc, "TripleKeyMap"):
        pytest.skip("no accelerator binding")
    rng = np.random.default_rng(3)
    calls = []
    for rows in _twin_calls():
        pick = rng.integers(0, rows.shape[0], size=3 * rows.shape[0])
        calls.append(rows[pick])
    monkeypatch.setattr(cf, "_TRIPLE_KEY_STATS", dict.fromkeys(cf._TRIPLE_KEY_STATS, 0))
    fused = cf._TripleKeys()
    got = []
    for asked in calls:
        urep, idx, n_distinct = fused.classify_asked(
            asked[:, 0], asked[:, 1], asked[:, 2]
        )
        got.append((urep.tobytes(), np.asarray(idx, np.int64).tobytes(), n_distinct))
    st_fused = dict(cf._TRIPLE_KEY_STATS)
    monkeypatch.setattr(cf, "_TRIPLE_KEY_STATS", dict.fromkeys(cf._TRIPLE_KEY_STATS, 0))
    monkeypatch.setattr(cf, "_TRIPLE_KEYS_ACCEL", False)
    split = cf._TripleKeys()
    assert split._fast is None
    for asked, g in zip(calls, got):
        rows, inverse = ni._unique_rows(asked[:, 0], asked[:, 1], asked[:, 2])
        _reps, urep, rinv = split.classify(rows)
        want = (
            urep.tobytes(),
            np.asarray(rinv[inverse], np.int64).tobytes(),
            rows.shape[0],
        )
        assert g == want
    assert st_fused == dict(cf._TRIPLE_KEY_STATS)
    assert len(fused) == len(split)


@pytest.fixture(autouse=True, scope="module")
def _shipped_crossing_route():
    """This module's subject is the crossing fill's own route: crossing_cheb,
    on by default since 2026-12-09 (momwire#1173) on a fill over its size
    scope, is held off, so every deck here still takes that route. Module
    scope, so the module's own module-scoped fills see it too."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("MOMWIRE_X_CROSSING_CHEB", "0")
        yield
