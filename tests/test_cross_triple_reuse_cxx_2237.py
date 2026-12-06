"""momwire#2237 step 6 in C++: `pair_reuse`'s keyed cross family in the bs2
crossing serve the executables run (`_bspline_crossing_core.cpp`), the twin of
`tests/test_cross_triple_reuse_2237.py`. (Its own switch, `cross_triple_reuse`,
until 2026-12-05; folded into `pair_reuse` since.)

The class map is one header (`_triple_keys_core.h`) that the Python route's
`TripleKeyMap` binding and the C++ crossing serve both include, so the two key
the same triples the same way; the C++ `main_split` then declines, routes, and
asks its tables as `_crossing_fill._main_split` does.

Pinned here, through the extension's buried stages hook (`features=` requests
`pair_reuse` for the call, as an executable's environment would; the hook then
fills as the printout's buried fill does, the same-edge Toeplitz form
included):

* the one-value key the C++ dense-or-ACA count reads (`key_round_one`) is
  `_key_round`'s numpy spelling to the bit, on adversarial values;
* `pair_reuse` on, the whole buried Z is Python's `pair_reuse=True`
  `compute_Z_operator_buried` to the bit (one radius, two radii, momwire#2192's
  stub with its per-radius groups), and every counter the Python fill keeps
  (`_ROUTES`' keyed / declined / far-block routes, `_TRIPLE_KEY_STATS`' calls,
  asked, distinct, classes, merged, evaluated and the decline's sample) is the
  C++ fill's, so the keyed path is shown to have run in both, the same way;
* the asymmetric control declines in both, and its Z is the switch-off Z;
* off, nothing keyed runs and Z is the switched-off Python Z; on, Z
  moves (the negative control);
* the test-only escapes (`_crossing_fill._KEYED_CROSS`,
  `bspline_keyed_cross`) hold `pair_reuse` on without the keyed family in
  both routes: nothing keyed runs, and the two Z are one.

Each fill is a few seconds in each route, so every test but the key's is in
the slow lane.
"""

from __future__ import annotations

import ctypes
import glob
import math
import warnings
from pathlib import Path

import numpy as np
import pytest

from momwire import _accel
from momwire import _crossing_fill as cf
from momwire.bspline import BSplineSolver

from test_cross_triple_reuse_2237 import _deck

acc = _accel.acc
pytestmark = pytest.mark.skipif(
    acc is None
    or not hasattr(acc, "bspline_cross_triple_routes")
    or not hasattr(acc, "bspline_keyed_cross")
    or not hasattr(acc, "TripleKeyMap"),
    reason="needs the extension's crossing serve hooks and TripleKeyMap",
)

FEATURE = "pair_reuse"

# `_ROUTES`' keyed counters and `_TRIPLE_KEY_STATS`' (bar peak_classes, which
# the C++ map does not keep) that the C++ serve reports under the same names.
ROUTE_KEYS = (
    "keyed_main_splits",
    "keyed_declined",
    "far_aca_blocks",
    "far_dense_blocks",
)
STAT_KEYS = (
    "calls",
    "asked",
    "distinct",
    "classes",
    "merged",
    "evaluated",
    "sample_rows",
    "sample_classes",
)


def _blas():
    import numpy

    found = sorted(
        glob.glob(
            str(Path(numpy.__file__).parent.parent / "numpy.libs" / "*openblas64*")
        )
    )
    if not found:
        pytest.skip("no bundled OpenBLAS beside numpy (not a wheel install)")
    lib = ctypes.CDLL(found[0])

    def sym(name):
        for n in (f"scipy_cblas_{name}64_", f"cblas_{name}64_"):
            if hasattr(lib, n):
                return ctypes.cast(getattr(lib, n), ctypes.c_void_p).value
        pytest.skip(f"no {name} in numpy's OpenBLAS")

    return [
        sym(n)
        for n in ("dgemm", "dgemv", "ddot", "zgemm", "zgemv", "zdotu_sub", "zdotc_sub")
    ]


def _cxx(deck, on):
    """The C++ buried Z (the crossing serve included), `pair_reuse` `on` or
    off for this call, and the serve's keyed counters: (entry, Z, counters)."""
    raw = deck.encode("latin-1")
    acc.bspline_cross_triple_routes(reset=True)
    stages = acc.bspline_buried_stages(raw, _blas(), True, [FEATURE] if on else [])
    counters = acc.bspline_cross_triple_routes(reset=True)
    entries = acc.bspline_front_geometry(raw)
    got = [(e, st) for e, st in zip(entries, stages, strict=False) if st]
    assert len(got) == 1, len(got)
    entry, st = got[0]
    assert "stopped" not in st, st.get("stopped")
    Z = np.ascontiguousarray(np.asarray(st["Z"], dtype=np.complex128))
    return entry, Z, counters


def _python(entry, n, on, monkeypatch):
    """`compute_Z_operator_buried` with the loading off, as the stages hook
    answers, `pair_reuse` `on` or off by the solver's keyword, and the Python
    fill's counters."""
    monkeypatch.setattr(cf, "_ROUTES", dict.fromkeys(cf._ROUTES, 0))
    monkeypatch.setattr(cf, "_TRIPLE_KEY_STATS", dict.fromkeys(cf._TRIPLE_KEY_STATS, 0))
    with warnings.catch_warnings():
        # The deck's advisories (near-surface wire, coarse crossing node) are
        # not this test's subject.
        warnings.simplefilter("ignore")
        s = BSplineSolver(**{**entry["kwargs"], "pair_reuse": on})
        s._apply_loading = lambda Z, **_k: Z
        g = s._build_geometry()
        supp, polys, *_ = s._build_basis_polynomials(g)
        Zp = np.ascontiguousarray(s._compute_Z_operator(g, supp, polys))
    assert Zp.shape == (n, n)
    counters = {k: cf._ROUTES[k] for k in ROUTE_KEYS}
    counters.update({k: cf._TRIPLE_KEY_STATS[k] for k in STAT_KEYS})
    return Zp.reshape(-1), counters


def _both(deck, on, monkeypatch):
    entry, z_c, c_c = _cxx(deck, on)
    n = int(round(math.sqrt(z_c.size)))
    z_p, c_p = _python(entry, n, on, monkeypatch)
    return z_c, c_c, z_p, c_p


def _same_bits(a, b):
    return np.array_equal(a.view(np.uint64), b.view(np.uint64))


def _stub(n=8):
    """momwire#2192's shape, invented values: a vertical through a short stub
    into the soil, `n` thinner buried radials bonded at its lower end, written
    at full precision (the per-radius groups, `_below_block_per_radius`)."""
    lines = [
        "CM invented: vertical, stub through the surface, thinner buried radials",
        "CE",
        "GW 1 12 0 0 0 0 0 5 0.006",
        "GW 2 1 0 0 0 0 0 -0.15 0.006",
    ]
    for i in range(n):
        c, s = math.cos(2 * math.pi * i / n), math.sin(2 * math.pi * i / n)
        lines.append(f"GW {i + 3} 8 0 0 -0.15 {4 * c!r} {4 * s!r} -0.15 0.0015")
    lines += ["GE -1", "GN 2 0 0 0 13 0.005", "FR 0 1 0 0 14.1 0", "EX 0 1 1 0 1 0"]
    return "\n".join([*lines, "XQ 0", "EN"]) + "\n"


def test_the_one_value_key_is_numpys():
    rng = np.random.default_rng(2237)
    x = np.concatenate(
        [
            rng.uniform(1e-6, 1e5, 2000),
            10.0 ** rng.uniform(-6, 5, 2000),
            # twins a few ulp apart, values on a quantum's half step
            np.nextafter(6.0, 7.0) + np.arange(50) * 2.0**-50,
            np.array([0.5, 1.0, 2.0**-41, 3.0 * 2.0**-41, 6.000000000000001]),
        ]
    )
    bits = cf._triple_key_bits()
    for scale in (x, x[::-1].copy(), np.full_like(x, 12.0)):
        want = cf._key_round(x, scale, bits)
        got = acc.triple_key_round(x, scale, bits)
        assert np.array_equal(got.view(np.uint64), want.view(np.uint64))


@pytest.mark.slow
@pytest.mark.parametrize(
    "deck",
    [
        pytest.param(_deck(n=8), id="radial8"),
        pytest.param(_deck(n=8, r_soil=0.002), id="radial8-two-radii"),
        pytest.param(_stub(8), id="stub8"),
    ],
)
def test_switched_on_the_cxx_fill_is_pythons_to_the_bit(deck, monkeypatch):
    z_c, c_c, z_p, c_p = _both(deck, True, monkeypatch)
    assert c_c["keyed_main_splits"] >= 1, c_c
    assert c_c["merged"] > 0 and c_c["evaluated"] < c_c["distinct"], c_c
    assert {k: c_c[k] for k in (*ROUTE_KEYS, *STAT_KEYS)} == c_p
    assert _same_bits(z_c, z_p)


@pytest.mark.slow
def test_switched_off_nothing_keyed_runs_and_on_moves_z(monkeypatch):
    """Off: no keyed counter moves and Z is Python's switch-off Z. On
    against off: Z differs, so the bit agreement above is the keyed path's
    and not the exact one's twice (the negative control)."""
    deck = _deck(n=8)
    z_off, c_off, z_p, c_p = _both(deck, False, monkeypatch)
    assert c_off["keyed_main_splits"] == c_off["keyed_declined"] == c_off["calls"] == 0
    assert c_off["sample_rows"] == 0
    assert (c_off["far_aca_blocks"], c_off["far_dense_blocks"]) == (
        c_p["far_aca_blocks"],
        c_p["far_dense_blocks"],
    )
    assert _same_bits(z_off, z_p)
    _e, z_on, c_on = _cxx(deck, True)
    assert c_on["keyed_main_splits"] >= 1
    assert not _same_bits(z_on, z_off)


@pytest.mark.slow
def test_the_asymmetric_control_declines_in_both(monkeypatch):
    deck = _deck(n=4, stretch=0.01)
    z_c, c_c, z_p, c_p = _both(deck, True, monkeypatch)
    assert c_c["keyed_declined"] >= 1 and c_c["keyed_main_splits"] == 0, c_c
    assert c_c["sample_rows"] > 0 and c_c["sample_classes"] == c_c["sample_rows"]
    assert {k: c_c[k] for k in (*ROUTE_KEYS, *STAT_KEYS)} == c_p
    _e, z_off, _c = _cxx(deck, False)
    assert _same_bits(z_c, z_off)
    assert _same_bits(z_c, z_p)


@pytest.mark.slow
def test_the_escape_holds_pair_reuse_on_without_the_keyed_family(monkeypatch):
    """`pair_reuse` on with the test-only escapes set in both routes: no
    main sandwich keys or declines, and the C++ Z is Python's to the bit --
    the rest of `pair_reuse` in the buried fill (the same-edge Toeplitz
    form) without the keyed family. The escape is restored after."""
    monkeypatch.setattr(cf, "_KEYED_CROSS", False)
    prev = acc.bspline_keyed_cross(False)
    try:
        z_c, c_c, z_p, c_p = _both(_deck(n=8), True, monkeypatch)
    finally:
        acc.bspline_keyed_cross(prev)
    assert prev is True
    assert c_c["keyed_main_splits"] == c_c["keyed_declined"] == c_c["calls"] == 0
    assert {k: c_c[k] for k in (*ROUTE_KEYS, *STAT_KEYS)} == c_p
    assert _same_bits(z_c, z_p)
