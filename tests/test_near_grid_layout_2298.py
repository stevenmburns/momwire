"""The above Sommerfeld grid's near grazing band keyed to the soil (momwire#2298).

The near grazing band (region 0, R1 < 0.2 lambda, theta <= 30 deg) takes the
steep band's keyed dR1, min(0.01 lambda, max(layer / 4, floor)), instead of a
fixed 0.01 lambda, on a layer thinner than 0.01 lambda or a ground wave
undamped across the band (and dtheta keyed on the latter). What this pins:

  * every other ground gets the lattice it had before, bit for bit,
    including average soil at 7 MHz whose layer / 4 is a little under
    0.01 lambda; a keyed ground keys region 0 like region 1, and every other
    region is untouched (`test_somm_grid_core.py` holds the C++ grid, the
    executables', to this one bit for bit);
  * the store: the layout is in the disk key, so a master stored on the old
    lattice is never read as the new one, and a grid of another lattice is
    refused by `take_nodes` even under the right key.
"""

from __future__ import annotations

import numpy as np
import pytest

from momwire import _somm_disk_cache, _sommerfeld

K2 = 2.0 * np.pi  # lambda = 1


@pytest.fixture
def cold():
    """Empty in-process grid caches for the test, the old ones restored."""
    saved = (dict(_sommerfeld._GRID_CACHE), dict(_sommerfeld._NORM_CACHE))
    _sommerfeld._GRID_CACHE.clear()
    _sommerfeld._NORM_CACHE.clear()
    yield
    _sommerfeld._GRID_CACHE.clear()
    _sommerfeld._NORM_CACHE.clear()
    _sommerfeld._GRID_CACHE.update(saved[0])
    _sommerfeld._NORM_CACHE.update(saved[1])


def _lattice(g):
    return [
        (r["r0"], r["dr"], r["n_r"], r["th0"], r["dth"], r["n_th"]) for r in g._regions
    ]


def _old_layout(mp):
    """The pre-#2298 lattice."""
    mp.setattr(_sommerfeld, "_SOMM_NEAR_GRAZE_KEYED", False)
    mp.setattr(_sommerfeld, "_SOMM_GRID_LAYOUT", 1)


def _layer(eps):
    return 1.0 / abs(K2 * np.sqrt(complex(eps)))


def _undamped(eps):
    return abs((K2 * np.sqrt(complex(eps))).imag) * 0.2 < 1.0


# Not keyed: the poor soil of the #2298 gate at 7 MHz (5 - 2.57j), average
# soil at 28 MHz (13 - 3.2j, undamped but layer / 4 over 0.01 lambda), a
# lossless eps 4, and the soils under layer / 4 < 0.01 lambda that are
# neither thin nor undamped: average soil at 7 MHz (13 - 12.84j, 0.0093
# lambda), the REF_GRAZE soil at 1.832 MHz (13 - 49.06j), the REF_12 / 48
# soil at 7.2 MHz (30 - 49.93j).
ORDINARY = [
    5.0 - 2.57j,
    13.0 - 3.2j,
    4.0 + 0.0j,
    13.0 - 12.84j,
    13.0 - 49.06j,
    30.0 - 49.93j,
]
# Keyed: lossless eps 80 (undamped), sea water and the eps~ -> infinity deck
# (thin; region 0 on its own 0.01 lambda / 16 floor).
KEYED = [80.0 + 0.0j, 80.0 - 12840.0j, 13.0 - 1.28e11j]


@pytest.mark.parametrize("eps", ORDINARY)
def test_a_ground_with_a_thick_layer_keeps_its_lattice_bit_for_bit(monkeypatch, eps):
    assert _layer(eps) >= 0.01 and not (_undamped(eps) and _layer(eps) < 0.04)
    new = _sommerfeld.SommerfeldGrid(eps, K2, 7.0, lazy=True)
    _old_layout(monkeypatch)
    old = _sommerfeld.SommerfeldGrid(eps, K2, 7.0, lazy=True)
    assert _lattice(new) == _lattice(old)
    assert new._r0_fill == old._r0_fill


@pytest.mark.parametrize("eps", KEYED)
def test_a_thin_layer_keys_the_grazing_band_like_the_steep_one(monkeypatch, eps):
    assert _layer(eps) < 0.01 or (_undamped(eps) and _layer(eps) < 0.04)
    new = _lattice(_sommerfeld.SommerfeldGrid(eps, K2, 7.0, lazy=True))
    _old_layout(monkeypatch)
    old = _lattice(_sommerfeld.SommerfeldGrid(eps, K2, 7.0, lazy=True))
    assert len(new) == len(old) == 6
    assert old[0][1] == 0.01  # the fixed spacing before
    assert new[1][1] == old[1][1] < 0.01  # region 1 as before
    # region 1's keyed spacing, floored at 0.01 lambda / 16 (sea water and
    # the eps~ -> infinity deck sit on the floor, eps 80 above it)
    floor = _sommerfeld._SOMM_GRAZE_DR_FLOOR_LAMBDA
    assert np.isclose(new[0][1], max(old[1][1], floor), rtol=1e-12, atol=0.0)
    assert (new[0][1] > old[1][1]) == (eps != 80.0 + 0.0j)
    if eps == 80.0 + 0.0j:  # undamped: theta keyed too, 10 -> 5 deg
        assert new[0][4] == np.radians(5.0) and new[0][5] == 7
    else:  # damped: theta as before
        assert new[0][3:] == old[0][3:]
    assert new[1:] == old[1:]  # every other region is untouched


@pytest.mark.parametrize("eps_r", [200.0, 1e3, 1e6, 1e12])
def test_the_grazing_theta_rows_stop_at_the_cap(eps_r):
    """A lossless eps~ -> infinity ground asks for ever finer theta (one
    radian of the ground wave per cell); without the cap eps_r = 1e12 asked
    for 6e5 rows, a 28 GB fill that took the default lane's worker down.
    Below the cap the bound holds; past it, 13 rows (2.5 deg) and no more."""
    g = _sommerfeld.SommerfeldGrid(complex(eps_r, 0.0), K2, 7.0, lazy=True)
    lat = _lattice(g)
    bound = np.degrees(1.0 / (g.r_break * (K2 * np.sqrt(eps_r))))
    n_th = lat[0][5]
    assert n_th <= _sommerfeld._SOMM_NTH0_CAP == 13
    if bound >= 2.5:
        assert np.degrees(lat[0][4]) <= bound
    else:
        assert n_th == 13 and np.isclose(np.degrees(lat[0][4]), 2.5)


def test_an_old_layout_master_is_not_read(monkeypatch, cold, tmp_path):
    """A master filled and stored on the pre-#2298 lattice (layout 1) is a
    different file: the new lattice finds nothing on disk and fills its own
    nodes. Stored under the new key by hand, it is still refused, by
    `take_nodes`' lattice check. Sea water, whose lattice moved."""
    monkeypatch.setenv("MOMWIRE_SOMM_CACHE", "1")
    monkeypatch.setenv("MOMWIRE_SOMM_CACHE_DIR", str(tmp_path))
    eps, rb = 80.0 - 12840.0j, 0.512
    nkey = ("above", eps, rb, eps)
    sel = [(0, 0, 0), (0, 1, 1), (1, 2, 2)]

    def master_with():
        _sommerfeld._NORM_CACHE.clear()
        m = _sommerfeld._norm_master(eps, rb, eps)
        need = [np.zeros(reg["have"].shape, bool) for reg in m._regions]
        for r, i, j in sel:
            need[r][i, j] = True
        _sommerfeld._ensure_master(nkey, m, need)
        return m

    with monkeypatch.context() as mp:
        _old_layout(mp)
        old = master_with()
        assert len(list(tmp_path.glob("*.npz"))) == 1
    _sommerfeld._NORM_CACHE.clear()
    hits = _somm_disk_cache.STATS["hits"]
    fresh = _sommerfeld._norm_master(eps, rb, eps)
    assert _somm_disk_cache.STATS["hits"] == hits
    assert not any(reg["have"].any() for reg in fresh._regions)
    assert fresh._regions[0]["dr"] < old._regions[0]["dr"]
    # Forced under the new key, the old lattice's nodes are not taken.
    _somm_disk_cache.store(nkey, old, extra=_sommerfeld._layout_key())
    assert _somm_disk_cache.fetch(nkey, extra=_sommerfeld._layout_key()) is not None
    _sommerfeld._NORM_CACHE.clear()
    again = _sommerfeld._norm_master(eps, rb, eps)
    assert not any(reg["have"].any() for reg in again._regions)
    # And the new lattice's own file round-trips.
    new = master_with()
    assert all(new._regions[r]["have"][i, j] for r, i, j in sel)
    assert len(list(tmp_path.glob("*.npz"))) == 2


def test_the_layout_is_in_the_disk_key():
    """The key names the lattice: another generation or keying is another
    file name (the file name is the identity's hash)."""
    nkey = ("above", 13.0 - 9.7j, 0.512, 13.0 - 9.7j)
    if _somm_disk_cache.code_fingerprint() is None:
        pytest.skip("no code fingerprint in this environment")
    now = _somm_disk_cache._identity(nkey, _sommerfeld._layout_key())[0]
    for other in (("layout", 1, False), ("layout", 2, False), ("layout", 1, True)):
        assert _somm_disk_cache._identity(nkey, other)[0] != now
