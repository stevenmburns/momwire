"""momwire#2198: with the below table's sweep anchors OFF, a buried deck's
answer does not depend on what the Sommerfeld caches already hold.

At the shipped default, `auto` (`_sommerfeld_below.anchor_mode`), a lone
frequency takes the exact fill on a cold cache but a blend across anchors
once a sweep on the same soil has left them behind (`_anchors_ready`), in
this process or on disk. The two tables differ, so the same deck on the same
commit answers differently by history. Steve, 2026-12-18: that is accepted in
production, and every byte gate pins the anchors off instead
(`scripts/golden_printouts.py`'s `_anchors_off`, the nightly's audit cells and
sweep, standalone.yml, windows-static.yml, eznec-dropin.yml's smoke).

Each case solves deck A cold, then deck B (a sweep on A's soil, long enough to
trigger the anchors) and A again without forgetting anything, and compares
the two answers for A. Off, the feed impedance must be the same bits and the
printout the same bytes. The `auto` control runs the same steps and must MOVE
Z, with the blend counted, so the off comparison is one that could have
failed; measured 2026-12-20 on Rocketlake (avx2), |dZ|/|Z| = 1.17e-11 (bs2) and
1.22e-11 (razor2p), in process and through the disk store alike. The printout
does not show it at five figures, which is why Z is compared at full width.
"""

from __future__ import annotations

import pytest
from threadpoolctl import threadpool_limits

from momwire import _sommerfeld as sm
from momwire import _sommerfeld_below as sb


def _deck(fr: str) -> str:
    # Invented: an all-buried dipole 0.4 m down in a lossy GN 2 soil.
    return f"""CM momwire#2198 order independence
CE
GW 1,17,-4.,0.,-.4,4.,0.,-.4,.0012
GE -1,-1
{fr}
GN 2,0,0,0,11.,.008
EX 0,1,9,0,1.,0.
XQ 0
EN
"""


# A: one frequency, inside B's window but on none of B's frequencies, so A
# never reuses a table B filled at A's own eps_t; with the anchors on it can
# only differ by reading B's anchors.
DECK_A = _deck("FR 0,1,0,0,6.9,0")
DECK_B = _deck(f"FR 0,{sb._SOMM_BELOW_ANCHOR_TRIGGER},0,0,6.8,.04")

# The control's upper bar: 1e-9 is test_below_sweep_anchors_1471's blend-vs-
# exact bar on Z, ~100x the 1.2e-11 measured here.
_BLEND_BAR = 1e-9


@pytest.fixture(scope="module", autouse=True)
def _libraries_loaded():
    """`threadpool_limits` limits only the libraries already loaded when it is
    entered, and the first solve in a process loads the accelerator's OpenMP
    and BLAS inside it: measured, that first solve runs threaded unless
    OMP_NUM_THREADS / OPENBLAS_NUM_THREADS say 1, and its Z differs from every
    later one by ~4e-16, anchors off or not. A free-space solve first, so
    every compared solve here runs on one thread."""
    from momwire.dropin.nec5 import _shell

    _shell._answer(
        "CE\nGW 1,11,0.,0.,-.25,0.,0.,.25,.001\nGE 0\nFR 0,1,0,0,299.8,0\n"
        "EX 0,1,6,0,1.,0.\nXQ 0\nEN\n",
        basis="bs2",
    )


@pytest.fixture
def cold(monkeypatch, tmp_path):
    """No grids, no anchors, no seen list; the counters at zero."""
    monkeypatch.setattr(sm, "_GRID_CACHE", {})
    monkeypatch.setattr(sb, "_GRID_CACHE", sm._GRID_CACHE)
    sb.reset_sweep_state()
    for k in sb.SWEEP_STATS:
        monkeypatch.setitem(sb.SWEEP_STATS, k, 0)
    yield
    sb.reset_sweep_state()


def _forget_in_process():
    """What a new process on the same disk cache starts from."""
    sb.reset_sweep_state()
    sm._GRID_CACHE.clear()


def _solve(text: str, basis: str) -> tuple[complex, bytes]:
    from momwire.dropin.nec5 import _shell

    with threadpool_limits(limits=1):
        answered = _shell._answer(text, basis=basis)
        printout = _shell.render(text, basis=basis)
    assert not isinstance(answered, str), answered[-800:]
    port = answered[1][0].sources[0]
    z = complex(port.voltage) / complex(port.current)
    return z, printout.encode("latin-1")


def _cold_then_warm(monkeypatch, tmp_path, basis, store):
    """A on cold caches, then A after B; with `store`, through the disk cache,
    B and the second A as a fresh process would see it."""
    if store:
        monkeypatch.setenv("MOMWIRE_SOMM_CACHE", "1")
        monkeypatch.setenv("MOMWIRE_SOMM_CACHE_DIR", str(tmp_path / "cold"))
    z_cold, p_cold = _solve(DECK_A, basis)
    blended_cold = sb.SWEEP_STATS["blended_grids"]
    _forget_in_process()
    if store:
        monkeypatch.setenv("MOMWIRE_SOMM_CACHE_DIR", str(tmp_path / "warm"))
    _solve(DECK_B, basis)
    if store:
        _forget_in_process()
    before = sb.SWEEP_STATS["blended_grids"]
    z_warm, p_warm = _solve(DECK_A, basis)
    blended_warm = sb.SWEEP_STATS["blended_grids"] - before
    return (z_cold, p_cold, blended_cold), (z_warm, p_warm, blended_warm)


_CASES = pytest.mark.parametrize(
    ("basis", "store"),
    [("bs2", False), ("bs2", True), ("razor2p", False), ("razor2p", True)],
    ids=["bs2-memory", "bs2-disk", "razor2p-memory", "razor2p-disk"],
)


@_CASES
def test_off_a_buried_answer_does_not_depend_on_the_cache(
    cold, monkeypatch, tmp_path, basis, store
):
    monkeypatch.setenv(sb.ENV_ANCHORS, "off")
    (z_cold, p_cold, b_cold), (z_warm, p_warm, b_warm) = _cold_then_warm(
        monkeypatch, tmp_path, basis, store
    )
    assert b_cold == b_warm == 0
    assert sb.SWEEP_STATS["anchor_fills"] == 0
    assert z_warm == z_cold, (z_cold, z_warm)
    assert p_warm == p_cold


@_CASES
def test_auto_the_same_steps_move_z(cold, monkeypatch, tmp_path, basis, store):
    """The control: B leaves anchors, and the second A reads a blend."""
    monkeypatch.delenv(sb.ENV_ANCHORS, raising=False)
    assert sb.anchor_mode() == "auto"
    (z_cold, _p, b_cold), (z_warm, _q, b_warm) = _cold_then_warm(
        monkeypatch, tmp_path, basis, store
    )
    assert b_cold == 0  # a lone frequency on a cold cache: the exact fill
    assert b_warm >= 1  # after B: blended from B's anchors
    rel = abs(z_warm - z_cold) / abs(z_cold)
    assert 0.0 < rel < _BLEND_BAR, rel
