"""razor2p's table route reads each distinct row once (momwire#2379).

A fill reads its crossing table at sites (a main block's mark pass and
contraction, each end batch's). With the row plan on, each distinct row a
fill asks is read once, at the first site that asks it, and every repeat is
gathered from that read; the plan (the distinct rows and each site's gather
map) is kept per geometry, so the next fill of a sweep reads through it.

The gates, and why none is green by construction:
  * the matrix with the plan on (built, then kept, at one and at four
    threads) against the plan off (`razor_row_plan_set(False)`, every row
    read as the shipped route reads it), byte for byte, at two wavenumbers
    on one geometry -- and the counters prove the plan RAN: sites built on
    the first fill, sites read through the kept plan on the second, fewer
    rows read than asked, no fallback, no mismatch; the off runs prove it
    did not;
  * a restricted fill (`z_rows`, momwire#2323) through the kept plan against
    the same fill off, and the replay-off hook's fill, which must not plan;
  * two Python threads filling two geometries at once (the GIL released in
    the fill), each fill's bytes its serial reference's.

The decks are invented: a 10 m vertical over radials sloping through the
interface, and an inverted-L into a buried counterpoise.
"""

from __future__ import annotations

import math
import sys
import threading
from pathlib import Path

import numpy as np
import pytest

from momwire._accel import acc

pytestmark = [
    pytest.mark.reach(8),
    pytest.mark.skipif(
        acc is None or not hasattr(acc, "razor_row_plan_counts"),
        reason="needs the razor2p table route's row plan (momwire#2379)",
    ),
    pytest.mark.filterwarnings("ignore"),
]

SPLIT = Path(__file__).resolve().parents[1] / "scripts" / "core_split"
TAIL = ["GE -1", "FR 0 1 0 0 7.15", "GN 2 0 0 0 15 0.003", "EX 0 1 1 0 1 0", "XQ", "EN"]


def _gw(tag, ns, a, b, r):
    return f"GW {tag} {ns} {a[0]:.6f} {a[1]:.6f} {a[2]:.6f} {b[0]:.6f} {b[1]:.6f} {b[2]:.6f} {r}"


def _sloping(n_rad: int = 6) -> str:
    lines = [
        f"CM row plan (invented): 10 m vertical over {n_rad} radials sloping through the interface",
        "CE",
    ]
    lines.append(_gw(1, 16, (0, 0, 0.4), (0, 0, 10.0), 0.0125))
    tag = 2
    for k in range(n_rad):
        a = 2 * math.pi * k / n_rad + 0.05
        c, s = math.cos(a), math.sin(a)
        mid = (2.5 * c, 2.5 * s, 0.0)
        lines.append(_gw(tag, 4, (0, 0, 0.4), mid, 0.001))
        lines.append(_gw(tag + 1, 6, mid, (5.0 * c, 5.0 * s, -0.25), 0.001))
        tag += 2
    return "\n".join(lines + TAIL) + "\n"


def _counterpoise(k_wires: int = 5) -> str:
    lines = ["CM row plan (invented): inverted-L into a buried counterpoise", "CE"]
    lines.append(_gw(1, 12, (0, 0, 0), (0, 0, 9.0), 0.008))
    lines.append(_gw(2, 12, (0, 0, 9.0), (8.0, 0, 9.0), 0.008))
    lines.append(_gw(3, 3, (0, 0, 0), (0, 0, -0.3), 0.008))
    ys = [1.0 * (j - (k_wires - 1) / 2) for j in range(k_wires)]
    tag = 4
    for y in ys:
        lines.append(_gw(tag, 8, (-4.0, y, -0.3), (0, y, -0.3), 0.0015))
        lines.append(_gw(tag + 1, 8, (0, y, -0.3), (4.0, y, -0.3), 0.0015))
        tag += 2
    for y0, y1 in zip(ys[:-1], ys[1:], strict=True):
        lines.append(_gw(tag, 2, (0, y0, -0.3), (0, y1, -0.3), 0.0015))
        tag += 1
    return "\n".join(lines + TAIL) + "\n"


def _fill_of(deck: str, monkeypatch) -> dict:
    """The table route's inputs, as the solver hands them."""
    sys.path.insert(0, str(SPLIT))
    import printout_compare as pc

    from momwire import RazorSolver

    seen: dict = {}
    orig = RazorSolver._crossing_cheb_terms

    def spy(self, geom, k, Z, z_of):
        seen.update(solver=self, geom=geom, k=k, n=Z.shape[0])
        return orig(self, geom, k, Z, z_of)

    monkeypatch.setattr(RazorSolver, "_crossing_cheb_terms", spy)
    monkeypatch.setenv("MOMWIRE_X_CROSSING_CHEB", "1")
    pc.python_printout(deck)
    monkeypatch.undo()
    assert "solver" in seen, "the fill never reached the table route"
    return seen


def _terms(seen: dict, k: float, z_rows=None, replay: bool = True) -> np.ndarray:
    n = seen["n"]
    geom = seen["geom"]
    if z_rows is None:
        Z = np.zeros((n, n), dtype=complex, order="F")
    else:
        Z = np.zeros((int(np.count_nonzero(z_rows >= 0)), n), dtype=complex)
    why = acc.razor_crossing_cheb(
        seen["solver"]._cxx_kwargs,
        float(k),
        Z,
        np.ascontiguousarray(geom["seg_p0"], dtype=np.float64),
        np.ascontiguousarray(geom["wing_seg"], dtype=np.int64),
        True,
        z_rows=z_rows,
        replay=replay,
    )
    assert why == "", why
    return Z


@pytest.fixture
def hooks():
    # these small decks take the table
    prev_pairs = acc.crossing_cheb_set_min_node_pairs(1)
    prev_plan = acc.razor_row_plan_set(True)
    acc.razor_row_plan_clear()
    acc.razor_row_plan_counts(True)
    try:
        yield
    finally:
        acc.razor_row_plan_set(prev_plan)
        acc.razor_row_plan_clear()
        acc.crossing_cheb_set_min_node_pairs(prev_pairs)


def test_planned_reads_are_every_reads_bits(monkeypatch, hooks):
    seen = _fill_of(_sloping(), monkeypatch)
    k0 = float(seen["k"])
    ks = (k0, 1.07 * k0)  # a sweep's two points on one geometry

    acc.razor_row_plan_set(False)
    acc.razor_row_plan_counts(True)  # the printout's fill planned
    ref = {}
    for k in ks:
        monkeypatch.setenv("MOMWIRE_THREADS", "4")
        ref[k] = _terms(seen, k)
    off = acc.razor_row_plan_counts(True)
    assert off["sites_built"] == off["sites_kept"] == off["rows_asked"] == 0, off
    acc.razor_row_plan_set(True)

    for threads in ("1", "4"):
        acc.razor_row_plan_clear()
        monkeypatch.setenv("MOMWIRE_THREADS", threads)
        first = _terms(seen, ks[0])
        built = acc.razor_row_plan_counts(True)
        second = _terms(seen, ks[1])
        kept = acc.razor_row_plan_counts(True)
        assert np.count_nonzero(ref[ks[0]]) > 0
        assert first.tobytes() == ref[ks[0]].tobytes(), threads
        assert second.tobytes() == ref[ks[1]].tobytes(), threads
        # the plan was built on the first fill, read through on the second
        assert built["sites_built"] > 0 and built["sites_kept"] == 0, built
        assert built["plans_kept"] == 1 and built["cached_plans"] == 1, built
        assert (
            kept["sites_kept"] == built["sites_built"] and kept["sites_built"] == 0
        ), kept
        for c in (built, kept):
            assert c["fallbacks"] == 0 and c["mismatches"] == 0, c
            # repeats were gathered, not read: the radials' symmetry
            assert 0 < 3 * c["rows_read"] < c["rows_asked"], c


def test_a_restricted_fill_reads_through_the_plan(monkeypatch, hooks):
    seen = _fill_of(_counterpoise(), monkeypatch)
    k = float(seen["k"])
    n = seen["n"]
    z_rows = np.full(n, -1, dtype=np.int64)
    kept_rows = np.arange(0, n, 3)
    z_rows[kept_rows] = np.arange(kept_rows.size)

    acc.razor_row_plan_set(False)
    ref = _terms(seen, k, z_rows)
    ref_noreplay = _terms(seen, k, z_rows, replay=False)
    acc.razor_row_plan_set(True)
    acc.razor_row_plan_clear()  # the printout's fill kept one
    acc.razor_row_plan_counts(True)

    square = _terms(seen, k)  # builds the plan the restricted fill reads
    on = _terms(seen, k, z_rows)
    c = acc.razor_row_plan_counts(True)
    assert on.tobytes() == ref.tobytes()
    assert c["sites_built"] > 0 and c["sites_kept"] == c["sites_built"], c
    assert c["fallbacks"] == 0 and c["mismatches"] == 0, c
    # the kept rows are the square fill's
    assert on.tobytes() == np.ascontiguousarray(square[kept_rows, :]).tobytes()

    # the replay off marks rows no plan's site does: read the shipped way
    noreplay = _terms(seen, k, z_rows, replay=False)
    c = acc.razor_row_plan_counts(True)
    assert noreplay.tobytes() == ref_noreplay.tobytes()
    assert c["sites_built"] == c["sites_kept"] == c["rows_asked"] == 0, c


def test_two_threads_two_geometries(monkeypatch, hooks):
    fills = [
        _fill_of(_sloping(4), monkeypatch),
        _fill_of(_counterpoise(3), monkeypatch),
    ]
    monkeypatch.setenv("MOMWIRE_THREADS", "2")
    ks = [[float(s["k"]) * f for f in (1.0, 1.04)] for s in fills]

    acc.razor_row_plan_set(False)
    ref = [[_terms(s, k) for k in kk] for s, kk in zip(fills, ks, strict=True)]
    acc.razor_row_plan_set(True)
    acc.razor_row_plan_clear()  # each thread's first fill builds its own
    acc.razor_row_plan_counts(True)

    got: list = [[None] * 2 for _ in fills]
    errors: list = []
    barrier = threading.Barrier(2)

    def run(i):
        try:
            barrier.wait()
            for rep in range(2):
                for j, k in enumerate(ks[i]):
                    Z = _terms(fills[i], k)
                    if rep == 0:
                        got[i][j] = Z
                    elif Z.tobytes() != got[i][j].tobytes():
                        errors.append((i, j, "repeat differs"))
        except Exception as e:  # noqa: BLE001 — a worker's failure is the test's, reported below
            errors.append((i, repr(e)))

    workers = [threading.Thread(target=run, args=(i,)) for i in range(2)]
    for w in workers:
        w.start()
    for w in workers:
        w.join()
    assert not errors, errors
    for i in range(2):
        for j in range(2):
            assert got[i][j].tobytes() == ref[i][j].tobytes(), (i, j)
    c = acc.razor_row_plan_counts(True)
    assert c["mismatches"] == 0 and c["fallbacks"] == 0, c
    assert c["cached_plans"] == 2, c
    assert c["sites_kept"] > 0, c
