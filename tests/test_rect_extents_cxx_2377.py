"""momwire#2377: razor's below-remainder grazing walk through a C++ candidate
kernel, bit-identical to the numpy walk.

`_below_geometry.pair_extents_below_rect` answers `(th_min, hh_at)`, the first
minimum in row-major order of numpy's arctan2(hh, hypot(dx, dy)) over every
(observer, source) pair inside the R1 cap. The kernel
(`pair_extents_rect_candidates`) decides no value: it returns a superset of
the pairs that can attain that minimum, ascending, and numpy's own
expressions are evaluated on those pairs only. So the claim gated here is
equality of BYTES with `_pair_extents_below_rect_numpy` on inputs built to
break each step of the superset argument: exact ties with different depth
sums (only the FIRST pair's hh is right), rho = 0 pairs at, above and below
the plane, a cap that keeps nothing or sits on a pair, single observers and
sources, the numpy walk's chunk boundaries, and inputs the kernel must
decline. Every comparison also asserts the kernel ANSWERED (the route
counter), so a build where it silently fell back to numpy fails here rather
than passing on the reference compared with itself.

Corpus side: `tests/test_razor_grazing_shared_1168.py` holds the walk equal
to razor's original hand-chunked loop on its decks, now through the kernel.
"""

from __future__ import annotations

import numpy as np
import pytest

import momwire._accel as _accel
from momwire import _below_geometry as _bg
from momwire import razor as _razor
from momwire.razor import RazorSolver

from test_crossing_serve_524 import crossing_deck, two_node_deck

pytestmark = pytest.mark.skipif(
    _accel.acc is None, reason="no compiled accelerator in this build"
)


def test_the_kernel_is_in_every_compiled_build():
    """The disabled-path probe's first half: a compiled build that lacks the
    kernel (or its flag) would route every call to numpy and every
    comparison below would compare numpy with itself."""
    assert _bg._HAVE_RECT_EXTENTS_ACCEL


def _bytes(t):
    th, hh = t
    return np.array([th, hh], dtype=np.float64).tobytes()


def _check(obs, src, d_obs, d_src, r1_cap=None, *, accel=True):
    """Both routes; the kernel's must have answered (unless `accel` False:
    an input it must decline), and the bytes must agree with the numpy walk
    at its default chunking and at one that splits every row."""
    before = dict(_bg._RECT_EXTENTS_ROUTES)
    got = _bg.pair_extents_below_rect(obs, src, d_obs, d_src, r1_cap=r1_cap)
    moved = {k: _bg._RECT_EXTENTS_ROUTES[k] - before[k] for k in before}
    assert moved == ({"accel": 1, "numpy": 0} if accel else {"accel": 0, "numpy": 1})
    for pairs in (1 << 20, 7, 1):
        want = _bg._pair_extents_below_rect_numpy(
            obs, src, d_obs, d_src, pairs, r1_cap=r1_cap
        )
        assert _bytes(got) == _bytes(want), (got, want, pairs)
    return got


def _cloud(rng, n, scale=20.0, depth=(1e-3, 2.0)):
    pts = np.empty((n, 3))
    pts[:, :2] = rng.uniform(-scale, scale, (n, 2))
    pts[:, 2] = -rng.uniform(*depth, n)
    return pts, -pts[:, 2]


@pytest.mark.parametrize(("n_o", "n_s"), [(1, 1), (1, 9), (9, 1), (5, 7), (40, 333)])
@pytest.mark.parametrize("cap", [None, 15.0])
def test_random_clouds(n_o, n_s, cap):
    rng = np.random.default_rng(1000 * n_o + n_s)
    obs, d_o = _cloud(rng, n_o)
    src, d_s = _cloud(rng, n_s)
    _check(obs, src, d_o, d_s, cap)


def test_the_kernel_filters():
    """The superset is small: were it every pair, the gates above would hold
    trivially and the kernel would cost what numpy did."""
    rng = np.random.default_rng(3)
    obs, d_o = _cloud(rng, 200)
    src, d_s = _cloud(rng, 300)
    cand = _accel.acc.pair_extents_rect_candidates(obs, src, d_o, d_s, None)
    assert 0 < cand.size < 10
    assert np.all(np.diff(cand) > 0)


def test_exact_ties_keep_the_first_pair_and_its_depth():
    """A ring of sources about one observer, all at one depth: every pair
    has the same rho and hh, so the same angle bit for bit, and the walk's
    answer is pair 0's. Then two pairs at the same RATIO but different depth
    sums (hh, rho) and (2 hh, 2 rho), placed so the deeper one comes first:
    the walk returns the first's hh whatever atan2 makes of the two."""
    n = 64
    a = 2 * np.pi * np.arange(n) / n
    src = np.stack([3.0 * np.cos(a), 3.0 * np.sin(a), np.full(n, -0.25)], axis=1)
    obs = np.array([[0.0, 0.0, -0.25]])
    _check(obs, src, -obs[:, 2], -src[:, 2])
    # Same ratio, depth sums 1.0 (first) and 0.5. When numpy's arctan2
    # rounds the two alike, only the first pair's hh is right.
    obs = np.array([[0.0, 0.0, -0.5]])
    src = np.array([[8.0, 0.0, -0.5], [-4.0, 0.0, 0.0], [0.0, 1.0, -3.0]])
    th, hh = _check(obs, src, -obs[:, 2], -src[:, 2])
    pair = np.arctan2(np.array([1.0, 0.5]), np.array([8.0, 4.0]))
    assert hh == (1.0 if pair[0] <= pair[1] else 0.5)


def test_duplicated_rows_and_columns():
    """Every observer duplicated and every source duplicated: each minimum
    is attained four times, in four places of the row-major order."""
    rng = np.random.default_rng(11)
    obs, d_o = _cloud(rng, 17)
    src, d_s = _cloud(rng, 23)
    obs2, src2 = np.concatenate([obs, obs]), np.concatenate([src, src])
    _check(obs2, src2, np.concatenate([d_o, d_o]), np.concatenate([d_s, d_s]))


@pytest.mark.parametrize(
    "hh_sum", [0.0, -1e-9, 1e-9], ids=["in-plane", "above", "deep"]
)
def test_rho_zero_pairs(hh_sum):
    """Observers sitting on sources: rho = 0 pairs, whose atan2 is 0 for a
    depth sum of 0 (the minimum here), -pi/2 for a negative one (the
    minimum) and pi/2 for a positive one (never the minimum)."""
    rng = np.random.default_rng(5)
    src, d_s = _cloud(rng, 30)
    obs = src[[4, 9, 9, 20]].copy()
    d_o = d_s[[4, 9, 9, 20]].copy()
    d_s[9] = 5e-4  # the shallowest source: every other pair's sum > hh_sum
    d_o[1] = d_o[2] = hh_sum - d_s[9]
    th, hh = _check(obs, src, d_o, d_s)
    if hh_sum == 0.0:
        assert (th, hh) == (0.0, 0.0)
    elif hh_sum < 0.0:
        assert th == -np.pi / 2 and hh == hh_sum - d_s[9] + d_s[9]
    else:
        assert 0.0 < th < np.pi / 2


def test_a_straight_down_vertical_every_pair_at_rho_zero():
    """One x, y for every point: rho = 0 everywhere, every angle pi/2."""
    z = -np.linspace(0.5, 3.0, 9)
    obs = np.stack([np.zeros(9), np.zeros(9), z], axis=1)
    src = obs[::2]
    th, _ = _check(obs, src, -obs[:, 2], -src[:, 2])
    assert th == np.pi / 2


def test_signed_zero_depths():
    """-0.0 and +0.0 depth sums compare equal; the first pair's sign is kept."""
    obs = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    src = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    for d_o in ([-0.0, 0.0], [0.0, -0.0]):
        for d_s in ([-0.0, 0.0], [0.0, -0.0]):
            _check(obs, src, np.array(d_o), np.array(d_s))


@pytest.mark.parametrize("cap", [1e-6, 0.0, -1.0], ids=["tiny", "zero", "negative"])
def test_a_cap_that_keeps_nothing(cap):
    rng = np.random.default_rng(8)
    obs, d_o = _cloud(rng, 12)
    src, d_s = _cloud(rng, 13)
    assert _check(obs, src, d_o, d_s, cap) == (np.inf, 0.0)


def test_a_cap_on_a_pair():
    """The cap set to pairs' own numpy r1, so the cap test is decided at
    equality, where the kernel can only say MAYBE; and just under it."""
    rng = np.random.default_rng(9)
    obs, d_o = _cloud(rng, 15)
    src, d_s = _cloud(rng, 19)
    rho = np.hypot(obs[:, None, 0] - src[None, :, 0], obs[:, None, 1] - src[None, :, 1])
    hh = d_o[:, None] + d_s[None, :]
    r1 = np.sqrt(rho * rho + hh * hh)
    th = np.arctan2(hh, rho)
    k = np.unravel_index(np.argmin(th), th.shape)
    for cap in (float(r1[k]), float(np.nextafter(r1[k], 0.0)), float(np.median(r1))):
        _check(obs, src, d_o, d_s, cap)


def test_a_cap_at_zero_keeps_the_coincident_in_plane_pair():
    obs = np.array([[1.0, 2.0, 0.0], [3.0, 2.0, -1.0]])
    src = np.array([[5.0, 5.0, -1.0], [1.0, 2.0, 0.0]])
    assert _check(obs, src, -obs[:, 2], -src[:, 2], 0.0) == (0.0, 0.0)


@pytest.mark.parametrize(
    "bad",
    [np.nan, np.inf, 1e101, 1e-101],
    ids=["nan", "inf", "huge", "tiny"],
)
def test_out_of_range_inputs_are_declined(bad):
    """Outside the range the superset argument holds on, the numpy walk
    answers (and does, bit for bit, whatever it makes of the input)."""
    rng = np.random.default_rng(10)
    obs, d_o = _cloud(rng, 6)
    src, d_s = _cloud(rng, 7)
    src[3, 1] = bad
    assert _accel.acc.pair_extents_rect_candidates(obs, src, d_o, d_s, None) is None
    with np.errstate(invalid="ignore", over="ignore"):
        _check(obs, src, d_o, d_s, accel=False)


def test_non_finite_caps():
    """+inf caps nothing, as None does, and is answered; NaN and -inf are
    declined to the numpy walk."""
    rng = np.random.default_rng(12)
    obs, d_o = _cloud(rng, 6)
    src, d_s = _cloud(rng, 7)
    assert _check(obs, src, d_o, d_s, np.inf) == _check(obs, src, d_o, d_s)
    _check(obs, src, d_o, d_s, np.nan, accel=False)
    _check(obs, src, d_o, d_s, -np.inf, accel=False)


def test_an_empty_side_takes_the_numpy_walk():
    obs = np.zeros((0, 3))
    src = np.array([[0.0, 0.0, -1.0]])
    _check(obs, src, np.zeros(0), np.ones(1), accel=False)


def test_the_kernel_runs_on_a_crossing_deck(monkeypatch):
    """A served crossing deck's pre-flight reaches the exact walk through
    the kernel, and the refusal is the numpy walk's to the byte."""
    monkeypatch.setattr(_razor, "_GRAZING_BOUND", False)
    for deck in (crossing_deck(1), two_node_deck()):
        before = _bg._RECT_EXTENTS_ROUTES["accel"]
        got = RazorSolver(**deck, n_qp_path=8).buried_serve_refusal()
        assert _bg._RECT_EXTENTS_ROUTES["accel"] > before
        monkeypatch.setattr(_bg, "_HAVE_RECT_EXTENTS_ACCEL", False)
        want = RazorSolver(**deck, n_qp_path=8).buried_serve_refusal()
        monkeypatch.setattr(_bg, "_HAVE_RECT_EXTENTS_ACCEL", True)
        assert got == want
