"""Below-interface pair geometry: the extents walks the buried serve plan and
the grazing floor read (momwire#553, #910, #914, #1168, #1187, #2377).

Two node clouds below the plane, and two questions about every pair in them:
the largest image distance hypot(rho, h_i + h_j) and the shallowest angle
atan2(h_i + h_j, rho). `pair_extents_below` asks a cloud against itself (the
serve plan's below/below block, the pre-flight's vertex cloud);
`pair_extents_below_rect` asks two clouds against each other (razor2p's
below remainder: testing-path points against Gauss nodes).

Geometry only, no solver and no basis: bs2, razor2p, sin and SG all reach
these, so they live beside the plan (`_below_interface`) rather than in any
one trunk. Each walk has a C++ kernel (`_accel_mw568.cpp`) and a numpy twin
that stays the reference and the fallback; tests flip the `_HAVE_*` flags and
monkeypatch the walks HERE, and every caller looks them up at call time
through this module, so a patch reaches the plan, the pre-flight and the
fill alike.
"""

from __future__ import annotations

import numpy as np

from ._accel import acc as _acc

# momwire#914 unit 1: the below/below plan extents in C++. Gated on the #914
# capability flag AND the symbol — the flag alone would be satisfied by a .so
# whose binding moved, and the symbol alone by a build predating the contract.
_HAVE_PLAN_EXTENTS_ACCEL = (
    _acc is not None
    and getattr(_acc, "plan_extents_914", False)
    and hasattr(_acc, "pair_extents_below")
)
# momwire#2377: the rectangular walk's candidate pairs, flag AND symbol as
# above.
_HAVE_RECT_EXTENTS_ACCEL = (
    _acc is not None
    and getattr(_acc, "rect_extents_2377", False)
    and hasattr(_acc, "pair_extents_rect_candidates")
)
# `pair_extents_below_rect`'s routes, by call: "accel" (the candidate kernel
# answered) or "numpy" (no kernel, an empty side, or the kernel declined).
_RECT_EXTENTS_ROUTES = {"accel": 0, "numpy": 0}


def pair_extents_below(x, y, d_b, rows=256, *, r1_cap=None, floor=None):
    """`(r1_max, th_min)` over every node pair for the below/below plan —
    the largest image distance hypot(rho, h_i + h_j) and the shallowest
    angle atan2(h_i + h_j, rho) — without an (n, n) array ever being live.

    `r1_cap` (momwire#1187): when given, th_min is the shallowest angle over
    the pairs INSIDE the cap only (image distance <= r1_cap) — the pairs
    whose below/below remainder the fill evaluates; past the cap it is served
    as zero and reads no surface. r1_max still reads every pair. No capped
    pair at all gives th_min = pi/2 (the minimum over an empty set, +inf
    ratio). `None` is the pre-#1187 walk exactly, and so is a cap no pair
    reaches.

    `floor` (radians) is the question the caller asks of th_min, and lets the
    capped walk run only where it can change the answer. The all-pairs
    minimum is taken first, on the accelerated walk when there is one; if no
    pair reaches past the cap, or that minimum is already at or above
    `floor` (every capped pair is then at least as steep, so `th_min < floor`
    answers the same), it is returned as it stands — the pre-#1187 value to
    the bit. Only a deck the all-pairs minimum puts under the floor with a
    pair past the cap, i.e. one refused before #1187, takes the capped walk,
    and it takes the numpy one.

    WHY THE C++ TWIN DOES NOT TAKE THE CAP. It did in a draft, and that cost
    the bit identity of every served buried deck: any edit to
    `_accel_mw568.cpp` moves GCC's translation-unit-wide inlining budget, and
    the rebuild changed the code of nine functions, among them the below and
    transmitted grid-fill integrands (`adaptive_segment<SixBelow>`,
    `transmitted_integrand_six`). hub_deck(16)'s Z moved at 7e-20 of its
    largest entry and its admittance at 2e-14 — a change that only removes
    refusals, moving numbers it does not touch. The capped walk only ever
    runs on decks that were refused, whose node counts are a rod's, so the
    numpy form is cheap where it runs.

    momwire#910: the all-pairs spelling built six (n, n) arrays over the
    3,924 buried nodes of a 12-radial screen (123 MB each) and spent 0.6 s,
    a third of it in arctan2, to find two scalars. Rows are walked in
    chunks, the squared distance is accumulated in place, and the angle is
    ONE atan at the end: on the closed quadrant hh, rho >= 0 the map
    atan2(hh, rho) is monotone in hh / rho, so the minimum angle is the
    minimum ratio. rho = 0 only where a node meets itself or a coincident one.
    Below the plane hh > 0 there and the ratio is +inf, never the minimum; a
    node ON the interface (a vertical's base, momwire#1036) makes it 0/0, and
    that pair has no angle at all. Either way the pair is dropped, as the C++
    twin drops it, never the whole chunk. Same two numbers to 1e-12 as the
    all-pairs form over the pairs that have an angle (gated).
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    d_b = np.asarray(d_b, dtype=np.float64)
    r1_max, th_min = _pair_extents_below_all(x, y, d_b, rows)
    if r1_cap is None or r1_max <= r1_cap or (floor is not None and th_min >= floor):
        return r1_max, th_min
    return r1_max, _pair_extents_below_numpy(x, y, d_b, rows, r1_cap)[1]


def plan_pair_extents(x, y, d_b, **kw):
    """`pair_extents_below` looked up at call time, so a test that
    monkeypatches it here reaches the buried plan's grazing probe too
    (`_below_interface.grazing_certain`, momwire#2318) as it reaches the
    serve plan."""
    return pair_extents_below(x, y, d_b, **kw)


# The AVX2 lanes of the accelerated walk (perf item 9): bit-identical to its
# scalar loop, which `False` selects (tests/test_pair_extents_lanes_1290.py).
_PAIR_EXTENTS_LANES = True


def _pair_extents_below_all(x, y, d_b, rows):
    """`pair_extents_below` over every pair: the accelerated walk when there
    is one, else the numpy one."""
    if _HAVE_PLAN_EXTENTS_ACCEL and x.size:
        # momwire#914 unit 1. The C++ twin walks the upper triangle (the pair
        # matrix is exactly symmetric) and minimises hh^2/rho^2, the same
        # argmin on the non-negative quadrant, so the per-pair sqrt is gone:
        # 2.31 s -> 0.062 s over the 246 M pairs of a 48-radial screen.
        # The numpy form below stays the reference and the fallback, and is
        # what G-914-1 gates against.
        r1_max, th_min = _acc.pair_extents_below(x, y, d_b, lanes=_PAIR_EXTENTS_LANES)
        return float(r1_max), float(th_min)
    return _pair_extents_below_numpy(x, y, d_b, rows)


def _pair_extents_below_numpy(x, y, d_b, rows, r1_cap=None):
    """`pair_extents_below`'s numpy walk, and its only capped one."""
    cap2 = None if r1_cap is None else float(r1_cap) * float(r1_cap)
    r1sq_max = 0.0
    ratio_min = np.inf
    for i0 in range(0, x.shape[0], rows):
        i1 = min(i0 + rows, x.shape[0])
        rho2 = (x[i0:i1, None] - x[None, :]) ** 2
        rho2 += (y[i0:i1, None] - y[None, :]) ** 2
        hh = d_b[i0:i1, None] + d_b[None, :]
        r1sq = rho2 + hh * hh
        r1sq_max = max(r1sq_max, float(np.max(r1sq)))
        np.sqrt(rho2, out=rho2)
        # rho = 0 pairs are dropped before the minimum (see the docstring): an
        # interface node's 0/0 must not reach `np.min`, which would carry the
        # NaN to the chunk and let the outer `min` discard every real pair in it.
        keep = rho2 > 0.0
        if cap2 is not None:
            # momwire#1187: and every pair past the cap, whose remainder is
            # served as zero.
            keep &= r1sq <= cap2
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(keep, hh / rho2, np.inf)
        ratio_min = min(ratio_min, float(np.min(ratio)))
    return float(np.sqrt(r1sq_max)), float(np.arctan(ratio_min))


def pair_extents_below_rect(obs, src, d_obs, d_src, pairs=1 << 20, *, r1_cap=None):
    """`(th_min, hh_at)` over every (observer, source) pair — the shallowest
    angle atan2(h_o + h_s, rho) and the depth sum h_o + h_s of the pair that
    attains it — without an (n_obs, n_src) array larger than `pairs` ever
    being live. `pair_extents_below`'s RECTANGULAR twin (momwire#1168 U3):
    that one asks a cloud against itself, this one asks two different
    clouds against each other, which is what razor's below remainder
    evaluates (testing-path points against Gauss nodes,
    `RazorSolver._below_remainder_th_min`).

    `obs` and `src` are (n, 3) (only x, y are read); `d_obs` / `d_src` the
    depths below the interface. Observers are walked in row chunks of at
    most `pairs` pairs.

    Deliberately NOT the square helper's pair rule: every pair is kept and
    its angle is `np.arctan2(hh, np.hypot(dx, dy))` itself, rho = 0 pairs
    included (atan2's own value there, pi/2 for a buried pair). The minimum
    is the FIRST one in row-major order, as a single `np.argmin` over the
    whole matrix would return, whatever the chunking — so the answer is
    bit-identical to the one-shot spelling and to razor's earlier
    hand-chunked one (gated, `tests/test_razor_grazing_shared_1168.py`).

    `r1_cap` (momwire#1187): when given, only pairs with image distance
    hypot(rho, h_o + h_s) <= r1_cap are kept — the pairs whose remainder is
    evaluated; the rest read +inf and are never the minimum. `(inf, 0.0)`
    when no pair is kept. `None` is the pre-#1187 walk exactly.

    Two routes, the same bytes (momwire#2377,
    `tests/test_rect_extents_cxx_2377.py`): with the accelerator, numpy's
    expressions over the C++ kernel's candidate pairs only; without it, or
    when the kernel declines an input, `_pair_extents_below_rect_numpy`
    over every pair. `pairs` bounds the numpy walk's chunks only.
    """
    obs = np.asarray(obs, dtype=np.float64)
    src = np.asarray(src, dtype=np.float64)
    d_obs = np.asarray(d_obs, dtype=np.float64)
    d_src = np.asarray(d_src, dtype=np.float64)
    if _HAVE_RECT_EXTENTS_ACCEL and obs.shape[0] and src.shape[0]:
        # momwire#2377. The kernel decides no value: it returns, ascending,
        # a superset of the pairs that can attain the minimum below (the
        # argument is at `pair_extents_rect_candidates`), and the angles and
        # the cap test are numpy's own expressions on those pairs. Each is
        # elementwise, so a pair's values do not depend on which other pairs
        # are in the array, and `np.argmin`'s first minimum over the
        # ascending candidates is the first minimum in row-major order.
        cand = _acc.pair_extents_rect_candidates(obs, src, d_obs, d_src, r1_cap)
        if cand is not None:
            _RECT_EXTENTS_ROUTES["accel"] += 1
            return _rect_extents_on(obs, src, d_obs, d_src, cand, r1_cap)
    _RECT_EXTENTS_ROUTES["numpy"] += 1
    return _pair_extents_below_rect_numpy(obs, src, d_obs, d_src, pairs, r1_cap=r1_cap)


def _rect_extents_on(obs, src, d_obs, d_src, cand, r1_cap):
    """`_pair_extents_below_rect_numpy`'s per-pair expressions and first
    minimum, over the flat pair indices `cand` (ascending) only."""
    if cand.size == 0:
        return np.inf, 0.0
    i, j = np.divmod(cand, src.shape[0])
    rho = np.hypot(obs[i, 0] - src[j, 0], obs[i, 1] - src[j, 1])
    hh = d_obs[i] + d_src[j]
    th = np.arctan2(hh, rho)
    if r1_cap is not None:
        th[np.sqrt(rho * rho + hh * hh) > r1_cap] = np.inf
    k = int(np.argmin(th))
    if th[k] < np.inf:
        return float(th[k]), float(hh[k])
    return np.inf, 0.0


def _pair_extents_below_rect_numpy(
    obs, src, d_obs, d_src, pairs=1 << 20, *, r1_cap=None
):
    """`pair_extents_below_rect`'s numpy walk: the reference the candidate
    kernel is gated against, and the route without it."""
    best, best_hh = np.inf, 0.0
    step = max(1, int(pairs) // max(1, src.shape[0]))
    for i0 in range(0, obs.shape[0], step):
        o = obs[i0 : i0 + step]
        rho = np.hypot(
            o[:, 0][:, None] - src[:, 0][None, :],
            o[:, 1][:, None] - src[:, 1][None, :],
        )
        hh = d_obs[i0 : i0 + step][:, None] + d_src[None, :]
        th = np.arctan2(hh, rho)
        if r1_cap is not None:
            th[np.sqrt(rho * rho + hh * hh) > r1_cap] = np.inf
        k = int(np.argmin(th))
        if th.flat[k] < best:
            best, best_hh = float(th.flat[k]), float(hh.flat[k])
    return best, best_hh
