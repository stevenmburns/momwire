"""momwire#2508: `bend_exact_kernel`'s pair search takes each source's own
reach, so a mixed deck (one long segment beside a fat, finely meshed bent
wire) no longer makes nearly every pair a candidate.

Held here, each against a reference of the deck-wide search kept in this
file (one cKDTree query at the largest reach, as at 8b085c1c), so a test
cannot pass by reading the new path twice:

- razor2p's `select_pairs` and bs2's (numpy and C++) return the same pairs,
  coordinates and weights, bit for bit, on invented mixed decks;
- bs2's `inside_weight` (numpy and C++) the same weights, on decks where it
  is under 1: a fold, a stepped-radius run, a node in the opening between
  two collinear wires;
- the coaxial labels (`_ek_axis_groups_coaxial`, now one vectorised pass per
  group) the one-segment-at-a-time rule's, near its tolerances too;
- `has_pairs` (the H-matrix and array-block routes' warning test) agrees
  with `_selected`, and those routes still warn on bent fat pairs only;
- the candidates on the mixed deck grow linearly with the mesh.
"""

import math
import warnings

import numpy as np
import pytest
from scipy.spatial import cKDTree

from momwire import _bend_exact_kernel as B
from momwire import _bend_exact_kernel_bs2 as BB
from momwire._bspline_kernels import _ek_axis_groups_coaxial
from momwire._vec3 import dot3, norm3
from momwire.array_block import ArrayBlockSolver
from momwire.hmatrix import HMatrixSolver

pytestmark = pytest.mark.reach(5)


# ---------------------------------------------------------------------------
# the references: the deck-wide search, as it was
# ---------------------------------------------------------------------------


def _ref_select(obs_pt, obs_seg, seg_p0, seg_t, seg_h, seg_a, labels, line):
    mid = seg_p0 + 0.5 * seg_h[:, None] * seg_t
    reach = float(np.max(0.5 * seg_h + (B.REGION_GAP_MAX + 2 * B.REGION_RHO) * seg_a))
    hits = cKDTree(obs_pt).sparse_distance_matrix(
        cKDTree(mid), reach, output_type="ndarray"
    )
    po = hits["i"].astype(np.int64)
    pj = hits["j"].astype(np.int64)
    d = obs_pt[po] - seg_p0[pj]
    z = dot3(d, seg_t[pj])
    gap = np.maximum(0.0, np.maximum(-z, z - seg_h[pj]))
    so = obs_seg[po]
    owned = (labels[so] == labels[pj]) | (line[so] == line[pj])
    keep = (gap < B.REGION_GAP_MAX * seg_a[pj]) & ~owned
    po, pj = po[keep], pj[keep]
    d = obs_pt[po] - seg_p0[pj]
    z = dot3(d, seg_t[pj])
    perp = d - z[:, None] * seg_t[pj]
    rho = np.sqrt(dot3(perp, perp))
    gap = np.maximum(0.0, np.maximum(-z, z - seg_h[pj]))
    w = B.region_weight(rho, gap, seg_a[pj])
    sel = w > 0.0
    order = np.lexsort((pj[sel], po[sel]))
    return tuple(x[sel][order] for x in (po, pj, z, rho, w))


def _ref_inside(pts, own, seg_l, seg_t, seg_h, seg_a, labels, line):
    out = np.ones(pts.shape[0])
    first, lo, hi = BB._runs(seg_l, seg_t, seg_h, line)
    mid = seg_l + 0.5 * seg_h[:, None] * seg_t
    reach = 0.5 * float(np.max(seg_h)) + 3.0 * float(np.max(seg_a))
    hits = cKDTree(pts).sparse_distance_matrix(
        cKDTree(mid), reach, output_type="ndarray"
    )
    q = hits["i"].astype(np.int64)
    j = hits["j"].astype(np.int64)
    o = own[q]
    keep = (labels[o] != labels[j]) & (line[o] != line[j])
    q, j, o = q[keep], j[keep], o[keep]
    r = first[line[j]]
    d = pts[q] - seg_l[r]
    z = dot3(d, seg_t[r])
    perp = d - z[:, None] * seg_t[r]
    rho = np.sqrt(dot3(perp, perp))
    a0, b = seg_a[o], seg_a[j]
    depth = np.minimum(z - lo[line[j]], hi[line[j]] - z)
    m = 1.0 - B._smoothstep(depth / a0) * B._smoothstep((a0 + b - rho) / b)
    np.minimum.at(out, q, m)
    return out


def _ref_labels(seg_l, seg_r, tangents, seg_a, tol=1e-6):
    centers = 0.5 * (seg_l + seg_r)
    labels = np.full(seg_l.shape[0], -1, dtype=np.int64)
    rep_c, rep_t, rep_a = np.empty((0, 3)), np.empty((0, 3)), np.empty(0)
    for i in range(seg_l.shape[0]):
        if rep_a.size:
            collinear = np.abs(dot3(rep_t, tangents[i])) >= 1.0 - tol
            same_a = np.abs(seg_a[i] / rep_a - 1.0) <= tol
            dvec = centers[i][None, :] - rep_c
            axial = dot3(dvec, tangents[i])
            perp = dvec - axial[:, None] * tangents[i][None, :]
            hit = np.flatnonzero(collinear & same_a & (norm3(perp) <= tol * rep_a))
            if hit.size:
                labels[i] = int(hit[0])
                continue
        labels[i] = rep_a.size
        rep_c = np.vstack([rep_c, centers[i]])
        rep_t = np.vstack([rep_t, tangents[i]])
        rep_a = np.append(rep_a, seg_a[i])
    return labels


# ---------------------------------------------------------------------------
# invented decks, as segment arrays
# ---------------------------------------------------------------------------


def _wire(p, q, n, a):
    p, q = np.asarray(p, float), np.asarray(q, float)
    t = np.linspace(0.0, 1.0, n + 1)[:, None]
    pts = p + t * (q - p)
    return pts[:-1], pts[1:], np.full(n, float(a))


def _polygon(r, sides, per, a, z=0.0):
    out = []
    for k in range(sides):
        t0, t1 = 2 * math.pi * k / sides, 2 * math.pi * (k + 1) / sides
        out.append(
            _wire(
                (r * math.cos(t0), r * math.sin(t0), z),
                (r * math.cos(t1), r * math.sin(t1), z),
                per,
                a,
            )
        )
    return out


def _deck(parts):
    seg_l = np.concatenate([p[0] for p in parts])
    seg_r = np.concatenate([p[1] for p in parts])
    seg_a = np.concatenate([p[2] for p in parts])
    d = seg_r - seg_l
    h = np.sqrt(dot3(d, d))
    return seg_l, seg_r, d / h[:, None], seg_a


def _mixed(per=8, sides=12):
    """A fat 12-gon (h/a 1) and a 1 m wire of two segments beside it."""
    r = 0.1
    h = 2 * r * math.sin(math.pi / sides) / per
    return _deck([*_polygon(r, sides, per, h), _wire((0, 0, 0.02), (0, 0, 1.02), 2, h)])


def _fold_stepped(n=12):
    """A 120-degree fold of fat wire whose second leg steps its radius
    halfway along (one run, two radii), and a 1 m wire well clear."""
    leg, a = 0.1, 0.1 / n
    o = np.zeros(3)
    p = np.array([0.0, 0.0, -leg])
    th = math.radians(120.0)
    q = np.array([leg * math.sin(th), 0.0, leg * math.cos(th)])
    m = 0.5 * q
    return _deck(
        [
            _wire(p, o, n, a),
            _wire(o, m, n // 2, a),
            _wire(m, q, n // 2, 1.6 * a),
            _wire((0.5, 0, -0.5), (0.5, 0, 0.5), 2, a),
        ]
    )


def _shallow(n=40):
    """Two legs of fat wire (h/a 1) bent by 0.3 degrees, under the coaxial
    tolerance's 0.08 no longer: pairs reach out to the 16-radius cap, near
    each source's bound; a 1 m wire."""
    leg = 0.2
    a = leg / n
    th = math.radians(0.3)
    o = np.zeros(3)
    return _deck(
        [
            _wire((0, 0, -leg), o, n, a),
            _wire(o, (leg * math.sin(th), 0, leg * math.cos(th)), n, a),
            _wire((0.5, 0, -0.5), (0.5, 0, 0.5), 2, a),
        ]
    )


def _opening(n=10):
    """Two collinear fat wires ten radii apart (one line, an opening between
    them, wider than a segment's reach) and a fat wire crossing the opening
    at a slant; a 1 m wire."""
    a = 0.01
    g = 5.0 * a
    return _deck(
        [
            _wire((0, 0, -0.1 - g), (0, 0, -g), n, a),
            _wire((0, 0, g), (0, 0, 0.1 + g), n, 1.3 * a),
            _wire((-0.05, 0, -0.01), (0.05, 0, 0.01), n, a),
            _wire((0.4, 0, -0.5), (0.4, 0, 0.5), 2, a),
        ]
    )


DECKS = {
    "mixed": _mixed,
    "fold_stepped": _fold_stepped,
    "opening": _opening,
    "shallow": _shallow,
}


def _prep(deck):
    seg_l, seg_r, tangents, seg_a = deck
    d = seg_r - seg_l
    seg_h = np.sqrt(dot3(d, d))
    labels, line = B._owner_labels(seg_l, seg_r, tangents, seg_a)
    o_seg, o_u, _w = BB.observer_rule(seg_h, seg_a)
    o_pt = seg_l[o_seg] + o_u[:, None] * tangents[o_seg]
    return o_pt, o_seg, seg_l, tangents, seg_h, seg_a, labels, line


def _same(a, b):
    assert len(a) == len(b)
    for x, y in zip(a, b):
        x, y = np.asarray(x), np.asarray(y)
        assert x.dtype == y.dtype or x.dtype.kind == y.dtype.kind
        assert x.shape == y.shape
        assert np.array_equal(x, y), "differs from the deck-wide search"


ACCEL = [
    False,
    pytest.param(
        True,
        marks=pytest.mark.skipif(
            not BB._HAVE_ACCEL, reason="the bs2 bend accelerator is not built"
        ),
    ),
]


# ---------------------------------------------------------------------------
# the pair search
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(DECKS))
def test_razor2p_pairs_are_the_deck_wide_search_s(name):
    args = _prep(DECKS[name]())
    ref = _ref_select(*args)
    assert ref[0].size > 0
    _same(B.select_pairs(*args), ref)


@pytest.mark.parametrize("accel", ACCEL)
@pytest.mark.parametrize("name", sorted(DECKS))
def test_bs2_pairs_are_the_deck_wide_search_s(name, accel, monkeypatch):
    monkeypatch.setattr(BB, "USE_ACCEL", accel)
    args = _prep(DECKS[name]())
    _same(BB.select_pairs(*args), _ref_select(*args))


@pytest.mark.parametrize("accel", ACCEL)
@pytest.mark.parametrize("name", sorted(DECKS))
def test_bs2_inside_weight_is_the_deck_wide_search_s(name, accel, monkeypatch):
    monkeypatch.setattr(BB, "USE_ACCEL", accel)
    o_pt, o_seg, seg_l, tangents, seg_h, seg_a, labels, line = _prep(DECKS[name]())
    ref = _ref_inside(o_pt, o_seg, seg_l, tangents, seg_h, seg_a, labels, line)
    if name in ("fold_stepped", "opening"):
        # the weight acts here, so the comparison is not of two arrays of 1
        assert np.min(ref) < 0.5
    got = BB.inside_weight(o_pt, o_seg, seg_l, tangents, seg_h, seg_a, labels, line)
    _same([got], [ref])


def test_the_stepped_run_s_radii_both_enter_the_inside_weight():
    """The fold's stepped leg: nodes near the apex see the run's segments of
    both radii, so the least over them is what each weight is."""
    o_pt, o_seg, seg_l, tangents, seg_h, seg_a, labels, line = _prep(_fold_stepped())
    assert np.unique(seg_a[line == line[-3]]).size == 2
    ref = _ref_inside(o_pt, o_seg, seg_l, tangents, seg_h, seg_a, labels, line)
    got = BB.inside_weight(o_pt, o_seg, seg_l, tangents, seg_h, seg_a, labels, line)
    assert np.array_equal(got, ref)
    assert np.any((ref > 0.0) & (ref < 1.0))


def test_the_mixed_deck_s_candidates_grow_linearly():
    """The issue's shape: at the deck-wide reach the long wire's h/2 made
    every loop source a candidate for every loop observer (quadratic); per
    source, a fourfold mesh takes about fourfold candidates."""

    def count(per):
        o_pt, _o, seg_l, tangents, seg_h, seg_a, _l, _ln = _prep(_mixed(per=per))
        mid = seg_l + 0.5 * seg_h[:, None] * tangents
        return sum(
            i.size for i, _j in B.near_pairs(o_pt, mid, B.search_reach(seg_h, seg_a))
        )

    c1, c4 = count(8), count(32)
    assert c4 < 5 * c1, (c1, c4)


def test_the_reach_bounds_every_weighted_pair():
    """`search_reach`'s bound, measured: no kept pair's observer is farther
    from its source's midpoint than the source's own bound."""
    for make in DECKS.values():
        o_pt, o_seg, seg_l, tangents, seg_h, seg_a, labels, line = _prep(make())
        po, pj = _ref_select(o_pt, o_seg, seg_l, tangents, seg_h, seg_a, labels, line)[
            :2
        ]
        mid = seg_l + 0.5 * seg_h[:, None] * tangents
        d = norm3(o_pt[po] - mid[pj])
        bound = 0.5 * seg_h + (B.REGION_GAP_MAX + 2 * B.REGION_RHO) * seg_a
        assert np.all(d < bound[pj])


# ---------------------------------------------------------------------------
# the labels
# ---------------------------------------------------------------------------


def test_the_coaxial_labels_are_the_sequential_rule_s():
    rng = np.random.default_rng(2508)
    decks = [deck() for deck in DECKS.values()]
    # Segments on a few lines, nudged across the 1e-6 tolerances (direction,
    # radius, offset) in a random order, so first-match order matters.
    base_t = rng.normal(size=(4, 3))
    base_t /= np.linalg.norm(base_t, axis=1)[:, None]
    base_p = rng.normal(size=(4, 3))
    n = 400
    k = rng.integers(0, 4, n)
    s = rng.uniform(-1.0, 1.0, n)
    t = base_t[k] + rng.normal(scale=1.5e-3, size=(n, 3)) * rng.integers(0, 2, (n, 1))
    t /= np.linalg.norm(t, axis=1)[:, None]
    a = 0.01 * (1.0 + rng.choice([0.0, 0.5e-6, 2e-6], n))
    off = (
        rng.normal(size=(n, 3))
        * a[:, None]
        * rng.choice([0.0, 0.5e-6, 2e-6], n)[:, None]
    )
    p0 = base_p[k] + s[:, None] * base_t[k] + off
    decks.append((p0, p0 + 0.02 * t, t, a))
    for seg_l, seg_r, tangents, seg_a in decks:
        got = _ek_axis_groups_coaxial(seg_l, seg_r, tangents, seg_a)
        assert np.array_equal(got, _ref_labels(seg_l, seg_r, tangents, seg_a))
    assert np.unique(got).size > 4


# ---------------------------------------------------------------------------
# the routes' test
# ---------------------------------------------------------------------------


def test_has_pairs_is_selected_s_verdict():
    straight = _deck([_wire((0, 0, -0.1), (0, 0, 0.1), 20, 0.01)])
    for deck in [*(make() for make in DECKS.values()), straight]:
        assert BB.has_pairs(*deck) == (BB._selected(*deck)[0].size > 0)
    assert not BB.has_pairs(*straight)


def _v_array(bent, a=0.006):
    leg, wires = 0.12, []
    th = math.radians(60.0 if bent else 180.0)
    for i in range(2):
        x = 0.6 * i
        p, o = np.array([x, 0.0, -leg]), np.array([x, 0.0, 0.0])
        q = np.array([x + leg * math.sin(th), 0.0, -leg * math.cos(th)])
        wires.append(np.array([p, o, q]))
    return dict(
        wires=wires,
        n_per_edge_per_wire=[[20, 20]] * 2,
        wavelength=1.0,
        wire_radius=a,
        feeds=[(w, 0.06, 1 + 0j) for w in range(2)],
    )


@pytest.mark.parametrize("cls", [ArrayBlockSolver, HMatrixSolver])
@pytest.mark.parametrize("bent", [True, False])
def test_the_routes_warn_on_bent_fat_pairs_only(cls, bent):
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        s = cls(**_v_array(bent), exact_kernel="auto", bend_exact_kernel=True)
    n = sum(issubclass(w.category, B.BendExactKernelDeclined) for w in rec)
    assert n == (1 if bent else 0)
    assert s.bend_exact_kernel_declined is not None
