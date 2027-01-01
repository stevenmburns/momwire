"""momwire#2407 steps 2 and 3a: every route gives the dense broken answer of
`feed_break`, by carrying the broken basis or by handing the deck to a route
that does.

`feed_break` (an opt-in feature of the B-spline family, `momwire._features`)
halves a fed segment centre and raises the break knot to multiplicity d. The
promotion path (momwire#2407) asks every route to give the dense broken
answer before the feature can be turned on by default; the flag-off cases
here pass `feed_break=False`, so they hold whatever its default. What this
file holds,
route by route, each with the flag off unchanged:

* the dense basis itself: a knot feed and a halved segment's new knot can
  carry the same solved knot index, so the basis cache keys the halved
  segments too (the two used to alias, order-dependent);
* the array-block route carries the break natively (each element's self
  block is keyed by its own solved segments and bases); its module operator
  cache now keys the break, so a flag-on solve is never served the flag-off
  operator or another feed set's. A partly fed array breaks its unfed
  elements alike (`_congruent_elements`), so it keeps one element shape and
  the lattice FFT; an element broken unalike (a port of its own beside the
  site) is a shape of its own, and the FFT steps aside to the per-pair
  blocks, as for any two shapes;
* the H-matrix route carries it: it fills the same basis;
* the rotational-symmetry sector route carries it where every break's image
  under the deck's symmetry is a break (a feed on the mast, a load repeated
  on every radial, either way round), since each reading fills the broken
  basis as built and pairs each wire's bases with its image's in order, the
  exact ring kernel included where `exact_kernel` gives it to the dense
  solve (the restricted rows take the correction). A
  break whose images are not breaks (a lone loaded or fed radial under the
  split, a lone loaded head wire under a mirror group) is broken alike on
  every image, with no source there, on every solve (the images are read
  off the geometry, `_congruent_elements.image_sites`), and carried. It
  steps aside to the dense solve, with a `RotationalSymmetryDeclined` note
  and the keyword included, where an image cannot take the break (a port
  of its own beside the site: then no image is broken), and where a break
  the symmetric idealisation moves off its knot or centre. A deck or a
  solver the keyword refuses is still refused.

Tolerances. The iterative routes answer to their own tolerance, not to
rounding: GMRES stops at `solve_tol` (1e-6 here, the class default) and the
far blocks are ACA factorisations at `aca_tol` (1e-6), so their Y lands on
the dense Y to ~1e-6 relative with the flag off as with it on (measured
4e-8 to 1e-6 on these decks; `ARRAY_BLOCK_VS_DENSE`, 1e-5, is the class
docstring's "~1e-5"). The sector route is exact algebra on the same fill, so
it lands on the dense Y to rounding, flag on as flag off (`SECTOR_VS_DENSE`).
Its step aside IS the dense solve, so that is compared bit for bit.

The decks are invented.
"""

import math
import warnings

import numpy as np
import pytest

import momwire.array_block as array_block
import momwire.bspline as bspline
from momwire import ArrayBlockSolver, BSplineSolver, HMatrixSolver
from momwire._rotational_symmetry import (
    RotationalSymmetryDeclined,
    RotationalSymmetryRefused,
)

WL = 299.792458 / 14.0
A = 5e-4
# The iterative routes' agreement with the dense fill (module docstring).
ARRAY_BLOCK_VS_DENSE = 1e-5
# The sector route's against the dense fill, max |dY| / max |Y|: measured
# 1.5e-13 to 7.1e-13 flag off and 8.6e-14 to 4.2e-13 flag on on these decks
# (Rocketlake, avx2), so one bar holds both.
SECTOR_VS_DENSE = 1e-11


@pytest.fixture(autouse=True)
def _no_env(monkeypatch):
    monkeypatch.delenv("MOMWIRE_X_FEED_BREAK", raising=False)
    monkeypatch.delenv("MOMWIRE_X_ROTATIONAL_SYMMETRY", raising=False)
    monkeypatch.delenv("MOMWIRE_X_PARTIAL_ROTATIONAL_SYMMETRY", raising=False)


def _y(s):
    return np.asarray(s.compute_y_matrix())


def _rel(y, ref):
    return float(np.max(np.abs(y - ref)) / np.max(np.abs(ref)))


# -- the dense basis cache ---------------------------------------------------


def _dipole(arc, nseg=10, **kw):
    return BSplineSolver(
        wires=[np.array([(0.0, -5.0, 10.0), (0.0, 5.0, 10.0)])],
        n_per_edge_per_wire=[[nseg]],
        feeds=[(0, arc, 1.0 + 0j)],
        wavelength=WL,
        wire_radius=A,
        **kw,
    )


@pytest.mark.parametrize("first", ["knot", "centre"])
def test_a_knot_feed_and_a_halved_segment_do_not_share_a_basis(first):
    """10 segments of 1 m: a feed at 5 m sits on knot 5; one at 4.5 m halves
    segment 4, whose new knot is also index 5 on the solved mesh. Each must
    solve on its own basis whichever ran first."""
    arcs = {"knot": 5.0, "centre": 4.5}
    fresh = {}
    for name, arc in arcs.items():
        bspline._BASIS_POLY_CACHE.clear()
        fresh[name] = _y(_dipole(arc, feed_break=True))
    bspline._BASIS_POLY_CACHE.clear()
    second = "centre" if first == "knot" else "knot"
    _y(_dipole(arcs[first], feed_break=True))
    assert np.array_equal(_y(_dipole(arcs[second], feed_break=True)), fresh[second])


# -- the array-block and H-matrix routes -------------------------------------


def _array(fed_every, n_elem=4, nseg=21, **kw):
    """A line of half-wave dipoles 5 m apart, every `fed_every`-th fed at its
    centre segment's centre (an odd count, so the break halves it)."""
    wires = [
        np.array([(i * 5.0, -5.0, 10.0), (i * 5.0, 5.0, 10.0)]) for i in range(n_elem)
    ]
    return dict(
        wires=wires,
        n_per_edge_per_wire=[[nseg]] * n_elem,
        feeds=[(i, 5.0, 1.0 + 0j) for i in range(0, n_elem, fed_every)],
        wavelength=WL,
        wire_radius=A,
        **kw,
    )


@pytest.mark.parametrize(
    ("fed_every", "n_elem", "operator"),
    [(1, 4, "ArrayBlock"), (2, 4, "ArrayBlock"), (1, 16, "LatticeArrayBlock")],
)
def test_the_array_block_route_carries_the_break(fed_every, n_elem, operator):
    """Flag-off operator first: the case the unkeyed cache served stale."""
    kw = _array(fed_every, n_elem)
    _y(ArrayBlockSolver(**kw))
    dense = _y(BSplineSolver(feed_break=True, **kw))
    s = ArrayBlockSolver(feed_break=True, **kw)
    assert _rel(_y(s), dense) <= ARRAY_BLOCK_VS_DENSE
    assert s.solver_diag()["operator"] == operator


def test_a_partly_fed_array_breaks_every_element_alike_and_keeps_the_lattice():
    """momwire#2407 PR 3: every third element fed, and every element broken
    at its centre segment's centre alike, so the array keeps ONE shape and
    the lattice FFT engages (read off the operator's own stats). Before, the
    fed elements were a second shape and the FFT stepped aside."""
    s = ArrayBlockSolver(feed_break=True, **_array(3, 16))
    dense = BSplineSolver(feed_break=True, **_array(3, 16))
    assert _rel(_y(s), _y(dense)) <= ARRAY_BLOCK_VS_DENSE
    diag = s.solver_diag()
    assert diag["operator"] == "LatticeArrayBlock"
    assert diag["lattice_fft"] is True and s._hmatrix.stats()["lattice_fft"]
    assert diag["n_shapes"] == 1 and diag["reason"] is None
    # all 16 elements broken: two more bases each than the flag-off basis
    off = BSplineSolver(feed_break=False, **_array(3, 16))
    n_on = dense._build_basis_polynomials(dense._build_geometry())[0].shape[0]
    n_off = off._build_basis_polynomials(off._build_geometry())[0].shape[0]
    assert n_on - n_off == 2 * 16
    assert ArrayBlockSolver(
        feed_break=True, require_lattice_fft=True, **_array(3, 16)
    ).compute_y_matrix().shape == (6, 6)


def _unalike():
    """`_array(3, 16)` with a 0 V port on element 4 a third of a segment off
    its centre, on no knot and no centre: that port is declined
    (`FeedBreakDeclined`) and no sibling break is placed on its wire."""
    kw = _array(3, 16)
    kw["feeds"] = kw["feeds"] + [(4, 5.0 + 10.0 / 21 / 3, 0j)]
    return kw


def test_a_port_beside_a_sibling_break_keeps_the_lattice():
    """A 0 V port on element 4 one segment past its centre: it is broken
    there, so is the centre beside it, and every element takes both sites
    alike, the fed ones beside their feeds too. One shape, the lattice FFT,
    four more bases an element. Until momwire#2407's neighbour fix the two
    breaks excluded each other and the array had three shapes."""
    kw = _array(3, 16)
    kw["feeds"] = kw["feeds"] + [(4, 5.0 + 10.0 / 21, 0j)]
    s = ArrayBlockSolver(feed_break=True, require_lattice_fft=True, **kw)
    dense = BSplineSolver(feed_break=True, **kw)
    assert _rel(_y(s), _y(dense)) <= ARRAY_BLOCK_VS_DENSE
    assert s.solver_diag()["operator"] == "LatticeArrayBlock"
    sites = dense._feed_break_sites(dense._build_geometry())
    assert len(sites) == 16 and len(set(sites.values())) == 1
    # the array is its own mirror image too, so segments 9, 10 and 11
    assert {len(v) for v in sites.values()} == {3}


@pytest.mark.filterwarnings("ignore::momwire.bspline.FeedBreakDeclined")
def test_an_element_broken_unalike_is_a_shape_of_its_own():
    s = ArrayBlockSolver(feed_break=True, **_unalike())
    dense = _y(BSplineSolver(feed_break=True, **_unalike()))
    assert _rel(_y(s), dense) <= ARRAY_BLOCK_VS_DENSE
    diag = s.solver_diag()
    assert diag["operator"] == "ArrayBlock"
    assert diag["reason"] == "2 distinct element shapes; the FFT path needs 1"


@pytest.mark.filterwarnings("ignore::momwire.bspline.FeedBreakDeclined")
def test_require_lattice_fft_names_the_break_that_split_the_shapes():
    """`require_lattice_fft=True` is an assertion, so an array broken unalike
    is still refused, and the sentence names `feed_break` as the cause."""
    s = ArrayBlockSolver(feed_break=True, require_lattice_fft=True, **_unalike())
    with pytest.raises(
        array_block.LatticeFFTUnavailable, match="2 distinct element shapes"
    ) as exc:
        s.compute_y_matrix()
    assert "the same site on every identical element" in str(exc.value)


def test_the_array_block_route_off_is_unchanged_after_a_flag_on_solve():
    kw = _array(2, 4)
    array_block._ARRAY_OP_CACHE.clear()
    off_fresh = _y(ArrayBlockSolver(feed_break=False, **kw))
    _y(ArrayBlockSolver(feed_break=True, **kw))
    assert np.array_equal(_y(ArrayBlockSolver(feed_break=False, **kw)), off_fresh)


@pytest.mark.parametrize("feed_break", [False, True])
def test_the_h_matrix_route_carries_the_break(feed_break):
    kw = _array(3, 16, nseg=41)
    dense = _y(BSplineSolver(feed_break=feed_break, **kw))
    s = HMatrixSolver(feed_break=feed_break, **kw)
    assert _rel(_y(s), dense) <= ARRAY_BLOCK_VS_DENSE
    # the accelerated route ran (far blocks exist), not a dense fallback
    assert s._hmatrix is not None and len(s._hmatrix.far) > 0


# -- the rotational-symmetry sector route -------------------------------------


def _screen(
    n_rad=4, mast=10.0, nmast=11, fseg=2, loads=False, back=False, a=1e-3, **kw
):
    """A vertical over `n_rad` elevated radials in free space, fed at the
    centre of the vertical's segment `fseg`. `loads`: a 0 V port (a lumped
    load's spelling) at the centre of every radial's segment 2 from the hub.
    `back`: every other radial drawn from its tip to the hub. `a`: the
    radius of every wire."""
    wires = [np.array([(0.0, 0.0, 3.0), (0.0, 0.0, 3.0 + mast)])]
    for i in range(n_rad):
        p = 2 * math.pi * i / n_rad
        r = np.array([(0.0, 0.0, 3.0), (10 * math.cos(p), 10 * math.sin(p), 3.0)])
        wires.append(r[::-1].copy() if back and i % 2 else r)
    feeds = [(0, (fseg + 0.5) * mast / nmast, 1 + 0j)]
    if loads:
        feeds += [
            (1 + i, (4.5 if back and i % 2 else 2.5) * 10.0 / 7, 0j)
            for i in range(n_rad)
        ]
    ends = [(0, "start")] + [
        (1 + i, "end" if back and i % 2 else "start") for i in range(n_rad)
    ]
    return dict(
        wires=wires,
        n_per_edge_per_wire=[[nmast]] + [[7]] * n_rad,
        wire_radius=a,
        wavelength=40.0,
        degree=2,
        feeds=feeds,
        junctions=[tuple(ends)],
        **kw,
    )


def _lone(seg=3, v=0j, every=False, own=None, **kw):
    """`_screen` at eight radials with a port of `v` volts (0 V: a load) at
    the centre of radial 0's segment `seg` alone. The harmonic route
    refuses it (condition 4); the split serves it, the fed radial inside R.
    `every`: a 0 V port at the corresponding site of every other radial
    too, the dense spelling of each image broken (radial 0's port keeps
    its index, 1). `own`: a 0 V port of radial 1's own at its segment
    `own`'s centre."""
    d = _screen(n_rad=8, **kw)
    back = kw.get("back", False)

    def at(i):
        return ((6 - seg if back and i % 2 else seg) + 0.5) * 10.0 / 7

    d["feeds"] = d["feeds"] + [(1, at(0), v)]
    if every:
        d["feeds"] += [(1 + i, at(i), 0j) for i in range(1, 8)]
    if own is not None:
        d["feeds"] += [(2, (own + 0.5) * 10.0 / 7, 0j)]
    return d


def _tee(loaded=(), **kw):
    """A T-top vertical over four radials: two head wires from the mast top
    along +x and -x, a 0 V port at the centre of each `loaded` head wire's
    segment 2. Its group is C2v, and the mirror reading is the cheapest."""
    wires = [
        np.array([(0.0, 0.0, 3.0), (0.0, 0.0, 13.0)]),
        np.array([(0.0, 0.0, 13.0), (5.0, 0.0, 13.0)]),
        np.array([(0.0, 0.0, 13.0), (-5.0, 0.0, 13.0)]),
    ]
    for i in range(4):
        p = 2 * math.pi * (i + 0.5) / 4
        wires.append(
            np.array([(0.0, 0.0, 3.0), (10 * math.cos(p), 10 * math.sin(p), 3.0)])
        )
    return dict(
        wires=wires,
        n_per_edge_per_wire=[[11], [5], [5]] + [[7]] * 4,
        wire_radius=1e-3,
        wavelength=40.0,
        degree=2,
        feeds=[(0, 2.5 * 10.0 / 11, 1 + 0j)] + [(w, 2.5, 0j) for w in loaded],
        junctions=[
            ((0, "start"), *((w, "start") for w in range(3, 7))),
            ((0, "end"), (1, "start"), (2, "start")),
        ],
        **kw,
    )


def _jittered(**kw):
    """`_screen` at eight radials whose tips miss the exact 8-fold positions
    by up to 2e-6 m (2e-7 of the deck), so the route solves its symmetric
    idealisation, with a 0 V port at each radial's own segment-3 centre: the
    arclength a deck front end hands over for a tag and segment."""
    rng = np.random.default_rng(7)
    jit = rng.uniform(-1, 1, size=(8, 2)) * 2e-6
    d = _screen(n_rad=8, **kw)
    for i in range(8):
        tip = d["wires"][1 + i][1]
        tip[0] += jit[i, 0]
        tip[1] += jit[i, 1]
        length = float(np.linalg.norm(tip - d["wires"][1 + i][0]))
        d["feeds"].append((1 + i, 3.5 * length / 7, 0j))
    return d


def _built(kw, **more):
    """The solver, with the sector notes the route raises on a served deck
    let through and any decline turned into an error."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", RotationalSymmetryDeclined)
        return BSplineSolver(**kw, **more)


CARRIED = {
    "mast": {},
    "every radial loaded": {"loads": True},
    "loaded, half drawn backwards": {"loads": True, "back": True},
    "eight radials loaded": {"n_rad": 8, "loads": True},
}


@pytest.mark.parametrize("ek", [False, "auto"])
@pytest.mark.parametrize("kw", ["rotational_symmetry", "partial_rotational_symmetry"])
@pytest.mark.parametrize("deck", list(CARRIED))
def test_the_sector_route_carries_a_break_that_maps_onto_itself(deck, kw, ek):
    """Served flag off and flag on, each at the dense answer of its own
    basis to rounding: the bar is the flag-off route's. Under
    exact_kernel="auto" too: every break here is between segments over
    `EXACT_KERNEL_AUTO_BREAK_H_OVER_A` radii (the mast's halves at 455, a
    radial's at 714), which the estimate does not ask, so "auto" is False
    on the dense solve as on the route and nothing steps aside
    (momwire#2407)."""
    for fb in (False, True):
        s = _built(
            _screen(feed_break=fb, exact_kernel=ek, **CARRIED[deck]), **{kw: True}
        )
        assert s._rotational_map is not None
        assert s.rotational_symmetry_declined is None
        dense = BSplineSolver(
            **_screen(feed_break=fb, exact_kernel=ek, **CARRIED[deck])
        )
        assert dense.exact_kernel is False
        assert _rel(_y(s), _y(dense)) <= SECTOR_VS_DENSE


def test_the_sector_route_does_not_drop_the_break():
    """A half-wave vertical fed one segment off its base is fed near a
    current minimum, where the break moves Y by 12 %. The route must land
    on the dense broken answer and NOT on the unbroken one, so a route that
    built its fill on the flag-off basis fails here by four orders."""
    kw = dict(mast=20.0, nmast=21, fseg=1)
    s = _built(_screen(feed_break=True, **kw), rotational_symmetry=True)
    assert s._rotational_map is not None
    on = _y(BSplineSolver(**_screen(feed_break=True, **kw)))
    off = _y(BSplineSolver(**_screen(feed_break=False, **kw)))
    move = _rel(on, off)
    assert move > 0.1  # measured 0.118
    assert _rel(_y(s), on) <= SECTOR_VS_DENSE
    assert _rel(_y(s), off) > 0.5 * move


def test_the_sector_variable_carries_the_break(monkeypatch):
    monkeypatch.setenv("MOMWIRE_X_ROTATIONAL_SYMMETRY", "1")
    s = _built(_screen(feed_break=True))
    assert s._rotational_map is not None
    assert _rel(_y(s), _y(BSplineSolver(**_screen(feed_break=True)))) <= (
        SECTOR_VS_DENSE
    )


# -- a break whose images are not breaks: broken alike on every image ------

# (deck, its keywords, the same deck with a 0 V port at every image's site,
# the reading expected, the images' (wire, u))
IMAGES = {
    # the split, R holding the loaded radial and its seven unloaded images
    "a lone loaded radial": (
        _lone,
        {},
        {"every": True},
        "split",
        [(w, 7) for w in range(2, 9)],
    ),
    "a lone fed radial": (
        _lone,
        {"v": 1 + 0j},
        {"every": True},
        "split",
        [(w, 7) for w in range(2, 9)],
    ),
    # every other radial drawn tip to hub reads the site as 2 n - u
    "a lone loaded radial, half drawn backwards": (
        _lone,
        {"seg": 2, "back": True},
        {"every": True},
        "split",
        [(w, 9 if w % 2 == 0 else 5) for w in range(2, 9)],
    ),
    # C2v: the mirror x -> -x carries head wire 1 onto unloaded head wire 2
    "a lone loaded head wire": (
        _tee,
        {"loaded": (1,)},
        {"loaded": (1, 2)},
        "mirror",
        [(2, 5)],
    ),
}


def _reading(smap):
    if smap.split is not None:
        return "split"
    return "harmonic" if smap.group is None else "mirror"


@pytest.mark.parametrize("deck", list(IMAGES))
def test_every_image_of_a_lone_break_is_broken_alike(deck):
    """momwire#2407 (Steve, 12-23: "Shouldnt we make full reuse and
    rotational symmetry work with feed_break"): a break whose images under
    the deck's symmetry are not breaks is broken alike on every image, with
    no source there, on every solve (`_congruent_elements.image_sites`), so
    the route is taken and lands on the plain dense solve to its own bar.
    The images are read off the geometry, not off the reading the route
    takes, so the dense solve and every reading break the same sites. A
    0 V port at every image site breaks the basis there too, so the deck
    spelled that way is the same Y. Against the one site broken (main's
    dense answer), the extra unknowns move Y by 7.1e-7 (a radial's segment
    3), 1.8e-5 (its segment 2, nearer the hub) and 8.5e-7 (the head wire):
    Steve's "only adds one unknown", under the 9e-3 of mesh error an
    eight-radial screen carries at this mesh (scratch/2407-rotated-siblings)."""
    make, kw, every_kw, reading, images = IMAGES[deck]
    s = _built(make(feed_break=True, **kw), partial_rotational_symmetry=True)
    assert s._rotational_map is not None
    assert _reading(s._rotational_map) == reading
    assert s.rotational_symmetry_declined is None
    dense = BSplineSolver(**make(feed_break=True, **kw))
    for solver in (s, dense):
        assert sorted((w, u) for w, u, _s in solver._feed_break_siblings) == images
    y = _y(s)
    assert _rel(y, _y(dense)) <= SECTOR_VS_DENSE
    n = y.shape[0]
    every = _y(BSplineSolver(**make(feed_break=True, **{**kw, **every_kw})))
    assert _rel(_y(dense), every[:n, :n]) <= SECTOR_VS_DENSE


def test_the_images_are_flag_on_only():
    """With the flag off nothing is broken, on the route or off it, and the
    route is the flag-off route."""
    served = _built(_lone(feed_break=False), partial_rotational_symmetry=True)
    flag_off = BSplineSolver(**_lone(feed_break=False))
    assert served._feed_break_siblings == () == flag_off._feed_break_siblings
    assert _rel(_y(served), _y(flag_off)) <= SECTOR_VS_DENSE


@pytest.mark.filterwarnings("ignore::momwire.bspline.FeedBreakDeclined")
def test_an_image_that_cannot_take_its_break_leaves_every_image_unbroken():
    """Radial 1's own port on no knot and no centre: its wire takes no break,
    so no image is broken: the dense solve breaks the other ports alone."""
    s = BSplineSolver(**_lone(feed_break=True, own=2.3))
    assert s._feed_break_siblings == ()


def test_an_image_beside_a_port_of_its_own_is_broken_and_the_route_serves():
    """Radial 1's own port one segment from its image site: both are broken,
    on every radial alike, so the sector route carries the deck. Until
    momwire#2407's neighbour fix no image was broken and it stepped aside."""
    dense = BSplineSolver(**_lone(feed_break=True, own=2))
    sites = dense._feed_break_sites(dense._build_geometry())
    assert {sites[w] for w in range(1, 9)} == {(3, 5)}
    s = _built(_lone(feed_break=True, own=2), partial_rotational_symmetry=True)
    assert s._rotational_map is not None
    assert _rel(_y(s), _y(dense)) <= SECTOR_VS_DENSE


STEPS_ASIDE = {
    # radial 1's own port on no knot and no centre: that port is declined
    # and its wire takes no break, so the images cannot all be broken
    "an image on a wire fed off any site": (_lone, {"own": 2.3}, "not broken alike"),
    # each radial's own centre, 1e-7 m from the idealised radial's
    "a break the idealisation moves": (_jittered, {}, "idealisation moves"),
}


@pytest.mark.filterwarnings("ignore::momwire.bspline.FeedBreakDeclined")
@pytest.mark.parametrize("deck", list(STEPS_ASIDE))
def test_the_sector_route_steps_aside_where_the_break_does_not_map(deck):
    """Served flag off; flag on, solved densely, bit for bit, with the note.
    Carrying any of these would pair a broken wire's bases with an unbroken
    image's: the lone radial's sectors then differ in size, and the
    idealised deck's do not and solve 1.5e-3 off the dense answer."""
    make, kw, why = STEPS_ASIDE[deck]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the idealisation's note
        served = BSplineSolver(
            **make(feed_break=False, **kw), partial_rotational_symmetry=True
        )
    assert served._rotational_map is not None
    with pytest.warns(RotationalSymmetryDeclined, match=why) as rec:
        s = BSplineSolver(
            **make(feed_break=True, **kw), partial_rotational_symmetry=True
        )
    notes = [str(r.message) for r in rec if r.category is RotationalSymmetryDeclined]
    assert "partial_rotational_symmetry=True: solved densely" in notes[0]
    assert s._rotational_map is None
    assert "feed_break" in s.rotational_symmetry_declined
    dense = BSplineSolver(**make(feed_break=True, **kw))
    assert np.array_equal(_y(s), _y(dense))


@pytest.mark.parametrize("ek", ["auto", True])
@pytest.mark.parametrize("kw", ["rotational_symmetry", "partial_rotational_symmetry"])
def test_the_sector_route_carries_a_break_that_engages_the_exact_kernel(kw, ek):
    """exact_kernel="auto" asks each break's segments under 20 radii
    (momwire#2418, momwire#2407), so on the reduced kernel such a break
    engages the exact ring kernel on the dense solve. The route's
    restricted rows take the kernel too (momwire#2407,
    `_add_exact_kernel_correction`'s `restrict`), so it carries the break:
    no step aside, the kernel on, and the dense answer to rounding. Flag
    off, nothing engages "auto" on either. The wires here are 30 mm, so the
    mast's halves are 15 radii long."""
    fat = dict(exact_kernel=ek, a=0.03)
    dense = BSplineSolver(**_screen(feed_break=True, **fat))
    assert dense.exact_kernel is True  # the break's halves engaged it
    s = _built(_screen(feed_break=True, **fat), **{kw: True})
    assert s._rotational_map is not None
    assert s.rotational_symmetry_declined is None
    assert s.exact_kernel is True
    assert _rel(_y(s), _y(dense)) <= SECTOR_VS_DENSE
    if ek == "auto":
        off = _built(_screen(feed_break=False, **fat), **{kw: True})
        assert off._rotational_map is not None and off.exact_kernel is False
        assert BSplineSolver(**_screen(feed_break=False, **fat)).exact_kernel is False


@pytest.mark.parametrize("bend", [False, True])
def test_a_lone_break_that_engages_the_exact_kernel_keeps_the_route(bend):
    """The lone loaded radial on 30 mm wires: its images are broken, and
    the breaks engage the exact kernel, which the route's restricted rows
    take (momwire#2490), so the route serves it at the dense answer. With
    `bend_exact_kernel` on too: its correction is reciprocal
    (momwire#2503), so the block the split reads by transpose is the
    filled one to rounding (`transpose_spread`)."""
    fat = dict(exact_kernel="auto", a=0.03, bend_exact_kernel=bend)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RotationalSymmetryDeclined)
        s = BSplineSolver(
            **_lone(feed_break=True, **fat), partial_rotational_symmetry=True
        )
    assert s._rotational_map is not None and s.exact_kernel is True
    assert len(s._feed_break_siblings) == 7
    dense = BSplineSolver(**_lone(feed_break=True, **fat))
    assert dense.exact_kernel is True
    assert _rel(_y(s), _y(dense)) <= SECTOR_VS_DENSE
    assert (s.bend_exact_kernel_pairs > 0) is bend
    assert s.rotational_symmetry_stats["transpose_spread"] <= 1e-12


def test_the_split_carries_a_lone_break_outside_r(monkeypatch):
    """The lone loaded head wire read by the split alone: the head is in T,
    which the rotation never moves, so its breaks (its own and its mirror
    image's, `image_sites`) are carried there, as the mirror group carries
    them when every reading is offered."""
    import momwire._rotational_symmetry as RS

    monkeypatch.setattr(RS, "READINGS", ("split",))
    s = _built(_tee(loaded=(1,), feed_break=True), partial_rotational_symmetry=True)
    assert s._rotational_map.split is not None
    dense = BSplineSolver(**_tee(loaded=(1,), feed_break=True))
    assert _rel(_y(s), _y(dense)) <= SECTOR_VS_DENSE


def test_the_sector_keyword_off_still_takes_the_route():
    with warnings.catch_warnings():
        warnings.simplefilter("error", RotationalSymmetryDeclined)
        s = BSplineSolver(**_screen(feed_break=False, rotational_symmetry=True))
    assert s._rotational_map is not None
    assert s.rotational_symmetry_declined is None


def test_what_the_keyword_refuses_is_still_refused():
    """The step aside is for a route that would serve; a solver with no
    sector solve, and a deck the reading refuses, are refused before it is
    asked."""
    with pytest.raises(RotationalSymmetryRefused, match="no sector solve"):
        HMatrixSolver(**_screen(feed_break=True, rotational_symmetry=True))
    with pytest.raises(RotationalSymmetryRefused, match="a load"):
        BSplineSolver(**_lone(feed_break=True, rotational_symmetry=True))


# -- port_sites ----------------------------------------------------------------


def _fed(extra=(), nseg=21, **kw):
    """A 10 m dipole of 21 segments fed at its centre segment's centre."""
    return BSplineSolver(
        wires=[np.array([(0.0, -5.0, 10.0), (0.0, 5.0, 10.0)])],
        n_per_edge_per_wire=[[nseg]],
        feeds=[(0, 5.0, 1.0 + 0j), *((0, x, 1.0 + 0j) for x in extra)],
        wavelength=WL,
        wire_radius=A,
        **kw,
    )


# Off every knot and segment centre of the 21-segment wire, and more than a
# segment from the feed, so a fresh solve with a feed there breaks only at
# the configured feed, as the sites do.
OFF_SITE = (1.37, 8.123)
# Knot 4: a fresh solve with a feed there breaks it too; the sites cannot.
ON_KNOT = 4 * 10.0 / 21


@pytest.mark.parametrize("feed_break", [False, True])
def test_port_sites_is_the_dense_solve_with_a_feed_added(feed_break):
    """`y([x])` against `compute_y_matrix()` of the same solver with a point
    feed added at x, to rounding (the house bar for this identity,
    `tests/test_port_sites_1915.py`, 1e-10), on and off."""
    s = _fed(feed_break=feed_break)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", bspline.FeedBreakDeclined)
        sites = s.port_sites(0)
    y_feed = np.asarray(sites.y([5.0]))
    assert abs(y_feed[1, 1] - _y(s)[0, 0]) <= 1e-12 * abs(_y(s)[0, 0])
    for x in OFF_SITE:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", bspline.FeedBreakDeclined)
            fresh = _y(_fed((x,), feed_break=feed_break))
        assert _rel(np.asarray(sites.y([x])), fresh) <= 1e-10


def test_port_sites_moving_port_carries_no_break_of_its_own():
    """On a knot the dense solve would break at x as well, and the sites do
    not: they differ there by the break's own size (5.9e-3 here), and on the
    flag-off basis they agree."""
    on = _fed(feed_break=True)
    with pytest.warns(bspline.FeedBreakDeclined, match="no break of its own"):
        sites = on.port_sites(0)
    fresh = _y(_fed((ON_KNOT,), feed_break=True))
    assert _rel(np.asarray(sites.y([ON_KNOT])), fresh) > 1e-3
    off = _fed(feed_break=False).port_sites(0)
    off_fresh = _y(_fed((ON_KNOT,), feed_break=False))
    assert _rel(np.asarray(off.y([ON_KNOT])), off_fresh) <= 1e-10


@pytest.mark.parametrize("feed_break", [False, None])
def test_port_sites_off_and_by_default_is_silent(recwarn, feed_break):
    # only an explicit ask says the moving port carries no break of its own
    _fed(feed_break=feed_break).port_sites(0)
    assert not [w for w in recwarn if issubclass(w.category, bspline.FeedBreakDeclined)]


# -- a malformed mesh ------------------------------------------------------------


@pytest.mark.parametrize("npe", [[[0]], [[5.0]]])
def test_a_malformed_mesh_is_refused_in_the_flag_off_words(npe):
    kw = dict(
        wires=[np.array([(0.0, -5.0, 10.0), (0.0, 5.0, 10.0)])],
        n_per_edge_per_wire=npe,
        feeds=[(0, None, 1.0 + 0j)],
        wavelength=WL,
        wire_radius=A,
    )
    with pytest.raises(Exception) as off:
        BSplineSolver(**kw)
    with pytest.raises(type(off.value), match=None) as on:
        BSplineSolver(feed_break=True, **kw)
    assert str(on.value) == str(off.value)
