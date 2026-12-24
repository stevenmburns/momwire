"""The rotational-symmetry rule for the sector (block-circulant) solve route,
and its refusals (momwire#1029 phase 1).

A radial screen is N copies of one sector about a vertical axis, so its Z is
block-circulant in the sector index and one sector's rows carry the whole
operator (`scratch/1029-block-circulant/PLAN.md` §1 registers the rule and
measures the premise). This module decides whether a deck IS that shape, and
says why not when it is not. It never fills, solves or touches a basis: every
condition here is a geometry, material or drive fact frozen at construction,
which is what lets the route refuse before a solve rather than after one.

WHAT THE GROUPING MEANS, because the refusals only read right once it is
fixed. The wires split in two:

* the **axial group** — wires the rotation leaves alone. Seeded by every wire
  whose vertices share one vertical line. When every such wire shares ONE
  line, it is the axis.
* the **sectors** — everything else, in orbits of size N under rotation by
  2*pi/N about the axis.

A deck whose vertical wires stand on several lines (momwire#1897: a whip on
the axis inside a cage of off-axis verticals) is read the same way with ONE
of those lines as the axis: its wires are the axial group, and every other
vertical wire is an ordinary sector wire that must find its orbit like any
radial. The lines are tried nearest the deck's vertex centroid first, which
is where any rotation axis of a finite structure has to pass. "Exactly one
axis" then means what it always meant: the axis-invariant wires share one
vertical line, and everything else lies in an orbit of size N.

That reading is tried FIRST and, when what is left of the deck is a screen,
it is the answer. Only when it is not does the axial group GROW across
junctions with exactly two members — a degree-2 junction is one conductor
continuing rather than a place sectors attach — and the grown group is then
held to condition 1. The growth exists to make condition 1 measurable: a
tilted mast is still the mast, so it joins the group and fails the group's
own rule, instead of reading as a spare sector and failing somebody else's.
Ordering it as a fallback is what keeps a one-radial deck — whose hub is
degree 2 — refused for having fewer than two sectors rather than for a
horizontal "axial" wire.

The sector LABELLING is free, and the route depends on that. Any transversal
of the orbits is a fundamental domain: Lambda_0 sums a row over a source
dof's whole orbit, so which member is called "sector 0" cannot change it.
What is not free is the POSITION of a dof inside its sector, which is what
pairs a row with its N images.

Order of the checks is `PLAN-phase1.md` §3's order — axis, sectors,
discretisation and material, ports, loads, ground — and the refusal names the
FIRST condition that fails.
"""

from __future__ import annotations

import hashlib
import math
import pickle
import warnings
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from typing import NamedTuple

import numpy as np
from threadpoolctl import threadpool_limits
from ._identity_memo import frozen_tuple
from ._vec3 import norm3
from . import _fill_report, _kcl_nullspace, _lapack, _wire_spec
from ._near_interface import _table_threads

# The bar a deck is READ at (§3.1): 1e-6 of its largest extent (Steve,
# 2026-12-01, momwire 0.100.1). A deck typed by hand at seven significant
# digits -- 32 radials at 11.25 deg, a metre across -- misses its own rotated
# copies by 2e-8 to 8e-7 m, which 1e-9 declined; a generated deck misses by
# 3.9e-16 m (4 radials) to 6.4e-15 m (48) on 6.33 m arms (the structure probe).
TOL_REL = 1e-6

# The bar the route was registered at, kept as the line between two answers.
# A deck that reads as N sectors at EXACT_REL is solved AS GIVEN, through the
# deck's own coordinates, exactly as before 0.100.1 (the same map, the same
# bits). One that needs the looser TOL_REL is solved as its symmetric
# idealisation (`_idealised`): sector 0 is the average of the N back-rotated
# copies, the other sectors are its exact rotations and the axial wires sit
# on the axis. That model is what the harmonic algebra assumes; feeding it
# the deck's own copies instead would solve neither the deck nor any
# symmetric structure once the copies miss by more than roundoff.
EXACT_REL = 1e-9

_WAY_OUT = "Drop rotational_symmetry=True to solve this deck densely."

# momwire#1132: the route fills a ROW-COMPACT Z (only the rows the harmonic-0
# block reads). False restores the square `rows=` destination; it exists so the
# gates can hold the two to the bit, not as a user knob.
COMPACT_Z = True

# The grounds that are invariant under rotation about a vertical axis. Any
# ground a solver can name outside this set breaks the route, and a solver
# family that grows a terrain or two-media ground says so by returning a name
# that is not here — see `BSplineSolver._rotational_ground_kind`.
AXISYMMETRIC_GROUNDS = ("free", "pec", "refl-coef", "sommerfeld")


class RotationalSymmetryRefused(NotImplementedError):
    """Raised by `rotational_symmetry=True` when a deck is not N copies of one
    sector about a vertical axis. The message names the first failing
    condition of `PLAN-phase1.md` §3 and the way out."""


class RotationalSymmetryIdealised(UserWarning):
    """The sector route served a deck whose rotated copies miss each other by
    more than `EXACT_REL` of its extent (inside `TOL_REL`), so it solved the
    deck's exactly symmetric idealisation. The message names the largest
    distance a deck vertex moved, and the wire; the same text is kept on the
    solver as `rotational_symmetry_idealised`."""


class RotationalSymmetryDeclined(UserWarning):
    """MOMWIRE_X_ROTATIONAL_SYMMETRY asked for the sector route on a deck or
    a solver it does not serve, so the deck was solved densely. The message
    is the reason, also kept on the solver as `rotational_symmetry_declined`
    and in its fill report's `sector.declined` (momwire#1338). Also raised
    when the keyword asked and the route stepped aside for a basis it cannot
    carry (`resolve`'s `step_aside`, momwire#2407)."""


# The refusal's way out, which a decline does not need: the dense solve has
# already been taken.
_DECLINED_TAIL = " " + _WAY_OUT


def resolve(
    solver,
    kwarg_value,
    bound,
    check,
    extra_refusal=None,
    *,
    step_aside=None,
    partial=None,
    partial_bound=False,
    readings=None,
    slower=None,
):
    """`(on, sector map)` for a constructor's `rotational_symmetry` and
    `partial_rotational_symmetry` (momwire#1338, #2238).

    The keyword is the contract it always was: True takes the route and a
    deck it does not serve is REFUSED (`check` raises
    `RotationalSymmetryRefused`), False is the dense solve. None defers to
    the registry (`bound`, `_features.bind`'s answer, so
    MOMWIRE_X_ROTATIONAL_SYMMETRY): on, the route is TRIED, and a deck it
    does not serve -- or a solver whose own `solve_strategy` axis has no
    "sector" (the H-matrix and array-block subclasses), or `extra_refusal`,
    a sentence the caller computed -- is DECLINED instead: solved densely,
    the reason kept on `solver.rotational_symmetry_declined` and warned as
    :class:`RotationalSymmetryDeclined`. The variable asks for what this
    solver can do here, as `pair_reuse`'s does; only the keyword insists.

    `partial_rotational_symmetry` (`partial`, its keyword; `partial_bound`,
    its registry answer) asks for the same route with every reading of the
    deck offered (`readings`, the family's: the harmonic reading, the mirror
    group, the split), the cheapest taken (`select`). It is kept on the
    solver as `_rotational_readings`, which `sector_map` reads, so it holds
    for this solver's reading alone and never for another's. Its keyword
    True insists as `rotational_symmetry=True` does, whatever that keyword
    says; its variable tries the route unless `rotational_symmetry=False`
    says no. Off, `readings` is None and everything below is the harmonic
    route's, as before the switch existed.

    `slower()` (momwire#2316, momwire#2323) is asked where the variable
    TRIES the route, BEFORE the deck is read: a sentence declines it,
    because the dense fill is the faster one there whatever the reading
    (razor2p's small crossing deck, whose table replay does not shrink with
    the rows, `RazorSolver._sector_route_slower`), and None goes on to the
    reading.
    First, because a declined deck then pays no reading: the readings
    `partial_rotational_symmetry` compares cost up to 0.3 s a construction
    at 64 radials, a tenth of that deck's solve. The keyword is not asked: it
    insists on the route, which is exact either way.

    `step_aside` (momwire#2407) is `f(smap)`, asked of the map `check`
    read: a sentence declines the route whoever asked, the keyword
    included, and the deck is solved densely with the reason kept and
    warned as for the variable; None takes the route. The keyword's
    refusals come first (`check` still raises for a deck or a solver the
    route does not serve), so it only declines a route that would otherwise
    have run. It is for a basis the map cannot carry (`feed_break`'s, broken
    at a port whose images under the map are not broken alike), where the
    dense answer IS the answer and a refusal would only make a caller
    choose between the route and the basis. It is judged on the map because
    the same break is carried by one reading and not by another: a break on
    the axis is its own image under every reading, one on a lone fed radial
    is under none."""
    solver.rotational_symmetry_declined = None
    solver.rotational_symmetry_idealised = None
    on_partial = bool(partial_bound) and readings is not None
    solver._rotational_readings = None
    solver.partial_rotational_symmetry = False
    variable = "MOMWIRE_X_ROTATIONAL_SYMMETRY"
    if on_partial and (partial is True or kwarg_value is not False):
        solver._rotational_readings = tuple(readings)
        solver.partial_rotational_symmetry = True
        if partial is True:
            kwarg_value = True
        variable = "MOMWIRE_X_PARTIAL_ROTATIONAL_SYMMETRY"
        bound = True
    if kwarg_value is not None:
        if not kwarg_value:
            return False, None
        # The deck and the solver are checked first, so what the keyword
        # refuses (an unserved deck, a solver with no sector solve) is still
        # refused; only a route that WOULD serve steps aside.
        smap = check()
        reason = None if step_aside is None else step_aside(smap)
        if reason is None:
            return True, _adopt(solver, smap)
        variable = (
            "partial_rotational_symmetry=True"
            if partial is True
            else "rotational_symmetry=True"
        )
        return _declined(solver, variable, reason)
    if not bound:
        return False, None
    strategies = solver.capabilities.axes.get("solve_strategy", ())
    if "sector" not in strategies:
        reason = (
            f"rotational symmetry: {type(solver).__name__} has no sector solve "
            f"(its solve_strategy is {', '.join(strategies)})."
        )
    elif extra_refusal is not None:
        reason = extra_refusal
    else:
        reason = None if slower is None else slower()
        if reason is None:
            try:
                smap = check()
            except RotationalSymmetryRefused as exc:
                reason = str(exc)
            else:
                reason = None if step_aside is None else step_aside(smap)
                if reason is None:
                    return True, _adopt(solver, smap)
    return _declined(solver, variable, reason)


def unlike_images(smap, sites, n_seg):
    """`(w, image)`, the first wire and its image under `smap` that are not
    marked alike, or None.

    `sites[w]` is a set of positions on wire w's own mesh in half segments
    (2k on knot k, 2s + 1 on segment s's centre), `n_seg[w]` its segment
    count; a wire drawn the other way reads position u as 2 n - u. Every
    reading's unknowns are matched wire by wire and dof by dof in each
    wire's own order (`run_image`), with no check of WHERE a wire's bases
    sit, so a per-wire mark that breaks the basis (`feed_break`'s, momwire
    #2407) is carried exactly when each wire's image carries it at the
    image position:

    * the harmonic route and the split: member c of every sector is marked
      as sector 0's member c is. The axial wires (T, for the split) are
      each their own image under the rotation, or not rotated at all, so
      they may carry anything;
    * a mirror group: every element carries each wire's marks onto its
      image's, which also holds a wire a mirror maps onto itself reversed
      to marks symmetric about its middle."""

    def on(w, back):
        u = sites.get(w, frozenset())
        return frozenset(2 * int(n_seg[w]) - x for x in u) if back else frozenset(u)

    if smap.group is not None:
        g = smap.group
        for perm, flip in zip(g.wire_perm, g.wire_flip):
            for w, img in enumerate(perm):
                if on(w, bool(flip[w])) != on(int(img), False):
                    return w, int(img)
        return None
    rev = smap.reversed
    for c, w0 in enumerate(smap.sectors[0]):
        want = on(w0, False)
        for s in range(1, smap.n_sectors):
            w = smap.sectors[s][c]
            if on(w, bool(rev and rev[s][c])) != want:
                return w0, w
    return None


def _declined(solver, variable, reason):
    """`(False, None)`, with `reason` kept on the solver and warned as
    :class:`RotationalSymmetryDeclined` under `variable`, the name of what
    asked for the route."""
    if reason.endswith(_DECLINED_TAIL):
        reason = reason[: -len(_DECLINED_TAIL)]
    solver.rotational_symmetry_declined = reason
    warnings.warn(
        f"{variable}: solved densely; {reason}",
        RotationalSymmetryDeclined,
        stacklevel=4,
    )
    return False, None


def _adopt(solver, smap):
    """`smap`, with the solver's polylines swapped for the map's symmetric
    idealisation when it carries one, and the swap advised.

    The swap is the whole of how the route solves the idealised model: every
    fill, port site and readout reads `wires_polylines` lazily, after
    construction, and nothing the constructor built from the deck's own
    coordinates moves under it (`_idealised` refuses a model that would
    change a junction or a ground contact)."""
    if smap.symmetric is None:
        return smap
    if getattr(solver, "_cached_geometry", None) is not None:
        raise AssertionError(
            "the sector route's symmetric model arrived after the solver "
            "built its geometry from the deck's own coordinates"
        )
    solver.wires_polylines = list(smap.symmetric)
    dist, w = smap.mismatch
    # A mirror group (momwire#2340) is named by its group, C16v, since its
    # order counts the mirrors as well as the rotations.
    shape = (
        f"{smap.n_sectors}-fold symmetric"
        if smap.group is None
        else f"{smap.group.name}-symmetric"
    )
    text = (
        f"rotational symmetry: solved the deck as exactly {shape}; "
        f"the largest rotated-copy mismatch was {dist:.2g} m "
        f"({_wire_name(smap.wire_labels, w)}), inside the route's bar of "
        f"{TOL_REL:.0e} x {smap.extent:.3g} m."
    )
    solver.rotational_symmetry_idealised = text
    warnings.warn(text, RotationalSymmetryIdealised, stacklevel=4)
    return smap


_wire_name = _wire_spec.wire_name


class SectorMap(NamedTuple):
    """The grouping the route fills and solves through.

    `sectors[s]` is the wire indices of the s-th image, `sectors[s][c]` and
    `sectors[t][c]` being the same wire of orbit `c` — so position `c` is the
    pairing and `s` is only a label. `axial` is the rotation's fixed wires.
    """

    axis: tuple[float, float]
    n_sectors: int
    sectors: tuple[tuple[int, ...], ...]
    axial: tuple[int, ...]
    tol: float
    extent: float
    # `reversed[s][c]`: sector s's wire of orbit c runs opposite to sector
    # 0's (momwire#1897). () when none does, which is every deck the route
    # served before the reversed reading existed.
    reversed: tuple[tuple[bool, ...], ...] = ()
    # The deck's exactly symmetric idealisation (`_idealised`), one read-only
    # polyline per wire, or None when the deck read as N sectors at
    # `EXACT_REL` and is solved as given. With it, `mismatch` is (the
    # largest distance a deck vertex moved, m; that solver wire).
    symmetric: tuple | None = None
    mismatch: tuple[float, int] | None = None
    # Per solver wire, the deck's tags (momwire#2111), or None: how the
    # advisory names `mismatch`'s wire.
    wire_labels: tuple | None = None
    # The deck's mirror group (`_mirror_symmetry.MirrorGroup`, momwire#2238),
    # or None for the harmonic route. With it, `sectors` is empty, `axial` is
    # the wires every element fixes, and `n_sectors` is the group's order.
    group: object | None = None
    # The sub-structure split (`_substructure.Split`, momwire#2238 step 2),
    # or None. With it, `sectors` is R's N sectors and `axial` is T: every
    # wire outside R, on the axis or not, which the rotation does NOT fix.
    split: object | None = None


def _refuse(sentence):
    return RotationalSymmetryRefused(f"rotational symmetry: {sentence} {_WAY_OUT}")


def _rot(theta):
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _rho(pl, axis):
    return np.hypot(pl[:, 0] - axis[0], pl[:, 1] - axis[1])


def _arc_length(pl):
    return float(np.sum(norm3(np.diff(pl, axis=0))))


def _worst_z_angle(pl):
    """(degrees off z, of the worst edge). 0 for a purely vertical wire."""
    d = np.diff(pl, axis=0)
    n = norm3(d)
    cos = np.abs(d[:, 2]) / np.maximum(n, 1e-300)
    return float(np.max(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))))


def _junction_of_end(junctions, n_wires):
    """{(wire, end): junction index} and the per-junction member count."""
    of_end = {}
    for j, members in enumerate(junctions):
        for w, end in members:
            of_end[(int(w), str(end))] = j
    sizes = [len(m) for m in junctions]
    return of_end, sizes


def _junction_point(polylines, junctions, j):
    w, end = junctions[j][0]
    pl = polylines[int(w)]
    return pl[0] if end == "start" else pl[-1]


def _vertical_seeds(polylines, tol):
    """`[(wire, xy centre)]` for every wire whose vertices share one vertical
    line. Raises condition 1's first out-of-scope form: no such wire at all."""
    seeds = []
    for w, pl in enumerate(polylines):
        xy = pl[:, :2]
        centre = xy.mean(axis=0)
        if float(np.max(np.linalg.norm(xy - centre, axis=1))) <= tol:
            seeds.append((w, centre))
    if not seeds:
        raise _refuse(
            "no wire lies on a single vertical line, so the deck has no axial "
            "group and no axis. The route serves a radial screen about a "
            "vertical axis."
        )
    return seeds


def _one_line(seeds, tol):
    """`(axis, seed wires)` when every seed stands on ONE vertical line, else
    None — the reading every deck before momwire#1897 had to satisfy, kept
    exactly: the axis is the mean of the seed centres, and one centre more
    than `tol` from it means more than one line."""
    axis = np.mean([c for _w, c in seeds], axis=0)
    for _w, centre in seeds:
        if float(np.linalg.norm(centre - axis)) > tol:
            return None
    return (float(axis[0]), float(axis[1])), tuple(sorted(w for w, _c in seeds))


def _lines(polylines, seeds, tol):
    """The seeds grouped by vertical line, as `[(axis, wires)]`, nearest the
    deck's vertex centroid first (momwire#1897).

    A rotation that maps a finite structure onto itself fixes the centroid of
    its vertices, so the axis of a C_N deck is the line through it; trying
    that line first makes the right reading the first one tried, and the
    others only cost a failed partition each. Grouping is greedy, in wire
    order, against each line's first centre."""
    groups = []
    for w, centre in seeds:
        for g in groups:
            if float(np.linalg.norm(centre - g[0][1])) <= tol:
                g.append((w, centre))
                break
        else:
            groups.append([(w, centre)])
    centroid = np.mean(np.concatenate([p[:, :2] for p in polylines]), axis=0)
    lines = []
    for g in groups:
        axis = np.mean([c for _w, c in g], axis=0)
        lines.append(
            (
                float(np.linalg.norm(axis - centroid)),
                (float(axis[0]), float(axis[1])),
                tuple(sorted(w for w, _c in g)),
            )
        )
    lines.sort(key=lambda t: (t[0], t[2]))
    return [(axis, wires) for _d, axis, wires in lines]


def _grown(polylines, junctions, seeds):
    """The seeds plus every wire reachable across a junction with exactly TWO
    members: a degree-2 junction is one conductor continuing, not a place
    sectors attach. A branch point of degree 3 or more STOPS the walk, which
    is what keeps the hub's radials out of the axial group."""
    of_end, sizes = _junction_of_end(junctions, len(polylines))
    by_junction = {}
    for (w, end), j in of_end.items():
        by_junction.setdefault(j, []).append((w, end))
    axial = set(seeds)
    frontier = list(axial)
    while frontier:
        w = frontier.pop()
        for end in ("start", "end"):
            j = of_end.get((w, end))
            if j is None or sizes[j] != 2:
                continue
            for u, _e in by_junction[j]:
                if u not in axial:
                    axial.add(u)
                    frontier.append(u)
    return tuple(sorted(axial))


def _condition_1(polylines, axial, axis, tol, labels=None):
    """Every wire of the axial group runs along the axis (§3.1)."""
    for w in axial:
        pl = polylines[w]
        if float(np.max(_rho(pl, axis))) > tol:
            raise _refuse(
                f"the axial group's wires are not parallel to z "
                f"({_wire_name(labels, w)} runs "
                f"{_worst_z_angle(pl):.3f} deg off). The symmetry axis must be "
                f"normal to the interface."
            )


# The wire count at and below which `_first_vertex_index` scans the
# endpoints in numpy rather than building a k-d tree (momwire#2407). The scan
# is O(wires) a query, the tree O(log wires) plus a per-query overhead the
# scan does not pay. Measured warm on Haswell, `find_group` over radial fans,
# dipole grids and edge-built lattices: the scan is no slower up to 64 wires
# (0.96-1.00x the tree), 1.0-1.1x at 100, and 1.07-1.42x at 400. Tests set
# it to force either path.
_ENDPOINT_SCAN_MAX_WIRES = 64


class _EndpointScan:
    """The brute-force twin of the k-d tree `_first_vertex_index` builds,
    for its one use: `query_ball_point(x, r)`, the indices of the rows within
    `r` of `x`. Same contract, so `_image_of` reads either."""

    def __init__(self, ends):
        self._ends = ends

    def query_ball_point(self, x, r):
        d = self._ends - np.asarray(x, dtype=float)
        return np.flatnonzero(np.einsum("ij,ij->i", d, d) <= r * r).tolist()


def _first_vertex_index(polylines, wires):
    """An index over the first and last vertex of each of `wires`
    (positions in the list, not wire numbers), one 6-vector a wire. Both
    ends, not the first alone (momwire#2407): N radials share their hub
    vertex, so a first-vertex ball held every radial and the search grew as
    N squared (0.6 s at 400 radials).

    Up to `_ENDPOINT_SCAN_MAX_WIRES` wires the index is a numpy scan
    (`_EndpointScan`); above it a k-d tree, imported here, so this search
    imports scipy.spatial only for a deck of more wires than that. It is not
    a route deck's cost alone: feed_break's symmetry search reads this index
    on every deck it serves (momwire#2407). The two give `_image_of`
    the same answer: see its docstring for why the ball's edge cannot
    matter."""
    ends = np.array(
        [np.concatenate([polylines[u][0], polylines[u][-1]]) for u in wires],
        dtype=float,
    ).reshape(len(wires), 6)
    if len(wires) <= _ENDPOINT_SCAN_MAX_WIRES:
        return _EndpointScan(ends)
    from scipy.spatial import cKDTree

    return cKDTree(ends)


def _image_of(polylines, wires, index, a, tol, taken):
    """The first wire of `wires`, in list order, that is not `taken` and lies
    within `tol` of the rotated polyline `a` vertex for vertex, else None.

    The index (a k-d tree or its numpy scan) only narrows the candidates:
    any wire within `tol` vertex for vertex has its first and its last vertex
    each within `tol`, so its 6-vector within sqrt(2) `tol`, and the ball
    (drawn wider, 3 `tol`, for either index's own rounding of the distance)
    holds every wire the full scan would accept, and visiting it in list
    order picks the same one. A candidate near the ball's edge is past
    sqrt(2) `tol`, so it fails the vertex test whichever index offered it.
    That keeps the answer the brute-force scan's (momwire#1029) at a cost
    that does not grow as wires squared — a 3,799-wire ground grid
    (momwire#1897) was the case that needed it."""
    for i in sorted(index.query_ball_point(np.concatenate([a[0], a[-1]]), r=3.0 * tol)):
        u = wires[i]
        b = polylines[u]
        if b.shape != a.shape:
            continue
        d = float(np.max(norm3(a - b)))
        if d <= tol and u not in taken:
            return u
    return None


def _image(polylines, wires, index, a, tol, taken):
    """`(wire, reversed)` for the image of rotated polyline `a`, else None.

    The same-direction copy is looked for FIRST, and only when there is none
    the copy that runs the other way (momwire#1897): a deck built edge by
    edge — sym4's ground lattice is 3,796 unit cells — has no reason to draw
    a rotated cell in the rotated direction, and 1,746 of its wires are
    reversed images. The preference is what keeps every deck the route read
    before reading the same: each of those found its forward copy."""
    u = _image_of(polylines, wires, index, a, tol, taken)
    if u is not None:
        return u, False
    u = _image_of(polylines, wires, index, a[::-1], tol, taken)
    if u is not None:
        return u, True
    return None


def _match_under(polylines, wires, axis, theta, tol, index=None):
    """`({w: its image}, {w: reversed})` when rotation by `theta` maps `wires`
    onto itself, else None. Vertex for vertex (§3.2), in the same vertex
    order or, since momwire#1897, the opposite one."""
    R = _rot(theta)
    centre = np.array([axis[0], axis[1], 0.0])
    if index is None:
        index = _first_vertex_index(polylines, wires)
    image = {}
    flip = {}
    taken = set()
    for w in wires:
        a = (polylines[w] - centre) @ R.T + centre
        found = _image(polylines, wires, index, a, tol, taken)
        if found is None:
            return None
        image[w], flip[w] = found
        taken.add(image[w])
    return image, flip


def _orbits(image, n):
    """The cycles of `image`, each required to have length exactly `n`."""
    seen = set()
    cycles = []
    for w in sorted(image):
        if w in seen:
            continue
        cyc = [w]
        seen.add(w)
        u = image[w]
        while u != w:
            if u in seen:
                return None
            cyc.append(u)
            seen.add(u)
            u = image[u]
        if len(cyc) != n:
            return None
        cycles.append(cyc)
    return cycles


def _far_azimuth(pl, axis):
    rho = _rho(pl, axis)
    v = pl[int(np.argmax(rho))]
    return math.atan2(v[1] - axis[1], v[0] - axis[0]) % (2 * math.pi)


def _diagnose_sectors(polylines, off, axis, tol, extent, labels=None, tol_rel=TOL_REL):
    """No rotation maps the off-axis wires onto themselves. Say which one
    breaks it, reading the deck as the registered class: one wire per sector,
    ordered by the azimuth of its farthest vertex."""
    n = len(off)
    order = sorted(off, key=lambda w: _far_azimuth(polylines[w], axis))
    w0 = order[0]
    pl0 = polylines[w0]
    len0 = _arc_length(pl0)
    az0 = _far_azimuth(pl0, axis)
    step = 2 * math.pi / n
    for s in range(1, n):
        w = order[s]
        pl = polylines[w]
        which = f"{_wire_name(labels, w)} against {_wire_name(labels, w0)}"
        if pl.shape != pl0.shape:
            raise _refuse(
                f"sector {s}'s wire has {pl.shape[0]} vertices against sector "
                f"0's {pl0.shape[0]} ({which}). Every sector must map onto "
                f"the next under rotation by 2*pi/N, vertex for vertex."
            )
        ls = _arc_length(pl)
        if abs(ls - len0) > tol:
            # Three decimals hide a difference near the bar (1e-6 of a metre
            # reads "+0.00 %, 1.000 m against 1.000 m"), so a small one is
            # printed in metres.
            pct = 100.0 * (ls - len0) / len0
            how = (
                f"{pct:+.2f} % longer than sector 0's ({ls:.3f} m against "
                f"{len0:.3f} m; {which})"
                if abs(pct) >= 0.01
                else f"{ls - len0:+.2g} m longer than sector 0's ({which})"
            )
            raise _refuse(
                f"sector {s}'s wire is {how}. Every sector must map onto the "
                f"next under rotation by 2*pi/N."
            )
        want = (az0 + s * step) % (2 * math.pi)
        got = _far_azimuth(pl, axis)
        rho = float(np.max(_rho(pl, axis)))
        if abs((got - want + math.pi) % (2 * math.pi) - math.pi) * rho > tol:
            raise _refuse(
                f"sector {s} sits at {math.degrees(got):.3f} deg, where {n} "
                f"sectors require {math.degrees(want):.3f} deg (tolerance "
                f"{tol_rel:.0e} x {extent:.1f} m; {_wire_name(labels, w)}). "
                f"Every sector must map onto the next under rotation by "
                f"2*pi/N."
            )
    raise _refuse(
        f"the {n} off-axis wires do not map onto themselves under rotation by "
        f"2*pi/{n} about ({axis[0]:.3f}, {axis[1]:.3f}), and no coarser "
        f"rotation serves either. Every sector must map onto the next."
    )


def _try_partition(polylines, off, axis, tol):
    """`(N, sectors, reversed)` when the off-axis wires ARE a screen, else
    None. `reversed` is `SectorMap.reversed`: () when every member runs the
    way its sector-0 wire does.

    N is the LARGEST divisor of the off-axis wire count whose rotation maps
    them onto themselves: the symmetry group is cyclic, so a rotation by
    2*pi/n is a symmetry exactly when n divides the true sector count, and the
    largest such n IS that count.
    """
    if len(off) < 2:
        return None
    index = _first_vertex_index(polylines, off)
    for n in sorted(
        (d for d in range(2, len(off) + 1) if len(off) % d == 0), reverse=True
    ):
        matched = _match_under(polylines, off, axis, 2 * math.pi / n, tol, index)
        if matched is None:
            continue
        image, flip = matched
        cycles = _orbits(image, n)
        if cycles is None:
            continue
        # Each member's direction against its orbit's sector-0 wire: the
        # rotation's flips, accumulated along the cycle.
        runs_back = {}
        for cyc in cycles:
            o = False
            for w in cyc:
                runs_back[w] = o
                o ^= flip[w]
        sectors = tuple(tuple(cyc[s] for cyc in cycles) for s in range(n))
        rev = tuple(tuple(runs_back[w] for w in sec) for sec in sectors)
        return n, sectors, (rev if any(any(r) for r in rev) else ())
    return None


def _check_mesh_and_material(solver, sectors, polylines, axis, tol, rev=()):
    """§3.3: the same mesh, the same metal, the same jacket, and junction
    membership that rotates with the wire. A member that runs the other way
    (`rev`) is compared end for opposite end, its per-edge counts read
    backwards."""
    n = len(sectors)
    of_end, sizes = _junction_of_end(solver.junctions, len(polylines))
    a_cond = solver._conductor_radius_per_wire
    per_wire_specs = (
        ("conductivity", solver.wire_conductivity, "S/m", 1.0),
        ("jacket radius", solver.insulation_radius, "mm", 1e3),
        ("jacket eps_r", solver.insulation_eps_r, "", 1.0),
        ("jacket loss tangent", solver.insulation_loss_tangent, "", 1.0),
    )
    for c in range(len(sectors[0])):
        w0 = sectors[0][c]
        for s in range(1, n):
            w = sectors[s][c]
            back = bool(rev) and rev[s][c]
            which = (
                f"{_wire_name(solver.wire_labels, w)} against "
                f"{_wire_name(solver.wire_labels, w0)}"
            )
            npe_w = list(solver.n_per_edge_per_wire[w])
            if (npe_w[::-1] if back else npe_w) != list(solver.n_per_edge_per_wire[w0]):
                raise _refuse(
                    f"sector {s}'s wire is meshed "
                    f"{list(solver.n_per_edge_per_wire[w])} against sector 0's "
                    f"{list(solver.n_per_edge_per_wire[w0])} ({which}). Every "
                    f"sector must carry the same per-edge segment counts and "
                    f"grading."
                )
            if float(a_cond[w]) != float(a_cond[w0]):
                raise _refuse(
                    f"sector {s}'s conductor radius is "
                    f"{1e3 * float(a_cond[w]):.3f} mm against sector 0's "
                    f"{1e3 * float(a_cond[w0]):.3f} mm ({which}). Every sector "
                    f"must carry the same radius, conductivity and jacket."
                )
            for name, arr, unit, scale in per_wire_specs:
                if arr is None:
                    continue
                x, y = float(arr[w]), float(arr[w0])
                same = (math.isnan(x) and math.isnan(y)) or x == y
                if not same:
                    raise _refuse(
                        f"sector {s}'s {name} is {scale * x:.6g} {unit} against "
                        f"sector 0's {scale * y:.6g} {unit} ({which}). Every "
                        f"sector must carry the same radius, conductivity and "
                        f"jacket."
                    )
            if solver.distributed_rlc is not None and (
                solver.distributed_rlc[w] != solver.distributed_rlc[w0]
            ):
                raise _refuse(
                    f"sector {s}'s distributed RLC is "
                    f"{solver.distributed_rlc[w]!r} against sector 0's "
                    f"{solver.distributed_rlc[w0]!r} ({which}). Every sector "
                    f"must carry the same radius, conductivity and jacket."
                )
            for end in ("start", "end"):
                end_w = {"start": "end", "end": "start"}[end] if back else end
                j0, j = of_end.get((w0, end)), of_end.get((w, end_w))
                if (j0 is None) != (j is None):
                    raise _refuse(
                        f"sector {s}'s wire is junctioned at its {end} where "
                        f"sector 0's is not (or the reverse; {which}). A "
                        f"junction must map to a junction under the rotation."
                    )
                if j is None:
                    continue
                p0 = _junction_point(polylines, solver.junctions, j0)
                on_axis = math.hypot(p0[0] - axis[0], p0[1] - axis[1]) <= tol
                if on_axis and j != j0:
                    raise _refuse(
                        f"sector {s}'s wire meets junction {j} at its {end} "
                        f"where sector 0's meets junction {j0}, and that node "
                        f"is ON the axis ({which}). An on-axis junction must "
                        f"be shared by every sector."
                    )
                if not on_axis and sizes[j] != sizes[j0]:
                    raise _refuse(
                        f"sector {s}'s {end} junction joins {sizes[j]} wire "
                        f"ends against sector 0's {sizes[j0]} ({which}). "
                        f"Junction membership must rotate with the wire."
                    )


def _port_sites(solver, polylines):
    """(name, 3-vector, wire) for every drive/readout site, in the house port
    order [gap feeds..., junction ports..., node gaps...]; a junction port's
    wire is its junction's first member."""
    sites = []
    for i, (w, arc, _v) in enumerate(solver.feeds):
        pl = polylines[int(w)]
        seg = norm3(np.diff(pl, axis=0))
        total = float(np.sum(seg))
        s = 0.5 * total if arc is None else float(arc)
        s = min(max(s, 0.0), total)
        # walk to the edge holding `s`; the site is the point at that arc
        acc = 0.0
        point = pl[-1]
        for e in range(len(seg)):
            if s <= acc + seg[e] or e == len(seg) - 1:
                t = 0.0 if seg[e] == 0.0 else (s - acc) / seg[e]
                point = pl[e] + t * (pl[e + 1] - pl[e])
                break
            acc += seg[e]
        sites.append((f"feed {i}", np.asarray(point, dtype=float), int(w)))
    # A family without junction ports or node gaps (the point-matched
    # sinusoidal one, momwire#1912) has nothing there to add.
    for i, (j, _v) in enumerate(getattr(solver, "junction_ports", None) or ()):
        sites.append(
            (
                f"junction port {i}",
                np.asarray(
                    _junction_point(polylines, solver.junctions, int(j)), dtype=float
                ),
                int(solver.junctions[int(j)][0][0]),
            )
        )
    for i, (w, end, _v) in enumerate(getattr(solver, "node_gaps", None) or ()):
        pl = polylines[int(w)]
        sites.append(
            (
                f"node gap {i}",
                np.asarray(pl[0] if end == "start" else pl[-1], float),
                int(w),
            )
        )
    return sites


class _SectorInputs:
    """Exactly what `sector_map` reads off a solver, and nothing else: the
    polylines, the mesh, the per-wire material, the junctions, the port and
    load sites, and the ground kind. A read of anything not copied here is an
    AttributeError rather than a silent hole in `_sector_map_key`, which is
    what makes the digest the whole of the map's dependence (momwire#1929).
    """

    __slots__ = (
        "wires_polylines",
        "junctions",
        "n_per_edge_per_wire",
        "_conductor_radius_per_wire",
        "wire_conductivity",
        "insulation_radius",
        "insulation_eps_r",
        "insulation_loss_tangent",
        "distributed_rlc",
        "feeds",
        "junction_ports",
        "node_gaps",
        "lumped_loads",
        "ground_kind",
        "ground_z",
        "port_driven",
        "wire_labels",
    )

    def __init__(self, solver):
        for name in self.__slots__[:9]:
            setattr(self, name, getattr(solver, name))
        # The sites only: a port's (wire, arclength), a junction port's
        # junction, a node gap's (wire, end), each in its own tuple shape with
        # the voltage blanked. The VOLTAGES are the drive, which no condition
        # reads (the drive guard is per solve, `check_drive`).
        self.feeds = [(w, arc, None) for w, arc, _v in solver.feeds]
        self.junction_ports = [
            (j, None) for j, _v in getattr(solver, "junction_ports", None) or ()
        ]
        self.node_gaps = [
            (w, end, None) for w, end, _v in getattr(solver, "node_gaps", None) or ()
        ]
        # A lumped load's impedance IS read (sectors must carry equal ones),
        # and it is frequency-dependent where a family has them, so it stays
        # in the key whole.
        self.lumped_loads = list(getattr(solver, "lumped_loads", ()) or ())
        self.ground_kind = solver._rotational_ground_kind()
        # The plane `_idealised` holds every vertex's side of (None: free
        # space).
        self.ground_z = getattr(solver, "ground_z", None)
        # Per port site, in `_port_sites`' order, whether it is driven: a
        # refusal names an undriven one a load and a driven one a source. The
        # drive itself stays out, as above.
        self.port_driven = tuple(
            bool(v != 0)
            for v in (
                *(v for _w, _a, v in solver.feeds),
                *(v for _j, v in getattr(solver, "junction_ports", None) or ()),
                *(v for _w, _e, v in getattr(solver, "node_gaps", None) or ()),
            )
        )
        # The deck's tags per solver wire (momwire#2111), None through the
        # Python API: only the refusals and the advisory read them.
        labels = getattr(solver, "_wire_labels", None)
        self.wire_labels = (
            None
            if labels is None
            else tuple(None if t is None else tuple(t) for t in labels)
        )

    def _rotational_ground_kind(self):
        return self.ground_kind


# `sector_map` by the digest of its inputs (momwire#1929): the map is
# geometry only, yet the nec2 launchers construct a solver per FR step and
# every construction re-ran the orbit search (2.2 s of the sym4 whip's 13
# steps under cProfile). Keyed on `_SectorInputs` whole plus the tolerance,
# never on the wavenumber, which no condition reads. A refusal is not cached:
# it raises on the first construction, so there is no second to save.
_SECTOR_MAP_CACHE: OrderedDict = OrderedDict()
_SECTOR_MAP_CACHE_SIZE = 4


def _sector_map_key(inputs, tol_rel, held=None, readings=None):
    """A digest of every field of `inputs` (pickled, so the floats and the
    arrays enter bit for bit), of `tol_rel`, and of which readings decide
    the map: the module switches, or with `readings` (a solver under
    `partial_rotational_symmetry`) that tuple, the switches then unread. The
    two never share a key, so a map read under one is never served under
    the other.

    `held` is the polylines as a frozen tuple (`_identity_memo`), or None.
    When given they enter by IDENTITY (their ids) instead of by their bytes
    (momwire#1943: pickling the whip's coordinates was most of the 8 ms a
    construction paid to recognise its own structure); the cache entry
    keeps them alive, so no other array can take those ids while it lives."""
    from . import _mirror_symmetry as _mirror
    from . import _substructure as _split

    fields = tuple(getattr(inputs, name) for name in type(inputs).__slots__)
    if held is not None:
        # `wires_polylines` is the first slot.
        fields = (("frozen", tuple(map(id, held))),) + fields[1:]
    # The route switches decide which reading a deck gets (momwire#2238).
    if readings is None:
        fields = fields + (
            ("mirrors", _mirror.MIRRORS, _mirror.MIRROR_GROUNDS),
            ("split", _split.SUBSTRUCTURE, _split.SPLIT_GROUNDS),
        )
    else:
        fields = fields + (
            ("readings", tuple(readings), _mirror.MIRROR_GROUNDS, _split.SPLIT_GROUNDS),
        )
    h = hashlib.blake2b(digest_size=20)
    h.update(
        pickle.dumps(
            (type(inputs).__slots__, fields, float(tol_rel)),
            protocol=pickle.HIGHEST_PROTOCOL,
        )
    )
    return h.digest()


def sector_map(solver, tol_rel=TOL_REL) -> SectorMap:
    """The deck's sector grouping, or a refusal naming the first condition of
    `PLAN-phase1.md` §3 that fails.

    Reads only what is frozen at construction — the polylines, the mesh, the
    per-wire material, the junctions, the ports and the ground kind
    (`_SectorInputs`) — so the refusal lands before any fill, and memoised on
    them (`_SECTOR_MAP_CACHE`), so a solver per frequency of one structure
    reads it once. The map is immutable (tuples of ints and floats), which is
    what lets the solvers share one.

    A solver under `partial_rotational_symmetry` carries the readings it
    offers (`_rotational_readings`, set by `resolve`); its map is `select`'s.
    Without it the map is the module switches' reading, as before.
    """
    readings = getattr(solver, "_rotational_readings", None)
    inputs = _SectorInputs(solver)
    held = frozen_tuple(inputs.wires_polylines)
    key = _sector_map_key(inputs, tol_rel, held, readings)
    hit = _SECTOR_MAP_CACHE.get(key)
    if hit is not None and (
        held is None
        or (
            hit[1] is not None
            and len(hit[1]) == len(held)
            and all(x is y for x, y in zip(hit[1], held))
        )
    ):
        _SECTOR_MAP_CACHE.move_to_end(key)
        return hit[0]
    if readings is None:
        smap = _sector_map(inputs, tol_rel)
    else:
        smap = select(inputs, tol_rel, readings)
    _SECTOR_MAP_CACHE[key] = (smap, held)
    while len(_SECTOR_MAP_CACHE) > _SECTOR_MAP_CACHE_SIZE:
        _SECTOR_MAP_CACHE.popitem(last=False)
    return smap


def _sector_map(solver, tol_rel) -> SectorMap:
    """`sector_map`'s reading, of a `_SectorInputs`: the rotation reading
    (`_rotation_map`), or the mirror group's (`_mirror_symmetry.read`,
    momwire#2238).

    `_mirror_symmetry.MIRRORS` decides. "off" (the default): the rotation
    reading alone, as before. "prefer": a deck with a mirror group goes
    through it first. "fallback" (and "prefer"): the mirror reading is
    tried when the rotation reading cannot partition the deck's wires at
    all; a deck whose wires ARE N sectors but which fails a later condition
    (a lone off-axis port, a mismatched mesh) keeps the rotation reading's
    refusal, and so does a deck the mirror reading finds no group in, word
    for word.

    `_substructure.SUBSTRUCTURE` (momwire#2238 step 2) is read the same way
    and LAST: "fallback" tries the split where the rotation reading cannot
    partition the wires and no mirror group serves, and then the split's
    own refusal is the one raised; "prefer" tries it first. Both "off", the
    rotation reading alone, the same call as before either switch existed.
    """
    from . import _mirror_symmetry as _mirror
    from . import _substructure as _split

    if _mirror.MIRRORS == "off" and _split.SUBSTRUCTURE == "off":
        return _rotation_map(solver, tol_rel)
    if _split.SUBSTRUCTURE == "prefer":
        try:
            return _split.read(solver, tol_rel)
        except RotationalSymmetryRefused:
            pass
    if _mirror.MIRRORS == "prefer":
        try:
            found = _mirror.read(solver, tol_rel)
        except RotationalSymmetryRefused:
            found = None
        if found is not None:
            return found
    try:
        return _rotation_map(solver, tol_rel)
    except RotationalSymmetryRefused as exc:
        refused = exc
    if _rotation_partitions(solver, tol_rel):
        raise refused
    if _mirror.MIRRORS != "off":
        found = _mirror.read(solver, tol_rel)
        if found is not None:
            return found
    if _split.SUBSTRUCTURE != "off":
        return _split.read(solver, tol_rel)
    raise refused


# The readings `partial_rotational_symmetry` offers (momwire#2238), in the
# order a tie in fill goes: the harmonic reading, the split, the mirror
# group, so a deck that is C_N whole keeps the harmonic route (which factors
# one harmonic block where the split factors all N). A family offers the ones
# it serves (`resolve`'s `readings`).
READINGS = ("harmonic", "split", "mirror")


def fill_segments(inputs, smap):
    """The observer segments `smap`'s fill computes, every one against every
    source: a mirror group's orbit representatives, else sector 0's wires and
    the axial group (T, for the split)."""
    wires = (
        smap.group.rep_wires()
        if smap.group is not None
        else (*smap.sectors[0], *smap.axial)
    )
    return sum(int(sum(int(x) for x in inputs.n_per_edge_per_wire[w])) for w in wires)


def select(inputs, tol_rel, readings=READINGS):
    """`partial_rotational_symmetry`'s map (momwire#2238): every reading the
    deck admits among `readings`, the cheapest taken.

    The readings: "harmonic" (`_rotation_map`, the C_N route, idealisation
    included), "mirror" (`_mirror_symmetry.read`, the deck's group of
    rotations and vertical mirrors) and "split" (`_substructure.read`, a
    C_N sub-structure R and the rest T). Each fills its observer rows
    against every source, so its cost is its fill, `fill_segments` x the
    deck's segments, and the smallest fill is taken; a tie goes to the
    harmonic reading, then the split, then the mirror group (`READINGS`). Each
    reading checks its own conditions, so a deck whose rotation reading
    fails a late condition (a lone off-axis port, a load on one sector) can
    still be served by another that holds.

    None admits the deck: the rotation reading's refusal where it
    partitions the wires, else the mirror reading's, else the split's
    unless the deck has no sub-structure at all, else the rotation
    reading's."""
    from . import _mirror_symmetry as _mirror
    from . import _substructure as _split

    found, refused = [], {}
    for rank, name in enumerate(READINGS):
        if name not in readings:
            continue
        try:
            if name == "harmonic":
                smap = _rotation_map(inputs, tol_rel)
            elif name == "mirror":
                smap = _mirror.read(inputs, tol_rel)
            else:
                smap = _split.read(inputs, tol_rel)
        except RotationalSymmetryRefused as exc:
            refused[name] = exc
            continue
        if smap is not None:
            found.append((fill_segments(inputs, smap), rank, smap))
    if found:
        return min(found, key=lambda t: t[:2])[2]
    if "harmonic" in refused and _rotation_partitions(inputs, tol_rel):
        raise refused["harmonic"]
    if isinstance(refused.get("split"), _split.NoSubstructure):
        # no sub-structure at all: the split has nothing to add
        del refused["split"]
    for name in ("mirror", "split", "harmonic"):
        if name in refused:
            raise refused[name]
    raise _refuse("no reading of the deck serves it.")


def _rotation_partitions(solver, tol_rel):
    """Whether the rotation reading finds the deck's wires to be an axial
    group plus N >= 2 sectors at `tol_rel` (conditions 1 and 2 only)."""
    polylines = [np.asarray(p, dtype=float) for p in solver.wires_polylines]
    extent = max(float(np.max(np.abs(p))) for p in polylines)
    tol = tol_rel * extent
    every = set(range(len(polylines)))
    try:
        seeds = _vertical_seeds(polylines, tol)
    except RotationalSymmetryRefused:
        return False
    one = _one_line(seeds, tol)
    if one is None:
        return any(
            _try_partition(polylines, sorted(every - set(axial)), axis, tol) is not None
            for axis, axial in _lines(polylines, seeds, tol)
        )
    axis, on_axis = one
    off = sorted(every - set(on_axis))
    return len(off) >= 2 and _try_partition(polylines, off, axis, tol) is not None


def _rotation_map(solver, tol_rel) -> SectorMap:
    """The rotation reading, of a `_SectorInputs` (named `solver` because
    the condition helpers read the same fields off it).

    Read at `EXACT_REL` first: a deck that passes there is solved as given,
    the map bit for bit what every release before the looser bar built. Only
    a deck that fails there is read again at `tol_rel`, and a map from that
    second reading carries the symmetric idealisation the route then solves
    (`_idealised`). The first reading skips the diagnoses, which only a
    refusal reads; the second gives the refusal the user sees.

    A deck that passes the exact reading can pass it at a LOWER order than
    its own (momwire#2340): 256 radials written at eight decimals, whose
    2*pi/256 rotation misses the bar by 1.25e-8 m while the 90-degree one
    maps the printed digits onto each other exactly, reads as 4 sectors.
    So a deck that passes exactly at N is read again at `tol_rel`, and when
    that finds N' > N sectors, N' a multiple of N, the looser map is taken,
    idealised and advised exactly as a deck that failed the exact reading.
    A deck whose exact order is its full order keeps the exact map, bit for
    bit; so does one whose higher-order model `_idealised` refuses."""
    if tol_rel > EXACT_REL:
        try:
            exact = _read(solver, EXACT_REL, diagnose=False)
        except RotationalSymmetryRefused:
            return _idealised(solver, _read(solver, tol_rel))
        return _higher_order(solver, exact, tol_rel)
    return _read(solver, tol_rel)


def _higher_order(solver, exact, tol_rel):
    """`exact` (a map read at `EXACT_REL`), or the idealised map of a
    reading at `tol_rel` that finds a multiple of its sector count
    (momwire#2340, `_rotation_map`)."""
    try:
        loose = _read(solver, tol_rel, diagnose=False)
    except RotationalSymmetryRefused:
        return exact
    if loose.n_sectors <= exact.n_sectors or loose.n_sectors % exact.n_sectors:
        return exact
    try:
        return _idealised(solver, loose)
    except RotationalSymmetryRefused:
        return exact


def _read(solver, tol_rel, diagnose=True) -> SectorMap:
    """One reading of the §3 rule at `tol_rel` of the deck's extent. Without
    `diagnose`, a geometry that is not a screen is refused with no reason
    worked out (the caller reads again)."""
    polylines = [np.asarray(p, dtype=float) for p in solver.wires_polylines]
    extent = max(float(np.max(np.abs(p))) for p in polylines)
    tol = tol_rel * extent
    labels = solver.wire_labels

    # 1 and 2 are read TOGETHER, and the order is what makes the refusals
    # land on the right condition. The wires on the axis are tried as the
    # axial group first: when what is left IS a screen, that reading is the
    # answer and nothing is grown. Only when it is not does the group grow
    # across degree-2 junctions — which is how a tilted mast becomes an axial
    # wire that fails condition 1 (its own sentence) rather than a spare
    # sector that fails condition 2 (somebody else's).
    every = set(range(len(polylines)))
    seed_centres = _vertical_seeds(polylines, tol)
    one = _one_line(seed_centres, tol)
    if one is None:
        # Vertical wires on more than one line (momwire#1897): one line is the
        # axis and the others are sector wires.
        axis, axial, n, sectors, rev = _off_axis_verticals(
            solver, polylines, seed_centres, every, tol, diagnose
        )
        return _rest_of_the_rule(
            solver, polylines, axis, axial, n, sectors, rev, tol, extent
        )
    axis, seeds = one
    off = sorted(every - set(seeds))
    # Growth can only ever take wires OUT of `off`, so too few of them here is
    # already the whole answer, and saying so beats a diagnosis of the one
    # arm's shape. A one-radial screen reaches this: its hub is degree 2, so
    # the growth below would swallow the arm and refuse it for running 90 deg
    # off the axis, which is true and useless.
    if len(off) < 2:
        raise _refuse(
            f"the deck has {len(off)} wire(s) off the axis, and the route "
            f"needs N >= 2 sectors. A single arm is not a screen."
        )
    found = _try_partition(polylines, off, axis, tol)
    if found is not None:
        axial, (n, sectors, rev) = seeds, found
    else:
        if not diagnose:
            raise _refuse("not a screen at this tolerance.")
        _diagnose_attributes(solver, polylines, tol)
        axial = _grown(polylines, solver.junctions, seeds)
        _condition_1(polylines, axial, axis, tol, labels)
        off = sorted(every - set(axial))
        if len(off) < 2:
            raise _refuse(
                f"the deck has {len(off)} wire(s) off the axis, and the route "
                f"needs N >= 2 sectors. A single arm is not a screen."
            )
        _diagnose_sectors(polylines, off, axis, tol, extent, labels, tol_rel)
        raise AssertionError("unreachable: _diagnose_sectors always refuses")
    return _rest_of_the_rule(
        solver, polylines, axis, axial, n, sectors, rev, tol, extent
    )


def _idealised(solver, smap):
    """`smap` with the deck's exactly symmetric idealisation attached, or a
    refusal when that model is not the deck's own structure.

    The model: each orbit's sector-0 wire is the MEAN of its N members
    rotated back into sector 0 (a reversed member read backwards), and
    sector s is that mean rotated by 2*pi*s/N; each axial wire is moved onto
    the axis. The mean rather than sector 0 itself, because it keeps every
    junction: a junction rotates with its wires (condition 3), so two ends
    that coincide in each sector average to two ends that coincide, to
    roundoff, and an end on the axis averages onto it. Snapping the copies
    to sector 0 instead would part every junction that sector 0 misses by,
    by up to twice `tol`.

    Three things are held, and a model that breaks one is refused rather
    than solved:

    * every deck vertex moves by at most `tol` -- the per-step match bounds
      neighbouring copies, not a copy against the mean, which a sawtooth of
      per-step errors can carry past it;
    * momwire's own junction rule (`_junction_rule.coincident_end_groups`,
      1e-9 m) groups the wire ends the same way in the model as in the deck.
      `tol` is 1e-6 of the extent and the rule is 1e-9 m absolute, so the
      mean CAN close a gap the deck left open, or open one it closed, and
      the constructor's junctions are the deck's;
    * every vertex keeps its side of the ground plane, by
      `_ground_spec.ground_touch_tol` (1e-6 of the wire's length, the same
      order as `tol`), since the constructor read ground contact off the
      deck."""
    polylines = [np.asarray(p, dtype=float) for p in solver.wires_polylines]
    axis, n, tol = smap.axis, smap.n_sectors, smap.tol
    centre = np.array([axis[0], axis[1], 0.0])
    out = list(polylines)
    for w in smap.axial:
        q = polylines[w].copy()
        q[:, 0], q[:, 1] = axis[0], axis[1]
        out[w] = q
    rev = smap.reversed
    for c in range(len(smap.sectors[0])):
        acc = np.zeros_like(polylines[smap.sectors[0][c]])
        for s in range(n):
            pl = polylines[smap.sectors[s][c]]
            if rev and rev[s][c]:
                pl = pl[::-1]
            acc += (pl - centre) @ _rot(-2 * math.pi * s / n).T
        mean = acc / n
        for s in range(n):
            q = mean @ _rot(2 * math.pi * s / n).T + centre
            if rev and rev[s][c]:
                q = q[::-1]
            out[smap.sectors[s][c]] = np.ascontiguousarray(q)
    worst, worst_w = _held_model(
        solver, polylines, out, tol, smap.extent, f"the mean of its {n} rotated copies"
    )
    return smap._replace(
        symmetric=tuple(out), mismatch=(worst, worst_w), wire_labels=solver.wire_labels
    )


_EVERY_SECTOR = "Every sector must map onto the next under rotation by 2*pi/N."


def _held_model(solver, polylines, out, tol, extent, mean_of, rule=_EVERY_SECTOR):
    """`(largest distance a deck vertex moved, that wire)` from the deck's
    `polylines` to its symmetric model `out`, or the refusal of a model that
    is not the deck's own structure (`_idealised`'s three holds). `mean_of`
    says what a wire's place in the model is, and `rule` what the deck
    breaks, for the refusals. Freezes `out`'s arrays."""
    from ._ground_spec import ground_touch_tol
    from ._junction_rule import coincident_end_groups

    labels = solver.wire_labels
    worst, worst_w = 0.0, 0
    for w, (a, b) in enumerate(zip(polylines, out)):
        d = float(np.max(norm3(a - b)))
        if d > worst:
            worst, worst_w = d, w
    if worst > tol:
        raise _refuse(
            f"{_wire_name(labels, worst_w)} lies {worst:.2g} m from its place "
            f"in the deck's symmetric model ({mean_of}), past the route's "
            f"bar of {TOL_REL:.0e} x {extent:.3g} m. {rule}"
        )
    _same_connectivity(polylines, out, labels, coincident_end_groups)
    if solver.ground_z is not None:
        gz = float(solver.ground_z)
        for w, (a, b) in enumerate(zip(polylines, out)):
            band = ground_touch_tol(a)
            side_a = np.where(
                a[:, 2] > gz + band, 1, np.where(a[:, 2] < gz - band, -1, 0)
            )
            side_b = np.where(
                b[:, 2] > gz + band, 1, np.where(b[:, 2] < gz - band, -1, 0)
            )
            if not np.array_equal(side_a, side_b):
                raise _refuse(
                    f"{_wire_name(labels, w)} touches the ground plane in the "
                    f"deck and not in its symmetric model (or the reverse): its "
                    f"copies differ in height by more than the ground "
                    f"contact tolerance. {rule}"
                )
    for q in out:
        q.setflags(write=False)
    return worst, worst_w


def _same_connectivity(deck, model, labels, groups_of):
    """Refuse a symmetric model whose wire ends the junction rule groups
    differently from the deck's (`_idealised`)."""

    def partition(polylines):
        ends = [(w, e) for w in range(len(polylines)) for e in ("start", "end")]
        rep = {}
        for g in groups_of(polylines):
            members = [(int(w), str(e)) for w, e in g]
            for m in members:
                rep[m] = min(members)
        return {m: rep.get(m, m) for m in ends}

    a, b = partition(deck), partition(model)
    for end, r in a.items():
        if b[end] == r:
            continue
        k_deck = sum(1 for m in a if a[m] == r) - 1
        k_model = sum(1 for m in b if b[m] == b[end]) - 1
        raise _refuse(
            f"the deck's symmetric model would change its connectivity: "
            f"momwire's junction rule (1e-9 m) joins the {end[1]} of "
            f"{_wire_name(labels, end[0])} to {k_deck} other wire end(s) in "
            f"the deck and to {k_model} in the model where every sector is "
            f"the exact rotation of the others. The rotated copies miss each "
            f"other by enough to carry a wire end across that tolerance; make "
            f"them agree, or join or part those ends in the deck itself."
        )


def _off_axis_verticals(solver, polylines, seed_centres, every, tol, diagnose=True):
    """`(axis, axial, N, sectors, reversed)` for a deck whose vertical wires stand on
    more than one line (momwire#1897), or a refusal saying which wire has no
    orbit.

    Each line is tried as the axis, nearest the vertex centroid first: its
    wires are the axial group, and every other wire — the other verticals
    included — must partition into orbits of size N, exactly as a screen's
    radials do. The first line that partitions is the answer; a finite
    structure has at most one vertical rotation axis, so at most one can."""
    lines = _lines(polylines, seed_centres, tol)
    for axis, axial in lines:
        off = sorted(every - set(axial))
        found = _try_partition(polylines, off, axis, tol)
        if found is not None:
            n, sectors, rev = found
            return axis, axial, n, sectors, rev
    if not diagnose:
        raise _refuse("not a screen at this tolerance.")
    axis, axial = lines[0]
    _diagnose_attributes(solver, polylines, tol)
    off = sorted(every - set(axial))
    vertical = {w: c for w, c in seed_centres}
    _diagnose_off_axis(polylines, off, axis, tol, vertical, solver.wire_labels)
    raise AssertionError("unreachable: _diagnose_off_axis always refuses")


def _diagnose_off_axis(polylines, off, axis, tol, vertical, labels=None):
    """No line's partition worked. Name the wires the rotation strands, under
    the N that strands the fewest: when a deck is a C_N structure with one
    wire moved, that N is the deck's own and the wire named is one of the two
    the move broke (the one moved, or the one whose image it was)."""
    index = _first_vertex_index(polylines, off)
    centre = np.array([axis[0], axis[1], 0.0])
    best = None
    for n in sorted(
        (d for d in range(2, len(off) + 1) if len(off) % d == 0), reverse=True
    ):
        R = _rot(2 * math.pi / n)
        stranded = [
            w
            for w in off
            if _image(
                polylines, off, index, (polylines[w] - centre) @ R.T + centre, tol, ()
            )
            is None
        ]
        if best is None or len(stranded) < len(best[1]):
            best = (n, stranded)
    if best is None:
        raise _refuse(
            f"the deck has {len(off)} wire(s) off the axis "
            f"({axis[0]:.3f}, {axis[1]:.3f}), and the route needs N >= 2 "
            f"sectors. A single arm is not a screen."
        )
    n, stranded = best
    if not stranded:
        raise _refuse(
            f"every one of the {len(off)} wires off the axis "
            f"({axis[0]:.3f}, {axis[1]:.3f}) has a copy under rotation by "
            f"2*pi/{n}, but they do not close into orbits of {n}. Every wire "
            f"off the axis must lie in an orbit of N rotated copies."
        )
    w = stranded[0]
    where = (
        f", which stands on a vertical line at "
        f"({vertical[w][0]:.3f}, {vertical[w][1]:.3f})"
        if w in vertical
        else ""
    )
    raise _refuse(
        f"under rotation by 2*pi/{n} about the axis "
        f"({axis[0]:.3f}, {axis[1]:.3f}), {len(stranded)} of the {len(off)} "
        f"wires off it have no rotated copy; the first is "
        f"{_wire_name(labels, w)}{where}. "
        f"Every wire off the axis, a vertical one included, must be one of N "
        f"rotated copies."
    )


def _chains(polylines, junctions):
    """`[(points, members)]`: the deck's conductors with every degree-2
    junction closed up, each read from a free end (or anywhere round a
    ring), and with every vertex dropped where the line runs straight on.

    This is the geometry with the deck's DIVISION into wires taken out: a
    load, a source or a change of radius splits a wire (the importer cuts an
    edge, or a whole wire, at the loaded segment), and a split is a vertex
    on a straight line or a degree-2 junction. Two decks with the same
    conductors read the same here whatever their splits, which is what
    lets `_diagnose_attributes` tell a broken geometry from broken loads."""
    partner = {}
    for members in junctions:
        if len(members) == 2:
            (a, ea), (b, eb) = members
            a, b = int(a), int(b)
            if a != b:
                partner[(a, str(ea))] = (b, str(eb))
                partner[(b, str(eb))] = (a, str(ea))
    other = {"start": "end", "end": "start"}
    seen = set()
    out = []
    for w in range(len(polylines)):
        if w in seen:
            continue
        # Back to a free end: leave each wire by the end opposite the one
        # the walk came in by.
        head, free = w, "start"
        visited = {w}
        while (head, free) in partner:
            u, ue = partner[(head, free)]
            if u in visited:
                break
            visited.add(u)
            head, free = u, other[ue]
        members = []
        pts = []
        cur, entry = head, free
        while True:
            seen.add(cur)
            members.append(cur)
            pl = polylines[cur]
            run = pl if entry == "start" else pl[::-1]
            pts.extend(run if not pts else run[1:])
            nxt = partner.get((cur, other[entry]))
            if nxt is None or nxt[0] in seen:
                break
            cur, entry = nxt
        out.append((_straightened(np.asarray(pts, dtype=float)), tuple(members)))
    return out


def _straightened(pts):
    """`pts` without the interior vertices that lie on the line through their
    neighbours (to 1e-12 of the edge lengths)."""
    keep = [pts[0]]
    for i in range(1, len(pts) - 1):
        a = pts[i] - keep[-1]
        b = pts[i + 1] - pts[i]
        la, lb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
        if la == 0.0:
            continue
        if (
            lb > 0.0
            and float(np.linalg.norm(np.cross(a, b))) <= 1e-12 * la * lb
            and (float(np.dot(a, b)) > 0.0)
        ):
            continue
        keep.append(pts[i])
    keep.append(pts[-1])
    return np.asarray(keep)


def _diagnose_attributes(solver, polylines, tol):
    """Refuse a deck whose CONDUCTORS are N copies of a sector when its
    division into wires is not, naming what breaks it: a load or a source
    with no rotated copies, or else the wire split where its copies are not.

    Called where the wire-by-wire reading has failed, before the geometry
    diagnoses: those read the split wires and blame the geometry (a deck of
    four sleeves with one load read as 13 off-axis wires, so only N = 13 was
    tried). Returns when the conductors are not a screen either, and the
    geometry diagnosis is then the right one."""
    chains = _chains(polylines, solver.junctions)
    pls = [c for c, _m in chains]
    try:
        seeds = _vertical_seeds(pls, tol)
    except RotationalSymmetryRefused:
        return
    every = set(range(len(pls)))
    found = None
    for axis, axial in _lines(pls, seeds, tol):
        found = _try_partition(pls, sorted(every - set(axial)), axis, tol)
        if found is not None:
            break
    if found is None:
        return
    n, sectors, _rev = found
    labels = solver.wire_labels
    lone = _lone_port(solver, _port_sites(solver, polylines), axis, n, tol)
    if lone is not None:
        raise _refuse(
            f"the conductors are {n}-fold symmetric about the axis "
            f"({axis[0]:.3f}, {axis[1]:.3f}), but the loads and sources are "
            f"not: " + _lone_port_sentence(solver, lone, axis)
        )
    for c in range(len(sectors[0])):
        c0 = chains[sectors[0][c]][1]
        for s in range(1, n):
            cs = chains[sectors[s][c]][1]
            k0 = (len(c0), sum(len(polylines[w]) for w in c0))
            ks = (len(cs), sum(len(polylines[w]) for w in cs))
            if ks != k0:
                w = (cs if ks > k0 else c0)[0]
                raise _refuse(
                    f"the conductors are {n}-fold symmetric about the axis "
                    f"({axis[0]:.3f}, {axis[1]:.3f}), but their division into "
                    f"wires is not: {_wire_name(labels, w)} is split where its "
                    f"rotated copies are not. A load, a source, or a change of "
                    f"radius or material splits a wire, and each must come as "
                    f"N identical rotated copies."
                )


def _lone_port(solver, sites, axis, n, tol):
    """`(index, name, point, wire)` of the first port site off the axis whose
    rotated images by 2*pi*t/n are not all port sites, else None."""
    for i, (name, point, w) in enumerate(sites):
        rho = math.hypot(point[0] - axis[0], point[1] - axis[1])
        if rho > tol and not _rotated_copies_are_ports(point, sites, axis, n, tol):
            return i, name, point, w
    return None


def _lone_port_sentence(solver, lone, axis):
    """Condition 4's refusal for `_lone_port`'s site. A deck's loads are
    undriven ports (the portal stamps them on Y), so an undriven site is
    named as the load it is, and the sentence says the geometry is not what
    failed."""
    i, name, point, w = lone
    where = (
        f"({point[0]:.3f}, {point[1]:.3f}, {point[2]:.3f}) on "
        f"{_wire_name(solver.wire_labels, w)}"
    )
    driven = solver.port_driven
    if driven and i < len(driven) and not driven[i]:
        return (
            f"port '{name}', a load (an undriven port), sits at {where}, off "
            f"the symmetry axis ({axis[0]:.3f}, {axis[1]:.3f}), and its "
            f"rotated images carry no load. The loads break the symmetry: a "
            f"load must sit on the axis or come as N identical rotated copies."
        )
    return (
        f"port '{name}' sits at {where}, off the symmetry axis "
        f"({axis[0]:.3f}, {axis[1]:.3f}), and its rotated images are not all "
        f"ports. An off-axis port needs a copy in every sector; alone, its "
        f"drive excites every harmonic, and this route serves the "
        f"axis-symmetric drive only."
    )


def _rotated_copies_are_ports(point, sites, axis, n, tol):
    """Whether every image of `point` under rotation by 2*pi*t/n, t = 1..n-1,
    is itself a port site."""
    centre = np.array([axis[0], axis[1], 0.0])
    for t in range(1, n):
        q = (np.asarray(point) - centre) @ _rot(2 * math.pi * t / n).T + centre
        if not any(float(np.linalg.norm(q - p)) <= tol for _nm, p, _w in sites):
            return False
    return True


def _rest_of_the_rule(solver, polylines, axis, axial, n, sectors, rev, tol, extent):
    """Conditions 3 to 6, once the axis and the sectors are read."""
    # 3. identical discretisation and material, junctions that rotate
    _check_mesh_and_material(solver, sectors, polylines, axis, tol, rev)

    # 4. the port SET maps onto itself. A port on the axis is its own image;
    #    one off it needs a port at each of its N-1 rotated images
    #    (momwire#1897: sym4's four loaded posts). A lone off-axis port is
    #    refused as it always was: no port set containing it is symmetric.
    sites = _port_sites(solver, polylines)
    lone = _lone_port(solver, sites, axis, n, tol)
    if lone is not None:
        raise _refuse(_lone_port_sentence(solver, lone, axis))

    # 5. lumped loads. The house spelling is per-wire and DISTRIBUTED, checked
    #    at 3 above. A formulation that serves discrete sites (razor's
    #    `lumped_loads`; bspline reaches the same physics as a node-gap port,
    #    so this loop is empty there) names one by (wire, arclength): a load on
    #    an axial wire is on the axis by condition 1, and a load on a sector
    #    wire needs its N rotated copies.
    of_sector = {w: (s, c) for s, sec in enumerate(sectors) for c, w in enumerate(sec)}
    copies = {}
    for w, arc, z in getattr(solver, "lumped_loads", ()) or ():
        if int(w) in set(axial):
            continue
        s, c = of_sector[int(w)]
        copies.setdefault((c, None if arc is None else float(arc), complex(z)), set())
        copies[(c, None if arc is None else float(arc), complex(z))].add(s)
    for (c, arc, z), seen in sorted(copies.items(), key=lambda kv: kv[0][0]):
        if len(seen) != n:
            raise _refuse(
                f"the lumped load {z} at arclength {arc} on sector position "
                f"{c} ({_wire_name(solver.wire_labels, sectors[min(seen)][c])}) "
                f"is carried by {len(seen)} of {n} sectors. The loads break the "
                f"symmetry: a load must sit on the axis or come as N identical "
                f"rotated copies."
            )

    # 6. a ground invariant under rotation about the axis
    kind = solver._rotational_ground_kind()
    if kind not in AXISYMMETRIC_GROUNDS:
        raise _refuse(
            f"the ground model {kind!r} is not invariant under rotation about "
            f"the axis. Free space, PEC, a reflection-coefficient ground and a "
            f"Sommerfeld half-space qualify."
        )

    return SectorMap(
        axis=axis,
        n_sectors=n,
        sectors=sectors,
        axial=axial,
        tol=tol,
        extent=extent,
        reversed=rev,
    )


# ---------------------------------------------------------------------------
# The route itself — momwire#1029 phase 2 unit D
#
# Moved here from `BSplineSolver` verbatim, `self` renamed to `solver` and
# nothing else changed; the four methods stay on the solver as one-line
# delegations, so every phase-1 test and every scratch harness keeps its call.
#
# It belongs beside the CHECK, not inside a 6,900-line solver, for the reason
# the check does: none of it is basis-shaped. `dof_groups` reads the sector
# map and the solver's own wire->basis table, `observer_rows` reads the
# geometry, and `harmonic_zero_block` and `solve` are linear algebra on the
# assembled Z. What is solver-shaped — the fills, the drive, the readout — is
# reached through the solver that is handed in, which is also what keeps this
# module free of an import back into `bs2`.
#
# Phase 2 grows exactly this code: phase 3's general drive builds the other
# N-1 harmonic blocks beside `harmonic_zero_block`, and an off-axis port
# picks the sectors apart in `dof_groups`. That is the reason to give it a
# module now rather than after. momwire#1897 is that growth:
# `harmonic_blocks` and `solve_ports` serve the port entries, harmonic by
# harmonic, and `dof_signs` lets a sector wire run either way round.
# ---------------------------------------------------------------------------


# The bar on "the drive is rotation-invariant", checked per right-hand side:
# a vector with content in another harmonic would need the N-1 blocks this
# route does not build, so it is refused as a drive that needs every harmonic.
# Relative to the vector's largest entry. The two right-hand sides this route
# ever sees are EXACTLY invariant, not approximately: the gap source vector is
# zero on every sector (phase 0's F2 measured 0), and the hub's KCL row
# carries the same sign on each sector's directional basis (S-0 measured the
# permuted row's largest change at exactly 0.0). The bar is loose against that
# so a port column built by a different route is judged by roundoff rather
# than by bit equality, and it is still 4 orders under anything physical.
DRIVE_TOL = 1e-12


def refuse_if_not_invariant(rhs, sectors):
    """Refuse a right-hand side that is not the same on every sector.

    `rhs` is (n_basis, n_columns); every column is judged together, against
    the whole array's largest entry, which is how the Schur step applies
    them. A vector with content in another harmonic would need the N-1
    blocks this route does not build, so it is refused rather than solved
    through the one block that exists.
    """
    r0 = rhs[sectors[0]]
    scale = max(float(np.max(np.abs(rhs))), 1e-300)
    for t in range(1, len(sectors)):
        spread = float(np.max(np.abs(rhs[sectors[t]] - r0))) / scale
        if spread > DRIVE_TOL:
            raise RotationalSymmetryRefused(
                f"rotational symmetry: the right-hand side differs "
                f"between sector 0 and sector {t} by {spread:.3e} of "
                f"its largest entry, so the drive is not "
                f"rotation-invariant and needs every harmonic. This "
                f"route serves the axis-symmetric drive only. Drop "
                f"rotational_symmetry=True to solve this deck densely."
            )


def check_drive(v, kcl_A, sectors):
    """The drive guard, BEFORE the fill (momwire#1029 phase 2b).

    Every other refusal on this route is frozen at construction, so a ticked
    box on the wrong design costs nothing. This one is about the right-hand
    side rather than the deck, and it used to sit inside the Schur step —
    after a fill on `compute_impedance`, and after k fills on a sweep.

    It does not have to. `_feed_drive_and_readout` never reads Z and the
    fill never reads the drive, so the two commute; checking here judges
    EXACTLY the two objects `solve` will apply Z^-1 to (the source vector,
    and the constraint rows), and there is nothing else the solve could
    reach that this does not.
    """
    refuse_if_not_invariant(np.asarray(v, dtype=np.complex128)[:, None], sectors)
    if kcl_A.shape[0]:
        refuse_if_not_invariant(kcl_A.T.astype(np.complex128), sectors)


def _invariant_rows(kcl_A, sectors):
    """Per row: True when it is the same on every sector, bit for bit."""
    r0 = kcl_A[:, sectors[0]]
    ok = np.ones(kcl_A.shape[0], dtype=bool)
    for t in range(1, len(sectors)):
        ok &= np.all(kcl_A[:, sectors[t]] == r0, axis=1)
    return ok


def _sparse_key(row):
    nz = np.flatnonzero(row)
    return nz.tobytes() + row[nz].tobytes()


def _row_orbits(kcl_A, sectors):
    """`(invariant, reps)`: per row, whether it is the same on every sector,
    and one representative row index per orbit of the others — each orbit
    checked to be exactly the N rotated copies of its representative.

    Every row is a +-1 pattern on directional bases, so a rotated copy is
    found by exact comparison."""
    invariant = _invariant_rows(kcl_A, sectors)
    if bool(np.all(invariant)):
        return invariant, []
    n = len(sectors)
    # dof -> its image one sector on; dofs outside every sector (the axial
    # group) are fixed by the rotation.
    step = np.arange(kcl_A.shape[1], dtype=np.int64)
    for s in range(n):
        step[sectors[s]] = sectors[(s + 1) % n]
    by_key = {}
    for r in np.flatnonzero(~invariant):
        by_key.setdefault(_sparse_key(kcl_A[r]), []).append(int(r))
    used = set()
    reps = []
    for r in np.flatnonzero(~invariant):
        r = int(r)
        if r in used:
            continue
        used.add(r)
        reps.append(r)
        image = kcl_A[r]
        for t in range(1, n):
            rotated = np.zeros_like(image)
            rotated[step] = image
            image = rotated
            hit = [q for q in by_key.get(_sparse_key(image), ()) if q not in used]
            if not hit:
                raise RotationalSymmetryRefused(
                    f"rotational symmetry: junction constraint {r} has no "
                    f"rotated copy among the deck's junctions (rotation by "
                    f"{t} of {n} sectors), so the junctions do not rotate "
                    f"with the wires. {_WAY_OUT}"
                )
            used.add(hit[0])
    return invariant, reps


def orbit_constraints(kcl_A, sectors):
    """The constraint rows an INVARIANT solution has to satisfy, one per
    orbit (momwire#1897).

    A KCL row closes one junction. A junction ON the axis is shared by every
    sector (condition 3), so its row is already the same on every sector and
    is kept as it is. A junction OFF the axis — a cage vertical meeting its
    ring — has N rotated copies, and each copy's row lives on one sector's
    dofs only, so no single row is rotation-invariant and the drive guard
    would refuse it.

    For a rotation-invariant solution x the N rows of one orbit say the same
    thing (row t applied to x equals row 0 applied to x), and the dense
    solve's multipliers on them are equal too, so the orbit's N constraints
    and their N multiplier columns are exactly one constraint, the orbit SUM,
    and one column, the same sum. That row is invariant by construction, so
    the harmonic-0 solve serves the deck unchanged. It is the harmonic-0 row
    of `_harmonic_constraints`.

    A matrix whose rows are all invariant is returned AS IS — the same
    object — which is what keeps every deck the route served before
    byte-identical.
    """
    if kcl_A.shape[0] == 0:
        return kcl_A
    invariant, reps = _row_orbits(kcl_A, sectors)
    if not reps:
        return kcl_A
    n = len(sectors)
    rep_of = {r: r for r in reps}
    out = []
    for r in range(kcl_A.shape[0]):
        if invariant[r]:
            out.append(kcl_A[r])
        elif r in rep_of:
            row = kcl_A[r]
            # the axial part, fixed by the rotation, is counted N times
            total = n * row
            block = sum(row[sectors[u]] for u in range(n))
            for u in range(n):
                total[sectors[u]] = block
            out.append(total)
    return np.vstack(out)


def _invariant(rhs, sectors):
    """`refuse_if_not_invariant`'s test, as a bool."""
    try:
        refuse_if_not_invariant(rhs, sectors)
    except RotationalSymmetryRefused:
        return False
    return True


def harmonics_needed(B, kcl_A, sectors):
    """`(0,)` when every port column is rotation-invariant (every port on the
    axis), else every harmonic: a port off the axis, one of N rotated
    copies, drives each of them. The constraints never add one: their orbit
    sums are harmonic-0 rows (`orbit_constraints`), and a harmonic no column
    excites has the zero solution under homogeneous constraints."""
    if B.shape[1] == 0 or _invariant(B, sectors):
        return (0,)
    return tuple(range(len(sectors)))


def harmonic_blocks(solver, Z, sectors, axial, harmonics, row_of=None, plans=None):
    """`{h: LU}`: the factorised block of each harmonic in `harmonics`, from
    the sector-0 rows of the (row-compact) fill (momwire#1897). A harmonic
    in `plans` (`kcl_plans`, the `kcl_nullspace` feature) is factorised
    REDUCED to its constraint rows' null space instead (momwire#1983).

    In the DFT over sectors the radial-radial part of Z is block-diagonal,
    Lambda_h = sum_d C_d exp(+2 pi j h d / N), C_d being sector 0's rows
    against sector d's columns, and only harmonic 0 couples to the axis: the
    axial rows read the SUM of a harmonic's sectors, which vanishes for
    h != 0. So harmonic 0 is the (m + p) block `harmonic_zero_block` builds,
    and every other harmonic is one m x m block — N factorisations of size m
    against one of size N m + p.

    Each Lambda_h is accumulated straight into its own Fortran-ordered
    array and factorised in place, so the route never holds a stack of the
    N blocks next to the fill. The caller drops Z after this returns; the
    solves read only the factors.
    """
    n = len(sectors)
    out = {}
    s0 = sectors[0]
    r_s0 = s0 if row_of is None else row_of[s0]
    m = int(s0.size)
    hs = [h for h in harmonics if h != 0]
    if not hs and 0 not in harmonics:
        return out
    # Lambda_h = sum_t w_ht C_t for every h at once (momwire#1919): per column
    # strip, the (N-1) x N weights against the N gathered strips of C_t, as one
    # product on the seam's matmul. The per-sector `multiply` + `add` passes it
    # replaces were single-threaded numpy over m x m blocks. The strips are
    # independent, so they run on a small pool, one single-threaded product
    # each: a threaded numpy product leaves its BLAS workers spinning, and the
    # factorisations that follow ran 40 % slower for it (measured, Haswell).
    # Strips are m / (N * workers) columns wide, so the gathered stacks are
    # together about one m x m block (the #1902 peak: one gathered block above
    # the accumulators, which are the blocks the factors replace in place).
    # Harmonic 0 rides the same product (a row of ones), straight into the
    # corner of its own F-ordered (m + p) block.
    p = int(axial.size)
    cols = ([0] if 0 in harmonics else []) + hs
    w = np.exp(2j * math.pi * np.outer(cols, np.arange(n)) / n)
    lams = {h: np.zeros((m, m), dtype=np.complex128, order="F") for h in hs}
    K0 = None
    if 0 in harmonics:
        K0 = np.zeros((m + p, m + p), dtype=np.complex128, order="F")
        lams[0] = K0[:m, :m]
    workers = max(1, min(_table_threads(), m))
    cb = max(8, m // (4 * n * workers))

    def _strip(j0):
        j1 = min(j0 + cb, m)
        stack = np.empty((n, m * (j1 - j0)), dtype=np.complex128)
        for t in range(n):
            stack[t] = Z[np.ix_(r_s0, sectors[t][j0:j1])].ravel()
        prod = _lapack.matmul(w, stack)
        del stack
        for i, h in enumerate(cols):
            lams[h][:, j0:j1] = prod[i].reshape(m, j1 - j0)

    starts = range(0, m, cb)
    if workers < 2:
        for j0 in starts:
            _strip(j0)
    else:
        with (
            threadpool_limits(limits=1, user_api="blas"),
            ThreadPoolExecutor(max_workers=workers) as pool,
        ):
            list(pool.map(_strip, starts))
    if K0 is not None:
        del lams[0]
        harmonic_zero_block(solver, Z, sectors, axial, row_of=row_of, K0=K0)
        _fill_report.note_sector_block(solver, K0.shape[0])
        out[0] = _factor(K0, plans, 0)
        del K0
    for h in hs:
        _fill_report.note_sector_block(solver, m)
        out[h] = _factor(lams.pop(h), plans, h)
    return out


def _factor(block, plans, h):
    """Harmonic h's block factorised in place: reduced when `plans` holds
    h, else as it stands."""
    if plans and h in plans:
        return _kcl_nullspace.factor_reduced(block, plans[h], overwrite=True)
    return _lapack.lu_factor_strict(block, overwrite_a=True)


def kcl_plans(solver, kcl_A, sectors, axial, harmonics):
    """`kcl_nullspace` on the sector route (momwire#1983): `{h: Plan}` for
    every harmonic in `harmonics` that carries constraint rows, or None for
    the Schur route (the feature off, no rows, or a harmonic whose rows are
    not of the reducible shape, which is then named on
    `solver.kcl_nullspace_route` as the dense route names its own).

    Harmonic h's rows are `_harmonic_constraints`', whose weights are not
    +-1 (sqrt(N) and DFT phases), hence `plan_weighted`; h != 0 tests with
    the conjugate rows, as `solve_ports`' Schur step does. All or none: one
    unreducible harmonic sends every harmonic through Schur, so the route
    a deck takes is one word."""
    if not getattr(solver, "_kcl_nullspace", False) or kcl_A.shape[0] == 0:
        return None
    rows0, rows_h = _harmonic_constraints(kcl_A, sectors, axial)
    plans = {}
    for h in harmonics:
        rows = rows0 if h == 0 else rows_h(h)
        if rows.shape[0] == 0:
            continue
        p = _kcl_nullspace.plan_weighted(rows, conj_test=h != 0)
        if isinstance(p, str):
            return _kcl_nullspace.record(solver, f"harmonic {h}: {p}")
        plans[h] = p
    if not plans:
        return None
    _kcl_nullspace.record(solver, next(iter(plans.values())))
    return plans


# `_harmonic_constraints` by the digest of its inputs (momwire#1902): the
# rows are geometry only (the KCL rows and the sector map), yet a frequency
# sweep on the route rebuilt them, orbit search and all, at every k.
_CONSTRAINTS_CACHE: OrderedDict = OrderedDict()
_CONSTRAINTS_CACHE_SIZE = 4


def _constraints_key(kcl_A, sectors, axial):
    """A digest of exactly what `_harmonic_constraints` reads: the shape,
    dtype, nonzero positions and values of `kcl_A` (a +-1 pattern, so its
    sparse form is small), and the sector map. One `flatnonzero` pass,
    against the orbit search it stands in for."""
    a = np.ascontiguousarray(kcl_A)
    nz = np.flatnonzero(a)
    h = hashlib.blake2b(digest_size=20)
    h.update(repr((a.shape, a.dtype.str, len(sectors))).encode())
    h.update(nz.astype(np.int64).tobytes())
    h.update(a.ravel()[nz].tobytes())
    for sec in sectors:
        h.update(np.asarray(sec, dtype=np.int64).tobytes())
        h.update(b"|")
    h.update(np.asarray(axial, dtype=np.int64).tobytes())
    return h.digest()


def _harmonic_constraints(kcl_A, sectors, axial):
    """The constraint rows harmonic by harmonic, `(rows0, rows_h)`: the
    rows `_harmonic_constraints_parts` derives, memoised on
    `_constraints_key`. The arrays handed back are read-only, since the
    cache shares them between calls."""
    key = _constraints_key(kcl_A, sectors, axial)
    hit = _CONSTRAINTS_CACHE.get(key)
    if hit is None:
        rows0, a_hat, m = _harmonic_constraints_parts(kcl_A, sectors, axial)
        rows0.setflags(write=False)
        if a_hat is not None:
            a_hat.setflags(write=False)
        hit = (rows0, a_hat, m)
        _CONSTRAINTS_CACHE[key] = hit
        while len(_CONSTRAINTS_CACHE) > _CONSTRAINTS_CACHE_SIZE:
            _CONSTRAINTS_CACHE.popitem(last=False)
    else:
        _CONSTRAINTS_CACHE.move_to_end(key)
    rows0, a_hat, m = hit

    def rows_h(h):
        return a_hat[h] if a_hat is not None else np.zeros((0, m), np.complex128)

    return rows0, rows_h


def _harmonic_constraints_parts(kcl_A, sectors, axial):
    """`(rows0, a_hat, m)`: the parts `_harmonic_constraints` serves.

    `rows0` is harmonic 0's, on its (m + p) unknowns [x_hat_0, x_axial]: an
    invariant row r reads sqrt(N) r_sector . x_hat_0 + r_axial . x_axial,
    and each orbit of the others reads its orbit sum (`orbit_constraints`).

    `a_hat[h]` is harmonic h's rows, on its m unknowns: an orbit whose
    representative row has sector blocks a_u enforces, for its N rotated
    copies together, a_hat_h . x_hat_h = 0 with a_hat_h = sum_u exp(+2 pi j
    h u / N) a_u — the N rows of an orbit ARE its N harmonic rows, under the
    same DFT that block-diagonalises Z. The multiplier columns are the
    conjugate (a_hat_{-h}), since the rows are real.
    """
    n = len(sectors)
    sq = math.sqrt(n)
    m = int(sectors[0].size)
    p = int(axial.size)
    invariant, reps = _row_orbits(kcl_A, sectors)
    inv = np.flatnonzero(invariant)
    rows0 = np.zeros((inv.size + len(reps), m + p), dtype=np.complex128)
    for i, r in enumerate(inv):
        rows0[i, :m] = sq * kcl_A[r, sectors[0]]
        rows0[i, m:] = kcl_A[r, axial]
    blocks = np.zeros((n, len(reps), m), dtype=np.float64)
    for i, r in enumerate(reps):
        if np.any(kcl_A[r, axial]):
            raise RotationalSymmetryRefused(
                f"rotational symmetry: junction constraint {r} joins the "
                f"axial group to the sectors without being shared by every "
                f"sector. {_WAY_OUT}"
            )
        for u in range(n):
            blocks[u, i] = kcl_A[r, sectors[u]]
    rows0[inv.size :, :m] = blocks.sum(axis=0)
    # a_hat[h] = sum_u exp(+2 pi j h u / N) a_u: numpy's inverse DFT, times N.
    a_hat = np.fft.ifft(blocks, axis=0) * n if reps else None
    return rows0, a_hat, m


def _constrained(lu, rhs, rows, cols):
    """`_solve_with_kcl_ports`'s Schur step on one harmonic's factor."""
    if rows.shape[0] == 0:
        return _lapack.lu_solve(lu, rhs)
    sol = _lapack.lu_solve(lu, np.hstack([rhs, cols]))
    r = rhs.shape[1]
    return _kcl_nullspace.schur_step(sol[:, :r], sol[:, r:], rows)


def solve_ports(blocks, B, kcl_A, sectors, axial, plans=None):
    """`_solve_with_kcl_ports` on the sector route (momwire#1897): every port
    column of `B` under the constraints `kcl_A`, through the harmonics
    `blocks` holds (`harmonic_blocks`, chosen by `harmonics_needed`). A
    harmonic in `plans` was factorised reduced (`kcl_plans`), and is solved
    reduced rather than by the Schur step.

    The columns are DFT'd over the sectors, each harmonic is solved under
    its own constraint rows (`_harmonic_constraints`) — the orbits of the
    deck's junctions block-diagonalise the Schur step exactly as the
    rotation block-diagonalises Z, so harmonic h carries one row per orbit
    rather than N — and the harmonics are summed back. Harmonic 0 carries
    the axial unknowns and the invariant rows too.
    """
    n = len(sectors)
    sq = math.sqrt(n)
    m = int(sectors[0].size)
    n_p = B.shape[1]
    rows0, rows_h = _harmonic_constraints(kcl_A, sectors, axial)
    b = np.empty((n, m, n_p), dtype=np.complex128)
    for t in range(n):
        b[t] = B[sectors[t]]
    # b_hat[h] = (1/sqrt N) sum_t exp(-2 pi j h t / N) b_t
    bh = np.fft.fft(b, axis=0) / sq
    xh = np.zeros_like(bh)
    top = np.vstack([bh[0], B[axial]])
    if plans and 0 in plans:
        sol0 = _kcl_nullspace.solve_factored(blocks[0], top, plans[0])
    else:
        sol0 = _constrained(blocks[0], top, rows0, rows0.T.astype(np.complex128))
    xh[0] = sol0[:m]
    for h in blocks:
        if h == 0:
            continue
        if plans and h in plans:
            xh[h] = _kcl_nullspace.solve_factored(blocks[h], bh[h], plans[h])
            continue
        rows = rows_h(h)
        xh[h] = _constrained(blocks[h], bh[h], rows, np.conj(rows).T)
    # x_t = (1/sqrt N) sum_h exp(+2 pi j h t / N) x_hat[h]
    x = np.fft.ifft(xh, axis=0) * sq
    X = np.empty((B.shape[0], n_p), dtype=np.complex128)
    for t in range(n):
        X[sectors[t]] = x[t]
    X[axial] = sol0[m:]
    return X


# Every sector and mirror step reads a wire's unknowns the same way: as its
# RUN, the unknowns' global indices in the wire's own order. A Galerkin
# family's run is the wire's bases (`basis_runs`), a segment-dof family's its
# contiguous segments (`segment_runs`). Over runs, a sector image and a group
# element's image are one step: the image wire's run, taken backwards when
# the image runs the other way (`sector_groups` / `sector_signs` for the
# harmonic route, `run_image` for one element of a mirror group, and
# razor2p's segment map under it).


def basis_runs(wire_basis_global):
    """Each wire's run of a Galerkin family: its kept bases' global indices,
    `wire_basis_global[w] = (kept, l2g)` read through `l2g`."""
    return [
        np.array([int(l2g[i]) for i in range(len(kept))], dtype=np.int64)
        for kept, l2g in wire_basis_global
    ]


def segment_runs(seg_first, n_segs):
    """Each wire's run of a segment-dof family: the contiguous segments from
    `seg_first[w]` up to the next wire's first, `n_segs` closing the last."""
    first = np.asarray(seg_first, dtype=np.int64)
    stop = np.append(first[1:], np.int64(n_segs))
    return [np.arange(first[w], stop[w], dtype=np.int64) for w in range(first.size)]


def sector_groups(solver, runs, n_total):
    """`(sectors, axial)` over `runs`: one global-index array per sector
    image, and the axial group's. Member c of sector s contributes its run,
    backwards when it runs opposite to its sector-0 wire
    (`SectorMap.reversed`)."""
    smap = solver._rotational_map
    rev = smap.reversed
    sectors = []
    for s in range(smap.n_sectors):
        idx = [
            runs[w][::-1] if rev and rev[s][c] else runs[w]
            for c, w in enumerate(smap.sectors[s])
        ]
        sectors.append(np.concatenate(idx) if idx else np.zeros(0, np.int64))
    on_sector = np.zeros(int(n_total), dtype=bool)
    for idx in sectors:
        on_sector[idx] = True
    return sectors, np.nonzero(~on_sector)[0].astype(np.int64)


def sector_signs(solver, runs, n_total):
    """`D` over `runs`: -1 on every unknown of a member drawn the other way,
    +1 elsewhere; None when no member is."""
    smap = solver._rotational_map
    if not smap.reversed:
        return None
    D = np.ones(int(n_total), dtype=np.float64)
    for s, row in enumerate(smap.reversed):
        for c, back in enumerate(row):
            if back:
                D[runs[smap.sectors[s][c]]] = -1.0
    return D


def run_image(runs, wire_perm, wire_flip, wires, n_total, mismatch):
    """`(img, flip)` of one group element over the unknowns of `wires`: wire
    w's run carried onto wire `wire_perm[w]`'s, backwards when
    `wire_flip[w]`, and `flip` True there; -1 and False off `wires`. An
    image run of another length raises `mismatch(w, u, n_w, n_u)`, each
    caller's own refusal."""
    img = np.full(int(n_total), -1, dtype=np.int64)
    flip = np.zeros(int(n_total), dtype=bool)
    for w in wires:
        d = runs[w]
        u = int(wire_perm[w])
        t = runs[u]
        if t.size != d.size:
            raise mismatch(w, u, d.size, t.size)
        back = bool(wire_flip[w])
        img[d] = t[::-1] if back else t
        flip[d] = back
    return img, flip


def dof_groups(solver, wire_basis_global, n_basis_total):
    """`(sectors, axial)`: one global-index array per sector image, and
    the axial group's.

    `sectors[s][i]` and `sectors[t][i]` are the SAME basis, of the same
    wire of the same orbit, under the rotation — gate S-0 pins that
    bijection dof by dof (kind, local index, end position and junction all
    match at equal position), and it is what lets row `i` of sector 0
    stand for its N images. `s` is only a label: the route sums a row over
    a source dof's whole orbit, so relabelling the sectors cannot change
    anything it computes.

    A member that runs opposite to its sector-0 wire (`SectorMap.reversed`,
    momwire#1897) lists its bases backwards: on a mesh that is the mirror
    of sector 0's, its basis i from the far end is the image of sector 0's
    basis i. Its current runs the other way too, which is `dof_signs`.
    """
    return sector_groups(solver, basis_runs(wire_basis_global), n_basis_total)


def dof_signs(solver, wire_basis_global, n_basis_total):
    """`D`, the +-1 per dof that turns the deck's bases into the ROTATED
    ones, or None when no member runs backwards (every deck before
    momwire#1897, which then sees none of this).

    A wire drawn the other way carries the same physical current with the
    opposite sign, so rotating sector 0's basis onto it gives MINUS its own
    basis. In the signed bases f~ = D f the operator is block-circulant
    again: Z~ = D Z D, the drive D v, the constraint rows A D, and the
    coefficients x = D x~. The route solves in those bases and signs back,
    every step exact, since D is a sign. Sector 0 and the axial group are
    never flipped, so the rows the fill holds keep their sign and only the
    columns of Z need it.
    """
    if not solver._rotational_map.reversed:
        return None
    return sector_signs(solver, basis_runs(wire_basis_global), n_basis_total)


def segment_groups(solver, seg_first, n_segs):
    """`(sectors, axial)` for a family whose unknowns are its SEGMENTS
    (momwire#1912: the point-matched sinusoidal solver, one three-term basis
    and one match point per segment) — `dof_groups` with the segment as the
    dof (`segment_runs`).

    `sectors[s][i]` and `sectors[t][i]` are the same segment of the same
    wire of the same orbit under the rotation, so the basis CENTRED on it
    and the match point AT its centre are both images of sector 0's — the
    one fact the block-circulant reading of a point-matched Z needs, since
    rows and columns are indexed by the same segments.

    A member drawn the other way (`SectorMap.reversed`) lists its segments
    backwards: condition 3 has already held its per-edge counts to the
    mirror of sector 0's, so its segment i from the far end is the image of
    sector 0's segment i. Its basis and its match-point tangent both run the
    other way too, which is `segment_signs`.

    Unlike `dof_groups`, this checks the sectors' sizes itself (there a
    caller that needs them equal checks, as `_substructure` does).
    """
    sectors, axial = sector_groups(solver, segment_runs(seg_first, n_segs), n_segs)
    sizes = {int(x.size) for x in sectors}
    if len(sizes) != 1:
        raise AssertionError(f"sector segment counts differ: {sorted(sizes)}")
    return sectors, axial


def segment_signs(solver, seg_first, n_segs):
    """`dof_signs` for a segment-dof family (momwire#1912): -1 on every
    segment of a member drawn the other way, None when there is none.

    The three-term basis on a segment is written along that segment's own
    tangent, and so is the point-matched row (the tangential field at its
    centre): reversing a wire flips both, so rotating sector 0's basis onto
    it gives MINUS its own, and the same for the row. The operator in the
    signed bases is D Z D; sector 0 and the axial group are never flipped,
    so the rows the route fills keep their sign and only the columns need
    it, exactly as on the Galerkin family."""
    if not solver._rotational_map.reversed:
        return None
    return sector_signs(solver, segment_runs(seg_first, n_segs), n_segs)


def observer_rows(solver, geom):
    """The observer segments one sector's fill needs: sector 0's wires and
    every axial wire. No basis straddles two wires (S-0's S0a), so a
    whole-wire segment set is exactly a whole-dof row set."""
    smap = solver._rotational_map
    seg_off = geom["seg_offsets"]
    per_wire = geom["per_wire"]
    runs = [
        np.arange(seg_off[w], seg_off[w] + per_wire[w]["n_total"])
        for w in (*smap.sectors[0], *smap.axial)
    ]
    return np.sort(np.concatenate(runs))


def harmonic_zero_block(solver, Z, sectors, axial, row_of=None, K0=None):
    """The harmonic-0 block and its consistency reading.

    `Z` is the square fill, or with `row_of` the ROW-COMPACT one
    (momwire#1132): basis row m held at row `row_of[m]`. Only sector 0's rows
    and the axial rows are read either way, so the gathers below are the
    same numbers from either shape.

    An on-axis drive is rotation-invariant, so the solution is too and
    only harmonic 0 is ever excited (`PLAN.md` §2, measured at F4). In the
    DFT over sectors the radial-radial part is block-diagonal with
    Lambda_h = sum_d C_d exp(+2 pi j h d / N), and harmonic 0 is the only
    block that couples to the axis:

        K_0 = [[Lambda_0, sqrt(N) B], [sqrt(N) C, Z_MM]]

    with c_hat_0 = sqrt(N) c_sector. Lambda_0 = sum_d C_d is the ROW SUM
    of sector 0's rows over every sector's columns, so it needs no
    labelling; B is sector 0's axial columns. The axis-against-sector
    block is the SUM of the N copies scaled by 1/sqrt(N) — using the sum
    rather than one copy averages their roundoff, and their spread is a
    free check on the sector assignment (they are not bit-identical:
    rotated copies round differently).

    `K0`, when given, is the (m + p) x (m + p) array to fill, whose upper-left
    m x m block already holds Lambda_0 (`harmonic_blocks` accumulates it with
    the other harmonics' sum, momwire#1919); the sector rows are then not
    gathered again.
    """
    n = len(sectors)
    m = int(sectors[0].size)
    p = int(axial.size)
    s0 = sectors[0]
    sq = math.sqrt(n)
    # The rows the gathers read, where they live in `Z`.
    r_s0 = s0 if row_of is None else row_of[s0]
    r_ax = axial if row_of is None else row_of[axial]
    if K0 is None:
        K0 = np.empty((m + p, m + p), dtype=np.complex128)
        lam0 = Z[np.ix_(r_s0, sectors[0])].copy()
        for t in range(1, n):
            lam0 += Z[np.ix_(r_s0, sectors[t])]
        K0[:m, :m] = lam0
    K0[:m, m:] = sq * Z[np.ix_(r_s0, axial)]
    c_0 = Z[np.ix_(r_ax, sectors[0])]
    c_sum = c_0.copy()
    worst = 0.0
    scale = float(np.max(np.abs(c_0))) if c_0.size else 1.0
    for t in range(1, n):
        c_t = Z[np.ix_(r_ax, sectors[t])]
        worst = max(worst, float(np.max(np.abs(c_t - c_0))))
        c_sum += c_t
    K0[m:, :m] = c_sum / sq
    K0[m:, m:] = Z[np.ix_(r_ax, axial)]
    solver._rotational_copy_spread = worst / max(scale, 1e-300)
    return K0, m, p


def solve(solver, Z, v, kcl_A, sectors, axial, row_of=None):
    """The constrained solve through K_0 — `_solve_with_kcl`'s Schur step
    with the sector inverse in place of the dense one.

    The Schur algebra only ever applies Z^-1 to `v` and to the constraint
    rows, and BOTH are rotation-invariant for an on-axis drive: the gap
    source vector is supported on the feed's own axial wire, and the hub's
    KCL row carries the same +1 on every sector's directional basis. That
    is asserted rather than assumed — a right-hand side with content in
    another harmonic would need the other N-1 blocks, which this route
    does not build.

    `row_of` is `harmonic_zero_block`'s: set when `Z` is row-compact.

    With `kcl_nullspace` on (momwire#1983) the constraints are eliminated
    from K_0 before its factor instead, on harmonic 0's rows (`kcl_plans`):
    the dense route's reduction, in the harmonic basis.
    """
    n = len(sectors)
    sq = math.sqrt(n)
    K0, m, _p = harmonic_zero_block(solver, Z, sectors, axial, row_of=row_of)
    plans = kcl_plans(solver, kcl_A, sectors, axial, (0,))
    if plans is not None:
        _fill_report.note_sector_block(solver, K0.shape[0])
        # `kcl_nullspace` (momwire#1983): K_0 reduced to the null space of
        # harmonic 0's rows, which for an invariant drive are all the rows.
        # The same two guards as `z_inv` below, for the same callers.
        refuse_if_not_invariant(v[:, None].astype(np.complex128), sectors)
        refuse_if_not_invariant(kcl_A.T.astype(np.complex128), sectors)
        top = np.concatenate([sq * v[sectors[0]], v[axial]])
        sol = _kcl_nullspace.solve_reduced(K0, top, plans[0], overwrite=True)
        out = np.empty(v.shape[0], dtype=np.complex128)
        per_sector = sol[:m] / sq
        for t in range(n):
            out[sectors[t]] = per_sector
        out[axial] = sol[m:]
        return out
    _fill_report.note_sector_block(solver, K0.shape[0])
    lu = _lapack.lu_factor_strict(K0, overwrite_a=True)

    def z_inv(rhs):
        rhs = np.asarray(rhs, dtype=np.complex128).reshape(rhs.shape[0], -1)
        # Kept here as well as in `check_drive` (momwire#1029 phase 2b), and
        # not as belt and braces: this is the guard for every caller that
        # reaches the solve directly — `BSplineSolver._rotational_solve` and
        # the scratch harnesses that drive it — where no `compute_impedance`
        # has run the early one.
        refuse_if_not_invariant(rhs, sectors)
        r0 = rhs[sectors[0]]
        top = np.vstack([sq * r0, rhs[axial]])
        sol = _lapack.lu_solve(lu, top)
        out = np.empty((rhs.shape[0], rhs.shape[1]), dtype=np.complex128)
        per_sector = sol[:m] / sq
        for t in range(n):
            out[sectors[t]] = per_sector
        out[axial] = sol[m:]
        return out

    w = z_inv(v[:, None])[:, 0]
    if kcl_A.shape[0] == 0:
        return w
    X = z_inv(kcl_A.T.astype(np.complex128))
    return _kcl_nullspace.schur_step(w, X, kcl_A)


def sector_fill(solver, geom, supp_seg, polys, sectors, axial, n_basis_total):
    """`(Z, row_of)`: the fill of sector 0's rows and the axial rows against
    every source — the route's one heavy call, shared by `compute_impedance`
    and `compute_port_solution`. `row_of` is None for the square
    destination."""
    rows = observer_rows(solver, geom)
    _fill_report.note_sector_rows(solver, rows.size, geom["n_segs_total"])
    # `_compute_Z_operator` takes `rows=` on both of its fills: the buried one
    # (momwire#1029) and, since momwire#1131, the above-ground one -- so the
    # route serves an elevated or surface screen through the same call.
    if not COMPACT_Z:
        Z = solver._compute_Z_operator(geom, supp_seg, polys, rows=rows)
        row_of = None
    else:
        # momwire#1132: only the rows the solve reads are ever allocated. The
        # square destination this replaced was fully resident for a 90-row
        # write (huge pages, column-major), 59 % of the 150-radial peak.
        Z, held = solver._compute_Z_operator(
            geom, supp_seg, polys, rows=rows, compact=True
        )
        want = np.union1d(sectors[0], axial)
        if not np.array_equal(held, want):
            raise AssertionError(
                "the compact fill holds a different row set than the sector "
                f"solve reads ({held.size} rows against {want.size})"
            )
        row_of = np.full(n_basis_total, -1, dtype=np.int64)
        row_of[held] = np.arange(held.size, dtype=np.int64)
    return Z, row_of


def compute_impedance(solver):
    """`compute_impedance` on the sector route (momwire#1029).

    One fill of sector 0's rows plus the axial rows against EVERY source,
    one (m + p) solve whatever N is, and the coefficients reassembled in
    the dense ordering — so `element_currents` and the far readout need no
    new code, and the caller cannot tell which route produced the vector.
    """
    if solver._rotational_map.group is not None:
        from . import _mirror_symmetry

        return _mirror_symmetry.bs2_compute_impedance(solver)
    if solver._rotational_map.split is not None:
        from . import _substructure

        return _substructure.bs2_compute_impedance(solver)
    geom = solver._build_geometry()
    supp_seg, polys, kcl_A, wire_knots, wire_basis_global = (
        solver._build_basis_polynomials(geom)
    )
    n_basis_total = supp_seg.shape[0]
    sectors, axial = dof_groups(solver, wire_basis_global, n_basis_total)
    # The drive is built BEFORE the fill so its refusal lands before one
    # (momwire#1029 phase 2b). Neither reads the other, and the fill is the
    # expensive half, so this is the order that makes every refusal on the
    # route cost milliseconds — on a sweep as much as on one solve.
    v, port_vectors, _vpf_T, all_voltages, kcl_con = solver._feed_drive_and_readout(
        geom, wire_knots, wire_basis_global, n_basis_total, kcl_A
    )
    # Members drawn backwards (momwire#1897) are solved in the signed bases
    # `dof_signs` describes; None, and nothing below is touched.
    D = dof_signs(solver, wire_basis_global, n_basis_total)
    if D is not None:
        v = D * v
        kcl_con = kcl_con * D[None, :]
    # An off-axis junction's N rows become their one invariant orbit sum
    # (momwire#1897); a deck with every junction on the axis gets its own
    # matrix back unchanged.
    kcl_con = orbit_constraints(kcl_con, sectors)
    check_drive(v, kcl_con, sectors)
    solver._checkpoint()  # after geometry/basis/drive, before the one-sector fill
    Z, row_of = sector_fill(
        solver, geom, supp_seg, polys, sectors, axial, n_basis_total
    )
    if D is not None:
        Z *= D[None, :]
    solver._checkpoint()  # before the harmonic-0 solve
    coeffs = solve(solver, Z, v, kcl_con, sectors, axial, row_of=row_of)
    del Z
    if D is not None:
        coeffs = D * coeffs
    return solver._per_feed_z(coeffs, port_vectors, all_voltages), coeffs


def compute_impedance_swept(solver, k_array, z_out):
    """`compute_impedance_swept` on the sector route (momwire#1029 phase 2b).

    A LOOP, and that is the honest shape rather than a shortcut: the route's
    fill is `_compute_Z_operator` under `rows=`, which has no k axis to
    batch over, so the sweep is one sector fill and one (m + p) solve per
    frequency. On a buried deck nothing is given up by looping — the dense
    sweep is a loop there too (`_swept_batched_available` needs
    `ground_eps is None`). On a free-space or PEC screen (momwire#1131) the
    dense sweep CAN batch, and the route still loops: its per-k fill is the
    (m + p)-row one, which is the saving the route exists for.

    THE CONTRACT IS THE DENSE PATH'S, not a second spelling of it: `z_out` is
    the caller's own allocation — (n_k,) for one port, (n_k, n_ports)
    otherwise, complex128 — and this fills it through the same `z_out[i] = z`
    line. So does the frequency triple: `_k_restored` puts k, omega and
    wavelength back the way the dense sweep does, including on a refusal part
    way through.

    No `same_edge_prep`. `_compute_Z_operator` ignores the hoist on its
    buried branch, so building it would be work no fill can read — measured
    as pure cost on the dense sweep of a buried deck too, which is a separate
    finding and not this route's to fix. The above-ground `rows=` fill
    (momwire#1131) would read one; it is not built here yet, so an
    above-ground route sweep rebuilds each same-edge block per k.
    """
    with solver._k_restored():
        for i, kk in enumerate(k_array):
            solver._checkpoint()  # top of each frequency iteration
            solver._set_k(kk)
            z, _ = compute_impedance(solver)
            z_out[i] = z
    return z_out


def compute_port_solution(solver):
    """`compute_port_solution` on the sector route (momwire#1897).

    Every port solved from ONE row-compact fill, as the dense entry does from
    one square one: `(Y, X, pieces)` with `Y = B^T X` and `X` in the dense
    ordering, so the caller wraps them in the same `PortSolution` the dense
    path returns and nothing downstream (the readout, a load stamped on a
    port, `element_currents`) can tell the routes apart. `pieces` is the
    basis build the wrapper needs.

    This is what a loaded deck needs: its loads are ports, stamped onto Y by
    the consumer's port algebra, so a deck with N identical loaded posts is
    a 1 + N port solve whose posts are off the axis. Condition 4 has already
    held the port set to the rotation, and `solve_ports` takes each column
    through the harmonics it needs.
    """
    if solver._rotational_map.group is not None:
        from . import _mirror_symmetry

        return _mirror_symmetry.bs2_compute_port_solution(solver)
    if solver._rotational_map.split is not None:
        from . import _substructure

        return _substructure.bs2_compute_port_solution(solver)
    geom = solver._build_geometry()
    supp_seg, polys, kcl_A, wire_knots, wire_basis_global = (
        solver._build_basis_polynomials(geom)
    )
    n_basis_total = supp_seg.shape[0]
    sectors, axial = dof_groups(solver, wire_basis_global, n_basis_total)
    B, kcl_con = solver._port_columns(
        geom, wire_knots, wire_basis_global, n_basis_total, kcl_A
    )
    D = dof_signs(solver, wire_basis_global, n_basis_total)
    Bt, kcl_t = (B, kcl_con) if D is None else (D[:, None] * B, kcl_con * D[None, :])
    harmonics = harmonics_needed(Bt, kcl_t, sectors)
    solver._checkpoint()  # after geometry/basis/ports, before the one-sector fill
    Z, row_of = sector_fill(
        solver, geom, supp_seg, polys, sectors, axial, n_basis_total
    )
    if D is not None:
        Z *= D[None, :]
    plans = kcl_plans(solver, kcl_t, sectors, axial, harmonics)
    blocks = harmonic_blocks(
        solver, Z, sectors, axial, harmonics, row_of=row_of, plans=plans
    )
    del Z
    solver._checkpoint()  # before the harmonic solves
    X = solve_ports(blocks, Bt, kcl_t, sectors, axial, plans=plans)
    if D is not None:
        X = D[:, None] * X
    Y = _lapack.matmul(B.T, X)
    pieces = (geom, supp_seg, polys, wire_knots, wire_basis_global, n_basis_total)
    return Y, X, pieces
