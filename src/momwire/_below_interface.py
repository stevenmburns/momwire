"""The below-interface family's plumbing, as functions of DATA (momwire#980
step C, part 1).

Everything a solver needs to decide *whether* and *how* to fill a deck with
wires below the ground plane, and nothing about *what* it fills with: the
crossing-junction scope, the node-mesh advisory's arms, the field-form
quadrature nodes, the grid extents and the named refusals. `BSplineSolver`
grew all of this for the momwire#553 serve and `RazorSolver` copied the
scope half of it for #813; the sinusoidal-Galerkin serve (#980) would have
been the third copy. It is one module instead, and each solver keeps thin
wrappers that hand in its own state.

Two rules, both gated:

* **No solver here.** Every function takes polylines, geometry columns,
  flags and scalars. `tests/test_below_interface_980.py` collects every
  attribute access in this module from the AST and asserts none is a solver
  method or field — the same gate `_crossing_fill` has carried since #801.
* **Bit identity.** The bodies are the solver methods' own, moved, not
  rewritten: the buried, crossing, transmitted and razor suites pin every
  number they pinned before the move.

What deliberately stays with the solvers: the `_wire_media` cache (the memo
is per instance and the labels come from `_medium_spec` already), the
`CrossingContext` adapter (it names the basis — polynomials for bspline and
razor, a sampler for SG), and the moment-shaped fills. The pair-extents
walks the plan reads are handed in as `pair_extents` (production passes
`_below_geometry`'s, looked up at call time so their tests can monkeypatch
them there), which keeps the accelerated kernels out of this module.
"""

from __future__ import annotations

import math
from typing import Callable, NamedTuple

import numpy as np

from . import (
    _crossing_fill,
    _ground_spec,
    _medium_spec,
    _sommerfeld,
    _sommerfeld_below,
    _sommerfeld_transmitted,
)
from ._quadrature import leggauss
from ._vec3 import norm3

# Gauss order for the buried fill's THREE field-form blocks. See
# `n_qp_buried_field` for the measurement that set it (momwire#553's fifth
# inversion, measured at ε̃ = 1 against the free-space block).
N_QP_BURIED_FIELD = 6

# ...and for the below/below REMAINDER block alone since momwire#1752 S1
# (Steve, 10-28): 3, the order `n_qp_buried_field`'s own measurement says a
# remainder is served by (the 6 is the CROSS block's, whose integrand is the
# whole field and falls like 1/R^3). The block's grazing pairs are still
# raised past it by the #1672 rule, now keyed off this base. Measured in the
# PR: Z_in moves at most 6e-4 ohm at the decks' own mesh, against a mesh error
# of ohms; razor2p's below remainder reads 3 source nodes a segment too.
N_QP_BELOW_REMAINDER = 3

# The named refusals a buried deck may draw. Every one names the geometry AND
# the limit in the same sentence, because the two buried Sommerfeld families
# refuse rather than clamp — there is no negligible tail to freeze below the
# interface — and a serve-time refusal with no numbers in it is not
# actionable. `bs2` re-exports them under its historical `_BURIED_*`
# names for `_couplings` and the tests.
BURIED_ENRICHMENT_REFUSAL = (
    "use_singular_enrichment=True + a wire below the ground plane is not "
    "served: the enrichment DOFs are a SECOND kernel implementation with "
    "their own quadrature over the s^(-1/2) shapes, in C++ with a `double k` "
    "and in a numpy twin, and neither carries an in-medium wavenumber or the "
    "buried image and remainder blocks (momwire#553 U5 widens the polynomial "
    "moment fill only). Solve the buried deck without singular enrichment"
)
BURIED_EXTENDED_KERNEL_REFUSAL = (
    "extended_kernel=True + a wire below the ground plane is not served: the "
    "extended kernel extends every pair of the geometry, and momwire#553 "
    "measured neither what that means for a pair spanning two media (the "
    "tube expansion's O(a^2) term is written at one wavenumber) nor for the "
    "image of a buried source, which lands in the OTHER medium. "
    "Solve the buried deck with extended_kernel=False, which is the default"
)
# momwire#1170 stage 0. The B-spline family no longer draws the refusal
# above: it serves the extended kernel on the pairs whose two segments are
# both above ground and keeps the reduced kernel on every pair that touches
# a buried segment. This sentence is what that family DECLARES in the
# refusal's place (`Capabilities.partials`) and what its advisory opens with,
# so a consumer reads one statement of what "extended" means on such a deck.
BURIED_EXTENDED_KERNEL_ABOVE_ONLY = (
    "extended_kernel=True + a wire below the ground plane is served in part: "
    "the extended kernel acts on the pairs whose two segments are both above "
    "the ground plane (and on their images), and every pair that touches a "
    "segment below it keeps the reduced kernel, because the extended kernel "
    "in the lower medium and across the interface is not derived yet "
    "(momwire#1170). A wire that crosses the plane at a junction changes "
    "kernel there"
)


class ExtendedKernelAboveGround(UserWarning):
    """`extended_kernel=True` on a deck with buried wires acted on the
    above-ground pairs only (momwire#1170 stage 0): the buried wires kept the
    reduced kernel. Raised once per solver, at its first buried fill."""


def extended_kernel_above_advisory(wire_extended):
    """The advisory for a mixed-kernel buried solve: the declared sentence,
    then WHICH wires kept the reduced kernel, by 0-based solver wire index.

    `wire_extended` is `BSplineSolver.extended_kernel_wires()`'s tuple."""
    reduced = [i for i, on in enumerate(wire_extended) if not on]
    shown = ", ".join(str(i) for i in reduced[:12])
    if len(reduced) > 12:
        shown += f", ... ({len(reduced)} in all)"
    return (
        f"{BURIED_EXTENDED_KERNEL_ABOVE_ONLY}. On this deck {len(reduced)} of "
        f"{len(wire_extended)} wires are below the plane and kept the reduced "
        f"kernel (wire index {shown})"
    )


BURIED_DENSE_BUDGET_REFUSAL = (
    "a deck with buried wires is filled through the DENSE moment tensor on "
    "this build and this one does not fit: {n} segments need about {need:.0f} "
    "MB per tensor against a swept_mem_mb budget of {budget} MB. The chunked "
    "fill+assemble route (momwire#915) needs the windowed C++ assemblers' "
    "complex-eps twins, which this accelerator build does not export, so the "
    "fill refuses rather than silently truncating the medium. Rebuild the "
    "accelerators, raise swept_mem_mb, or mesh the deck coarser"
)
BURIED_GRAZING_REFUSAL = (
    "this deck's buried wires reach a below/below pair elevation of "
    "theta = {th:.4g} deg among the pairs inside the cap, below the "
    "{floor:g} deg grazing floor the below/below surfaces are tabulated from "
    "(the pair's two depths add to {depth:.4g} m, and theta = atan2(depth "
    "sum, horizontal separation)). The floor is asked only of pairs inside "
    "the cap — image distance R1 within "
    f"{_sommerfeld_below._SOMM_BELOW_R1_CAP_LAMBDA_M:g} in-medium "
    "wavelengths, the pairs whose remainder is evaluated; past it the "
    "remainder is served as zero (momwire#1053, #1187). "
    "Below the floor the surfaces carry the lateral wave's LOGARITHMIC "
    "structure — measured drift 1.1 to 3.3 of scale between 2 and 0.05 deg — "
    "which no uniform lattice resolves, and theta = 0 has no node at all "
    "because h = 0 leaves the tail without its exponential decay. Bury the "
    "wires deeper, shorten them, or wait for the log-spaced grazing band "
    "(momwire#553 U2's recorded follow-up)"
)
BURIED_CROSS_RANGE_REFUSAL = (
    "this deck's cross-medium pairs reach an observer radius of R = {r:.6g} m "
    "({wl:.3g} free-space wavelengths) about a buried source's ground "
    "projection, past the {cap:.6g} m ({capwl:g} free-space wavelengths) the "
    "transmitted family is tabulated to. The transmitted integral is the "
    "WHOLE field above a buried source, not a remainder, so there is no "
    "negligible tail to freeze and no honest clamp. Extending the log-R axis "
    "costs 7 rows per doubling of range, but each extension is a measurement "
    "first: past 2 free-space wavelengths the theta step had to halve to hold "
    "the table's accuracy (momwire#2214), and range past this cap has not "
    "been measured. Extrapolating past it is not honest. Shorten the wires "
    "above the ground or bring the buried part nearer them"
)
BURIED_DEPTH_REFUSAL = (
    "this deck buries a wire {d:.6g} m down, past the {cap:.6g} m "
    "({capwl:g} in-medium wavelengths, lambda_m = {lam_m:.4g} m) the "
    "transmitted family's z' ladder reaches. Beyond a quarter lambda_m the "
    "two-ray (lambda_1/lambda_2 saddle) structure of the transmitted "
    "integral returns and the single e^(-j k_m |z'|) divide-out the whole "
    "ladder architecture rests on no longer flattens it (momwire#524 phase 0 "
    "measured >33 nodes over the deep range at every soil, and a spherical-"
    "phase divide is no better). Bury the wire shallower: this cap is "
    "permanent (momwire#666), because extending the ladder would cost about "
    "8 extra rungs per additional quarter lambda_m, each rung a full "
    "(R, theta) fill"
)
BURIED_CROSS_GRAZING_REFUSAL = (
    "this deck's cross-medium pairs reach an observer elevation of "
    "theta = {th:.4g} deg, below the {floor:.4g} deg this transmitted grid "
    "can pay for. That floor is a COST law rather than a physics one: the "
    "transmitted tail is panelled on the J0(lam rho) zeros and must reach "
    "lam ~ 35/(z + |z'|), so a node costs about 16*cot(theta_true) panels, "
    "and at this deck's range {r:.6g} m over a shallowest buried depth of "
    "{depth:.6g} m the bottom row runs out of budget. A truncated tail here "
    "does NOT degrade gracefully — the acceleration fallback was measured "
    "4.5e+3 relative wrong — so it refuses. Raise the above-ground wires "
    "clear of the plane, bury the wires deeper, or shrink the deck's extent"
)


# ---------------------------------------------------------------------------
# media and junction scope
# ---------------------------------------------------------------------------


def lower_medium(ground_eps, ground_model):
    """Whether this ground has a HALF-SPACE below the interface — a medium
    with a wavenumber of its own, not just a boundary condition. Exactly the
    Sommerfeld ground. `_ground_spec.ground_config` answers the same
    question in its own vocabulary (`mode == "compose"`), but it needs an ω
    to fold ε̃ at and this one is asked at geometry time."""
    return ground_eps is not None and ground_model == "sommerfeld"


def grounded_junction_ends(polylines, ground_z, groups):
    """The `(wire, "start"|"end")` pairs that participate in a junction
    whose shared point lies IN the ground plane — the crossing-junction
    exemption `_medium_spec.wire_media` keys on (momwire#524 phase 2).

    Pure geometry: no media labels yet (the labels are what this feeds).
    Which of those junctions actually SPAN the interface, and whether the
    deck is inside the crossing serve's scope, is `crossing_junctions`'
    question, asked after the labels exist. The two conditions
    (momwire#698, #700 — at least two members, at least one reaching above
    the plane) live in `_medium_spec.grounded_crossing_exemption`; the two
    trunks differ only in where `groups` comes from — declared (bspline) or
    detected (razor) — and momwire#700 is what two copies of the geometry
    cost.
    """
    if ground_z is None:
        return frozenset()
    return _medium_spec.grounded_crossing_exemption(polylines, ground_z, groups)


def grounded_junctions(polylines, ground_z, groups):
    """Indices of junctions whose shared point lies in the ground plane.

    Their KCL row (Σ signed outflows = 0) is dropped: at a grounded node
    current may flow into the ground stake (completed by the image), so
    enforcing closure among the real wires alone would be wrong physics."""
    if ground_z is None or not groups:
        return frozenset()
    grounded = set()
    for j_idx, jw in enumerate(groups):
        w, end = jw[0]
        pl = polylines[w]
        pt = pl[0] if end == "start" else pl[-1]
        if abs(pt[2] - ground_z) <= _ground_spec.ground_touch_tol(pl):
            grounded.add(j_idx)
    return frozenset(grounded)


# The closest two crossing nodes the crossing serve completes:
# `crossing_node_floor(a) = max(MIN_CROSSING_NODE_SEPARATION_M,
# MIN_CROSSING_NODE_SEPARATION_RADII * a)`, `a` the largest wire radius among
# both nodes' members (momwire#2314, `scratch/2314-floor/`). The C++ fronts
# read both constants from `_crossing_node_floor.h`.
#
# The metre term is #2209's, and #2314 measured what moves it. Over wire
# radius a = 0.25, 1, 4, 10 mm, node-adjacent segments 0.0125-0.1 m and 7 and
# 21 MHz, razor2p's rate gate (below) holds at 0.02 m in 23 of 24 cells (2.99
# in the 24th) and fails at 1/64 m in every one: neither a, nor the segment
# at the node, nor the wavelength moves it. Refining the segments ALONG the
# two wires' parallel run does (2x holds it to 1/64 m), so the term is a mesh
# length on #2209's deck family, about 0.04 of its 0.5 m far segments. It
# stays in metres here until that ratio is measured on more than one family.
#
# The radius term is #2314's. On the thick-wire rungs (d = 2.25a to 16a,
# a = 4, 10, 20 mm, 7 MHz) the study first found the two-node collapse below
# holding bs2 at its class floor only down to 8a (a = 4 mm, 0.05 m node
# segments: 1.11x the floor at 6a, 1.9x at 4a, 10x at 2.5a), and set ten radii
# as that 8a envelope rounded up. Re-run on main after bs2's graded close-pair
# rule (momwire#2296), that collapse holds to 2.25a at 4 and 10 mm; what is
# left is 5a (bs2's collapse at a = 20 mm, 0.05 m node segments) and razor2p's
# rate gate at 4a (a = 4 mm); the soil gaps hold to 2.25a. Six radii is that
# 5a envelope rounded up, approved 2026-12-19 in place of ten
# (`scratch/2314-floor/PLAN.md`, Amendment 5 and its addendum). The two terms
# meet at a = 0.02 / 6 m (about 3.33 mm), so every thinner wire keeps 0.02 m
# as before. The metre term alone served wires whose surfaces touch (a =
# 10 mm at 0.02 m) or overlap (thicker); six radii refuses them.
#
# Not a crossing limit, so not in the floor: razor2p's agreement with the
# licensed NEC-5 (black box) on the same two rods falls as d/a does (0.3 % at
# 8a, 1 % at 4a, 3 % at 2.5a, one curve for a = 1 to 20 mm), but it falls the
# same way in FREE SPACE, with no crossing node at all: it is the
# close-parallel-wire regime of the thin-wire kernel.
#
# #2209's gates, on `two_node_deck`'s pairs (node-adjacent segments 0.05 m,
# a = 1 mm; `scratch/2209-many-radials/` from 8 m to 0.25 m,
# `scratch/2209-floor/` below it):
#
# * The two-node ε̃ = 1 collapse (antennaknobs plan U9 (b), PB4) holds bs2's
#   2x2 Z at its one-node class floor against the free-space two-wire truth —
#   2.024e-4 Ω at 8 m, 2.057e-4 at 0.25 m, 2.086e-4 at 0.05 m, 1.895e-4 at
#   0.02 m and 9.7e-5 at 0.01 m, while Z12 moves 480 Ω; sg's holds at its own
#   level (3.0e-5 Ω) from 2 m down to 1e-4 m. razor2p's collapse is
#   structural (its node term is zero at ε̃ = 1), so soil A's reference-free
#   gates carry it:
# * the bs2-vs-razor2p 2-port Z gap shrinks ≤ 0.55x per doubling at every
#   rung down to 5 mm (sg's the same, down to 1e-6 m);
# * razor2p's 2-port non-reciprocity falls ≥ 3.0x per doubling at the
#   finest doubling (m 8 -> 16) down to 0.02 m (3.04 there). Below 0.25 m the
#   approach is slower at coarse m — the m 1 -> 2 ratio is 2.75 at 0.10 m —
#   because the coarse non-reciprocity starts LOWER (0.17x the 0.25 m value
#   at 0.02 m, m = 1) onto the same h² line: at every m and every rung it is
#   within 1.12x of the 0.25 m value. The rate returns once the mesh along the
#   parallel run is fine against the separation (#2314); at 0.01 m it has not
#   by m = 16 (2.19), which is why 0.01 m is refused.
# * Against the licensed NEC-5 (black box) on a 32-radial elevated-hub field
#   whose neighbouring nodes stand d apart, razor2p agrees to 1.6e-4
#   relative, and bs2 and sg to 0.7 %, at d = 0.25, 0.10, 0.05 and 0.02 m:
#   bs2's gap is 0.60 % at 0.25 m and 0.67 % at 0.02 m.
#
# Closer than this has no measured completion, and some of it is measured
# WRONG: two nodes inside 1e-9 m read as one node in the corner
# (`_crossing_fill._SAME_NODE_RHO`) and sg's collapse is off by 600 Ω there,
# and bs2's own free-space fill of two parallel wires (no crossing at all)
# stops being physical once they stand a few mm apart on this mesh. Two nodes
# that close are one conductor drawn twice; the served spelling is ONE
# crossing node, one above wire over its buried wires (the node fan,
# momwire#524), which the refusal names.
MIN_CROSSING_NODE_SEPARATION_M = 0.02
MIN_CROSSING_NODE_SEPARATION_RADII = 6.0


def crossing_junction_port_refusal(j_idx):
    """Why a junction port at CROSSING junction `j_idx` is refused, and what
    serves the case instead (momwire#849).

    The refusal used to quote the ground CONTACT's reason -- the node's
    voltage pinned by its own image -- at a node that has no contact image:
    the crossing fill carries the current across it. What is true there is
    #813's adjudication: a junction port drives the node's potential against
    a reference, and none can be taken at a node between two media, where
    each medium's (A, Phi) is in its own gauge. A series source on the node
    takes no reference and is served (momwire#1285)."""
    return (
        f"junction {j_idx} is a crossing node -- it joins a wire above the "
        "ground interface to one below it -- and a junction port is not "
        "served there: a junction port drives the node's potential against a "
        "reference, and no potential reference can be taken at a node "
        "between two media (momwire#813). A series source ON the node is "
        "served instead: pass node_gaps at the node (momwire#1285), or feed "
        "a segment beside it"
    )


def crossing_node_floor(radius):
    """The closest two crossing nodes the crossing serve completes, in
    metres, when `radius` is the larger wire radius at either node:
    `max(MIN_CROSSING_NODE_SEPARATION_M, MIN_CROSSING_NODE_SEPARATION_RADII
    * radius)` (momwire#2314)."""
    return max(
        MIN_CROSSING_NODE_SEPARATION_M, MIN_CROSSING_NODE_SEPARATION_RADII * radius
    )


def _binding_crossing_nodes(crossing, groups, polylines, radii):
    """`(separation, radius, floor, i, j, points)` for the pair of crossing
    nodes that stands closest AGAINST ITS OWN FLOOR (the smallest
    separation / `crossing_node_floor`; the first such pair in
    `np.triu_indices` order). Each node stands at its first member's end;
    `radius` is the largest radius among both nodes' members. With one radius
    across the deck this is the closest pair, as before momwire#2314."""
    pts, node_a = [], []
    for j_idx in crossing:
        w, end = groups[j_idx][0]
        pl = np.asarray(polylines[w], dtype=float)
        pts.append(pl[-1] if end == "end" else pl[0])
        node_a.append(max(float(radii[m]) for m, _e in groups[j_idx]))
    pts = np.asarray(pts)
    node_a = np.asarray(node_a)
    iu, ju = np.triu_indices(len(pts), 1)
    sep = np.hypot(pts[iu, 0] - pts[ju, 0], pts[iu, 1] - pts[ju, 1])
    a = np.maximum(node_a[iu], node_a[ju])
    floor = np.maximum(
        MIN_CROSSING_NODE_SEPARATION_M, MIN_CROSSING_NODE_SEPARATION_RADII * a
    )
    k = int(np.argmin(sep / floor))
    return float(sep[k]), float(a[k]), float(floor[k]), int(iu[k]), int(ju[k]), pts


def crossing_node_floor_refusal(j_a, j_b, p_a, p_b, sep, radius):
    """Why crossing junctions `j_a` and `j_b`, at `p_a` and `p_b`, `sep` m
    apart with `radius` the larger wire radius at either, are refused, which
    term of the floor binds, and what serves instead (momwire#2209,
    momwire#2314). The C++ fronts print the same sentence."""
    floor = crossing_node_floor(radius)
    radius_binds = floor > MIN_CROSSING_NODE_SEPARATION_M
    c_a = MIN_CROSSING_NODE_SEPARATION_RADII
    if radius_binds:
        binding = (
            f"the wire radius binds: a = {radius:.6g} m, so the floor is "
            f"{c_a:g}a = {floor:.6g} m, and separation / a = "
            f"{sep / radius:.6g} is under {c_a:g}"
        )
    else:
        binding = (
            f"the {MIN_CROSSING_NODE_SEPARATION_M:g} m term binds (a = "
            f"{radius:.6g} m, separation / a = {sep / radius:.6g})"
        )
    return (
        f"crossing junctions {j_a} and {j_b}, at "
        f"({p_a[0]:.6g}, {p_a[1]:.6g}) and ({p_b[0]:.6g}, {p_b[1]:.6g}), stand "
        f"{sep:.6g} m apart: the crossing serve completes several crossing "
        f"nodes per deck from max({MIN_CROSSING_NODE_SEPARATION_M:g} m, "
        f"{c_a:g} x the larger wire radius at either node) apart, the closest "
        "separation its two-node gates were measured to hold at (antennaknobs "
        "plan U9, momwire#2209, momwire#2314), and closer crossing nodes have "
        f"no measured completion. Here {binding}. Move the two nodes at least "
        f"{floor:.6g} m apart"
        + (", or use thinner wires at them" if radius_binds else "")
        + ", or bring their wires to the interface as ONE crossing node: one "
        "above wire over the buried wires (the node fan, momwire#524)"
    )


def crossing_junctions(
    media, groups, grounded, polylines, ground_z, radii, *, two_radius=False
):
    """Indices of junctions that CROSS the interface — grounded junctions
    joining an ABOVE wire to a BELOW wire — after checking the deck against
    the crossing serve's scope (momwire#524 phase 2).

    `groups[j]` is junction `j`'s member list of `(wire, end)` pairs;
    `grounded` the set of `j` whose shared point lies in the plane; `radii`
    the per-wire radius. The scope is what the phase-2 adjudication
    validated, refused by name past it:

    * any number of crossing junctions, each pair at least
      `crossing_node_floor` of the larger wire radius at either apart
      (antennaknobs plan U9, momwire#2314). The
      by-parts end terms were always evaluated at every end-to-node distance;
      the corner is a point-charge pair term, and each end pair now reads V at
      its own separation √(ρ² + a²), so a second node is a second V rather
      than a new term. Closer nodes are refused by name. A TWO-RADIUS deck
      with several nodes is served when every node's above member has one
      radius (momwire#2209, `crossing_above_member`); nodes whose above
      members disagree are refused by name.
      Before this a second node was refused outright (momwire#1054), and
      before THAT a two-vertical deck passed the serve plan and died on the
      corner's assert (antennaknobs#1464);
    * exactly ONE above member per crossing junction, N ≥ 1 below members —
      the node fan (a monopole over a buried radial screen risen to the node,
      momwire#524 fan widening). Multiple above members share the interface
      corner between above tents, a pair class no adjudicator has measured;
    * ONE wire radius across the deck — the radius rule ρ_eff = √(ρ² + a²) is
      the corner's regularization and a per-pair radius has no pinned
      convention — unless the caller passes `two_radius=True` (BSpline, U5):
      then every above wire at one radius and every below wire at another is
      served (`crossing_side_radii`), and so is a spread within a side whose
      node member is ONE wire — among the other above wires since
      momwire#1140, among the other buried wires since momwire#2192 — while
      a spread among several members AT the node is refused;
    * OTHER junctions off the plane, with every member on ONE side. Wholly
      below is the buried hub (one rise + N radials joined at depth, the
      screen's other spelling): its by-parts end terms cancel through the
      hub's own KCL row (probe35: fan M+hub ≡ M to the digit), and the
      hub ≡ N-rises gate holds the two spellings of the same screen
      together. Wholly ABOVE is the antenna's own wire joins, served since
      momwire#1133 on the same argument and measured the same way — two
      spellings of one antenna, a straight above wire over a rod against
      the same wire cut at a junction, agreeing to 1.6e-3 Ω on 194 at the
      buried default order. What is left is quadrature, not a missing
      term: it falls 1.85e-2 → 1.56e-3 Ω over n_qp_pair 4 → 32 and then
      stops moving. A junction standing IN the plane stays refused — that
      is where the corner and image terms live, and it has no measured
      completion.

    The exemption audit (momwire#698) runs before the empty-crossing return
    because the escape it closes is exactly the empty case:
    `grounded_junction_ends` grants its exemption on GEOMETRY — a junction
    whose shared point lies in the plane — and that exemption silences
    `_medium_spec.wire_media`'s contact+buried refusal. Only a junction that
    actually CROSSES earns the silence: the crossing fill is what carries
    the contact end's current into the lower medium, and a grounded junction
    that turned out not to span the interface leaves the deck on the
    field-form transmitted block with the contact basis's O(1) boundary term
    unaccounted for. So the refusal predicate is re-asked here with the
    exemption narrowed from "touches the plane" to "validated as crossing".
    """
    if _medium_spec.BELOW not in media:
        return ()
    crossing = []
    for j_idx, jw in enumerate(groups):
        if j_idx not in grounded:
            continue
        sides = {media[w] for w, _e in jw}
        if len(sides) == 2:
            crossing.append(j_idx)

    earned = {tuple(m) for j_idx in crossing for m in groups[j_idx]}
    stranded = [
        c for c in _ground_spec.contact_ends(polylines, ground_z) if c not in earned
    ]
    if stranded:
        raise ValueError(
            _medium_spec.contact_with_buried_refusal(
                stranded[0][0], media.index(_medium_spec.BELOW)
            )
        )

    if not crossing:
        return ()
    if len(crossing) > 1:
        sep, a, floor, i, j, pts = _binding_crossing_nodes(
            crossing, groups, polylines, radii
        )
        if sep < floor:
            raise NotImplementedError(
                crossing_node_floor_refusal(
                    crossing[i], crossing[j], pts[i], pts[j], sep, a
                )
            )
    for j_idx in crossing:
        n_above = sum(1 for w, _e in groups[j_idx] if media[w] == _medium_spec.ABOVE)
        if n_above != 1:
            raise NotImplementedError(
                "crossing junction with more than one above member: the "
                "crossing serve joins ONE above wire to N below wires "
                "at the interface (momwire#524 fan widening); the "
                "above-tent x above-tent interface corner has no "
                "measured convention"
            )
    for j_idx, jw in enumerate(groups):
        if j_idx in crossing:
            continue
        # An ordinary junction OFF the plane with every member on one side
        # is served: wholly below is the buried hub (momwire#524 phase 2),
        # wholly above is the antenna's own wire joins (momwire#1133). Both
        # rest on the same argument — the by-parts end terms cancel through
        # the junction's own KCL row — and the above side is measured the
        # same way the hub was, by holding two spellings of one antenna
        # together: a straight above wire over a rod against the same wire
        # cut at a junction. They agree to 1.6e-3 ohm on 194 at the buried
        # default order, and the gap is QUADRATURE rather than a missing
        # term — it falls 1.85e-2 -> 1.56e-3 over n_qp_pair 4 -> 32 and then
        # stops moving (`test_g1133_*`). A junction standing IN the plane
        # is a different class, still refused below: it sits where the
        # corner and image terms live.
        if j_idx not in grounded and len({media[w] for w, _e in jw}) == 1:
            continue
        raise NotImplementedError(
            "a deck with a crossing junction and an in-plane or "
            "media-mixing OTHER junction is not served: the complete "
            "crossing spelling completes every value-1 end on its axes, "
            "and a junction standing in the interface sits where the "
            "corner and image terms live, which has no measured "
            "completion (momwire#524 phase 2, momwire#1133)"
        )
    radii = np.asarray(radii, dtype=float)
    if float(radii.max()) - float(radii.min()) > 0.0:
        if not two_radius:
            raise NotImplementedError(
                "crossing serve with per-wire radii: the radius rule "
                "rho_eff = sqrt(rho^2 + a^2) regularizes the corner with "
                "ONE wire radius, and a mixed-radius convention is not "
                "pinned (momwire#524 phase 2)"
            )
        above = crossing_above_member(crossing, groups, media, radii)
        if above is None and len(crossing) > 1:
            raise NotImplementedError(
                f"a TWO-RADIUS crossing deck with {len(crossing)} crossing "
                "junctions whose above members differ in radius: the node's "
                "above radius a_above is one value per deck, measured with "
                "several crossing nodes only when every node's above member "
                "has one radius (momwire#2209); crossing nodes whose above "
                "members disagree have no measured completion"
            )
        crossing_side_radii(
            media,
            radii,
            above,
            crossing_below_member(crossing, groups, media),
        )
    return tuple(crossing)


def crossing_above_member(crossing, groups, media, radii=None):
    """The ABOVE wire standing at the deck's crossing node — the owner of
    `a_above` (momwire#1140) — or None.

    One crossing node: its above member (the scope grants exactly ONE per
    crossing junction). Several nodes (momwire#2209): `a_above` is one
    deck-level scalar, so it has an owner only when every node's above member
    has ONE radius; the first node's member is then returned, standing for all
    of them. Members that disagree answer None, and `crossing_junctions`
    refuses that deck by name before the whole-side rule is asked.
    """
    members = [
        next(w for w, _e in groups[j] if media[w] == _medium_spec.ABOVE)
        for j in crossing
        if any(media[w] == _medium_spec.ABOVE for w, _e in groups[j])
    ]
    if len(members) != len(crossing) or not members:
        return None
    if len(members) == 1:
        return members[0]
    if radii is None:
        return None
    r = np.asarray(radii, dtype=float)[members]
    return members[0] if float(r.max()) - float(r.min()) <= 0.0 else None


def two_radius_crossing(media, radii, crossing, groups):
    """`(a_above, a_below)` for a served TWO-RADIUS crossing deck, else None
    (antennaknobs plan U5): the one reading of the rule every crossing family
    shares (bspline, and the sinusoidal pair since momwire#1630).

    None without asking anything else when every wire has one radius, so the
    shipped one-radius decks never reach the side rule from here, and None
    when `crossing` (the deck's validated crossing junctions,
    `crossing_junctions(..., two_radius=True)`) is empty. A spread within one
    side raises (`crossing_side_radii`)."""
    radii = np.asarray(radii, dtype=float)
    if float(radii.max()) - float(radii.min()) <= 0.0 or not crossing:
        return None
    return crossing_side_radii(
        media,
        radii,
        crossing_above_member(crossing, groups, media, radii),
        crossing_below_member(crossing, groups, media),
    )


def crossing_below_member(crossing, groups, media):
    """The single BELOW wire standing at the deck's crossing node — the owner
    of `a_below` (momwire#2192) — or None when the deck does not have exactly
    one crossing node, or when that node is a FAN (several below members).

    The mirror of `crossing_above_member`, with one difference the scope
    forces: the above side is ONE member per node by rule, the below side is
    N ≥ 1. A fan of buried members at different radii all meeting the node
    is a different question (momwire#1147) — the node's point tests would
    have no one radius to take — and None keeps it on the whole-side rule,
    which refuses it by name. A fan at ONE radius is not this rule's either:
    the measurement behind it was made on one member.
    """
    if len(crossing) != 1:
        return None
    below = [w for w, _e in groups[crossing[0]] if media[w] == _medium_spec.BELOW]
    return below[0] if len(below) == 1 else None


def crossing_side_radii(media, radii, above_member=None, below_member=None):
    """`(a_above, a_below)` for a TWO-RADIUS crossing deck (antennaknobs plan
    U5): line tests at their observer's radius, the node's point tests at the
    buried radius (`_crossing_fill.cross_complete_blocks_two_radius`).

    `a_above` is the radius of the ABOVE wire STANDING AT THE NODE, which
    `above_member` names — so a spread among the other above wires is served
    since momwire#1140. That is a measurement, not a relaxation. The plain
    oracle ladder cannot decide it (the momwire-vs-engine gap is itself a node
    convention difference, so it scales with the quantity being measured and
    caps S/D at 0.68 over 30 geometries). A DIFFERENTIAL against a control
    deck that shares every card at and below the node can: the node gap
    cancels for a rule that holds `a_above` across the pair and does not for
    one that lets it follow the far wire. Headline rung, poor soil, h/a 1.88:
    the node member's radius answers 0.087 ohm, the far wire's 4.514, against
    a knob range of 4.597 (S/E 52.7), and `a_above` swept continuously has ONE
    minimum that does not move when the far radius moves 16x — which rules out
    every rule in which `a_above` is a function of the far wire, not just that
    one candidate (`scratch/u5-mixed-radius/d_verdict_ladder.py`).

    `above_member` names one node's member even when the deck has several
    crossing nodes, provided every node's above member has its radius
    (momwire#2209): the same differential, run on elevated radial fields of
    2, 4 and 8 crossing nodes with the mast's radius swept
    (`scratch/2209-many-radials/`), keeps the node member's radius. Nodes that
    disagree are refused by `crossing_junctions` before this is asked; None
    (no member) keeps the whole-side rule.

    `a_below` is the radius of the BELOW wire standing at the node, which
    `below_member` names (momwire#2192): one crossing node, ONE below member
    there, and the deck's other buried wires — radials joined to that member's
    far end at an ordinary below-below junction — at any radii. Measured the
    way #1140 measured the above side, by a differential against a control
    deck sharing every card at and above the node with the far radials'
    radius swept (`scratch/2192-below-member/`). The far wires' line tests
    keep their own radius in the fill (`CrossingContext.wire_radius`); only
    the point tests take `a_below`.

    `below_member` is None for a FAN at the node (several below members) and
    for a deck with several crossing nodes (that extension is unmeasured), and
    the BELOW side then keeps the whole-side rule and its refusal. A fan of buried members at different
    radii all meeting the node is still unmeasured (momwire#1147): the node's
    point tests would have no one radius to take.
    """
    radii = np.asarray(radii, dtype=float)
    out = []
    for side in (_medium_spec.ABOVE, _medium_spec.BELOW):
        member = above_member if side == _medium_spec.ABOVE else below_member
        if member is not None:
            out.append(float(radii[member]))
            continue
        r = radii[[w for w, m in enumerate(media) if m == side]]
        if float(r.max()) - float(r.min()) > 0.0:
            raise NotImplementedError(
                f"crossing serve with per-wire radii that differ within the "
                f"{side} wires: the two-radius rule serves one radius per side "
                "of the interface (the node's point tests at the buried "
                "radius, antennaknobs plan U5); a spread within one side has "
                "no measured node radius"
            )
        out.append(float(r[0]))
    return tuple(out)


def crossing_node_members(
    crossing, media, groups, polylines, n_per_edge_per_wire, stand_off_floor
):
    """A `_crossing_fill.NodeArm` per member of every crossing junction.

    Each arm is walked OUTWARD from the shared point, edge by edge, until
    the walk passes `_crossing_fill.NODE_REACH`. Two lengths come back per
    arm: the finest segment length seen inside that reach (`h_resolved`,
    what the advisory gates) and the length of the segment actually touching
    the node (`h_adjacent`). They are gated separately because the touching
    segment does not predict the error — a 50 mm feed gap in front of a
    chain graded to 6 mm is a resolved node, while a single 667 mm tent is
    not, and node-adjacent h reads those 13x apart when their errors are
    ~200x apart. `_crossing_fill`'s constants carry the measurement.

    The first edge always counts, however long it is: an arm made of one
    coarse edge must not read as "unmeasured" and escape.

    `stand_off_floor(w)` is the caller's: the height wire `w` must clear
    above the interface (jacket radius or the bare-wire floor), asked only
    for above-side arms (momwire#926).
    """
    reach = _crossing_fill.NODE_REACH
    out = []
    for j_idx in crossing:
        for w, end in groups[j_idx]:
            pl = polylines[w]
            npe = n_per_edge_per_wire[w]
            # Edge indices ordered from the node outward.
            order = range(len(npe)) if end == "start" else range(len(npe) - 1, -1, -1)
            h_resolved = h_adjacent = None
            slope = 0.0
            walked = 0.0
            for e in order:
                if walked > 0.0 and walked >= reach:
                    break
                edge = np.asarray(pl[e + 1], dtype=float) - np.asarray(
                    pl[e], dtype=float
                )
                length = float(norm3(edge))
                h = length / int(npe[e])
                if h_adjacent is None:
                    h_adjacent = h
                    # momwire#926: the NODE-ADJACENT edge's rise per unit
                    # arclength. This is what prices the stand-off floor
                    # against node grading — the arm leaves the interface
                    # at this slope, so a vertex at arclength l sits at
                    # h = slope * l. Taken from the first edge rather than
                    # end to end because grading only ever puts vertices
                    # inside it.
                    slope = abs(float(edge[2])) / length if length > 0 else 0.0
                h_resolved = h if h_resolved is None else min(h_resolved, h)
                walked += length
            side = "above" if media[w] == _medium_spec.ABOVE else "below"
            out.append(
                _crossing_fill.NodeArm(
                    h_resolved,
                    h_adjacent,
                    w,
                    end,
                    side,
                    slope,
                    stand_off_floor(w) if side == "above" else None,
                )
            )
    return out


# ---------------------------------------------------------------------------
# the fill's quadrature, grids and scope
# ---------------------------------------------------------------------------


# The most the separation rule may multiply the base order by (momwire#1004).
# Measured factors are 4 and 10 (see `n_qp_buried_field`); 16 is the ceiling,
# not a measurement. Past it the order saturates and the collapse residual
# rises again — `test_near_plane_collapse_1004` records where that starts, so a
# deck beyond the cap gets a worse answer rather than an unaffordable fill. The
# cost is linear in q per source node on a table the grid fill dwarfs, but
# q = 6 * (h/sep) is unbounded as sep -> 0 and something has to stop it.
_MAX_NEAR_Q_FACTOR = 16


def cross_pair_separation(seg_l, seg_r, a_idx, b_idx):
    """`(separation, h)` for the closest ABOVE/BELOW segment pair.

    `separation` is the smallest centre-to-centre distance between a segment
    above the interface and one below it; `h` is the longest segment length
    among those two classes. Their ratio is what
    `n_qp_buried_field` reads.

    Centres rather than true segment-to-segment distance: the quantity being
    resolved is the pair integrand's feature width, which scales with the pair
    separation, and the centres are what the fill's own pair geometry uses.
    Cheap — O(n_a x n_b) on centres, against a fill that is O(N^2 q) with a
    Sommerfeld grid behind it.

    Returns `(None, None)` when either class is empty, which is every
    single-medium deck and is how the caller keeps today's order.
    """
    if a_idx.size == 0 or b_idx.size == 0:
        return None, None
    c = 0.5 * (np.asarray(seg_l) + np.asarray(seg_r))
    ca = c[a_idx]
    cb = c[b_idx]
    d = norm3(ca[:, None, :] - cb[None, :, :])
    h = float(
        max(
            norm3(np.asarray(seg_r)[a_idx] - np.asarray(seg_l)[a_idx]).max(),
            norm3(np.asarray(seg_r)[b_idx] - np.asarray(seg_l)[b_idx]).max(),
        )
    )
    return float(d.min()), h


def near_q_factor(separation, seg_h):
    """How many times the base Gauss order the cross block needs (momwire#1004).

    `1` unless the closest above/below pair is nearer than a segment — which is
    every single-medium deck and every deck in the suite today — and past that
    `ceil(seg_h / separation)`, capped at `_MAX_NEAR_Q_FACTOR`. `separation`
    and `seg_h` come from `cross_pair_separation`; either one `None` or
    non-positive means "no cross pair to resolve" and keeps the base order.

    The rule, its two measured ratios and what it cannot go below are all in
    `n_qp_buried_field`'s docstring. It is exposed as a FACTOR because the two
    trunks hold different halves of the order: the sinusoidal-Galerkin plan has
    `n_qp_sommerfeld` and wants the whole order, while
    `compute_Z_operator_buried` never sees that knob and only needs to raise an
    order the solver already chose. One rule, two spellings of the same answer,
    and neither trunk owns a second copy of the arithmetic.

    The comparison is TOLERANCED because a deck sitting exactly a segment apart
    is not unusual — it is what a uniform mesh either side of the plane
    produces — and a bare `ceil` turns h/sep = 1+1e-16 into factor 2, doubling
    that deck's order for a rounding.
    """
    if separation is None or seg_h is None or separation <= 0.0 or seg_h <= 0.0:
        return 1
    ratio = seg_h / separation
    if ratio <= 1.0 + 1e-9:
        return 1  # a segment or more apart: today's decks, unchanged
    return min(int(math.ceil(ratio - 1e-9)), _MAX_NEAR_Q_FACTOR)


def n_qp_buried_field(n_qp_sommerfeld, *, separation=None, seg_h=None):
    """Gauss order for the buried fill's THREE field-form blocks.

    **This is momwire#553's fifth inversion, and it is a tolerance inherited
    from "the remainder is small".** `n_qp_sommerfeld` is 3 because the ±=+
    remainder is a smooth correction over a segment — no near zone, nothing
    to resolve. Two of the three blocks here are remainders and 3 would
    serve them. The CROSS block is not a remainder: the transmitted integral
    is the WHOLE field, near zone and all, so the quantity a cross pair
    integrates over a segment falls like 1/R³ and 3-point Gauss
    under-resolves it exactly where an above wire and a buried wire come
    close — which on a buried radial screen is every pair that matters.

    Measured at ε̃ = 1, where the whole cross block must reproduce the
    free-space mixed-potential block over the same pairs and the two
    disagree only by quadrature and interpolation (worst entry, relative to
    the block's largest):

        deck                       q=3      q=4      q=6      q=8
        10 m mono / 5 m radial,
        3 + 2 segments           6.6e-3   3.1e-3   6.8e-4   6.8e-4
        15 + 10 segments         3.9e-4   1.1e-5   1.0e-5   1.0e-5

    — the floor in each row is the GRID's own interpolation error, which the
    quadrature cannot go below, and q = 6 reaches it on both. Cost is q² per
    pair on a table the grid fill already dwarfs, so the order is set at the
    measurement rather than at the cheapest passing rung.

    **SUB-SEGMENT SEPARATION NEEDS MORE (momwire#1004).** The table above was
    taken on a deck whose above/below pairs are never closer than a segment.
    When they ARE closer the same 1/R^3 argument bites again, and 6 is short:
    on two 0.6 m wires with 15 segments each (h = 0.04 m) sitting 5 mm either
    side of the plane, the cross block misses the free-space block it must
    reproduce at eps-tilde = 1 by 5.5e-02, thirteen times its own floor.

    The order therefore scales with `seg_h / separation` when that exceeds 1,
    and the rule is MEASURED at two ratios rather than fitted to one — it
    predicts the convergence point at both:

        h/separation    rule q    residual at q=6   at the rule's q   converged
        4  (5 mm gap)      24          5.489e-02        4.118e-03      yes, 24
        10 (2 mm gap)      60          1.492e+00        1.616e-02      yes, 60

    Raising q past the rule's value buys nothing (q = 48 and 96 at ratio 4 read
    4.120e-03 and 4.119e-03), and the observer rule is already converged —
    `n_qp_test` 8 / 32 / 128 at q = 48 reads 4.120e-03 / 4.118e-03 / 4.119e-03.
    What remains at the rule's q is the GRID's own near-plane interpolation
    floor, which this knob cannot go below and which grows as the plane is
    approached: 5.4e-06 / 3.8e-05 / 5.6e-04 / 4.1e-03 at gaps of 0.5 / 0.1 /
    0.02 / 0.005 m.

    All of those are on the corrected metric — `|G_mixed + G_free| / |G_free|`
    over the cross block. The mixed cross block is stored NEGATED relative to
    the free-space one, so a naive `|G_mixed - G_free|` reads a constant 2.0
    and no knob appears to move anything.

    `separation` / `seg_h` come from `cross_pair_separation`; omitting them
    keeps the pre-#1004 order exactly, which is what every single-medium deck
    gets.

    `n_qp_sommerfeld` still raises it if a caller asked for more: the knob
    keeps meaning "at least this". Since momwire#692 the CROSSING fill's axes
    no longer route through this knob — its density ladder banked its own
    `_NEAR_Q`/`_FAR_Q` in `_crossing_fill`. The q = 6 measurement above
    stays authoritative for the three grid field-form blocks.
    """
    return max(int(n_qp_sommerfeld), N_QP_BURIED_FIELD) * near_q_factor(
        separation, seg_h
    )


def field_nodes(seg_l, seg_r, tangents, h, q):
    """`(points, tangents, u_phys, w_node)` for the field-form quadrature
    over a set of segments — `_Z_sommerfeld_remainder`'s own node rule at
    order `q`. The nodes are strictly interior to each segment, which is
    what keeps a wire ending IN the plane off its own singularity and what
    bounds every grid extent the plan sizes.

    Basis-agnostic: `u_phys[i, q]` is each node's arc from its segment's
    start and `w_node[i, q]` its weight. A polynomial caller folds them into
    its moment weights `w·u^p`; a sampler caller multiplies its samples by
    `w_node` directly.
    """
    xg, wg = leggauss(q)
    tq = 0.5 * (xg + 1.0)
    nodes = seg_l[:, None, :] + tq[None, :, None] * (seg_r - seg_l)[:, None, :]
    u_phys = h[:, None] * tq[None, :]
    w_node = 0.5 * h[:, None] * wg[None, :]
    n = seg_l.shape[0]
    return nodes.reshape(n * q, 3), np.repeat(tangents, q, axis=0), u_phys, w_node


def refuse_out_of_scope(
    *,
    use_singular_enrichment,
    extended_kernel,
    n,
    degree,
    dense_fits,
    chunked_serves,
    swept_mem_mb,
):
    """The three solver configurations a buried deck may not reach.

    Each one is a SECOND kernel that has no medium, not a tolerance:
    refusing by name is the same discipline U1 applied one level down to the
    fills it did not widen.
    """
    if use_singular_enrichment:
        raise NotImplementedError(BURIED_ENRICHMENT_REFUSAL)
    if extended_kernel:
        raise NotImplementedError(BURIED_EXTENDED_KERNEL_REFUSAL)
    if not dense_fits and not chunked_serves:
        raise NotImplementedError(
            BURIED_DENSE_BUDGET_REFUSAL.format(
                n=n,
                need=(degree + 1) ** 2 * n * n * 16 / (1 << 20),
                budget=swept_mem_mb,
            )
        )


def somm_grid(eps_t, k, r1_max, omega, mu, cancel_flag, lazy=False):
    """The above/above Sommerfeld remainder grid, sized to `r1_max`; `lazy`
    the view whose nodes its reader names (`_sommerfeld.get_grid`)."""
    return _sommerfeld.get_grid(
        eps_t,
        k,
        r1_max,
        omega=omega,
        mu=mu,
        cancel_flag=cancel_flag,
        lazy=lazy,
    )


def _crossing_above_remainder(
    Z,
    f,
    rule_out,
    pair_entries,
    pair_correction,
    geom,
    supp_seg,
    polys,
    a_idx,
    obs_a_idx,
    narrow,
    sub_field_galerkin,
    *,
    grid,
    ground_z,
    k_p,
    cancel_flag,
    basis_rows,
    row_of,
):
    """`Z -= Q_aa`, the above/above Sommerfeld remainder of a crossing deck
    at the solver's own above-ground rule (momwire#1860 B1, the opt-in
    feature `crossing_above_rule`).

    The shipped crossing route fills these pairs as a field-form block at
    `n_qp_buried_field` (q = 6 for bspline), the order set for the cross
    block's 1/R^3 integrand. The remainder is the smooth part of the
    above-ground field, and a deck without the rod fills the very same pairs
    at the base order plus #1189's raised pairs (`_remainder_prep`): that is
    the rule this takes, through the same field-form block and the same
    pair correction, on the grid `crossing_above_grid` chose. On efhw_hi
    (nec5-bs2, T1) it is ~0.5 s of a ~2.1 s fill.

    The base-order block is subtracted as the shipped block is
    (`sub_field_galerkin`, observer-restricted by `narrow`); the raised
    pairs' corrections are formed into a side store over their entries
    (`pair_entries`, as `_Z_sommerfeld_remainder_into` does) and subtracted
    after it. `rule_out` is the bundle's `crossing_above_rule` answer, and
    `pair_entries` and `pair_correction` its `remainder_pair_entries` and
    `remainder_pair_correction`, handed in by the routing (its seam,
    `test_g980c_5`); `f` serves only `sub_field_galerkin`. A restricted
    fill corrects only the pairs observed on its rows (momwire#2318) and
    writes only the entries on `basis_rows` (None: all), so its rows are
    the full fill's bit for bit."""
    pts, tang, W, pairs, _reads = rule_out

    def proj(o, to, s, ts):
        return _sommerfeld.remainder_field_proj(
            o, to, s, ts, ground_z, k_p, grid, cancel_flag=cancel_flag
        )

    o, ot, oW = narrow(a_idx, obs_a_idx, pts, tang, W)
    sub_field_galerkin(
        Z, f, supp_seg, polys, proj, obs_a_idx, a_idx, o, ot, oW, pts, tang, W
    )
    if pairs is not None and basis_rows is not None:
        # momwire#2318: a restricted fill evaluates only the pairs whose
        # OBSERVER segment it fills. A pair writes the rows of the bases
        # resting on its observer segment, and `basis_rows` are whole
        # supports inside the observer set (`_crossing_basis_rows`), so a
        # pair observed elsewhere writes no kept row. The kept pairs keep
        # their order, so each kept entry sums the same products in the same
        # sequence -- the `restrict=` contract of the solver's correction.
        on = np.isin(pairs[0], obs_a_idx)
        pairs = tuple(p[on] for p in pairs)
    if pairs is None or not pairs[0].size:
        return
    n_basis = supp_seg.shape[0]
    E = pair_entries(supp_seg, polys, int(geom["n_segs_total"]), pairs[0], pairs[1])
    side = np.zeros(E.size, dtype=np.complex128)
    pair_correction(side, geom, supp_seg, polys, grid, pairs, entries=E)
    er, ec = np.divmod(E, n_basis)
    if basis_rows is not None:
        on = np.isin(er, basis_rows)
        er, ec, side = er[on], ec[on], side[on]
    if row_of is not None:
        er = row_of[er]
    Z[er, ec] -= side


# B1 serves a crossing deck with at least this many above-ground segments
# (momwire#1860). Below it the q = 6 block is small enough that B1's fixed
# costs (the pair correction's calls, its side store) outweigh the order it
# saves: on d3_hub (16 above segments) B1 was 1.1 ms slower at T1 (median of
# 11, 162.5 against 161.3 ms); the Beverage (130) saves ~20 ms and efhw_hi
# (552) ~470 ms.
_B1_MIN_ABOVE_SEGS = 64


def crossing_above_grid(somm_grid_fn, eps_t, r1_max, obs, reads, ground_z, cancel_flag):
    """The grid B1 (`crossing_above_rule`, momwire#1860) reads on this fill.

    The view is decided on the deck alone -- never what the cache holds -- so
    a deck takes one route on every point of a sweep:

    * no lazy view: the shipped route reads the whole grid, and so does B1;
    * the shipped census (`obs` x `obs`, the cross block's order) does not
      pay on an empty cache (`census_pays` at every node unfilled), so the
      shipped route fills every node on a sweep's first point: B1 reads the
      whole view (efhw_hi);
    * otherwise B1 needs `reads`, every point its grid reads take (its base
      nodes and its raised pairs' Gauss nodes), and reads the view filled at
      their census, which `proj_census` takes or skips by the same cost test
      the shipped census uses. On the decks measured it asks no node the
      shipped census does not, or one (the Beverage: 384 against 383 of
      1937). The rule hands None when a pair goes on #1201's graded panels,
      whose read points are drawn as they go: B1 reads the whole view
      (efhw_lo, whose counterpoise pairs are graded).

    Until B1 was on by default (momwire#2298) it declined that last case,
    the shipped route then filling the deck at q = 6: B1 was a lighter rule
    and was not to make the grid dearer. It is the converged rule, and the
    decks that declined are where q = 6 is furthest off (an 8-radial screen
    5e-2, the WA7ARK ground-rod EFHW 8e-5), so it no longer declines.
    """
    grid = somm_grid_fn(eps_t, r1_max, lazy=True)
    if getattr(grid, "_lazy_src", None) is None:
        return grid
    every = [np.ones(r["vals"].shape[1:], dtype=bool) for r in grid._regions]
    n_every = sum(int(m.size) for m in every)
    obs = np.ascontiguousarray(obs, dtype=np.float64)
    n_obs = np.unique(obs.view(np.dtype((np.void, 24))), axis=0).shape[0]
    if not _sommerfeld.census_pays(n_obs * obs.shape[0], n_every):
        _sommerfeld.ensure_nodes(grid, every, cancel_flag)
        return grid
    if reads is None:
        _sommerfeld.ensure_nodes(grid, every, cancel_flag)
        return grid
    need = _sommerfeld.proj_census(grid, reads, reads, ground_z)
    if need is None:
        return somm_grid_fn(eps_t, r1_max)
    _sommerfeld.ensure_nodes(grid, need, cancel_flag)
    return grid


def lazy_above_grid(somm_grid_fn, eps_t, r1_max, obs, ground_z, cancel_flag):
    """The above/above remainder grid with only the nodes its reads over
    `obs` x `obs` take (momwire#1512, razor's `field_windows` pattern; bs2's
    above remainder since momwire#1517): the lazy view, its census, the
    nodes filled. Every node holds the value the whole grid's does, so the
    remainder is the same floats; without the census kernel, the whole grid."""
    grid = somm_grid_fn(eps_t, r1_max, lazy=True)
    if getattr(grid, "_lazy_src", None) is None:
        return grid
    need = _sommerfeld.proj_census(grid, obs, obs, ground_z)
    if need is None:
        return somm_grid_fn(eps_t, r1_max)
    _sommerfeld.ensure_nodes(grid, need, cancel_flag)
    return grid


# momwire#1187: the plan counts a pair as INSIDE the cap up to this relative
# slack past it. The fill zeroes by its own exact test (`> grid.r1_cap`,
# `_sommerfeld_below._zero_past_cap`) on its own arithmetic, so a pair on the
# cap to the last few ulps could be classified differently by the plan's
# squared-distance walk. With the slack the plan's capped set CONTAINS the
# fill's, so the error can only be an over-refusal at 1e-9 of the cap, never
# a grazing pair reaching the grid unasked.
_PLAN_CAP_SLACK = 1e-9


def plan_r1_cap(r1_cap):
    """The cap the plan's floor walk is handed: the fill's, widened by
    `_PLAN_CAP_SLACK` so the plan's capped pair set contains the fill's."""
    return float(r1_cap) * (1.0 + _PLAN_CAP_SLACK)


def below_grazing(x, y, d_b, k_m, pair_extents, *, self_pairs=False):
    """`(r1_max, th_min, r1_cap, floor)`: the below/below grazing floor asked
    of a node cloud (horizontal `x`, `y`; depths `d_b` below the plane) in
    the medium of wavenumber `k_m`.

    The one sequence every buried pre-flight and plan runs (bs2's serve plan
    and vertex pre-flight, sin's plan, razor2p's grazing refusal, the plan's
    grazing probe): the cap in in-medium wavelengths widened by
    `_PLAN_CAP_SLACK`, the floor in radians, and `pair_extents` (the caller's
    walk, `_below_geometry.pair_extents_below` in production) over the pairs
    inside that cap (momwire#1187). `r1_max` reads every pair.

    `self_pairs=True` adds the rho = 0 pairs `pair_extents` drops, as
    razor2p's all-pairs form read them through atan2: pi/2 at depth, but
    atan2(0, 0) = 0 for a point exactly in the plane and -pi/2 for one above
    it. Over those pairs the least value is the deepest-negative self-pair,
    atan2(2 min d, 0), so that one term restores the all-pairs minimum
    exactly: bit for bit when min d <= 0 (both are then atan2 of the same two
    floats, and every rho > 0 pair is at least it), and untouched when
    min d > 0 (pi/2 there, never below a rho > 0 pair's angle)."""
    floor = math.radians(_sommerfeld_below._SOMM_BELOW_TH_MIN_DEG)
    r1_cap = plan_r1_cap(_sommerfeld_below.below_r1_cap(k_m))
    r1_max, th_min = pair_extents(x, y, d_b, r1_cap=r1_cap, floor=floor)
    if self_pairs:
        depth = 2.0 * float(np.min(d_b))
        if depth <= 0.0:
            th_min = min(th_min, math.atan2(depth, 0.0))
    return r1_max, th_min, r1_cap, floor


def grazing_refusal(th_min, depth):
    """`BURIED_GRAZING_REFUSAL` for the pair at angle `th_min` (radians)
    whose two depths add to `depth` metres."""
    return BURIED_GRAZING_REFUSAL.format(
        th=math.degrees(th_min),
        floor=_sommerfeld_below._SOMM_BELOW_TH_MIN_DEG,
        depth=depth,
    )


def serve_plan(
    ground_z,
    seg_l,
    seg_r,
    a_idx,
    obs_a,
    obs_b,
    k_p,
    k_m,
    *,
    crossing,
    pair_extents,
    clamp_grazing=False,
):
    """Grid extents for the three field-form blocks, or a named refusal.

    Every extent is measured on the QUADRATURE NODES the fill will actually
    query (`obs_a`, `obs_b`), not on segment endpoints. That is not an
    optimisation: a wire standing in the plane has an endpoint AT the
    interface, whose transmitted-grid radius about a buried source's ground
    projection is zero, and the nodes are strictly interior, so the node set
    is both the honest domain and a smaller one.

    Nothing here clamps. Both buried families' `eval` refuse rather than
    freeze an amplitude — the transmitted surface is the whole field, and the
    below/below remainder is no tail against the direct term — so a geometry
    past the transmitted range or depth, or under either grazing floor, has
    no answer to give, and the refusal is raised HERE, before an 80-second
    grid fill, with the deck's own numbers and the limit in the same sentence.

    The below/below R1 cap is the one range that is not refused, and it is
    not a clamp either (momwire#1053): past `_SOMM_BELOW_R1_CAP_LAMBDA_M` the
    projection serves the remainder as ZERO, and `get_grid_below` tabulates
    to the cap and no further.

    `crossing=True` skips the cross-medium section entirely: a crossing
    deck's cross pair is `_crossing_fill`'s designed DIRECT evaluation — no
    transmitted grid is ever built — so its θ-floor cost law must not refuse
    the deck (a node-graded crossing mesh routinely puts quadrature nodes
    fractions of a millimetre below the plane, which is exactly the grazing
    geometry the grid can't pay for and the designed evaluator doesn't care
    about).

    `clamp_grazing=True` serves a below/below pair under the grazing floor
    (but above the plane) at the floor's angle instead of refusing, and sets
    `plan["grazing_clamped"]`. Only a crossing deck with nothing left to
    halve asks for it (`plan_buried`, `grazing_clamp_rule`).

    `pair_extents(x, y, d_b, *, r1_cap, floor) -> (r1_max, th_min)` is the
    caller's — `_below_geometry.pair_extents_below`, an accelerated kernel
    with a numpy twin whose own tests monkeypatch it there. `th_min`
    answers the floor over the pairs inside the cap only (momwire#1187),
    which is the whole of the grazing floor's reach: a pair past the cap is
    served as zero.

    **`obs_a` / `obs_b` must be the union of EVERY rule the caller will query
    with, not just its field rule** (momwire#980 D2). bspline never meets
    this: both axes of a transmitted pair use the same buried field rule, so
    its plan and its fill query the same points. The Galerkin trunk tests on
    its own quadrature (`n_qp_test`, 8) while sourcing on the field rule (6),
    and the higher rule's outermost node sits CLOSER to a segment end —
    0.150945 m against 0.151608 m on a 21-segment radial — so a plan sized on
    the field nodes alone builds a z' ladder the fill then queries outside of,
    and the grid refuses. Pass both rules' points.
    """
    gz = ground_z
    lam_p = 2.0 * np.pi / k_p
    lam_m = 2.0 * np.pi / abs(k_m)
    plan = {}

    # --- below/below: R1 = |two depths added|, theta = atan2(h, rho) ---
    d_b = gz - obs_b[:, 2]
    r1_max, th_min, _cap, floor = below_grazing(
        obs_b[:, 0], obs_b[:, 1], d_b, k_m, pair_extents
    )
    # No range refusal here since momwire#1053. Past the below/below cap
    # (`_SOMM_BELOW_R1_CAP_LAMBDA_M`) the projection serves the remainder as
    # zero. Zeroing every pair past the cap on a screen 4.76 lambda_m across
    # moved Z by at most 5.0e-3 of that deck's own ladder step (fresh water at
    # 28 MHz; 2.1e-4 at soil A and 3.5 MHz). The field-level bound, its one
    # exception, and the geometry left unmeasured are written out at that
    # constant. The grazing floor below reads the pairs INSIDE the cap only
    # (momwire#1187): a pair served as zero reads no surface, so its angle
    # cannot reach the answer, and asking the floor of it refused a Beverage's
    # two ground rods ~246 m (10 lambda_m) apart. `r1_max` still reads every
    # pair; the grid clamps it to the cap.
    if th_min < floor and clamp_grazing and th_min > 0.0:
        # momwire#2209 G1: a crossing deck's sub-floor pairs are served AT the
        # floor (`grazing_clamp_rule`); the plan records that it did so, and
        # the projection clamps only for a plan that says so.
        plan["grazing_clamped"] = True
    elif th_min < floor:
        raise ValueError(grazing_refusal(th_min, 2.0 * float(np.min(d_b))))
    plan["r1_below"] = r1_max

    if a_idx.size == 0:
        return plan

    # --- above/above: the shipped sizing, over the above segments -----
    plan["r1_above"] = _sommerfeld.max_image_distance(seg_l[a_idx], seg_r[a_idx], gz)

    if crossing:
        return plan

    # --- cross-medium: observer polar radius about the SOURCE's ground
    #     projection, and the source depth ladder -----------------------
    z_a = obs_a[:, 2] - gz
    cdx = obs_a[:, 0][:, None] - obs_b[:, 0][None, :]
    cdy = obs_a[:, 1][:, None] - obs_b[:, 1][None, :]
    crho = np.hypot(cdx, cdy)
    r_obs = np.hypot(crho, z_a[:, None])
    r_lo = float(np.min(r_obs))
    r_hi = float(np.max(r_obs))
    zp_lo = float(np.min(d_b))
    zp_hi = float(np.max(d_b))

    r_cap = _sommerfeld_transmitted._R_CAP_LAMBDA_P * lam_p
    if r_hi > r_cap:
        raise ValueError(
            BURIED_CROSS_RANGE_REFUSAL.format(
                r=r_hi,
                wl=r_hi / lam_p,
                cap=r_cap,
                capwl=_sommerfeld_transmitted._R_CAP_LAMBDA_P,
            )
        )
    zp_cap = _sommerfeld_transmitted._ZPRIME_MAX_LAMBDA_M * lam_m
    if zp_hi > zp_cap:
        raise ValueError(
            BURIED_DEPTH_REFUSAL.format(
                d=zp_hi,
                cap=zp_cap,
                capwl=_sommerfeld_transmitted._ZPRIME_MAX_LAMBDA_M,
                lam_m=lam_m,
            )
        )
    th_cross = float(np.min(np.arctan2(z_a[:, None], crho)))
    # Against the domain the grid will HAVE, not the one asked for: r_max
    # buckets up and that raises the floor (`grid_extent`).
    _rmin_eff, r_hi_eff, th_floor = _sommerfeld_transmitted.grid_extent(
        k_p, r_hi, zp_lo, r_min=r_lo
    )
    if th_cross < th_floor:
        raise ValueError(
            BURIED_CROSS_GRAZING_REFUSAL.format(
                th=math.degrees(th_cross),
                floor=math.degrees(th_floor),
                r=r_hi_eff,
                depth=zp_lo,
            )
        )
    plan["r_cross_max"] = r_hi
    plan["r_cross_min"] = r_lo
    plan["zp_min"] = zp_lo
    plan["zp_max"] = zp_hi
    return plan


class BuriedFills(NamedTuple):
    """The moment-shaped fills, handed in rather than imported.

    Everything here is basis- or solver-shaped: the assemblers own the
    quadrature and the moment tensors, `crossing_context` names the basis
    (polynomials for bspline and razor, a sampler for SG), and `nodes` and
    `wire_media` read per-instance caches. `compute_Z_operator_buried` owns
    only the ROUTING between the three pair classes, which is the part every
    formulation shares -- momwire#980 step C part 2.
    """

    checkpoint: Callable
    nodes: Callable
    wire_media: Callable
    crossing_context: Callable
    assemble_Z: Callable
    build_J_blocks_subset: Callable
    accumulate_Z_subset_chunked: Callable
    image_Z_weighted: Callable
    image_tangent_dot: Callable
    field_galerkin_block: Callable
    apply_loading: Callable
    # Whether `field_galerkin_block` may be handed `out=`/`scale=` against a
    # column-major target (momwire#1115 part 3). False keeps the transient.
    field_galerkin_out_ok: bool = False
    # Whether every writer above takes a ROW-COMPACT target through `row_of`
    # (momwire#1132). False, and a `compact=True` fill falls back to the square
    # Z and slices it: the same bits, none of the saving.
    compact_ok: bool = False
    # `(seg_l, seg_r, ground_z, base) -> (I, J, Q)`: the below/below segment
    # pairs whose remainder needs more than the base order, keyed to grazing
    # height (momwire#1672), local to the below segments; None lists none.
    below_remainder_pairs: Callable | None = None
    # `(x, y, d_b, *, r1_cap, floor) -> (r1_max, th_min)`: the extents the
    # serve plan reads (`_below_geometry.pair_extents_below`), so the plan can
    # decide a grazing pass on a subset first (`grazing_certain`,
    # momwire#2318); None runs every pass in full.
    pair_extents: Callable | None = None
    # `(geom, seg_idx) -> (points, tangents, W)` at the below/below
    # remainder's own order (momwire#1752 S1); None reads `nodes`' (the
    # cross block's) for it, as before.
    remainder_nodes: Callable | None = None
    # momwire#1860 B1 (the opt-in feature `crossing_above_rule`): `(geom,
    # a_idx, obs_idx) -> (points, tangents, W, pairs, reads)`, the solver's own
    # above-ground remainder rule over the above segments -- its base-order
    # nodes and moment weights, the segment pairs it raises (global indices,
    # as `remainder_pair_correction` takes them, or None), and every point
    # its grid reads take (None when they cannot be listed). Given, a
    # CROSSING deck's above/above remainder is filled at that rule instead of
    # at the cross block's `n_qp_buried_field`, unless that would fill more
    # grid than the shipped route (`crossing_above_grid`); None is the
    # shipped fill. `obs_idx` (momwire#2318) is a restricted fill's above
    # observers, whose pairs alone are listed; None lists every pair.
    crossing_above_rule: Callable | None = None
    # With `crossing_above_rule`: `(supp_seg, polys, n_seg, I, J) -> E` and
    # `(side, geom, supp_seg, polys, grid, pairs, entries=E)`, the raised
    # pairs' entries and their correction into a side store (bspline's
    # `_remainder_pair_entries` / `_remainder_pair_correction`).
    remainder_pair_entries: Callable | None = None
    remainder_pair_correction: Callable | None = None
    # The opt-in feature `crossing_cheb` on the crossing serve:
    # `(ctx, a_idx, b_idx, Z) -> served`, the whole serve (cross blocks and
    # self completions) folded into the square Z by the formulation's own
    # table route, or False with Z untouched and the serve below runs. None
    # (off, or a formulation without one) is the serve below, bit for bit.
    crossing_cheb: Callable | None = None
    # momwire#2296: each medium's close pairs and their images, added just
    # before the loading (`BSplineSolver._add_close_pair_buried_correction`,
    # with `row_of` the fill's observer-row map); None adds nothing.
    close_pairs: Callable | None = None


class BuriedPlan(NamedTuple):
    """What `plan_buried` hands the fill: the media, the pair-class index
    sets, the quadrature nodes at each order the fill queries, the crossing
    labels and the serve plan."""

    below: object
    a_idx: object
    b_idx: object
    eps_t: object
    eps_m: object
    k_p: object
    k_m: object
    c2: object
    a_m: object
    obs_a: object
    t_a: object
    W_a: object
    obs_b: object
    t_b: object
    W_b: object
    crossing_j: object
    crossing_plan: object
    obs_ax: object
    t_ax: object
    W_ax: object
    obs_bx: object
    t_bx: object
    W_bx: object
    plan: object
    # momwire#1672: the below/below pairs raised above the base order
    # (`BuriedFills.below_remainder_pairs`), or None.
    bb_pairs: object = None
    # momwire#1752 S1: the below/below remainder's nodes at its own order
    # (`obs_b`'s when the caller names no `remainder_nodes`).
    obs_bb: object = None
    t_bb: object = None
    W_bb: object = None


# `grazing_certain` (momwire#2318): the shallowest nodes of a plan's below
# cloud it walks, and the relative margin its verdict keeps from the floor and
# the cap.
_GRAZING_PROBE_NODES = 1024
_GRAZING_PROBE_MARGIN = 1e-6


def grazing_certain(points, ground_z, k_m, pair_extents):
    """Whether `serve_plan` over the below cloud `points` certainly refuses
    at the below/below grazing floor (momwire#2318), decided on the cloud's
    `_GRAZING_PROBE_NODES` shallowest nodes.

    The subset's pairs are pairs of the cloud, each computed by the same
    arithmetic, so the cloud's shallowest angle is at most the subset's. A
    verdict of True needs the subset under the floor, and every subset pair
    inside the R1 cap, each by `_GRAZING_PROBE_MARGIN` relative: then the
    full walk refuses whichever of its routes it takes -- the accelerated
    all-pairs walk, or (a cloud reaching past the cap) the capped numpy
    walk, whose per-pair rounding can differ from the accelerated one's in
    the last bits, which the margin covers. False promises nothing: the
    caller runs the full plan, as it always did. Shallow nodes are where the
    floor is reached (a depth sum near zero across a plane-wide spacing),
    which is why the raised nodes beside a crossing node refuse here.
    """
    pts = np.asarray(points, dtype=np.float64)
    d = ground_z - pts[:, 2]
    if d.size > _GRAZING_PROBE_NODES:
        take = np.argpartition(d, _GRAZING_PROBE_NODES)[:_GRAZING_PROBE_NODES]
        take.sort()
        pts, d = pts[take], d[take]
    r1_max, th_min, cap, floor = below_grazing(
        np.ascontiguousarray(pts[:, 0]),
        np.ascontiguousarray(pts[:, 1]),
        d,
        k_m,
        pair_extents,
    )
    keep = 1.0 - _GRAZING_PROBE_MARGIN
    return bool(r1_max <= cap * keep and th_min < floor * keep)


def plan_buried(
    geom,
    *,
    nodes,
    below_segments,
    buried_medium,
    refuse_out_of_scope_fn,
    crossing_junctions_fn,
    serve_plan_fn,
    below_pairs_fn=None,
    ground_z=None,
    remainder_nodes=None,
    pair_extents=None,
):
    """Everything the buried fill decides before it fills a grid, in the
    order it decides it: the solver's out-of-scope configurations, the
    crossing labels and their scope check, the cross block's Gauss order,
    and the serve plan over the union of every node rule the fill will query.

    One body with two callers. `compute_Z_operator_buried` runs it and then
    fills. `BSplineSolver.buried_serve_refusal` runs it and stops, so a
    caller that wants to refuse before paying for a fill (antennaknobs#1135,
    #1464) gets the fill's own verdict on the fill's own quadrature nodes.
    A second copy of this sequence would be a verdict that can part from
    the fill's; `below_reach_refusal` over polyline vertices is the
    conservative approximation it replaces for callers that have a solver.

    `pair_extents` is the extents `serve_plan_fn` reads
    (`_below_geometry.pair_extents_below`), handed in so the grazing passes
    can be decided on a subset first (`grazing_certain`); None decides every
    pass by the full call.
    """
    below = below_segments(geom)
    b_idx = np.nonzero(below)[0]
    a_idx = np.nonzero(~below)[0]
    eps_t, eps_m, k_p, k_m, c2, a_m = buried_medium()

    refuse_out_of_scope_fn(geom)
    obs_a, t_a, W_a = nodes(geom, a_idx)
    obs_b, t_b, W_b = nodes(geom, b_idx)
    # Asked ONCE, and asked UNCONDITIONALLY (momwire#700). It used to sit
    # inside `bool(a_idx.size and ...)` at the plan site and behind the
    # same guard again below, so on a WHOLLY-below deck — no above
    # segment — Python short-circuited both calls and momwire#698's
    # exemption audit never ran at all. `_crossing_junctions` is a
    # VALIDATION as much as a label (it is where a grounded junction that
    # cannot cross gives its exemption back), and a validation behind a
    # short-circuit is a validation that does not run. Razor asks it
    # unconditionally in `_refuse_buried_geometry`, which is why the two
    # trunks answered differently on the same deck.
    crossing_j = crossing_junctions_fn()
    # A DETACHED deck -- wires on both sides and no crossing junction --
    # takes the crossing serve too since momwire#2354, with no crossing node
    # (`detached_crossing`).
    crossing_plan = bool(a_idx.size and (crossing_j or DETACHED_CROSSING))

    # --- the cross block's own Gauss order (momwire#1004) ----------------
    # PER PAIR CLASS, not per fill: the raised order is for the transmitted
    # blocks, whose two media can come closer than a segment. The two
    # same-medium remainders above have no such pair — the closest above/above
    # distance is a mesh spacing, not a clearance — so raising them would
    # multiply the most expensive blocks in the fill by up to 16 for nothing.
    # A crossing deck skips the transmitted grid entirely (`_crossing_fill`'s
    # designed direct evaluation), so it skips this too.
    #
    # The nodes carry the order; nothing downstream is told it. Both
    # `f.field_galerkin_block` calls below read it back off the arrays' own
    # shapes, which is what makes "the order the nodes were built at" and "the
    # order the table is reshaped by" one fact instead of two that can part.
    q_factor = 1
    if a_idx.size and not crossing_plan:
        q_factor = near_q_factor(
            *cross_pair_separation(geom["seg_l"], geom["seg_r"], a_idx, b_idx)
        )
    if q_factor > 1:
        obs_ax, t_ax, W_ax = nodes(geom, a_idx, q_factor=q_factor)
        obs_bx, t_bx, W_bx = nodes(geom, b_idx, q_factor=q_factor)
        # `serve_plan` sizes every extent on "the union of EVERY rule the
        # caller will query with" — its own D2 contract, and this is the
        # second trunk to have two rules. A ladder built on the base nodes
        # alone is one the raised-order fill then queries outside of, and the
        # grid refuses rather than clamps.
        plan_a = np.vstack([obs_a, obs_ax])
        plan_b = np.vstack([obs_b, obs_bx])
    else:
        obs_ax, t_ax, W_ax = obs_a, t_a, W_a
        obs_bx, t_bx, W_bx = obs_b, t_b, W_b
        plan_a, plan_b = obs_a, obs_b

    # --- the below/below remainder's grazing pairs (momwire#1672) ---------
    # The remainder is "smooth over a segment" only away from the surface: a
    # buried wire within a segment of it sees its own mirror at d + d', a
    # spike the base order cannot see, and shallow radials converged tens of
    # ohms slowly in X. The pairs that need more are listed by the rule the
    # above-ground remainder keys its order by (momwire#631/#1189), and their
    # raised-order nodes join the plan, which sizes the grid on the union of
    # every node rule the fill will query.
    # momwire#1752 S1: the below/below remainder's own order. Its nodes do
    # not join the plan: an n-point Gauss rule's nodes lie inside the hull of
    # an m-point rule's for n < m, so the base nodes' extents already cover
    # them (R1 is convex over a segment pair, the depth sum linear), and the
    # grid and the cross block's sizing stay exactly what they were.
    if remainder_nodes is not None and b_idx.size:
        obs_bb, t_bb, W_bb = remainder_nodes(geom, b_idx)
    else:
        obs_bb, t_bb, W_bb = obs_b, t_b, W_b
    bb_pairs = None
    q_base = 0
    if below_pairs_fn is not None and b_idx.size:
        q_base = obs_bb.shape[0] // b_idx.size
        bb_pairs = below_pairs_fn(
            geom["seg_l"][b_idx], geom["seg_r"][b_idx], float(ground_z), q_base
        )
        bb_pairs = _same_wire(bb_pairs, geom, b_idx)

    # A raised node sits closer to its segment's ends than any base node, so
    # beside a crossing node (depth 0 at the shared end) the raised pairs can
    # reach under the grid's grazing floor and refuse a deck the base order
    # served. They are raised only as far as the grid serves: each refusal of
    # the floor halves every listed order, and a list that halves away to the
    # base is the base fill exactly -- the deck serves, or refuses, as before.
    #
    # Only when nothing is left to halve does a CROSSING deck take the floor
    # clamp (momwire#2209 G1, `grazing_clamp_rule`): every deck served before
    # it is served by the same sequence and keeps its bytes.
    #
    # A refusal the plan would raise is decided first on the cloud's
    # shallowest nodes where it can be (`grazing_certain`, momwire#2318): the
    # first lists put thousands of raised nodes in the cloud, and each
    # refused pass walked every pair of it only to be thrown away. Only a
    # certain refusal is skipped, so every pass that is not refused is the
    # full call it always was, and the plan is the same bytes.
    clamp = False
    while True:
        pb = plan_b
        if bb_pairs is not None:
            pb = np.vstack([plan_b, _raised_nodes(geom, b_idx, bb_pairs)])
            if pair_extents is not None and grazing_certain(
                pb, ground_z, k_m, pair_extents
            ):
                bb_pairs = _halved(bb_pairs, q_base)
                continue
        try:
            kw = {"clamp_grazing": True} if clamp else {}
            plan = serve_plan_fn(
                geom,
                a_idx,
                plan_a,
                pb,
                k_p,
                k_m,
                crossing=crossing_plan,
                **kw,
            )
            break
        except ValueError as exc:
            if not _is_grazing_refusal(exc):
                raise
            if bb_pairs is None:
                # Keyed on the crossing JUNCTIONS, not the plan: a detached
                # deck on the crossing plan (momwire#2354) keeps the
                # below/below refusal it had, since the clamp was measured
                # beside crossing nodes only.
                if clamp or not grazing_clamp_rule(crossing_j, exc):
                    raise
                clamp = True
                continue
            bb_pairs = _halved(bb_pairs, q_base)
    return BuriedPlan(
        below,
        a_idx,
        b_idx,
        eps_t,
        eps_m,
        k_p,
        k_m,
        c2,
        a_m,
        obs_a,
        t_a,
        W_a,
        obs_b,
        t_b,
        W_b,
        crossing_j,
        crossing_plan,
        obs_ax,
        t_ax,
        W_ax,
        obs_bx,
        t_bx,
        W_bx,
        plan,
        bb_pairs,
        obs_bb,
        t_bb,
        W_bb,
    )


# momwire#2209 G1: whether a crossing deck serves its sub-floor below/below
# pairs at the floor (`grazing_clamp_rule`). A module switch rather than a
# constant so the floor's own measurements (the pre-#2209 refusals of the
# crossing decks that #1187 and U9 pinned) can still be asked with it off.
GRAZING_CLAMP = True

# momwire#2354: a DETACHED deck (wires above and below the interface, no
# crossing junction) takes the crossing serve -- `_crossing_fill`'s
# mixed-potential cross blocks with no crossing node, and the
# `crossing_cheb` table -- instead of the two field-form transmitted blocks
# over the below->above grid, as razor2p's detached route has since
# momwire#1149 U1. Measured on invented 32/64-radial decks
# (`scratch/2354/`): the two forms agree to ~1e-6 of |Z| with each wire at
# its own radius, and the crossing form is ~5x faster warm.
#
# TEST-ONLY to set False: the field form, the independent spelling the
# crossing form was measured against (and razor2p's detached gates' own
# reference). Python only: the C++ fill core (`fill_buried`, the bs2
# executables) has no field-form detached route any more, so with this off
# exe == Python does not hold on a detached deck.
DETACHED_CROSSING = True


def grazing_clamp_rule(crossing, exc):
    """Whether a below/below grazing refusal `exc` is served at the floor
    instead (momwire#2209 G1): on a CROSSING deck only, and only the
    below/below floor (the cross-medium one never reaches a crossing deck).

    Owner decision (option B): the raised #1672 orders halve first, as they
    always have, and the clamp is asked only of the base order, so every deck
    served before keeps its bytes. Measured on elevated radial fields of
    4-32 radials with legs at 1-5 deg either side of the interface
    (`scratch/2209-many-radials/`, PLAN.md G1/B): the pairs under the floor
    carry ~1e-3 ohm of Z, and a buried leg leaving a crossing node at any
    slope puts quadrature nodes a fraction of a millimetre deep, so pairs
    between legs of two DIFFERENT nodes graze."""
    return (
        GRAZING_CLAMP
        and bool(crossing)
        and str(exc).startswith(BURIED_GRAZING_REFUSAL.split("{", 1)[0])
    )


def _is_grazing_refusal(exc):
    """Whether `exc` is a plan's grazing-floor refusal (below/below, or the
    cross block's), the refusals raised nodes can bring on."""
    prefixes = tuple(
        t.split("{", 1)[0]
        for t in (BURIED_GRAZING_REFUSAL, BURIED_CROSS_GRAZING_REFUSAL)
    )
    return str(exc).startswith(prefixes)


def _same_wire(pairs, geom, b_idx):
    """The listed pairs whose two segments lie on one wire, or None.

    Pairs across wires are the corner where radials meet at a hub, listed
    there because each radial's mirror passes close to its neighbours'
    first nodes. Raising them cost a 32-radial screen 5x and moved X by at
    most 0.3 ohm, within 0.1 ohm of the converged value either way (16
    radials: -1.55 / -1.35 ohm at 40 segments per wavelength with / without
    them, -1.46 / -1.44 at 400), so only the pairs along a wire are raised."""
    I, J, Q = pairs
    wire = np.searchsorted(np.asarray(geom["seg_offsets"]), b_idx, side="right") - 1
    keep = wire[I] == wire[J]
    if not np.any(keep):
        return None
    return I[keep], J[keep], Q[keep]


def _halved(pairs, base):
    """Every listed order halved; the pairs that reach the base order drop
    out, and an empty list is None (the base fill)."""
    I, J, Q = pairs
    Q = Q // 2
    keep = Q > base
    if not np.any(keep):
        return None
    return I[keep], J[keep], Q[keep]


def _raised_nodes(geom, b_idx, pairs):
    """Every listed below segment's Gauss nodes at the largest order any of
    its pairs takes: the points `_below_pair_correction` will query."""
    I, J, Q = pairs
    n = b_idx.size
    qmax = np.zeros(n, dtype=np.int64)
    np.maximum.at(qmax, I, Q)
    np.maximum.at(qmax, J, Q)
    out = []
    for q in np.unique(qmax[qmax > 0]):
        segs = b_idx[qmax == q]
        xg, _wg = leggauss(int(q))
        tq = 0.5 * (xg + 1.0)
        sl, sr = geom["seg_l"][segs], geom["seg_r"][segs]
        out.append(
            (sl[:, None, :] + tq[None, :, None] * (sr - sl)[:, None, :]).reshape(-1, 3)
        )
    return np.vstack(out)


def _pair_side(geom, segs, q, d1):
    """`(nodes (n, q, 3), tangents (n*q, 3), W (n, d1, q))` at Gauss order q:
    `field_nodes`' rule with the polynomial moment weights folded on."""
    xg, wg = leggauss(int(q))
    tq = 0.5 * (xg + 1.0)
    sl, sr = geom["seg_l"][segs], geom["seg_r"][segs]
    h = geom["h_per_seg"][segs]
    nodes = sl[:, None, :] + tq[None, :, None] * (sr - sl)[:, None, :]
    u = h[:, None] * tq[None, :]
    w = 0.5 * h[:, None] * wg[None, :]
    W = w[:, None, :] * np.float_power(u[:, None, :], np.arange(d1)[None, :, None])
    return nodes, np.repeat(geom["tangents"][segs], int(q), axis=0), W


def _pair_moments(F, Wo, Ws):
    """`Jf[k, p, P] = Σ_a Σ_b Wo[k, p, a] F[k, a, b] Ws[P, b]` for one source
    segment's pairs, in arithmetic the C++ fill replays bit for bit: the real
    and imaginary parts apart, each sum numpy's pairwise sum over a
    contiguous last axis (`_bspline_fill_core.cpp`'s `below_pair_moments`)."""
    out = np.empty(F.shape[:1] + (Wo.shape[1], Ws.shape[0]), dtype=np.complex128)
    for part, F_part in ((0, F.real), (1, F.imag)):
        Fp = np.ascontiguousarray(F_part)
        t = np.add.reduce(Fp[:, :, None, :] * Ws[None, None, :, :], axis=-1)
        tT = np.ascontiguousarray(t.transpose(0, 2, 1))
        J = np.add.reduce(Wo[:, :, None, :] * tT[:, None, :, :], axis=-1)
        if part == 0:
            out.real = J
        else:
            out.imag = J
    return out


def _below_pair_correction(
    Z, geom, b_idx, pairs, supp_seg, polys, proj, obs_b, W_b, *, keep_obs, row_of
):
    """The listed below/below pairs at their own order, in place
    (momwire#1672): the block was filled at the base order over every pair,
    so each listed pair swaps its base-order moments for its own,
    `Z -= P·(Jf_q − Jf_base)·P` (the field-form block subtracts).

    `keep_obs` is the observer restriction (global below segments; None for
    all) and `row_of` the row-compact map, as the block itself takes them.
    Every step is one the C++ fill replays: the moments by `_pair_moments`,
    the scatter in list order with scalar sums.
    """
    I, J, Q = pairs
    if keep_obs is not None:
        keep = np.isin(b_idx[I], keep_obs)
        I, J, Q = I[keep], J[keep], Q[keep]
    if I.size == 0:
        return
    d1 = polys.shape[2]
    q0 = obs_b.shape[0] // b_idx.size
    nodes0 = obs_b.reshape(b_idx.size, q0, 3)
    tang = geom["tangents"]
    W0 = np.ascontiguousarray(W_b.transpose(1, 0, 2))  # (segment, p, node)
    dJ = np.zeros((I.size, d1, d1), dtype=np.complex128)
    # One projection per (source segment, order): its observers are that
    # column of the list, each read at the pair's own order on both sides.
    grp = np.lexsort((J, Q))
    cuts = np.flatnonzero((np.diff(Q[grp]) != 0) | (np.diff(J[grp]) != 0)) + 1
    for run in np.split(grp, cuts):
        j, q = int(J[run[0]]), int(Q[run[0]])
        obs = I[run]
        on, ot, oW = _pair_side(geom, b_idx[obs], q, d1)
        sn, st, sW = _pair_side(geom, b_idx[[j]], q, d1)
        F = proj(on.reshape(-1, 3), ot, sn.reshape(-1, 3), st).reshape(obs.size, q, q)
        hi = _pair_moments(F, oW, sW[0])
        # the base order's own moments, on the nodes and weights the block read
        F0 = proj(
            nodes0[obs].reshape(-1, 3),
            np.repeat(tang[b_idx[obs]], q0, axis=0),
            nodes0[j],
            np.repeat(tang[b_idx[[j]]], q0, axis=0),
        ).reshape(obs.size, q0, q0)
        lo = _pair_moments(F0, W0[obs], W0[j])
        dJ[run] = hi - lo
    # (basis, wing) resting on each segment, live wings only, by basis then wing
    live = (supp_seg >= 0) & np.any(polys != 0.0, axis=2)
    mm, aa = np.nonzero(live)
    by_seg = {}
    for m, a in zip(mm.tolist(), aa.tolist(), strict=True):
        by_seg.setdefault(int(supp_seg[m, a]), []).append((m, a))
    for k in range(I.size):
        go, gs = int(b_idx[I[k]]), int(b_idx[J[k]])
        dr, di = dJ[k].real.tolist(), dJ[k].imag.tolist()
        for m, a in by_seg.get(go, ()):
            r = m if row_of is None else int(row_of[m])
            if r < 0:
                continue
            pm = polys[m, a].tolist()
            # u[P] = Σ_p pm[p] dJ[p, P], then v = Σ_P u[P] pn[P], in order
            ur = [0.0] * d1
            ui = [0.0] * d1
            for P in range(d1):
                sr = pm[0] * dr[0][P]
                si = pm[0] * di[0][P]
                for p in range(1, d1):
                    sr += pm[p] * dr[p][P]
                    si += pm[p] * di[p][P]
                ur[P], ui[P] = sr, si
            for n, b in by_seg.get(gs, ()):
                pn = polys[n, b].tolist()
                vr = ur[0] * pn[0]
                vi = ui[0] * pn[0]
                for P in range(1, d1):
                    vr += ur[P] * pn[P]
                    vi += ui[P] * pn[P]
                Z[r, n] -= complex(vr, vi)


def _crossing_basis_rows(supp_seg, polys, rows):
    """The BASIS rows whose whole live support lies inside the segment set
    `rows` — the crossing family's restriction (momwire#1029 phase 2).

    ALL-OR-NOTHING, asserted rather than assumed. The crossing block is
    basis-shaped on both axes, so a partially-covered basis has no honest row
    to write: half its support would be filled and half left out, and the
    answer would be neither the full row nor zero. It cannot happen for the
    callers that exist — no basis straddles two wires (momwire#1029 S-0's S0a)
    and the sector route restricts by whole wires — so a violation is a new
    caller, and it gets a refusal by name rather than a silent half-row.

    The mask is on the POLYNOMIAL, never on the segment id: `supp_seg` rows are
    zero-padded, so an unlive slot naming segment 0 would otherwise read as a
    support segment (the padding trap `_crossing_fill._basis_samples` guards).
    """
    supp_seg = np.asarray(supp_seg)
    live = np.any(np.asarray(polys) != 0.0, axis=2)
    inside = np.isin(supp_seg, rows) & live
    n_in = inside.sum(axis=1)
    n_live = live.sum(axis=1)
    bad = np.flatnonzero((n_in != 0) & (n_in != n_live))
    if bad.size:
        m = int(bad[0])
        raise ValueError(
            f"rows= restricts the crossing block by BASIS row, and basis {m} "
            f"has {int(n_in[m])} of its {int(n_live[m])} live support segments "
            f"inside the requested segment set. A partly-covered basis has no "
            f"honest crossing row: the block is basis-shaped on both axes, so "
            f"half a support would fill half a row. Restrict by whole wires "
            f"(momwire#1029 phase 2; {int(bad.size)} basis rows are split)"
        )
    return np.flatnonzero((n_live > 0) & (n_in == n_live)).astype(np.int64)


def compute_Z_operator_buried(
    geom,
    supp_seg,
    polys,
    *,
    f,
    below_segments,
    buried_medium,
    refuse_out_of_scope_fn,
    crossing_junctions_fn,
    serve_plan_fn,
    somm_grid_fn,
    crossing_node_members_fn,
    ground_z,
    eps,
    omega,
    mu,
    cancel_flag,
    chunked,
    rows=None,
    compact=False,
    wire_labels=None,
):
    """The mixed-medium dense Z: per-segment media, three pair classes,
    one matrix (momwire#553 U5).

    `rows` (momwire#1029) restricts the OBSERVER axis of the fill. None is
    exactly today's path, byte for byte. A subset — an array of global segment
    indices — computes only those rows of Z and leaves EVERY OTHER ROW EXACTLY
    ZERO. The PLAN is never restricted — every grid extent and quadrature order
    is computed from the full index sets — so a restricted fill and a full one
    agree row by row on the requested rows. A caller that restricts rows owns
    the consequences downstream: the result is not a solvable operator on its
    own.

    **`compact=True` (momwire#1132) returns `(Z[R], R)` instead**, R being the
    basis rows `rows` covers (`_crossing_basis_rows`: whole supports, refused
    by name if split). A `rows=` fill writes only those rows, yet the square
    destination it wrote them into was fully RESIDENT: numpy backs a large
    `np.zeros` with transparent huge pages, and in column-major order one
    2 MB page spans ~16 columns, so writing 90 rows across every column
    touched every page -- 1047 MB at 150 radials to hold 11 MB. The compact
    fill allocates `(len(R), n_basis)` and hands every writer the map
    `row_of` (basis row -> compact row, -1 off R): the windowed assemblers,
    the field-form block, the crossing composition and the loading. Each
    moves only the ADDRESS of its adds, never their arithmetic or order, so
    `Z[R]` is the `rows=` fill's rows bit for bit. On a solver without the
    `row_of` kernels (`f.compact_ok` False) or off the chunked route, the
    square fill runs and is sliced -- the same bits, none of the saving.

    **The crossing family is restricted too, since phase 2 (momwire#1109).**
    Phase 1 filled it whole and said so, because the routing reads its
    transpose (`Z -= t; Z -= t.T`) and a row restriction would drop the columns
    that transpose needs. Phase 2 asks the fill for BOTH slices — `t[R, :]` and
    `t[:, R]` — out of one evaluation of the kernel tables, so the transpose
    costs a different gather rather than a second fill. `R` is the BASIS rows
    whose whole support lies inside `rows`, which is exactly the basis rows of
    those segments: no basis straddles two wires (momwire#1029 S-0's S0a) and
    the callers restrict by whole wires, so the map is all-or-nothing and this
    routine refuses by name if it is ever not.

    A deck with buried wires is filled pair class by pair class, and the
    classes are not variants of each other:

    * **above/above** — the shipped composition, unchanged. Direct at k₀
      through the mixed potential in air, minus `C₂·image + Q`.
    * **below/below** — the same SHAPE in the lower medium and nothing
      else shared. Direct at k_m through the mixed potential written in
      the medium (jωμ₀ on A, 1/(jωε̃_m) on Φ — the `float(self.eps)` seam
      this unit lands), minus `A_m·image + Q_below`, with the image
      mirrored through the interface exactly as the ±=+ one is and
      `A_m = (1 − ε̃)/(1 + ε̃)` in C₂'s place. The image of a below source
      is ABOVE, and its interaction with a below observer is the k_m
      direct kernel at the image distance — the phase-0 composition,
      EQUATIONS.md §Regime 2.
    * **cross-medium** — neither. The transmitted integral is the WHOLE
      field across the interface: no direct term, no image term, no
      mixed-potential prefactors, just `⟨E, testing⟩` subtracted like any
      field-form block. Both directions are filled and their agreement is
      the reciprocity gate. It is also the only block on this fill whose
      quadrature order depends on the GEOMETRY: `near_q_factor` raises it
      when the two media come closer than a segment, which is exactly where
      the calibrated order under-resolves the 1/R^3 integrand (momwire#1004).

    The three field-form blocks (the two remainders and the transmitted
    pair) all subtract, because a field's contribution to the EFIE
    Galerkin matrix is `−⟨f, E⟩` and the mixed-potential block is that
    same functional written out; the ±=+ path's single `Z -= (C₂·img + Q)`
    is the same convention and this method keeps it verbatim.

    **The fifth inversion lives in that last sentence.** "The
    mixed-potential block is that same functional written out" is true up
    to an integration-by-parts BOUNDARY TERM `[f_m·Φ_n]` at each end of a
    basis's support, and momwire has always mixed the two forms — MP for
    direct and image, field-form for the remainder — because every basis
    that vanishes at its own ends makes that term identically zero. A
    ground CONTACT basis does not vanish there. The shipped path gets away
    with it because its field-form block is a small REMAINDER, so a
    boundary term on a small block is a small error; this fill's
    cross-medium block is the WHOLE interaction between the two media, and
    the same term is O(1) of it. Measured at ε̃ = 1, where the entire
    buried fill must reproduce the free-space fill exactly: 2.5 relative
    on the contact basis and 1e-8 on every other one, unmoved by
    quadrature order, against 1.0e-5 everywhere once the above wire is
    lifted clear of the plane. That is why `_medium_spec` refuses a
    ground contact and a buried wire on the same deck, and it is the same
    shape as the arc's other four inversions: a ±=+ convenience whose
    licence is "the remainder is small", used where nothing is a
    remainder. Undoing it wants the transmitted family's scalar
    POTENTIALS, so the cross block can be written mixed-potential like
    its neighbours — and on a deck with a CROSSING junction that is now
    exactly what happens: the crossing branch below fills the cross pair
    with `_crossing_fill`'s complete designed mixed-potential spelling,
    boundary terms, corner and all (momwire#524 phase 2, adjudicated
    2026-08-26). The contact-plus-buried refusal itself still stands
    while P3 re-scores its anchors under the same machinery.

        Moved verbatim from `BSplineSolver._compute_Z_operator_buried` (momwire
        #980 step C part 2). The bodies are the solver method's own -- the
        buried, crossing, transmitted and razor suites pin every number they
        pinned before the move -- with `self.X` replaced by the data or the
        callable it stands for and nothing else changed.
    """

    def _sub_field_galerkin(Z, f, *args, symmetric=False):
        """The block, subtracted from Z without the (n, n) transient when the
        kernel can accumulate into a strided target (momwire#1115 part 3).

        The two spellings are NOT bit-identical: the block's observer loop
        chunks, so a basis row straddling a chunk boundary reassociates into
        Z. They agree to the 1e-12 the buried gates carry, which is the
        tolerance this lever was registered under.

        Nested rather than module level on purpose: `test_g980c_5` walks THIS
        function's AST to prove the routing reaches the solver only through
        the bundle, and a helper lifted out of it takes
        `f.field_galerkin_block` and `f.field_galerkin_out_ok` out of that
        proof -- the seam would still hold and the test could no longer see
        it.
        """
        # `symmetric` rides only when asked for, so every other block's call
        # is the one it always was.
        kw = {"symmetric": True} if symmetric else {}
        if row_of is not None:
            # momwire#1132: `f.compact_ok` promises the row-compact target.
            f.field_galerkin_block(*args, out=Z, scale=-1.0, row_of=row_of, **kw)
        elif f.field_galerkin_out_ok:
            f.field_galerkin_block(*args, out=Z, scale=-1.0, **kw)
        else:
            np.subtract(Z, f.field_galerkin_block(*args, **kw), out=Z)

    (
        below,
        a_idx,
        b_idx,
        eps_t,
        eps_m,
        k_p,
        k_m,
        c2,
        a_m,
        obs_a,
        t_a,
        W_a,
        obs_b,
        t_b,
        W_b,
        crossing_j,
        crossing_plan,
        obs_ax,
        t_ax,
        W_ax,
        obs_bx,
        t_bx,
        W_bx,
        plan,
        bb_pairs,
        obs_bb,
        t_bb,
        W_bb,
    ) = plan_buried(
        geom,
        nodes=f.nodes,
        below_segments=below_segments,
        buried_medium=buried_medium,
        refuse_out_of_scope_fn=refuse_out_of_scope_fn,
        crossing_junctions_fn=crossing_junctions_fn,
        serve_plan_fn=serve_plan_fn,
        below_pairs_fn=f.below_remainder_pairs,
        ground_z=ground_z,
        remainder_nodes=f.remainder_nodes,
        pair_extents=f.pair_extents,
    )
    gz = ground_z
    # momwire#1132: the row-compact target, resolved before any fill so a
    # split basis is refused before one. `row_of` stays None on the square
    # path and on the sliced fallback, which is what keeps both byte for byte
    # today's fill.
    compact_rows = row_of = None
    if compact:
        if rows is None:
            raise ValueError("compact=True restricts rows: pass rows= as well")
        compact_rows = _crossing_basis_rows(
            supp_seg, polys, np.asarray(rows, dtype=np.int64)
        )
        if chunked and f.compact_ok:
            row_of = np.full(supp_seg.shape[0], -1, dtype=np.int64)
            row_of[compact_rows] = np.arange(compact_rows.size, dtype=np.int64)
    # momwire#1029: the observer restriction, per pair class. Resolved AFTER
    # `plan_buried`, so nothing the plan decides can see it.
    if rows is None:
        obs_a_idx, obs_b_idx = a_idx, b_idx
    else:
        rows = np.asarray(rows, dtype=np.int64)
        obs_a_idx = np.intersect1d(a_idx, rows, assume_unique=True)
        obs_b_idx = np.intersect1d(b_idx, rows, assume_unique=True)

    def _narrow(idx, keep, obs, t_obs, W):
        """The node rows of `keep` within `idx`, at the plan's own order."""
        if rows is None or len(keep) == len(idx):
            return obs, t_obs, W
        pos = np.searchsorted(idx, keep)
        q = len(obs) // max(len(idx), 1)
        take = (pos[:, None] * q + np.arange(q)[None, :]).ravel()
        return obs[take], t_obs[take], W[:, pos, :]

    # --- the two direct blocks and the two image blocks, each in its
    #     own medium. Chunked whenever the windowed assemblers' complex-
    #     eps~ twins are built (momwire#915): the same four terms with the
    #     same signs, never a (d+1, d+1, N, N) tensor, and faster even
    #     where the tensor fits (12 radials: 3.5 -> 2.7 s) because the
    #     zero-padded scatter of `_build_J_blocks_subset` is gone. The
    #     dense route below is the REFERENCE every buried gate was pinned
    #     on and the chunked route is gated against it at 1e-12.
    if not chunked:
        f.checkpoint()
        Z = f.assemble_Z(
            f.build_J_blocks_subset(geom, k_m, b_idx, obs_idx=obs_b_idx),
            supp_seg,
            polys,
            geom,
            eps=eps_m,
        )
        td_img = f.image_tangent_dot(geom["tangents"])
        if a_idx.size:
            f.checkpoint()
            Z += f.assemble_Z(
                f.build_J_blocks_subset(geom, k_p, a_idx, obs_idx=obs_a_idx),
                supp_seg,
                polys,
                geom,
            )
            f.checkpoint()
            Z -= f.image_Z_weighted(
                f.build_J_blocks_subset(
                    geom, k_p, a_idx, mirror_sources=True, obs_idx=obs_a_idx
                ),
                supp_seg,
                polys,
                c2 * td_img.astype(np.complex128),
                np.full(td_img.shape, c2, dtype=np.complex128),
            )
        f.checkpoint()
        Z -= f.image_Z_weighted(
            f.build_J_blocks_subset(
                geom, k_m, b_idx, mirror_sources=True, obs_idx=obs_b_idx
            ),
            supp_seg,
            polys,
            a_m * td_img.astype(np.complex128),
            np.full(td_img.shape, a_m, dtype=np.complex128),
            eps=eps_m,
        )
        del td_img
    else:
        n_basis = supp_seg.shape[0]
        if row_of is None:
            Z = np.zeros((n_basis, n_basis), dtype=np.complex128, order="F")
        else:
            # C order: the (n, n) Z is column-major only for LAPACK's in-place
            # factor (momwire#136), and nothing factors this one.
            Z = np.zeros((compact_rows.size, n_basis), dtype=np.complex128)
        f.accumulate_Z_subset_chunked(
            Z,
            geom,
            k_m,
            b_idx,
            supp_seg,
            polys,
            mirror_sources=False,
            eps=eps_m,
            scale=1.0,
            obs_idx=obs_b_idx,
            row_of=row_of,
        )
        if a_idx.size:
            f.accumulate_Z_subset_chunked(
                Z,
                geom,
                k_p,
                a_idx,
                supp_seg,
                polys,
                mirror_sources=False,
                eps=eps,
                scale=1.0,
                obs_idx=obs_a_idx,
                row_of=row_of,
            )
            f.accumulate_Z_subset_chunked(
                Z,
                geom,
                k_p,
                a_idx,
                supp_seg,
                polys,
                mirror_sources=True,
                eps=eps,
                scale=-1.0,
                weight=complex(c2),
                obs_idx=obs_a_idx,
                row_of=row_of,
            )
        f.accumulate_Z_subset_chunked(
            Z,
            geom,
            k_m,
            b_idx,
            supp_seg,
            polys,
            mirror_sources=True,
            eps=eps_m,
            scale=-1.0,
            weight=complex(a_m),
            obs_idx=obs_b_idx,
            row_of=row_of,
        )

    # --- the three field-form blocks -----------------------------------
    # momwire#1860 B1 (on by default since momwire#2298): a crossing deck
    # with `_B1_MIN_ABOVE_SEGS` above segments takes the above-ground rule,
    # on the grid `crossing_above_grid` chooses.
    b1_rule = grid_b1 = None
    if (
        a_idx.size >= _B1_MIN_ABOVE_SEGS
        and crossing_j
        and f.crossing_above_rule is not None
    ):
        # momwire#2318: a restricted fill's rule lists only its observed pairs
        b1_rule = f.crossing_above_rule(
            geom, a_idx, None if rows is None else obs_a_idx
        )
        grid_b1 = crossing_above_grid(
            somm_grid_fn, eps_t, plan["r1_above"], obs_a, b1_rule[4], gz, cancel_flag
        )
    if grid_b1 is not None:
        _crossing_above_remainder(
            Z,
            f,
            b1_rule,
            f.remainder_pair_entries,
            f.remainder_pair_correction,
            geom,
            supp_seg,
            polys,
            a_idx,
            obs_a_idx,
            _narrow,
            _sub_field_galerkin,
            grid=grid_b1,
            ground_z=gz,
            k_p=k_p,
            cancel_flag=cancel_flag,
            basis_rows=None
            if rows is None
            else _crossing_basis_rows(supp_seg, polys, rows),
            row_of=row_of,
        )
    elif a_idx.size:
        # The lazy view (momwire#1517): the nodes the above remainder reads
        # over every above node pair, a superset of any `rows=` restriction's.
        grid_above = lazy_above_grid(
            somm_grid_fn, eps_t, plan["r1_above"], obs_a, gz, cancel_flag
        )

        def proj_aa(o, to, s, ts):
            return _sommerfeld.remainder_field_proj(
                o, to, s, ts, gz, k_p, grid_above, cancel_flag=cancel_flag
            )

        o_a, ot_a, oW_a = _narrow(a_idx, obs_a_idx, obs_a, t_a, W_a)
        _sub_field_galerkin(
            Z,
            f,
            supp_seg,
            polys,
            proj_aa,
            obs_a_idx,
            a_idx,
            o_a,
            ot_a,
            oW_a,
            obs_a,
            t_a,
            W_a,
        )

    # A matrix fill integrates the table, so it takes the fill spacing
    # (`_sommerfeld_below._SOMM_BELOW_SPACING_FILL`).
    grid_below = _sommerfeld_below.get_grid_below(
        eps_t,
        k_p,
        plan["r1_below"],
        omega,
        mu=mu,
        cancel_flag=cancel_flag,
        spacing=_sommerfeld_below._SOMM_BELOW_SPACING_FILL,
        # its one reader (`remainder_field_proj_below`) is census-aware
        # (momwire#1512): the lazy table, as razor's below remainder reads it
        lazy=True,
    )

    clamp = bool(plan.get("grazing_clamped", False))

    def proj_bb(o, to, s, ts):
        return _sommerfeld_below.remainder_field_proj_below(
            o, to, s, ts, gz, k_p, k_m, grid_below, cancel_flag, clamp_grazing=clamp
        )

    o_b, ot_b, oW_b = _narrow(b_idx, obs_b_idx, obs_bb, t_bb, W_bb)
    _sub_field_galerkin(
        Z,
        f,
        supp_seg,
        polys,
        proj_bb,
        obs_b_idx,
        b_idx,
        o_b,
        ot_b,
        oW_b,
        obs_bb,
        t_bb,
        W_bb,
        # momwire#1224: unrestricted, the below/below block's two axes are
        # one node set and its table is reciprocal, so each unordered pair
        # is projected once (`_field_galerkin_block_symmetric`). An observer
        # restriction makes the block rectangular, which takes the full one.
        symmetric=rows is None,
    )
    if bb_pairs is not None:
        _below_pair_correction(
            Z,
            geom,
            b_idx,
            bb_pairs,
            supp_seg,
            polys,
            proj_bb,
            obs_bb,
            W_bb,
            keep_obs=None if rows is None else obs_b_idx,
            row_of=row_of,
        )

    crossing = crossing_j if a_idx.size else ()
    # momwire#2354: a detached deck (no crossing junction) takes the same
    # serve with no crossing node, as `plan_buried` planned it.
    if crossing or crossing_plan:
        # The node-mesh advisory (momwire#696) goes first, because
        # this is the one place per fill where the crossing serve
        # actually engages: the plan site above asks the same question
        # before the deck is committed to the crossing path. A detached
        # deck has no node to advise on.
        if crossing:
            _crossing_fill.warn_coarse_node(
                crossing_node_members_fn(crossing, f.wire_media()),
                wire_labels=wire_labels,
            )
        # The crossing serve (momwire#524 phase 2): the cross pair is
        # the COMPLETE designed mixed-potential spelling on graded
        # axes. Near / corner-adjacent pairs are direct contour
        # evaluations — no grid, no interpolation to exclude the
        # corner — while admissible far blocks ride the #688
        # admissibility split (coarse axes + low-rank ACA, parity-
        # gated against the dense fill). The transpose is
        # reciprocity, measured on the adjudication decks rather
        # than assumed. The self families get their missing by-parts
        # bnd + corner content on the dense axes; continuity through
        # the node and the AGARD slope condition then emerge from
        # the fill with no constraint row and no merged dof.
        f.checkpoint()
        ctx = f.crossing_context(geom, supp_seg, polys)
        cross_rows = (
            None if rows is None else _crossing_basis_rows(supp_seg, polys, rows)
        )
        # Where those rows live in Z: themselves on the square target, their
        # compact rows on the row-compact one (momwire#1132).
        z_rows = cross_rows if row_of is None else row_of[cross_rows]
        served = False
        if f.crossing_cheb is not None:
            if cross_rows is None:
                served = f.crossing_cheb(ctx, a_idx, b_idx, Z)
            else:
                # `crossing_cheb` on a restricted fill (momwire#2320): the kept
                # rows are the square table serve's, and only the kernel pairs
                # they read are contracted.
                z_row_of = np.full(supp_seg.shape[0], -1, dtype=np.int64)
                z_row_of[cross_rows] = z_rows
                served = f.crossing_cheb(ctx, a_idx, b_idx, Z, z_rows=z_row_of)
        if not served:
            ax_a = _crossing_fill.axis_data(ctx, a_idx)
            ax_b = _crossing_fill.axis_data(ctx, b_idx)
            if ctx.a_below is not None:
                # A TWO-RADIUS node (antennaknobs plan U5): the two cross blocks
                # are no longer transposes — above rows test lines at the above
                # radius, below rows at the buried one, and the node's point tests
                # share one radius — and continuity is closed by the crossing
                # junction's KCL row rather than left to emerge.
                if cross_rows is None:
                    # `Z -= t_above; Z -= t_below.T`, folded on the blocks' live
                    # support (momwire#1941): neither (n, n) block is held.
                    _crossing_fill.cross_complete_blocks_two_radius(
                        ctx, a_idx, b_idx, ax_a, ax_b, into=Z
                    )
                    f.checkpoint()
                    _crossing_fill.self_completions_two_radius(ctx, ax_b, ax_a, out=Z)
                else:
                    t_above, t_below = _crossing_fill.cross_complete_blocks_two_radius(
                        ctx, a_idx, b_idx, ax_a, ax_b, rows=cross_rows
                    )
                    # `t_above` is already its row slice and `t_below` its column
                    # slice: the two blocks are not transposes at two radii, so
                    # each is asked for the one half the composition below reads.
                    Z[z_rows, :] -= t_above
                    Z[z_rows, :] -= t_below.T
                    Z[z_rows, :] += _crossing_fill.self_completions_two_radius(
                        ctx, ax_b, ax_a, rows=cross_rows
                    )
            else:
                if cross_rows is None:
                    # `Z -= t_ab; Z -= t_ab.T`, folded on the block's live support
                    # (momwire#1941): the (n, n) block and its `c1 *` copy were the
                    # fill's high-water mark at bs2 hub_deck(16) x32.
                    _crossing_fill.cross_complete_block_split(
                        ctx, a_idx, b_idx, ax_a, ax_b, into=Z
                    )
                    f.checkpoint()
                    _crossing_fill.self_completions(ctx, ax_b, ax_a, out=Z)
                else:
                    t_r, t_c = _crossing_fill.cross_complete_block_split(
                        ctx, a_idx, b_idx, ax_a, ax_b, rows=cross_rows
                    )
                    Z[z_rows, :] -= t_r
                    f.checkpoint()
                    Z[z_rows, :] -= t_c.T
                    f.checkpoint()
                    Z[z_rows, :] += _crossing_fill.self_completions(
                        ctx, ax_b, ax_a, rows=cross_rows
                    )
    elif a_idx.size:
        grid_t = _sommerfeld_transmitted.get_grid_below_above(
            eps_t,
            k_p,
            plan["r_cross_max"],
            plan["zp_min"],
            plan["zp_max"],
            omega,
            mu=mu,
            r_min=plan["r_cross_min"],
            cancel_flag=cancel_flag,
        )

        def proj_ab(o, to, s, ts):
            return _sommerfeld_transmitted.transmitted_field_proj_below_to_above(
                o, to, s, ts, gz, k_p, k_m, grid_t
            )

        def proj_ba(o, to, s, ts):
            return _sommerfeld_transmitted.transmitted_field_proj_above_to_below(
                o, to, s, ts, gz, k_p, k_m, grid_t
            )

        o_ax, ot_ax, oW_ax = _narrow(a_idx, obs_a_idx, obs_ax, t_ax, W_ax)
        o_bx, ot_bx, oW_bx = _narrow(b_idx, obs_b_idx, obs_bx, t_bx, W_bx)
        _sub_field_galerkin(
            Z,
            f,
            supp_seg,
            polys,
            proj_ab,
            obs_a_idx,
            b_idx,
            o_ax,
            ot_ax,
            oW_ax,
            obs_bx,
            t_bx,
            W_bx,
        )
        _sub_field_galerkin(
            Z,
            f,
            supp_seg,
            polys,
            proj_ba,
            obs_b_idx,
            a_idx,
            o_bx,
            ot_bx,
            oW_bx,
            obs_ax,
            t_ax,
            W_ax,
        )

    if f.close_pairs is not None:
        if row_of is not None:
            f.close_pairs(Z, row_of=row_of)
        elif rows is not None and not compact:
            # the square target: only the restricted rows are filled
            held = _crossing_basis_rows(
                supp_seg, polys, np.asarray(rows, dtype=np.int64)
            )
            keep = np.full(supp_seg.shape[0], -1, dtype=np.int64)
            keep[held] = held
            f.close_pairs(Z, row_of=keep)
        else:
            f.close_pairs(Z)
    if row_of is not None:
        return f.apply_loading(Z, row_of=row_of), compact_rows
    Z = f.apply_loading(Z)
    if compact:
        return np.ascontiguousarray(Z[compact_rows]), compact_rows
    return Z
