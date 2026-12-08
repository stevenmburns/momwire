"""Mixed-potential-trunk ground composition: the `PotentialGround` object.

The potential-trunk sibling of `_field_ground.FieldGround`, and the first
unit of the razor-grounds pilot (momwire#398) that
`docs/design/solver-architecture.md` §6 proposes and §0.1 criterion 2 buys.
`FieldGround` serves `Z_mn = ⟨t_m, E[b_n]⟩`; this object serves

    Z_mn = jωμ (t_m·t_n) ⟨f_m, G f_n⟩ + (1/jωε) ⟨f′_m, G f′_n⟩,

which is `bspline.py` / `hmatrix.py` / `array_block.py` / `razor.py`. The
two never merge into one class — §2.2 of the architecture doc is explicit
about why, and the three rows of its table are visible in this file:

* the image is **mirrored geometry into the moment builder**, with the
  image sign **fused into the tangent-dot table** (`ImageGeometry` below),
  not a mirrored source handed to a field evaluator;
* the reflection-coefficient weight is **two scalars per pair**
  `(w_A, w_Φ)` — the Fresnel dyad pre-resolved into the potential
  decomposition — not a projector on `(E_ρ, E_z)`;
* `ground_phi_mode` exists at all. The field form never separates the
  charge term, so it has no analogue; here it is part of the weights'
  physics and rides inside `weight_tables` / `weight_windows`.

What IS shared with the field trunk is exactly the vocabulary the sketch
(`docs/design/field-ground-interface.md`, "what deliberately stays out")
promised would be shared: the FACTORY shape (`potential_ground_for(solver,
geom, k, omega) -> object | None`, with `None` meaning free space) and the
MODE contract (`"fold"` vs `"compose"`). Nothing else, and nothing is
imported from `_field_ground`.

Unit 1 lands the object and the **bspline dense fill's** consumption of
it: `_compute_Z_operator`'s image branch, both of its routes (the chunked
weighted-windowed accumulator and the no-accelerator moment-tensor
fallback), the enrichment fill's ε̃/sommerfeld hoists, and
`_ground_finite_Z`, whose `ground_model != "sommerfeld"` string test is
now a `mode` test. The solver's existing evaluators stay exactly where
they are and this object delegates to them, the same division
`FieldGround` draws.

Unit 2 lands the pilot's actual claim: `razor.py` — which implemented
**zero** ground methods — gains the PEC image by consuming this object and
writing no reflection of its own. It changed one thing here, and the
change is the interesting part of the unit. `ImageGeometry` had been
shaped entirely by its first consumer (mirrored segment ENDPOINTS and an
N² tangent-dot table, because that is what the B-spline moment builder
eats); razor quadratures in each segment's own arc frame and must never
materialise anything N², so it needs a mirrored (origin, tangent) pair and
an O(N) tangent table instead. Neither shape is the mirror — so the class
now exposes the two OPERATIONS (`mirror_positions` / `mirror_tangents`)
and keeps both consumers' shapes as conveniences on top. That is the
generalisation a second consumer is supposed to force, and it is the
cheapest possible one: no new concept, one layer removed.

Unit 4 lands razor's REFLECTION-COEFFICIENT ground, and it forced the
same generalisation one row down the table — on `weight_windows` this
time, and for the same reason. That producer had been shaped by its
first consumer too: "observer rows" meant rows of the geometry's own
square segment × segment table, because the B-spline fill's observers
ARE its segments. Razor's are not. Its A-term observers are the
testing-path quadrature points (each with the path's own tangent) and
its Φ-term observers are the segment centroids its charge term
differences between — two different observer sets, neither of them the
source set, and its `geom` dict does not even carry the keys the old
spelling read. So `weight_windows` now takes an observer set and a
source set as `(centres, tangents)` pairs, with the square
geometry-shaped case as the DEFAULT rather than the definition
(`own_segments`). Same shape of result as unit 2's: one operation
exposed, the existing consumer's call unchanged and bit-identical, no
new concept.

Unit 5 lands razor's SOMMERFELD ground — `mode == "compose"`, the third
row of the §2.2 table and the first COMPOSING ground on this solver —
and it forced the same generalisation a third time, on `Remainder`. That
class had one method, `evaluate(supp_seg, polys)`, which takes a B-spline
basis description and returns a finished `(n_basis, n_basis)` GALERKIN
block; razor's rows are razor-blade path integrals, so the block is the
wrong OPERATION for it rather than the wrong shape of the right one. Two
independent consumers said so before a line was written — unit 4's report
and the `PulseSolver` probe (momwire#416,
`docs/design/pulse-probe.md` §4.1), which was blocked by the identical
signature — and both named the same fix, which is the one taken:
`field_windows(observers, sources)` hands back the remainder FIELD of each
source segment's basis arc moments, projected on the observer tangents, in
observer-row windows, and `evaluate` stays as the Galerkin convenience over
it. `_sommerfeld.remainder_field_proj` was already that primitive one level
down, so once again the generalisation exposes a layer that exists rather
than inventing one.

**What stays out**, deliberately, and named here so its later migration is
a decision rather than a discovery:

* **the schedule** — bands, chunk sizes, budgets, the `Z -=` seams. In
  particular `BSplineSolver._image_weight_row_bytes` still reads
  `ground_eps` / `ground_model`: it prices what a chunk's weight producer
  allocates, which is budget arithmetic, and the field trunk's precedent
  keeps budgets out of the object.
* **the hmatrix / array_block block paths** (`_zblock_image`,
  `_zblock_image_refl`, `_zblock_sommerfeld_remainder`). They inherit
  `BSplineSolver` and keep calling the methods this object delegates to,
  so they are unaffected; migrating them is a later unit.
  `_refl_weight_tables` came over with momwire#429 unit 1 and is now
  `weight_windows` taken as one full-width rectangle — the audit's
  prediction that the rectangle form maps with NO generalisation, held.
* **`_image_weight_enrich_blocks`** — the enrichment reaction's third
  weight shape (row / col / ee rectangular sub-blocks). Its ε̃ and its
  "is this sommerfeld" question now come from this object; its per-mode
  algebra does not yet.
* **the batched swept fill** (`_swept_batched_z_chunks`). It is PEC-only
  by `_swept_batched_available`, and its weight is a FOURTH spelling —
  the C++ batched assembler forms the tangent dot in-kernel from two
  `(N, 3)` tangent tables (momwire#333), so there is no `(w_A, w_Φ)` pair
  to hand it at all.

Unit 1 of momwire#429 (the sharing audit's rank 2, filed as momwire#424)
finished the job on the WEIGHT chain. `weight_tables`' refl-coef branch
had called back into `BSplineSolver._image_refl_prep` /
`._image_refl_weights`, so the one surface documented as "the whole
geometry's weights" raised `AttributeError` on every other solver —
momwire#416's first interface finding, found the way all four of the
pilot's generalisations were found, by a second consumer. The chain is
`specular_prep` / `refl_weight_tables` here now; the CACHE stayed on the
solver (it is schedule) and reaches this object through
`weight_tables(prep=…)`, the same supplier indirection
`FieldGround.projector(tables=…)` uses on the sibling trunk.

Unit 2 of momwire#429 (rank 5) took the FACTORY's decision tree out from
under this module and `_field_ground` both. `potential_ground_for` and
`field_ground_for` were 82 % literally identical — the same four-way
branch answering the same three numbers — so the branch is
`_ground_spec.ground_config` now and each factory keeps only its own
object construction. `ground_phi_mode` stays here, because it is the one
part of the decision the field form cannot express.

Unit 3 of momwire#429 (rank 6) promoted the MIRROR MAP out of this file.
`ImageGeometry`'s two operations were the tree's only named ones and its
`_MIRROR` array the tree's only named one of those; the audit counted
fourteen spellings across six files, so both live in `_ground_mirror` now
and `ImageGeometry` binds `ground_z` over them.

Evaluation-order discipline is part of this module's interface for the
same reason it is part of `_field_ground`'s (momwire#392, architecture doc
§3.4): every expression below is the call site's own, moved and not
rewritten, which is what makes the migration bit-identical rather than
merely equivalent.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
from ._vec3 import norm3

from . import (
    _ground_mirror,
    _remainder_graded,
    _ground_refl,
    _ground_spec,
    _near_interface,
    _sommerfeld,
    _sommerfeld_below,
)
from ._accel import acc as _acc
from ._quadrature import leggauss

# The remainder windows' arc-moment reduction in C++ (momwire#1290,
# `remainder_moment_reduce`): einsum's own arithmetic, threaded. False is
# the einsum, the in-process reference. TEST-ONLY to clear.
_MOMENT_REDUCE = True


def _arc_moments(proj, W):
    """`einsum("ojq,pjq->ojp", proj.reshape(m, N, q), W)` for the (m, N*q)
    projected table and the (n_moment, N, q) real moment weights."""
    if _MOMENT_REDUCE and _acc is not None and hasattr(_acc, "remainder_moment_reduce"):
        return _acc.remainder_moment_reduce(proj, W)
    n_src, n_qp = W.shape[1], W.shape[2]
    return np.einsum("ojq,pjq->ojp", proj.reshape(proj.shape[0], n_src, n_qp), W)


def specular_prep(geom, ground_z):
    """The k-INDEPENDENT half of the reflection-coefficient weight chain:
    per-pair specular geometry (cos θ, the PEC mirror tangent dot, the
    out-of-plane dyad component) for a geometry's own segments against
    themselves, mirrored across `z = ground_z`.

    Moved here from `BSplineSolver._image_refl_prep` (momwire#429 unit 1,
    the audit's rank 2). What stayed behind is the CACHE — that method is
    now a memo over this function, keyed on the geometry object, which is
    its first consumer's SCHEDULE and not part of what the ground means.
    The expression is that method's own, moved and not rewritten.
    """
    seg_c = 0.5 * (geom["seg_l"] + geom["seg_r"])
    return _ground_refl.specular_pair_tables(seg_c, geom["tangents"], ground_z)


def refl_weight_tables(prep, eps_tilde, phi_mode):
    """The per-ω half: `(w_A, w_Φ)` from the k-independent specular `prep`.

    ε̃ at this ω → ρ_v/ρ_h at each pair's specular angle → the A-term dyad
    table `w_A` and the Φ-term image-charge table `w_Φ` (`phi_mode` picks
    which image-charge weighting, this trunk's own knob). A scalar `w_Φ`
    — "image" and "normal" are pair-independent — is broadcast to the pair
    shape so both tables reach the assembler as complex128 blocks.

    Moved here from `BSplineSolver._image_refl_weights` (momwire#429
    unit 1). It took ε̃ from `ground_eps`/`omega` itself; the ground has
    already hoisted exactly that value into `eps_tilde`, so the caller
    passes it rather than recomputing a pure function of arguments the
    fill holds fixed.
    """
    cos_th, td_img, P = prep
    rho_v, rho_h = _ground_refl.fresnel_rho(eps_tilde, cos_th)
    w_A = _ground_refl.a_term_weights(rho_v, rho_h, td_img, P)
    w_Phi = _ground_refl.phi_term_weights(phi_mode, eps_tilde, rho_v)
    if np.ndim(w_Phi) == 0:
        w_Phi = np.full(w_A.shape, complex(w_Phi))
    return w_A, w_Phi


# Default per-source-segment Gauss order for `Remainder.field_windows`. The
# remainder field is smooth on the scale of a segment (it is the ground
# field with its singular C₂-image part already removed), so a low order
# converges: this is `BSplineSolver.n_qp_sommerfeld`'s own default, and a
# consumer that carries its own knob passes `n_qp=` instead of taking it.
_N_QP_REMAINDER = 3


class ImageGeometry:
    """The mirror map, as OPERATIONS first and tables second.

    The reflection through `z = ground_z` is M = diag(1, 1, −1) applied to
    positions about the plane and to direction vectors about the origin,
    and those two are the whole of it:

    `mirror_positions(p)` — any `(..., 3)` array of points, reflected.
    `mirror_tangents(t)` — any `(..., 3)` array of directions, z-flipped.

    Both are `_ground_mirror`'s since momwire#429 unit 3 — this class
    binds `ground_z` and is otherwise a pass-through. Naming the two
    operations here was the pilot's move (unit 2 below); promoting them to
    a module both trunks and every solver import is the audit's rank 6,
    which retired fourteen spellings of the same reflection.

    Everything else on this class is a CONVENIENCE built out of those two,
    in the shape one consumer happens to want. Unit 1 shipped only the
    conveniences and unit 2 (razor's PEC ground) is what forced the split:
    the B-spline fill wants mirrored segment endpoints and an N² table
    because its moment builder quadratures from endpoints and its kernel
    contracts tangents pairwise; the razor fill wants a mirrored segment
    ORIGIN + TANGENT pair (it quadratures in each segment's own arc frame)
    and a `(3, n_basis)` tangent table, and it must never materialise
    anything N². Two solvers, two shapes, one mirror — so the mirror is
    what the object exposes, and neither consumer is the other's shape.

    The conveniences, both B-spline-shaped and both lazy (a razor `geom`
    dict does not even carry the keys they read, and never touches them):

    `seg_l` / `seg_r` — the segment ENDPOINTS mirrored, which is what the
    B-spline moment builder consumes.

    `tangent_dot()` — the `(N_obs, N_src)` table `t_m · M·t_n`. This is the
    potential trunk's IMAGE SIGN, fused into a table rather than carried as
    a separate factor: the horizontal image current's anti-parallel
    direction and the image charge's sign flip are both absorbed by it plus
    the seams' single global minus (architecture doc §2.2, "image sign
    fused into the `td_all` table"). It is O(N²) and built only when asked.
    Razor gets the same sign from `mirror_tangents` on its own
    `(3, n_basis)` table plus the same single minus, which is the same
    physics at O(N) storage.

    `BSplineSolver._image_positions` / `_image_tangent_dot` still spell the
    same two operations, because hmatrix's block paths call them on their
    own sub-blocks and are not migrated yet; `tests/test_potential_ground.py`
    pins the two spellings bit-equal so they cannot drift apart before that
    migration lands.
    """

    __slots__ = ("_geom", "_ground_z", "_seg_l", "_seg_r")

    def __init__(self, ground_z, geom):
        self._ground_z = ground_z
        self._geom = geom
        self._seg_l = None
        self._seg_r = None

    # --- the operations ------------------------------------------------

    def mirror_positions(self, positions):
        """Reflect `(..., 3)` POINTS through the plane `z = ground_z`."""
        return _ground_mirror.mirror_positions(positions, self._ground_z)

    def mirror_tangents(self, tangents):
        """Reflect `(..., 3)` DIRECTIONS: `t → (t_x, t_y, −t_z)`.

        The plane's offset does not enter — a direction is a difference of
        positions, and `2·ground_z` cancels — so this is a pure z-flip and
        `ground_z` is deliberately unread here.
        """
        return _ground_mirror.mirror_tangents(tangents)

    # --- the B-spline-shaped conveniences ------------------------------

    @property
    def seg_l(self):
        """Mirrored segment start points, built on first read."""
        if self._seg_l is None:
            self._seg_l = self.mirror_positions(self._geom["seg_l"])
        return self._seg_l

    @property
    def seg_r(self):
        """Mirrored segment end points, built on first read."""
        if self._seg_r is None:
            self._seg_r = self.mirror_positions(self._geom["seg_r"])
        return self._seg_r

    def tangent_dot(self):
        """`t_m · M·t_n`, complex-free (float64) — the PEC mirror table."""
        tangents = self._geom["tangents"]
        return tangents @ self.mirror_tangents(tangents).T


class Remainder:
    """The Sommerfeld remainder operator: the smooth field `Q` that the
    C₂-scaled exact image is composed WITH — as an OPERATION first and a
    Galerkin block second.

    `field_windows(observers, sources)` — the remainder FIELD of each
    source segment's basis ARC MOMENTS, already projected on the observer
    tangents, produced in observer-row windows.

    `evaluate(supp_seg, polys)` — the finished `(n_basis, n_basis)`
    Galerkin block, i.e. that field with the B-spline fill's own testing
    rule already applied. A CONVENIENCE, in the shape of the first
    consumer, exactly as `ImageGeometry`'s `seg_l` / `tangent_dot` (unit 2)
    and `weight_windows`' square `own_segments` default (unit 4) are.

    Unit 5 is what forced the split, and TWO independent consumers named
    the same reason (momwire#398 unit 4's report §6.4; the `PulseSolver`
    probe, momwire#416, `docs/design/pulse-probe.md` §4.1):

    * **razor** tests on PATH INTEGRALS between element centroids, not on
      Galerkin projections. A finished Galerkin block is the wrong
      OPERATION for it at any argument shape — it would have to undo one
      testing rule to apply another. What it needs is the field of each
      source segment's tent moments (∫Λ and ∫τΛ, `n_moment = 2`) at its
      testing-path quadrature points, which is `field_windows` with the
      path points as observers;
    * **pulse** point-matches, so it needs the plain rectangular
      `(n_obs, n_src)` field at one centroid per row — the same call with
      `n_moment = 1`, whose trailing axis it drops.

    And `_sommerfeld.remainder_field_proj(obs, t_obs, src, t_src, gz, k,
    grid)` was ALREADY that primitive one level down: this generalisation
    exposes the layer that exists rather than inventing one, which is the
    same "one layer removed, no new concept" move units 2 and 4 made.

    **Why `evaluate` is not spelled as a composition of `field_windows`,
    when unit 2's conveniences were.** `_Z_sommerfeld_remainder`'s hot path
    is a single fused C++ kernel (`sommerfeld_remainder_bspline_Q`) that
    interpolates, projects, moment-quadratures on BOTH axes and assembles
    into `Q` without ever forming the intermediate this operation returns —
    the same reason `weight_tables` answers `None` for PEC where
    `weight_windows` spells the tables out: there are two kernels, not one
    kernel behind two shapes. So `evaluate` keeps delegating, is
    bit-identical across this generalisation, and
    `tests/test_potential_ground.py` pins the two spellings against each
    other at the quadrature's own agreement instead of at `array_equal`.

    Deliberately NOT the field trunk's prepare/replay pair, and unit 5 did
    not change that either. There, the remainder is evaluated at whatever
    observer set a caller reaches, so the observer-independent state has to
    be hoisted out of the schedule by hand (momwire#357 item 1). Here
    `field_windows` IS that hoist — the grid, the source nodes and the
    moment weights are built once when the producer is made and every
    window replays them — so the split the field trunk spells as two
    methods is spelled here as a closure, which is the same shape
    `weight_windows` already uses on this trunk.

    **The k this object carries is the GROUND's, not the solver's.** Both
    are the same number for `BSplineSolver` (its factory call passes
    `self.k`, and its swept path moves `self.k` itself), but razor sweeps
    by passing k to the factory while `self.k` stays at the constructor's
    value — so a grid built off `solver.k` would silently freeze at one
    wavenumber down a sweep. The Sommerfeld grid is k-dependent through
    and through (its lattice is in wavelengths), which is why unit 5's
    schedule rule is that nothing here may cross a prepare/replay
    boundary.
    """

    __slots__ = ("_eps_tilde", "_geom", "_k", "_omega", "_solver")

    def __init__(self, solver, geom, eps_tilde, k, omega):
        self._solver = solver
        self._geom = geom
        self._eps_tilde = eps_tilde
        self._k = k
        self._omega = omega

    # --- the operation --------------------------------------------------

    def source_segments(self):
        """This geometry's own `(seg_l, seg_r, tangents)` — the default
        `field_windows` takes on its source axis.

        The B-spline-shaped reading of "where the sources are", and lazy
        for the same reason `PotentialGround.own_segments` is: a razor
        `geom` dict carries none of the keys it reads, and razor names its
        own source set instead. Endpoints rather than centres, because the
        source axis is INTEGRATED over here, not sampled at a point.
        """
        geom = self._geom
        return geom["seg_l"], geom["seg_r"], geom["tangents"]

    def field_windows(
        self,
        observers,
        sources=None,
        *,
        n_moment=1,
        n_qp=_N_QP_REMAINDER,
        raise_pairs=False,
        observer_segments=None,
    ):
        """A producer `moments_fn(i0, i1) -> (i1-i0, n_src, n_moment)` of
        observer-row windows of the projected remainder field's source arc
        moments.

        `raise_pairs` (momwire#2298): `n_qp` is the BASE order, and the
        (observer, source) pairs the remainder's per-pair rule lists
        (`_remainder_graded.point_pairs`, the rule bs2 lists its Galerkin
        pairs by) carry their own moments instead
        (`_remainder_graded.point_moments`: graded panels for a narrow
        spike, the keyed Gauss rule otherwise). The producer's
        `raised` is the list `(I, J, Q)`, and `raise_rows(mom, i0)` writes
        the listed moments into rows `[i0, i0 + len(mom))` of any moment
        table laid out as a window's (the fill-pair reuse's gathered rows).
        `observer_segments` names the source segment each observer sits on
        (-1: none), which the rule's dilation reads.

        Entry `[m, n, p]` is

            ∫_{segment n} τ^p · t̂_m · F(r_m, r'(τ)) · t̂_n dτ

        with τ the source's local arc length from its segment start, F the
        smooth remainder field of a unit current MOMENT (theory manual
        eqs 143-147, the ground field minus its C₂-scaled exact image) and
        t̂_m the observer's own tangent. Sign convention unchanged and
        shared with `evaluate`: the caller ADDS this term's contribution to
        the C₂ image and takes one global minus (`C2·img + Q`, then
        `Z -=`), which is the composition `mode == "compose"` names.

        `observers` is a `(points, tangents)` pair of `(n_obs, 3)` arrays —
        the same spelling `weight_windows` takes, and for the same reason:
        an observer is a point plus the direction the row projects on, and
        no consumer's observers have to be its segments. `sources` is a
        `(seg_l, seg_r, tangents)` triple and **defaults to
        `source_segments()`**, the geometry-shaped case.

        `n_moment` is how many arc moments the caller's basis needs on the
        source segment, and it is the whole of what separates the two
        known consumers:

        * `n_moment = 2` — a TENT (razor): `[..., 0]` is ∫Λ-shaped and
          `[..., 1]` the first moment, from which `M1/h` (rising wing) and
          `M0 − M1/h` (falling wing) are the same two combinations razor's
          reduced-kernel moments already take;
        * `n_moment = 1` — a PULSE, or any point-matched consumer: the
          trailing axis is length 1 and `[..., 0]` is the plain rectangular
          `(n_obs, n_src)` table the momwire#416 probe asked for. Note that
          the source axis is still INTEGRATED over its segment (weight 1,
          which is exactly a pulse's own basis shape); the probe's sketch
          left that implicit by passing `src_seg_l` / `src_seg_r`, and
          spelling it as the zeroth moment is what makes the two consumers
          one call rather than two;
        * `n_moment = degree + 1` — the B-spline moments `evaluate`'s own
          fused kernel forms internally.

        Everything observer-independent is hoisted into the producer and
        every window replays it: the interpolation grid, the source
        quadrature nodes and their moment weights. The grid's extent is
        sized from the SOURCE segment endpoints exactly as
        `_Z_sommerfeld_remainder` sizes it (`max_image_distance`, issue
        #331); observers lying on those segments are covered by convexity,
        and anything further out is served past the grid's own `r1_max`
        (issue #157) by its matched large-R₁ continuation (momwire#1258).
        """
        if sources is None:
            sources = self.source_segments()
        seg_l, seg_r, src_t = sources
        obs_p, obs_t = observers
        solver = self._solver
        gz = solver.ground_z
        k = self._k
        cancel_flag = solver._cancel_flag

        # k-dependent, so it is built HERE — inside the per-solve, per-ω
        # object — and can never be cached across a wavenumber.
        r1_max = _sommerfeld.max_image_distance(seg_l, seg_r, gz)
        # The lazy view (momwire#1512): only the nodes the windows read are
        # filled, named below by the census of every window's pairs.
        grid = _sommerfeld.get_grid(
            self._eps_tilde,
            k,
            r1_max,
            omega=self._omega,
            mu=solver.mu,
            cancel_flag=cancel_flag,
            lazy=True,
        )

        n_src = seg_l.shape[0]
        xg, wg = leggauss(n_qp)
        tq = 0.5 * (xg + 1.0)
        span = seg_r - seg_l
        nodes = seg_l[:, None, :] + tq[None, :, None] * span[:, None, :]
        h = norm3(span)
        u_phys = h[:, None] * tq[None, :]  # (n_src, n_qp) physical arc offsets
        w_node = 0.5 * h[:, None] * wg[None, :]
        # Moment weights W[p, j, q] = w_q · u_q^p, the quadrature dual of
        # the source basis's own u^p moments — the same convention
        # `_Z_sommerfeld_remainder` builds for the B-spline polynomials.
        W = w_node[None] * np.float_power(
            u_phys[None], np.arange(n_moment)[:, None, None]
        )
        src = nodes.reshape(n_src * n_qp, 3)
        t_src = np.repeat(src_t, n_qp, axis=0)
        # Collect, then fill: every window reads the observers' rows against
        # `src`, so their census names every node any window will read.
        need = _sommerfeld.proj_census(grid, obs_p, src, gz)
        raised = None
        if raise_pairs:
            raised = _remainder_graded.point_pairs(
                obs_p, seg_l, seg_r, gz, n_qp, obs_seg=observer_segments
            )
            if raised[0].size == 0:
                raised = None
        if need is not None and raised is not None and _sommerfeld.unfilled_nodes(grid):
            # the listed pairs' reads join the census (their panels' nodes)
            more = _remainder_graded.point_census(obs_p, seg_l, seg_r, raised, gz, grid)
            need = (
                None
                if more is None
                else [a | b for a, b in zip(need, more, strict=True)]
            )
        if need is None:
            grid = _sommerfeld.get_grid(
                self._eps_tilde,
                k,
                r1_max,
                omega=self._omega,
                mu=solver.mu,
                cancel_flag=cancel_flag,
            )
        else:
            _sommerfeld.ensure_nodes(grid, need, cancel_flag)
        check = _sommerfeld.lazy_check()
        r_ptr = r_src = r_mom = None
        if raised is not None:
            I_r, J_r, _Q_r = raised
            r_mom = _remainder_graded.point_moments(
                obs_p, obs_t, seg_l, seg_r, src_t, raised, gz, k, grid, n_moment,
                cancel_flag,
            )  # fmt: skip
            if check:
                _sommerfeld.check_read(r_mom, "the above remainder's raised pairs")
            r_ptr = np.searchsorted(I_r, np.arange(obs_p.shape[0] + 1))
            r_src = J_r

        def raise_rows(mom, i0):
            # rows [i0, i0 + len(mom)) of a window's moment table: each listed
            # pair's base-order moments replaced by its own
            if r_ptr is None:
                return mom
            a, b = r_ptr[i0], r_ptr[i0 + mom.shape[0]]
            if b > a:
                rows = np.repeat(
                    np.arange(mom.shape[0]), np.diff(r_ptr[i0 : i0 + mom.shape[0] + 1])
                )
                mom[rows, r_src[a:b]] = r_mom[a:b]
            return mom

        def field_moments(i0, i1, distinct=False):
            # `distinct` answers `(moments, None)`: every row its own.
            proj = _sommerfeld.remainder_field_proj(
                obs_p[i0:i1],
                obs_t[i0:i1],
                src,
                t_src,
                gz,
                k,
                grid,
                cancel_flag=cancel_flag,
            )
            if check:
                _sommerfeld.check_read(proj, "the above remainder window")
            mom = raise_rows(_arc_moments(proj, W), i0)
            return (mom, None) if distinct else mom

        def pair_moments(pts, tans, src_idx):
            # razor's fill-pair reuse (momwire#1971): observers of the
            # caller's own (points among the census's, so their grid nodes
            # are filled) against the sources `src_idx` only, on this
            # producer's grid, nodes and moment weights.
            s_idx = np.asarray(src_idx, dtype=np.int64)
            proj = _sommerfeld.remainder_field_proj(
                pts,
                tans,
                np.ascontiguousarray(nodes[s_idx].reshape(-1, 3)),
                np.repeat(src_t[s_idx], n_qp, axis=0),
                gz,
                k,
                grid,
                cancel_flag=cancel_flag,
            )
            if check:
                _sommerfeld.check_read(proj, "the above remainder pairs")
            return _arc_moments(proj, np.ascontiguousarray(W[:, s_idx, :]))

        field_moments.pair_moments = pair_moments
        field_moments.raise_rows = raise_rows
        field_moments.raised = raised
        field_moments.raised_moments = r_mom
        return field_moments

    # --- the B-spline-shaped convenience --------------------------------

    def evaluate(self, supp_seg, polys, restrict=None):
        """`Q[m, n]` over the whole basis, as `_Z_sommerfeld_remainder`
        returns it — the Galerkin block, i.e. `field_windows`' operation
        with the B-spline fill's own testing rule already applied.

        `restrict` (momwire#1131) is the B-spline fill's observer-row
        restriction, passed straight through: Q comes back as the
        `(len(R), n_basis)` rows it names.

        Sign convention unchanged: the caller ADDS this to the C₂ image and
        takes one global minus (`C2·img + Q`, then `Z -=`), which is the
        composition `mode == "compose"` names.
        """
        if restrict is None:
            return self._solver._Z_sommerfeld_remainder(
                self._geom, supp_seg, polys, self._eps_tilde
            )
        return self._solver._Z_sommerfeld_remainder(
            self._geom, supp_seg, polys, self._eps_tilde, restrict=restrict
        )

    def fold_into(self, T, sign, supp_seg, polys):
        """`T -= evaluate(supp_seg, polys)` (sign -1) or `T += ...` (sign
        +1), in place and to the same bits, without the n_basis^2 Q
        (momwire#1798, `_Z_sommerfeld_remainder_into`). Returns T."""
        return self._solver._Z_sommerfeld_remainder_into(
            T, sign, self._geom, supp_seg, polys, self._eps_tilde
        )


# The directions `_r1_max_below` bounds the horizontal extent with: the
# maximum over pairs of |o − e| is at most max_k u_k·(o − e) / cos(π/K) for
# K unit vectors spaced 2π/K, since every vector lies within π/K of one.
# K = 64 overstates by 0.12 %, against buckets 25 % wide.
_R1_DIRECTIONS = 64
# TEST-ONLY. False takes the exact all-pairs walk every time (the in-process
# reference); `_R1_ROUTES` counts which answered.
_R1_BRACKET = True
_R1_ROUTES = {"bracket": 0, "exact": 0}


def _r1_max_exact(obs_p, ends, d_o, d_s, rows=256):
    """The all-pairs grid radius, max hypot(ρ, d_o + d_s) × 1.001, walked in
    observer chunks. The same float as the one-shot spelling it replaced:
    each pair's value is the same expression on the same operands, and a
    maximum does not depend on how the pairs are grouped (`np.max` over the
    chunk maxima carries a NaN exactly as the one-shot `np.max` did)."""
    parts = []
    for i0 in range(0, obs_p.shape[0], rows):
        o = obs_p[i0 : i0 + rows]
        rho = np.hypot(
            o[:, 0][:, None] - ends[:, 0][None, :],
            o[:, 1][:, None] - ends[:, 1][None, :],
        )
        parts.append(np.max(np.hypot(rho, d_o[i0 : i0 + rows][:, None] + d_s[None, :])))
    return float(np.max(np.asarray(parts))) * 1.001


def _r1_max_below(obs_p, ends, d_o, d_s, eps_t, k_p):
    """A grid radius that builds the SAME below grid as the all-pairs
    `_r1_max_exact` (momwire#1173 design B), from O(n · K) work.

    `get_grid_below` reads the radius only through its bucket
    (`_sommerfeld_below._r1_bucket_below_wl`), so any value in the exact
    radius's bucket is the same grid. The bracket:

      * lo — the exact expression over a subset of REAL pairs (each
        direction's extreme observer against its opposite extreme source,
        plus the deepest of each), × 1.001: a maximum over a subset of the
        same floats, so lo <= the exact value;
      * hi — hypot(ρ bound, max|d_o| + max|d_s|) × 1.001, with the ρ bound
        from `_R1_DIRECTIONS` support values and a relative and absolute
        slack far above the rounding of any pair's ρ: so hi >= the exact
        value.

    When `r1_bracket_one_bucket(lo, hi)` holds, every value in between —
    the exact one included — is one bucket, and `hi` is returned. Otherwise
    the exact walk answers, chunked, so the (n_obs, n_src) transient the
    one-shot spelling built is gone on either route."""
    if not _R1_BRACKET or obs_p.shape[0] == 0 or ends.shape[0] == 0:
        _R1_ROUTES["exact"] += 1
        return _r1_max_exact(obs_p, ends, d_o, d_s)
    th = 2.0 * np.pi * np.arange(_R1_DIRECTIONS) / _R1_DIRECTIONS
    u = np.stack([np.cos(th), np.sin(th)], axis=1)
    po, pe = obs_p[:, :2] @ u.T, ends[:, :2] @ u.T  # (n, K) support values
    i_o = np.argmax(po, axis=0)
    i_e = np.argmin(pe, axis=0)
    span = float(np.max(np.max(po, axis=0) - np.min(pe, axis=0)))
    scale = float(max(np.max(np.abs(obs_p[:, :2])), np.max(np.abs(ends[:, :2])), 1.0))
    rho_hi = (max(span, 0.0) + 1e-9 * scale) / math.cos(math.pi / _R1_DIRECTIONS)
    h_hi = float(np.max(np.abs(d_o)) + np.max(np.abs(d_s)))
    hi = float(np.hypot(rho_hi, h_hi)) * 1.001 * (1.0 + 1e-9)
    so = np.unique(np.concatenate([i_o, [int(np.argmax(d_o))]]))
    se = np.unique(np.concatenate([i_e, [int(np.argmax(d_s))]]))
    lo = _r1_max_exact(obs_p[so], ends[se], d_o[so], d_s[se])
    if np.isfinite(hi) and _sommerfeld_below.r1_bracket_one_bucket(lo, hi, eps_t, k_p):
        _R1_ROUTES["bracket"] += 1
        return hi
    _R1_ROUTES["exact"] += 1
    return _r1_max_exact(obs_p, ends, d_o, d_s)


class RemainderBelow(Remainder):
    """The below/below remainder (momwire#553's lower-medium family), in the
    `Remainder` contract, for a consumer whose sources AND observers lie
    below the interface (momwire#812).

    Same `field_windows` shape, three substitutions: the grid is
    `_sommerfeld_below.get_grid_below` (keyed by ε̃ and the FREE-SPACE k₂,
    which derives k_m itself), the projection is
    `remainder_field_proj_below` (which raises rather than clamps when a
    point is not below the plane), and the grid radius is the largest
    two-depth image distance over observer × source endpoints, which is what
    `BSplineSolver._buried_serve_plan` sizes the same grid by. Sign
    convention unchanged: the caller adds `A_m·img + Q` and takes one minus.

    The order is NOT keyed to grazing height here: that keying is the
    above-plane spike an observer sees over a source's image, and below the
    plane the remainder is a smooth correction (`_n_qp_buried_field`'s
    reasoning, the two remainder blocks of three), so the constructor's
    `n_qp` is taken flat.
    """

    def field_windows(
        self, observers, sources=None, *, n_moment=1, n_qp=_N_QP_REMAINDER
    ):
        if sources is None:
            sources = self.source_segments()
        seg_l, seg_r, src_t = sources
        obs_p, obs_t = observers
        solver = self._solver
        gz = float(solver.ground_z)
        k_p = float(self._k)
        eps_t = complex(self._eps_tilde)
        k_m = _sommerfeld_below.k_medium(eps_t, k_p)

        # Grid radius: R₁ = hypot(ρ, d_obs + d_src) over observer points ×
        # source ENDPOINTS (convex in the source parameter, so endpoints
        # bound it), oversized the way `max_image_distance` oversizes.
        ends = np.concatenate([seg_l, seg_r])
        d_o = gz - obs_p[:, 2]
        d_s = gz - ends[:, 2]
        r1_max = _r1_max_below(obs_p, ends, d_o, d_s, eps_t, k_p)
        grid = _sommerfeld_below.get_grid_below(
            eps_t,
            k_p,
            r1_max,
            self._omega,
            mu=solver.mu,
            cancel_flag=solver._cancel_flag,
            # A fill integrates the table: the fill spacing.
            spacing=_sommerfeld_below._SOMM_BELOW_SPACING_FILL,
            # momwire#1512: only the nodes the projection reads are filled
            # (`remainder_field_proj_below` takes their census per window).
            lazy=True,
        )

        n_src = seg_l.shape[0]
        # `n_qp` is one order for every segment, or (momwire#1688) one per
        # segment. Segments of one order form a GROUP laid out exactly as
        # the uniform rule lays the whole set, so each group's moments are
        # that rule's reduction over its own columns; a per-segment array
        # with one value is the uniform rule, bit for bit.
        orders = np.asarray(n_qp, dtype=np.int64).reshape(-1)
        if orders.size == 1 or bool(np.all(orders == orders[0])):
            groups = [(int(orders[0]), None)]
        else:
            if orders.size != n_src:
                raise ValueError(
                    f"field_windows: {orders.size} orders for {n_src} segments"
                )
            groups = [(int(q), np.flatnonzero(orders == q)) for q in np.unique(orders)]
        span_all = seg_r - seg_l
        h_all = norm3(span_all)
        src_parts, t_parts, layout = [], [], []
        col = 0
        for q, idx in groups:
            xg, wg = leggauss(q)
            tq = 0.5 * (xg + 1.0)
            sl = seg_l if idx is None else seg_l[idx]
            span = span_all if idx is None else span_all[idx]
            h = h_all if idx is None else h_all[idx]
            st = src_t if idx is None else src_t[idx]
            nodes = sl[:, None, :] + tq[None, :, None] * span[:, None, :]
            u_phys = h[:, None] * tq[None, :]
            w_node = 0.5 * h[:, None] * wg[None, :]
            W = w_node[None] * np.float_power(
                u_phys[None], np.arange(n_moment)[:, None, None]
            )
            m = sl.shape[0]
            src_parts.append(nodes.reshape(m * q, 3))
            t_parts.append(np.repeat(st, q, axis=0))
            layout.append((idx, col, col + m * q, W))
            col += m * q
        if len(groups) == 1:
            src, t_src = src_parts[0], t_parts[0]
        else:
            src, t_src = np.concatenate(src_parts), np.concatenate(t_parts)

        def _moments(proj):
            if len(layout) == 1:
                return _arc_moments(proj, layout[0][3])
            mom = np.empty((proj.shape[0], n_src, n_moment), dtype=proj.dtype)
            for idx, c0, c1, W in layout:
                mom[:, idx, :] = _arc_moments(np.ascontiguousarray(proj[:, c0:c1]), W)
            return mom

        def field_moments(i0, i1, distinct=False):
            # `distinct`: answer `(moments of the distinct rows, each row's
            # place among them or None)` instead of the gathered rows.
            o_p, o_t = obs_p[i0:i1], obs_t[i0:i1]
            first, inv = _distinct_observers(o_p, o_t)
            if first is not None:
                o_p, o_t = o_p[first], o_t[first]
            proj = _sommerfeld_below.remainder_field_proj_below(
                o_p,
                o_t,
                src,
                t_src,
                gz,
                k_p,
                k_m,
                grid,
                solver._cancel_flag,
                clamp_grazing=bool(getattr(solver, "_grazing_clamped", False)),
            )
            mom = _moments(proj)
            if distinct:
                return mom, inv
            return mom if first is None else mom[inv]

        return field_moments


def _distinct_observers(o_p, o_t):
    """`(first, inverse)` of the observer rows (point, tangent) equal to the
    BIT (so -0.0 is not 0.0), or `(None, None)` when every row is distinct
    or the hash kernel is not built.

    A path-tested fill observes each wing centroid once per basis that ends
    on it, with the same tangent when the two bases flow the same way
    (razor under `nec5_quadrature`), so a window asks most points twice. A
    row's projected remainder is a function of its own point and tangent and
    the source set, and the distinct rows are exactly the window's points,
    so the window's extremes (which size the lazily filled grid regions) are
    unchanged: the gathered rows are the rows the whole window gave."""
    n = o_p.shape[0]
    if n < 2:
        return None, None
    bp = np.ascontiguousarray(o_p).view(np.int64)
    bt = np.ascontiguousarray(o_t).view(np.int64)
    got_p = _near_interface._factorize((bp[:, 0], bp[:, 1], bp[:, 2]), ints=True)
    got_t = _near_interface._factorize((bt[:, 0], bt[:, 1], bt[:, 2]), ints=True)
    if got_p is None or got_t is None:
        return None, None
    got = _near_interface._factorize((got_p[1], got_t[1]), ints=True)
    if got is None or got[0].size == n:
        return None, None
    return got


# The two windows a fused assembler can evaluate pair-by-pair, as tags on
# `FusedWindowRule`. They are the ground's vocabulary, not the kernel's: a
# ground answers WHICH window it is, and the kernel applies it.
WINDOW_RULE_FRESNEL = 0
WINDOW_RULE_CONSTANT_MIRROR = 1


class FusedWindowRule(NamedTuple):
    """The A-term window as a recipe, from `PotentialGround.fused_window_rule`.

    One shape for both rules so a consumer forwards it without branching and
    the kernel takes no optional argument:

    * `WINDOW_RULE_FRESNEL` -- the stock chain from `eps_t` and `ground_z`;
      `coefficient` is 1 and unread.
    * `WINDOW_RULE_CONSTANT_MIRROR` -- `coefficient` times the mirrored
      tangent dot; `eps_t` and `ground_z` are carried but unread.

    `coefficient` is the ground's own, handed over deliberately so no consumer
    reads `image_coefficient` itself. See `fused_window_rule` for why that
    distinction is the entire content of momwire#806.
    """

    kind: int
    eps_t: complex
    ground_z: float
    coefficient: complex


class PotentialGround:
    """One solve's ground, in the mixed-potential trunk: which weights,
    which coefficient, which composition.

    Frozen per `(geom, k, ω)` and built by `potential_ground_for`, which is
    the ONE place the `ground_z` / `ground_eps` / `ground_model` /
    `ground_phi_mode` strings are read on this trunk's dense fill. A
    consumer branches on `mode` and applies the members below.

    Attributes:

    `mode` — `"fold"` (PEC, refl-coef, and the radial-wire screen when it
    lands): the image block may go through the seams' single `Z -= …`
    entry by entry, in any order. `"compose"` (sommerfeld):
    `C₂·img + Q` must be associated BEFORE that minus, because
    `free − (c2·img + Q) ≠ (free − c2·img) − Q` in float64. Same contract,
    same words, as `FieldGround.mode` — the one piece of vocabulary the two
    trunks share besides the factory. (The `+ Q` where the field trunk
    writes `− rem` is this trunk's own sign convention, not a difference in
    the contract: `_Z_sommerfeld_remainder` returns `Q` with the EFIE
    contribution `−Q` already folded into the seams' minus.)

    `image_coefficient` — 1.0, or C₂ = (ε̃−1)/(ε̃+1) for sommerfeld.
    **Spelled differently from the field trunk, on purpose.** There, C₂ is
    applied by the consumer to a finished image block, and the operand
    order (`np.multiply(coef, block, out=block)` — coefficient on the LEFT)
    is a measured one-ULP contract. Here it never reaches a block: it
    enters through the constant `(w_A, w_Φ)` tables, which is how
    `_ground_finite_Z` has always spelled it, so the multiply happens once
    per pair inside the assembly kernel instead of once per matrix entry
    afterwards. The attribute is exposed anyway because it is the same
    physical quantity and the same shared vocabulary — a consumer that
    wants to know "how strong is this image" asks it here — but a
    potential-trunk consumer must NOT apply it itself: `weight_tables` and
    `weight_windows` have already folded it in, and applying it twice is
    the obvious bug this sentence exists to prevent.

    `eps_tilde` — the complex relative permittivity ε̃(ω) the weights are
    taken at; `None` over a PEC ground (and the tell for "PEC" throughout
    this class). Hoisted into the factory so a chunked fill pays
    `_ground_refl.eps_tilde` once per fill rather than once per chunk —
    same value either way, it is a pure function of arguments the fill
    holds fixed.

    `phi_mode` — `ground_phi_mode` for a refl-coef ground, `None`
    otherwise. The potential trunk's own knob, with NO field-trunk
    analogue (architecture doc §2.2's tell): the field form never
    separates the charge term, so it cannot express a modelling choice
    about the image charge. It is not a scheduling flag and consumers do
    not read it — it is carried here because it is part of what
    `weight_tables` means, and named on the object so that "which Φ
    weighting" is visibly a ground decision.

    `standard_fresnel` — True when this ground's per-pair weights are the
    stock Fresnel ones. **On the field trunk this gates a backend
    dispatch; here, on the dense fill, it does not, and the difference is
    a finding rather than an oversight.** The bspline dense fill's fused
    kernels (`assemble_Z_bspline_weighted` and its windowed twin) take
    `w_A` / `w_Phi` as complex128 DATA and never compute a reflection
    coefficient, so they already serve ANY coefficient-level ground — the
    radial-wire screen included — with no kernel work and no key. What
    keeps the attribute from being purely vestigial is that this trunk
    DOES have an in-kernel spelling, one layer out from unit 1's scope:
    `bspline_assemble_offedge_block_refl` (and its EK twin) computes ρ_v /
    ρ_h from ε̃ inside the loop and takes `ground_phi_mode` as the two
    coefficients `_ground_refl.phi_mode_coeffs` reduces it to. That kernel
    is hmatrix's / array_block's block path, which this unit does not
    migrate; when it is migrated, `standard_fresnel` is the key its
    dispatch must consult, exactly as `_field_tensor_image_refl`'s does.
    Until then no unit-1 consumer reads it, and the ground-row test is
    what keeps it honest.
    """

    __slots__ = (
        "_geom",
        "_k",
        "_omega",
        "_solver",
        "eps_tilde",
        "image_coefficient",
        "mode",
        "phi_mode",
        "standard_fresnel",
    )
    # True on `BelowMediumGround` only: the lower-medium family (momwire#812).
    below = False

    def __init__(
        self,
        solver,
        geom,
        k,
        omega,
        *,
        mode,
        eps_tilde,
        image_coefficient,
        phi_mode=None,
        standard_fresnel=True,
    ):
        self._solver = solver
        self._geom = geom
        self._k = k
        self._omega = omega
        self.mode = mode
        self.eps_tilde = eps_tilde
        self.image_coefficient = image_coefficient
        self.phi_mode = phi_mode
        self.standard_fresnel = standard_fresnel

    # ------------------------------------------------------------------
    # the mirror map
    # ------------------------------------------------------------------

    def image_geometry(self) -> ImageGeometry:
        """The mirror map: two operations, plus lazy conveniences on top.

        Built fresh on every call and cached nowhere — the object itself is
        two attributes, and everything it can produce is either O(N) or
        materialised only when asked for. EK policy is NOT here:
        `_ek_spec(geom, mirror=True)` stays with the moment builder, the
        same line `FieldGround.image_sources` draws (the ground supplies
        mirrored geometry, never the extended kernel's opinion about it).
        """
        return ImageGeometry(self._solver.ground_z, self._geom)

    # ------------------------------------------------------------------
    # the weight tables — this trunk's (w_A, w_Φ) row
    # ------------------------------------------------------------------

    def weight_tables(self, prep=None):
        """The whole-geometry `(w_A, w_Φ)` pair, or `None` for PEC.

        `None` means "assemble the image UNWEIGHTED, with the image
        tangent-dot table" — the free/PEC kernel `_assemble_Z(...,
        td_all=…)`, whose Φ term carries no weight at all and whose A term
        takes a real table. That is a genuinely different kernel, not a
        `w_A = td_img, w_Φ = 1` special case of the weighted one, which is
        why `None` is the honest answer rather than a pair of synthesised
        tables.

        Otherwise:

        * refl-coef — the Fresnel pair, `specular_prep` then
          `refl_weight_tables`, both of them module functions here since
          momwire#429 unit 1. Before that unit this branch called back
          into `BSplineSolver._image_refl_prep` / `._image_refl_weights`
          and therefore raised `AttributeError` on any other solver
          (momwire#416's first interface finding); it is self-contained
          now, and `tests/test_pulse_ground.py` pins it served on a
          non-B-spline solver.
        * sommerfeld — the constant C₂ tables that carry the exact-image
          part. This is the `image_coefficient` spelling difference the
          class docstring describes: C₂ multiplies the mirror table here,
          not the assembled block later.

        `prep` is the caller's own SUPPLIER of the k-independent specular
        tables: a zero-argument callable, consulted only on the refl-coef
        branch, so no other ground builds an O(N²) table it would not
        read. That is the indirection `FieldGround.projector(tables=...)`
        already uses on the sibling trunk and for the same reason — the
        DECISION is the ground's and the CACHE is the caller's schedule.
        `BSplineSolver._image_refl_prep` is that cache and the B-spline
        fill passes it, so a swept grounded fill still pays the O(N²)
        specular build once per geometry rather than once per frequency.
        Omit it and the ground builds its own, cached nowhere.

        Beware the asymmetry with `weight_windows` below: the same PEC
        ground answers `None` here and a real `(td_img, ones)` pair there.
        It is not an inconsistency in the ground, it is the two kernels:
        the windowed assembler speaks only weighted, so the chunked route
        has to spell PEC's "no weight" as tables, while the tensor route
        has a kernel that can say it structurally.
        """
        if self.eps_tilde is None:
            return None
        if self.mode == "compose":
            # NEC's decomposition (theory manual eqs 136-147): the exact
            # image scaled by the constant C₂, which absorbs all the
            # singular behaviour, plus the smooth remainder block. ε̃ → ∞:
            # C₂ → 1 and Q → 0, PEC image exactly; ε̃ → 1: both vanish.
            c2 = self.image_coefficient
            td_img = self.image_geometry().tangent_dot()
            w_A = c2 * td_img.astype(np.complex128)
            return w_A, np.full_like(w_A, c2)
        tables = (
            specular_prep(self._geom, self._solver.ground_z) if prep is None else prep()
        )
        return refl_weight_tables(tables, self.eps_tilde, self.phi_mode)

    def own_segments(self):
        """This geometry's own `(centres, tangents)` — the default both
        axes of `weight_windows` take.

        The B-spline-shaped reading of "where the weights live", and lazy
        for the same reason `ImageGeometry`'s conveniences are: a razor
        `geom` dict carries none of the keys it reads, and razor never
        calls it (it names its own observer and source sets instead).
        """
        geom = self._geom
        return 0.5 * (geom["seg_l"] + geom["seg_r"]), geom["tangents"]

    def weight_windows(self, observers=None, sources=None):
        """A producer `weights_fn(i0, i1) -> (w_A, w_Φ)` of observer-row
        WINDOWS, each complex128 `(i1-i0, n_src)`.

        The chunked accumulator's contract (momwire#323): the windows are
        produced per chunk and nothing N²-scale in the weights is ever
        allocated, which is what retired the 2× dense-Z residency the
        grounded fill used to carry. Every mode's algebra is row-local, so
        each producer restricts on the observer axis directly rather than
        slicing a global table — the refl-coef one bypasses the
        `_image_refl_prep` cache entirely for that reason
        (`specular_pair_tables` already takes a rectangular observer ×
        source block); the cache stays for `weight_tables` and the
        enrichment path, which do want the whole thing.

        `observers` and `sources` are each a `(centres, tangents)` pair of
        `(n, 3)` arrays. **`sources` defaults to `own_segments()` and
        `observers` defaults to `sources`** — the square, geometry-shaped
        case the B-spline fill takes, in which a window is a band of the
        square table. That default is a CONVENIENCE over the operation,
        exactly the split `ImageGeometry` draws between `mirror_positions`
        / `mirror_tangents` and its `seg_l` / `seg_r` / `tangent_dot`
        conveniences — and unit 4 (razor's refl-coef ground) is what forced
        it, the same way unit 2 forced that one. Razor's A-term observers
        are its testing-path QUADRATURE POINTS, each with the path's own
        tangent there, and its Φ-term observers are the segment centroids
        its charge term differences between; neither is "the geometry's
        segments", and razor's `geom` does not even carry the keys the
        default reads. So the object exposes the operation — Fresnel
        weights between an observer set and a source set — and keeps the
        first consumer's shape as the default, bit for bit (the two
        spellings are pinned equal in `tests/test_potential_ground.py`).

        A weight pair is per (observer, SOURCE SEGMENT): the Fresnel
        coefficients are evaluated once per pair at the specular angle of
        the ray from the source segment's image midpoint to the observer,
        and held constant over the source segment. Both axes' tangents
        enter only through the A-term dyad (`w_Φ` never reads them), which
        is why a consumer that wants the Φ weighting alone may hand the
        same set in twice.

        ε̃ and C₂ are frequency- but not row-dependent and are the
        factory's, so the closures capture them and no chunk recomputes
        them.

        Unlike `weight_tables`, this NEVER returns `None`: see that
        method's last paragraph for why PEC has to spell itself out here.
        """
        if sources is None:
            sources = self.own_segments()
        if observers is None:
            observers = sources
        obs_c, obs_t = observers
        src_c, src_t = sources
        mirror_tangents = _ground_mirror.mirror_tangents

        if self.eps_tilde is None:

            def pec_weights(i0, i1):
                # float64 gemm → C-contiguous; astype gives the complex128
                # the assembler wants without a wrapper copy on top.
                w_A = (obs_t[i0:i1] @ mirror_tangents(src_t).T).astype(np.complex128)
                return w_A, np.ones_like(w_A)

            return pec_weights

        eps_t = self.eps_tilde

        if self.mode == "compose":
            c2 = self.image_coefficient

            def sommerfeld_weights(i0, i1):
                # complex scalar × float64 array → complex128 C-contiguous.
                # The smooth remainder is a separate, already-chunked term.
                w_A = c2 * (obs_t[i0:i1] @ mirror_tangents(src_t).T)
                return w_A, np.full(w_A.shape, c2)

            return sommerfeld_weights

        phi_mode = self.phi_mode
        ground_z = self._solver.ground_z

        def refl_weights(i0, i1):
            cos_th, td_img, P = _ground_refl.specular_pair_tables(
                obs_c[i0:i1],
                obs_t[i0:i1],
                ground_z,
                src_centers=src_c,
                src_tangents=src_t,
            )
            rho_v, rho_h = _ground_refl.fresnel_rho(eps_t, cos_th)
            w_A = _ground_refl.a_term_weights(rho_v, rho_h, td_img, P)
            w_Phi = _ground_refl.phi_term_weights(phi_mode, eps_t, rho_v)
            if np.ndim(w_Phi) == 0:
                # "image"/"normal" are pair-independent; "rho_v"/"blend"
                # already come back as per-pair windows.
                w_Phi = np.full(w_A.shape, complex(w_Phi))
            return w_A, w_Phi

        return refl_weights

    def fused_window_rule(self) -> FusedWindowRule | None:
        """The A-term window as a RULE a fused assembler can apply, or None.

        `weight_windows` hands a consumer the window as a TABLE, already
        evaluated. A fused kernel cannot take that -- materialising the
        `(n_obs, n_src)` plane is the cost it exists to avoid -- so it needs
        the same window as a recipe it can evaluate one pair at a time. This
        is that recipe, and the two must stay the same window said twice.

        **Why this is a method on the ground rather than the consumer reading
        attributes** (momwire#806, and #804 is the cautionary tale). C2 reaches
        Z THROUGH THE WINDOWS by design: `weight_windows` bakes
        `image_coefficient` into what it returns, and no consumer may apply
        that attribute itself. #804's first draft fused the composing ground by
        reading `image_coefficient` in the fill, which doubled the exact-image
        half -- exactly what
        `test_the_consumer_never_applies_the_image_coefficient_itself` pins,
        with a ground that lies about its coefficient while its weights stay
        honest. That test caught it, and this method is the fix: the
        coefficient is handed over BY THE GROUND, from the same `self` the
        closure reads, so a lying wrapper delegates this method to the honest
        inner object exactly as it delegates `weight_windows`. The consumer
        forwards an opaque rule and never names the attribute.

        `None` means "not fusable, take the closure", and it is the honest
        answer for two grounds:

        * **PEC** (`eps_tilde is None`), whose fold has no weighted branch to
          fuse -- the unweighted assembler already serves it;
        * **a ground whose weights are not the stock Fresnel pair**
          (`standard_fresnel = False`, the radial-wire screen of architecture
          doc 6.1), whose rho_v / rho_h are screen-modified. A rule naming
          `FRESNEL` would be served with the stock chain and silently give a
          wrong answer, so the screen declines to be a rule at all and keeps
          the closure, which reads its own coefficient functions.
        """
        if self.eps_tilde is None:
            return None
        if self.mode == "compose":
            # The window is the constant C2 on the mirrored tangent dot. The
            # coefficient travels IN THE RULE, which is the whole point.
            return FusedWindowRule(
                kind=WINDOW_RULE_CONSTANT_MIRROR,
                eps_t=complex(self.eps_tilde),
                ground_z=float(self._solver.ground_z),
                coefficient=complex(self.image_coefficient),
            )
        if not self.standard_fresnel:
            return None
        # The stock Fresnel chain. `coefficient` is 1 and unused by that rule;
        # it is carried so the two rules are one shape and the kernel needs no
        # optional argument.
        return FusedWindowRule(
            kind=WINDOW_RULE_FRESNEL,
            eps_t=complex(self.eps_tilde),
            ground_z=float(self._solver.ground_z),
            coefficient=1.0 + 0.0j,
        )

    # ------------------------------------------------------------------
    # the remainder
    # ------------------------------------------------------------------

    def remainder(self) -> Remainder | None:
        """The remainder operator, or `None` for a ground that has none
        (PEC and refl-coef).

        Present exactly when `mode == "compose"` — the remainder IS what
        the composition is about, so the two are the same fact asked two
        ways, and a consumer may branch on either.
        """
        if self.mode != "compose":
            return None
        return Remainder(self._solver, self._geom, self.eps_tilde, self._k, self._omega)


def potential_ground_for(solver, geom, k, omega) -> PotentialGround | None:
    """The factory: `solver`'s ground as one object, or `None` for free
    space.

    Since momwire#429 unit 2 the DECISION is `_ground_spec.ground_config`,
    shared with `field_ground_for` — free space, PEC, the refl-coef fold,
    the Sommerfeld composition and the three numbers each implies — and
    what is left here is this trunk's own construction: the object, and
    `ground_phi_mode`, which is the one part of the decision the field
    form cannot express (architecture doc §2.2).

    `None` is not a null object and must not become one — the free-space
    fill takes the path it always took, with the ground branch
    structurally absent rather than skipped, so not one float operation
    differs. Same standard as `extended_kernel=False`, and the same
    standard `FieldGround` holds itself to.

    The four grounds momwire ships, and the fifth this interface is
    designed against (architecture doc §6.1: the radial-wire screen must
    land by changing coefficient functions in `_ground_refl`, not
    assembly code in any solver):

    | ground        | mode    | weight_tables | coef  | remainder |
    |---------------|---------|---------------|-------|-----------|
    | free          | *(None — no object)*                        |
    | PEC           | fold    | None          | 1     | None      |
    | refl-coef     | fold    | Fresnel w_A/w_Φ | 1   | None      |
    | sommerfeld    | compose | constant C₂   | C₂(ε̃) | evaluate  |
    | radial screen | fold    | screen-modified ρ_v/ρ_h through the same
                                `a_term_weights` / `phi_term_weights`
                                pair; `standard_fresnel=False`          |

    The screen row is the acceptance test, not a promise about today: it
    lands as a modified reflection-coefficient function one level down and
    a `standard_fresnel=False` row here, with zero edits to `bspline.py`'s
    fill — the dense assembly kernels take the weights as data (see
    `standard_fresnel`), so on THIS trunk's dense route even the fused
    path serves it unchanged.
    """
    cfg = _ground_spec.ground_config(solver, omega)
    if cfg is None:
        return None
    return PotentialGround(
        solver,
        geom,
        k,
        omega,
        mode=cfg.mode,
        eps_tilde=cfg.eps_tilde,
        image_coefficient=cfg.image_coefficient,
        # This trunk's own knob, with no field-trunk analogue: carried
        # for the one ground that has a per-pair weight to apply it to.
        phi_mode=solver.ground_phi_mode if cfg.weighted else None,
        standard_fresnel=cfg.standard_fresnel,
    )


class BelowMediumGround(PotentialGround):
    """The lower medium as a `PotentialGround` (momwire#812): what a
    consumer whose wires are wholly BELOW the interface composes with.

    It is the composing ground with three numbers swapped and one block
    substituted, which is the whole of momwire#553's below family read
    through this trunk's vocabulary:

    * the kernel wavenumber is `k_m = k₂·√ε̃` (the consumer passes it; the
      object records it), and the Φ term divides by `eps_m = ε₀·ε̃`;
    * `image_coefficient` is `A_m = image_coefficient_below(ε̃)` — measured,
      not derived, and the negative of C₂ — reaching Z THROUGH the windows
      exactly as C₂ does (`weight_windows` and `fused_window_rule` are
      inherited unchanged, so #806's rule seam serves it with no kernel work);
    * `remainder()` is `RemainderBelow`.

    `mode` is `"compose"` because the composition contract is the same
    (`A_m·img + Q` associated before the one minus). `below` is the tell a
    consumer may branch on when it needs to.
    """

    __slots__ = ("k_m", "eps_m")
    below = True

    def __init__(self, solver, geom, k, omega, *, eps_tilde):
        eps_t = complex(eps_tilde)
        super().__init__(
            solver,
            geom,
            k,
            omega,
            mode="compose",
            eps_tilde=eps_t,
            image_coefficient=_sommerfeld_below.image_coefficient_below(eps_t),
        )
        self.k_m = _sommerfeld_below.k_medium(eps_t, float(k))
        self.eps_m = solver.eps * eps_t

    def remainder(self) -> Remainder:
        return RemainderBelow(
            self._solver, self._geom, self.eps_tilde, self._k, self._omega
        )
