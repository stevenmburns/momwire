"""The exact ring kernel's solver-independent plumbing (momwire#1433).

`_exact_kernel` is the kernel layer -- K(z), its exact log split, and the
integrals of K against a basis. This module is everything a SOLVER needs
around it that does not depend on how that solver integrates: the
`exact_kernel=False | True | "auto"` option and its resolution, the
construction-time and fill-route refusals, the coaxial groups the correction
covers, and the axial frame of a group. It was `BSplineSolver`'s own code
until momwire#1433 lifted it here so razor2p (#1433), sin (#1434) and SG
(#1435) take the same option with the same semantics, and so a front end
(the roster in `deck/_solver.py`, the advisories in `_wire_spec`) can ask a
solver class the same questions whichever family it is.

What stays per solver, and why it is not lifted here
----------------------------------------------------
The correction INTEGRAL. bs2 tests by Galerkin, so its correction needs the
2-D moments J_pq = ∫∫ u^p v^q K(c + v - u) du dv of every coaxial pair; the
self and adjacent pairs carry the log singularity across the whole of both
segments, and `_exact_kernel.pair_moments` reduces them EXACTLY to one
dimension (the closed-form piecewise-polynomial weight W_pq) before any
quadrature. The crossing trunk's composition seams (`_crossing_fill`'s
`BasisSampler` on the source side, `path_test_axis` on the test side) sample
a basis at fixed quadrature NODES and contract point kernel tables between
them; a node-sampled outer integral over a self or adjacent pair sees an
(u - e) ln|u - e| endpoint singularity and converges algebraically (~n^-4),
eight orders short of the 1e-12 the 2-D closed form holds -- and a
re-spelling of bs2's correction would change its bits, which this module's
own gate forbids. A point- or path-tested row (razor2p's centroids, sin's
match points) has no outer integral to lose: it needs only the 1-D moments of
K against the source polynomials at an observer point, which is the kernel
layer's second primitive, 1-D point moments (razor2p, momwire#1433). So the
kernel and its integration primitives are shared, this plumbing is shared,
and each solver keeps the lines that assemble a primitive into its own rows.
"""

from __future__ import annotations

import math
import warnings

import numpy as np

from . import _medium_spec
from ._bspline_kernels import _ek_coaxial_group_labels, _ek_coaxial_line_labels
from ._vec3 import dot3, norm3

# What `exact_kernel=` accepts. Public on every serving class (re-exported as
# `EXACT_KERNEL_CHOICES`), so a consumer can gate on the capability ("auto"
# in Solver.EXACT_KERNEL_CHOICES) instead of parsing a version or a signature.
EXACT_KERNEL_CHOICES = (False, True, "auto")
# "auto" engages when some segment's length is below this many radii (the
# kernel-error table: EK 2.1e-3 at |z|/a = 3, 3.1e-2 at 1).
EXACT_KERNEL_AUTO_H_OVER_A = 3.0

# momwire#2418: "auto" also engages from an ERROR ESTIMATE at a node gap.
#
# Where two wires meet at a fed knot (a node gap, a port on a junction of two
# or more wires, or a `feed_break` break), the basis is C0 and the gap's two
# segments carry a charge the reduced thin-wire kernel gets wrong: an excess
# shunt susceptance dB = w |eps| a f(h/a), f a function of h/a alone, which
# the exact ring kernel removes (scratch/2418-node-gap, T4; re-measured in
# scratch/2418-fix/f_main.jsonl, a split dipole in a homogeneous lossless
# medium at lambda/L = 3.6 and 40, radii 0.5-2 mm, where |Z| is large and the
# shunt dominates the move). Its share of Z is |Z| dB = |Z| w |eps| a f.
#
# f, as (h/a, f) knots of the measured envelope (the larger of the radii and
# lengths at each h/a), interpolated and extrapolated linearly in log-log:
GAP_EXCESS_REDUCED = (
    (0.78125, 185.4),
    (1.5625, 20.92),
    (3.125, 4.96),
    (6.25, 1.62),
    (12.5, 0.754),
    (25.0, 0.377),
    (50.0, 0.231),
    (100.0, 0.151),
)
# |Z| before the solve: a conservative proxy, |Z| <= 10 eta_m (the medium's
# wave impedance), so the estimate is 10 |k a| f(h/a) (w |eps| eta_m = |k|
# for mu = mu0). On the golden corpus's node-gap feeds |Z| / eta0 runs from
# 0.03 to 2.6, and to 25.8 on the two antiresonant loop decks (0081/0083);
# the study's buried dipole is 2.7 eta_m.
GAP_ESTIMATE_Z_OVER_ETA = 10.0
# Engage above this predicted relative error: half a unit in the fifth figure
# of the largest five-figure mantissa (0.5 / 99999), so a five-figure
# printout is unaffected where the switch stays off.
EXACT_KERNEL_AUTO_GAP_ERROR = 5e-6
# The same test for a BURIED gap segment (momwire#2498), whose estimate is
# compared against this instead: above-ground segments keep 5e-6 (bs2 under
# `extended_kernel=False`, and a `feed_break` break under
# `EXACT_KERNEL_AUTO_BREAK_H_OVER_A` radii, momwire#2407).
#
# Constraint: switch the kernel on where it changes the answer's error
# against the NEC-5 twin, not where it would move a five-figure printout.
# Below ground the estimate over-reads by one to two decades (below), so at
# 5e-6 it engaged on buried meshes far from any gap trouble, each paying the
# exact-kernel fill (+15-22 % wall on razor2p, momwire#2498) and the dense
# solve for a move the twin cannot see.
#
# Derivation (the momwire#2498 review sweep, PR #2499): 52 invented buried
# centre-fed dipoles, 0.1 m deep; 1.8, 7 and 28 MHz; soil eps_r 13 sigma
# 5e-3 and eps_r 5 sigma 1e-3; radii 1, 3 and 10 mm; 11, 41 and 151
# segments; every h/a >= 5.5, so the 3-radii rule is silent. The kernel
# forced on and off on each, and NEC-5 run on each deck:
#   - the estimate over-reads the kernel's real move by about 10x on bs2
#     and about 100x on razor2p;
#   - where the estimate is under 1e-3, the move on -> off is at most
#     2.5e-4 of |Z| on bs2 (a few units in a five-figure printout's 5th
#     figure) and 6.5e-5 on razor2p, and the error against NEC-5 is the same
#     to two figures in every deck, on both engines;
#   - from about 2e-2 up the kernel clearly improves that error (razor2p,
#     28 MHz, eps_r 13, a 3 mm, 151 segments, h/a 5.5: 0.41 % -> 0.014 %;
#     bs2 on the same deck 9.5 % -> 6.8 %).
# So 1e-3 is below the move that changes the answer's error against the
# twin, with the factor-of-20 gap to 2e-2 as margin.
EXACT_KERNEL_AUTO_BURIED_GAP_ERROR = 1e-3
# momwire#2407: a `feed_break` break's two segments are asked by the estimate
# only where the SOLVED segment is shorter than this many radii -- above the
# ground; a buried one is always asked (momwire#2418).
#
# The estimate does not over-read at a break. Measured against the kernel's
# own move there (scratch/2407-break-kernel: ten invented decks, the break's
# halves at 2.5 to 500 radii; the break's share is the kernel's move with the
# break less its move on the unbroken deck), the shunt a break adds is 0.6 to
# 0.8 of w eps a f(h/a) -- the node-gap table holds at a break -- so the
# estimate bounds the share to within its |Z| <= 10 eta proxy (est / share
# 0.8 on a 17 eta vertical, 1.4 on a full wave, 65 on a half wave). It is the
# 5e-6 target a break cannot meet: the share is 3e-6 to 1.4e-3 of |Z| at 20
# radii and over, so the estimate engaged the kernel at every break, and with
# it the dense solve (no sector route) and 25-40 % of the wall at fine
# meshes.
#
# What skipping it leaves, at 20 radii and over: the whole kernel move is at
# most 1.5e-3 of |Z| (a trap dipole's trap ports, 30.8 radii) and the
# break's share of it 1.4e-3; the rung's own discretisation error (against
# the deck's finest kernel answer, a lower bound) is 9 to 3000 times the
# share and 4.5 times the whole move or more; and on every rung from 5 radii
# up the kernel-free answer is the nearer of the two to that finest answer.
# Between 10 and 20 radii the discretisation error is 4.5 to 19 times the
# share, at 5 to 6.25 two to three times, and at 2.5 the share exceeds it.
EXACT_KERNEL_AUTO_BREAK_H_OVER_A = 20.0

# The route refusals, one spelling for every family (momwire#1408).
RESTRICTED_ROUTE_REFUSAL = (
    "exact_kernel=True serves the dense fill only; a restricted-row "
    "fill (sector route) has no exact-kernel correction (momwire#1408)"
)
BURIED_REFUSAL = (
    "exact_kernel=True is refused for buried wires: the exact ring "
    "kernel here is written for a real wavenumber (momwire#1408)"
)
# What a family that serves the above-ground half of a buried deck does there
# (momwire#1619 stage 1): the sentence its docstrings and the advisories read.
BURIED_ABOVE_ONLY = (
    "exact_kernel on a deck with buried wires is served in part: the exact "
    "ring kernel corrects the coaxial pairs whose two segments are both "
    "above the ground, and every pair that touches a buried segment (or "
    "observes at a crossing node) keeps the fill's kernel, because the "
    "lower medium's wavenumber is complex (momwire#1619)"
)
# What a family that serves the BELOW-ground pairs too does (momwire#2418):
# the sentence its docstrings read.
BURIED_BOTH_MEDIA = (
    "exact_kernel on a deck with buried wires corrects the coaxial pairs "
    "whose two segments are in one medium: the above-ground pairs at the "
    "upper medium's wavenumber, and the buried pairs at the real part of "
    "the lower medium's (the correction is static to O((k a)^2) where it "
    "lives, `below_kernel_wavenumber`); a pair spanning the interface keeps "
    "the fill's kernel (momwire#2418)"
)
LOSSY_REFUSAL = (
    "exact_kernel=True is refused in a lossy medium (complex k or "
    "permittivity) (momwire#1408)"
)


def gap_excess(h_over_a):
    """The reduced kernel's node-gap excess f(h/a) (`GAP_EXCESS_REDUCED`),
    log-log linear between knots and beyond the ends. Plain float arithmetic
    in a fixed order: the executables' C++ mirrors it
    (`bspline::gap_excess`), and the "auto" decision must be the same bit."""
    t = GAP_EXCESS_REDUCED
    x = float(h_over_a)
    i = 0
    while i < len(t) - 2 and x > t[i + 1][0]:
        i += 1
    x0, y0 = t[i]
    x1, y1 = t[i + 1]
    slope = math.log(y1 / y0) / math.log(x1 / x0)
    return y0 * math.exp(slope * math.log(x / x0))


def break_segment_asked(h, a, below):
    """Whether "auto"'s estimate asks one of a `feed_break` break's two
    solved segments (momwire#2407): a buried one always (momwire#2418), an
    above-ground one only under `EXACT_KERNEL_AUTO_BREAK_H_OVER_A` radii. The
    executables' C++ mirrors it (`bspline::break_segment_asked`)."""
    return bool(below) or float(h) < EXACT_KERNEL_AUTO_BREAK_H_OVER_A * float(a)


def gap_estimates_engage(above, below):
    """The "auto" gap test on the two estimates (momwire#2498): the largest
    over above-ground gap segments against `EXACT_KERNEL_AUTO_GAP_ERROR`,
    the largest over buried ones against
    `EXACT_KERNEL_AUTO_BURIED_GAP_ERROR`. The executables' C++ mirrors it
    (`bspline::exact_kernel_gap_engages`)."""
    return bool(
        float(above) > EXACT_KERNEL_AUTO_GAP_ERROR
        or float(below) > EXACT_KERNEL_AUTO_BURIED_GAP_ERROR
    )


def gap_error_estimate(k_abs, a, h):
    """The predicted relative error the exact kernel would remove at one
    reduced-kernel node-gap segment: GAP_ESTIMATE_Z_OVER_ETA |k| a f(h/a)."""
    return GAP_ESTIMATE_Z_OVER_ETA * float(k_abs) * float(a) * gap_excess(h / a)


def below_kernel_wavenumber(k_m):
    """The real wavenumber the exact ring kernel's correction is evaluated at
    on a buried wire (momwire#2418): Re(k_m), the lower medium's k_m being
    complex in a lossy soil. The fill keeps k_m everywhere else; only the
    correction Z_exact - Z_base on the buried coaxial pairs takes Re(k_m), BOTH
    halves of it (the exact moments and the base the correction removes), and
    it is assembled in the lower medium's own permittivity eps0 eps~.

    The error bound. Write the correction's kernel as
        D(z; k) = K_exact(z; k) - K_reduced(z; k),
        K_exact   = (1/2pi) int_0^2pi e^(-jkR) / (4 pi R) dphi,
                    R^2 = z^2 + rho^2,  rho = 2a sin(phi/2),
        K_reduced = e^(-jkr) / (4 pi r),  r^2 = z^2 + a^2.
    Then dD/dk = (-j / 4pi) (<e^(-jkR)> - e^(-jkr)), <.> the ring average.
    With k = k_r - j k_i and k_i >= 0 (a passive soil), |e^(-jks)| <= 1 for
    s >= 0, so |e^(-jkR) - e^(-jkr)| <= |k| |R - r|; and
    |R - r| = |rho^2 - a^2| / (R + r) <= min(a, 3a^2 / (2|z|)). Integrating
    dD/dk from k_r to k_m along the imaginary direction:
        |D(z; k_m) - D(z; k_r)| <= (k_i |k_m| / 4pi) min(a, 3a^2 / (2|z|))
                                 = [1 / (4 pi a)] k_i |k_m| a^2 min(1, 3a / (2|z|)).
    The correction itself is O(1 / (4 pi a)) where it acts (|z| a few radii:
    the static part (<1/R> - 1/r) / 4pi), so relative to it the error is
    O(k_i |k_m| a^2) <= |k_m a|^2, falling off as a/|z| beyond a radius. Far
    out, where D is no longer static, the same bound is O(k_i |k_m| a^2 a/|z|)
    relative to the kernel's near scale, and the Z entry there is the
    thin-wire kernel to O((a/z)^2) anyway. On momwire#2418's soil (eps_r 13,
    sigma 5 mS/m, 300 MHz, a = 0.5 mm) k_i |k_m| a^2 = 1.5e-6.

    Why Re(k_m) rather than k = 0 or |k_m|: the expansion
    D = D_0 - (k^2/2)(<R> - r) + j (k^3/6) a^2 + ... makes the leading error
    (k_m^2 - k_e^2)/2 (<R> - r) for an evaluation point k_e. k_e = Re(k_m)
    leaves |2 k_r k_i + k_i^2| ~ 2 k_r k_i; k_e = 0 leaves |k_m|^2, larger
    by |k_m| / (2 k_i) (43 on that soil); k_e = |k_m| leaves 2 k_i |k_m|,
    no better. Evaluating at k_m itself needs a complex-k exact kernel, which
    the C++ kernel (shared with the executables) is not; the measurement in
    scratch/2418-fix/ compares Re(k_m) against the numpy kernel run at the
    complex k_m."""
    return float(np.real(k_m))


def parse_option(exact_kernel):
    """``(requested, exact)`` for an `exact_kernel=` argument: what was asked
    for (False, True or "auto"), and the value `exact_kernel` holds until
    "auto" is resolved (False for "auto")."""
    if isinstance(exact_kernel, str):
        if exact_kernel != "auto":
            raise ValueError(
                f"exact_kernel must be True, False or 'auto', got {exact_kernel!r}"
            )
        return "auto", False
    return bool(exact_kernel), bool(exact_kernel)


def not_served_refusal(cls_name):
    """The construction-time refusal of a class whose fills never reach the
    correction."""
    return (
        f"exact_kernel=True is not served by {cls_name}: "
        "its fills never reach the exact-kernel correction "
        "(momwire#1408)"
    )


def point_gap_warning(fixed_gap_feed=True):
    """The RuntimeWarning text for `exact_kernel=True` with a zero-width
    (point or knot) gap feed."""
    head = (
        "exact_kernel=True with a point-gap feed: under the exact ring "
        "kernel a zero-width gap has no limiting reactance (each halving "
        "of the gap adds 4 ln2 w eps0 a of susceptance), so the feed "
        "reactance drifts with the mesh. "
    )
    if fixed_gap_feed:
        return head + (
            "A fixed geometric gap is two "
            "facing wire ends driven through junction_ports (momwire#1408)."
        )
    return head + (
        "This solver has no fixed-width gap; bspline's end-port feed (two "
        "facing wire ends driven through junction_ports) is one "
        "(momwire#1408)."
    )


def coaxial_groups(seg_l, seg_r, tangents, seg_a):
    """``(labels, [(label, segment indices)])`` per coaxial equal-radius
    group, in label order: the segments the one-radius exact ring kernel
    covers. Every segment is in one (its own, at least). The pairs between
    groups on one line are `coaxial_lines`'.

    The groups split `coaxial_lines`' lines by radius (momwire#2565), so the
    two cannot disagree: no group straddles two lines, and equal radii on
    one line share a group."""
    labels = _ek_coaxial_group_labels(
        _ek_coaxial_line_labels(seg_l, seg_r, tangents, seg_a), seg_a
    )
    return labels, [(int(g), np.flatnonzero(labels == g)) for g in np.unique(labels)]


def coaxial_lines(seg_l, seg_r, tangents, seg_a, labels):
    """``[(segment indices, their radius-group labels)]`` per coaxial LINE
    that carries more than one radius (momwire#1438): the segments whose
    cross-radius pairs take the two-radius kernel (`_exact_kernel.
    ring_kernel2`). `labels` are `coaxial_groups`' one-radius labels.

    Which pairs, and why all of them: every pair on the line whose two
    segments sit in different radius groups, at any separation. The exact
    kernel is exact at every distance, so engagement is a property of the
    geometry (same line) and never of a distance cutoff that Z could jump
    across; the one-radius groups take every pair of the group the same
    way. Far pairs cost one vectorised rule each and move by the EK error
    there (3.6e-5 relative at |z|/a = 10). The pairs that matter are the
    ones touching the step, where the fat side's h/a is small and the
    thin-wire kernel's error is O(1).

    A line is the one-radius rule with the radius test dropped and each
    pair's perpendicular tolerance taken against the larger of its two radii
    (`_ek_coaxial_line_labels`): same line in NEC's thresholds. A line
    holding one radius group has no cross pairs and is not listed, so a deck
    without a radius step never enters the two-radius path. `labels` must be
    `coaxial_groups`' for the same segments: those split these lines by
    radius, which is what keeps equal radii out of the two-radius kernel
    (momwire#2565)."""
    seg_a = np.asarray(seg_a, dtype=float)
    line = _ek_coaxial_line_labels(seg_l, seg_r, tangents, seg_a)
    out = []
    for g in np.unique(line):
        S = np.flatnonzero(line == g)
        if np.unique(labels[S]).size > 1:
            out.append((S, labels[S]))
    return out


def group_frame(S, seg_l, seg_r, tangents):
    """``(axis, x0, sgn, h)`` of group `S`: the axis (the first segment's
    tangent), each segment's START along it measured from the first
    segment's start, its direction ±1 along it, and its length."""
    axis = tangents[S[0]]
    # `dot3`, not `@`: a (n, 3) @ (3,) product is numpy's BLAS dgemv, an FMA
    # chain in the kernel's own order (momwire#1479: one fixed order that a
    # C++ replay of the exact-kernel plan can match; `_vec3`'s docstring).
    x0 = dot3(seg_l[S] - seg_l[S[0]], axis)
    sgn = np.where(dot3(tangents[S], axis) >= 0.0, 1.0, -1.0)
    h = norm3(seg_r[S] - seg_l[S])
    return axis, x0, sgn, h


class ExactKernelOption:
    """The `exact_kernel` option, mixed into a serving solver class.

    The class supplies four hooks -- what it refuses besides the shared
    routes, whether the deck is buried or lossy, and its segment lengths and
    radii -- and gets the option's parsing, the "auto" resolution, the
    servable check and the fill-route gate, with the semantics bs2 shipped in
    momwire#1408 (see `BSplineSolver`'s `exact_kernel` docstring, which is
    the long form).
    """

    # Subclasses that replace the dense fill (H-matrix, array blocks) never
    # reach the correction, so they set this False and refuse it.
    _serves_exact_kernel = True
    # Whether this family serves the ABOVE-ground half of a deck with buried
    # wires (momwire#1619 stage 1): the coaxial pairs whose two segments are
    # both above ground take the correction, in the upper medium where k is
    # real, and every pair touching a buried segment keeps the fill's kernel
    # (`BURIED_ABOVE_ONLY`). False refuses every buried deck (`BURIED_REFUSAL`),
    # as every family did before; a wholly buried deck is refused either way,
    # since nothing on it is above ground.
    _serves_exact_kernel_above_buried = False
    # Whether this family serves the BELOW-ground pairs too (momwire#2418,
    # bs2 only): the coaxial pairs whose two segments are both buried take the
    # correction at Re(k_m) (`below_kernel_wavenumber`), assembled in the
    # lower medium's permittivity, so a wholly buried deck is served and
    # "auto" asks every segment (`BURIED_BOTH_MEDIA`). Implies the above half.
    _serves_exact_kernel_below_buried = False
    # Whether this family's restricted-row fills (`rows=` / `compact=`, the
    # sector routes) take the correction on the rows they fill (momwire#2407,
    # bs2 only). False refuses them (`RESTRICTED_ROUTE_REFUSAL`).
    _serves_exact_kernel_rows = False
    EXACT_KERNEL_CHOICES = EXACT_KERNEL_CHOICES
    EXACT_KERNEL_AUTO_H_OVER_A = EXACT_KERNEL_AUTO_H_OVER_A
    # Whether this family can drive a gap of FIXED width (bs2's end-port
    # feed: two facing wire ends through `junction_ports`). Under the exact
    # kernel a zero-width gap has no limiting reactance, so the advisories
    # and the point-gap warning name that feed -- or, for a family without
    # one, say where it is (`_wire_spec.advise_gap_mesh_floor`).
    EXACT_KERNEL_FIXED_GAP_FEED = True

    # -- hooks ----------------------------------------------------------------
    def _exact_kernel_family_refusals(self):
        """``[(condition, message)]``: construction-time refusals of
        `exact_kernel=True` specific to this family (each also makes "auto"
        resolve False)."""
        return []

    def _exact_kernel_buried(self):
        """Whether some wire lies below the ground (refused by name)."""
        raise NotImplementedError

    def _exact_kernel_lossy(self):
        """Whether the medium is lossy (complex k or permittivity)."""
        raise NotImplementedError

    def _exact_kernel_h_and_a(self):
        """``(h, a, wire)``: every segment's length, radius and wire index, on
        the final mesh -- on a buried deck, of the segments above ground only,
        the ones the correction can reach (momwire#1619)."""
        raise NotImplementedError

    def _exact_kernel_any_above(self):
        """Whether some wire lies above the ground, asked only of a buried
        deck by a family that serves its above-ground half."""
        raise NotImplementedError

    def _exact_kernel_gap_estimates(self):
        """The largest predicted relative error at a node gap the fill gives
        the reduced kernel (momwire#2418, `gap_error_estimate`), over the
        segments "auto" asks, as ``(above, below)``: above-ground segments
        and buried ones apart, since each has its own threshold
        (`gap_estimates_engage`, momwire#2498); ``(0.0, 0.0)`` for a family
        without the estimate."""
        return 0.0, 0.0

    def _exact_kernel_gap_estimate(self):
        """The larger of `_exact_kernel_gap_estimates`' two (a report; "auto"
        decides on the pair)."""
        return max(self._exact_kernel_gap_estimates())

    def _exact_kernel_buried_served(self):
        """Whether this buried deck's route serves the correction: the family
        serves both media (momwire#2418), or it serves the above-ground half
        and there is one."""
        if self._serves_exact_kernel_below_buried:
            return True
        return bool(
            self._serves_exact_kernel_above_buried and self._exact_kernel_any_above()
        )

    # -- the option -----------------------------------------------------------
    def _exact_kernel_init(self, exact_kernel, refusals=(), auto_skip=()):
        """Parse `exact_kernel` and raise this class's construction-time
        refusals of True: the shared one, then `refusals` -- the family's
        ``[(condition, message)]`` read off the constructor's arguments,
        since the attributes `_exact_kernel_family_refusals` reads may not
        exist yet. "auto" is resolved later (`_resolve_exact_kernel_auto`),
        once geometry and ground are known."""
        self.exact_kernel_requested, self.exact_kernel = parse_option(exact_kernel)
        # momwire#1649: wires whose segments "auto" does not ask -- the pieces
        # a deck seam cut at z = 0, whose length is where the plane fell
        # rather than the user's mesh. An explicit True still reaches them.
        self.exact_kernel_auto_skip = tuple(int(w) for w in auto_skip)
        if self.exact_kernel:
            if not self._serves_exact_kernel:
                raise NotImplementedError(not_served_refusal(type(self).__name__))
            for cond, message in refusals:
                if cond:
                    raise NotImplementedError(message)

    def _resolve_exact_kernel_auto(self):
        """`exact_kernel="auto"`'s value: True iff this route serves the
        exact kernel and either some segment it can correct is shorter than
        `EXACT_KERNEL_AUTO_H_OVER_A` radii -- on a family that serves the
        above-ground half of a buried deck only, an above-ground one
        (`_exact_kernel_h_and_a`) -- or the predicted error at a node gap the
        fill gives the reduced kernel exceeds `EXACT_KERNEL_AUTO_GAP_ERROR`
        above the ground, or `EXACT_KERNEL_AUTO_BURIED_GAP_ERROR` below it
        (momwire#2418, momwire#2498, `_exact_kernel_gap_estimates`). Never
        raises a refusal. The estimates are kept as
        `exact_kernel_gap_estimate_above` / `_below`, and their larger as
        `exact_kernel_gap_estimate`."""
        self.exact_kernel_gap_estimate = 0.0
        self.exact_kernel_gap_estimate_above = 0.0
        self.exact_kernel_gap_estimate_below = 0.0
        if not self._exact_kernel_servable():
            return False
        return self._exact_kernel_auto_engages()

    def _exact_kernel_auto_engages(self):
        """`_resolve_exact_kernel_auto`'s condition (ii) alone: whether the
        segment lengths or the node-gap estimate engage the kernel, on a
        route that serves it. Keeps the estimates (as
        `_resolve_exact_kernel_auto` names them)."""
        h, a, wire = self._exact_kernel_h_and_a()
        short = h < self.EXACT_KERNEL_AUTO_H_OVER_A * a
        if self.exact_kernel_auto_skip:
            short &= ~np.isin(wire, self.exact_kernel_auto_skip)
        if bool(np.any(short)):
            return True
        above, below = (float(v) for v in self._exact_kernel_gap_estimates())
        self.exact_kernel_gap_estimate_above = above
        self.exact_kernel_gap_estimate_below = below
        self.exact_kernel_gap_estimate = max(above, below)
        return gap_estimates_engage(above, below)

    def _exact_kernel_servable(self):
        """Whether this solver's construction-time route serves the exact
        ring kernel: condition (i) of "auto"."""
        if not self._serves_exact_kernel:
            return False
        if any(cond for cond, _m in self._exact_kernel_family_refusals()):
            return False
        if self._exact_kernel_buried() and not self._exact_kernel_buried_served():
            return False
        return not self._exact_kernel_lossy()

    def _exact_kernel_resolved(self):
        """``(exact_runs, servable)`` after "auto" is resolved, for the
        advisories (momwire#1412). True with a route the fill will refuse
        (buried, lossy) counts as not running: the fill raises before any
        number comes out. A wire-media reading the fill refuses by name (a
        crossing, a wire below a ground with no lower medium) says so there,
        not from an advisory, so it reads as not servable."""
        try:
            servable = self._exact_kernel_servable()
        except ValueError:
            servable = False
        return bool(self.exact_kernel) and servable, servable

    def exact_kernel_wires(self):
        """Per wire, whether the exact ring kernel reaches its pairs: a tuple
        of bools, one per wire, all False when it does not run (momwire#1619,
        `extended_kernel_wires`' twin). All True on a deck with no buried
        wire; on a buried deck a wire below the ground is False, its pairs
        keeping the fill's kernel."""
        n = len(self.wires_polylines)
        if not self.exact_kernel:
            return (False,) * n
        if not self._exact_kernel_buried() or self._serves_exact_kernel_below_buried:
            return (True,) * n
        return tuple(m != _medium_spec.BELOW for m in self._wire_media())

    def _exact_kernel_advisory_kernels(self, exact_runs, servable, gaps):
        """``(short, gap)``: what `advise_short_segments` and
        `advise_gap_mesh_floor` are told about the exact kernel. On a buried
        deck it reaches the above-ground wires only (momwire#1619), so the
        short-segment advisory still names the buried wires it misses, and
        the gap text is the exact kernel's only when every gap is on a wire
        it reaches -- a gap on a buried wire reads as a route it does not
        serve."""
        if not exact_runs:
            return False, (False if servable else None)
        covered = self.exact_kernel_wires()
        if all(covered):
            return True, True
        wires = {int(w) for _label, sites in gaps for w, _where in sites}
        return covered, (True if all(covered[w] for w in wires) else None)

    def _exact_kernel_route_refusal(self, rows, compact):
        """Why this fill route does not serve `exact_kernel`, or None."""
        if (rows is not None or compact) and not self._serves_exact_kernel_rows:
            return RESTRICTED_ROUTE_REFUSAL
        if self._exact_kernel_buried() and not self._exact_kernel_buried_served():
            return BURIED_REFUSAL
        if self._exact_kernel_lossy():
            return LOSSY_REFUSAL
        return None

    def _refuse_exact_kernel_route(self, rows, compact):
        """The routes `exact_kernel` does not serve, refused by name."""
        why = self._exact_kernel_route_refusal(rows, compact)
        if why is not None:
            raise NotImplementedError(why)

    def _exact_kernel_fill_gate(self, rows=None, compact=False):
        """Whether this fill applies the correction. "auto" never refuses: an
        unserved route skips the correction and the solver says so
        (`exact_kernel` drops to False); True refuses it by name."""
        use_exact = self.exact_kernel
        if use_exact:
            if self.exact_kernel_requested == "auto":
                why = self._exact_kernel_route_refusal(rows, compact)
                if why is not None:
                    use_exact = self.exact_kernel = False
                    self._advise_exact_kernel_dropped(why)
            else:
                self._refuse_exact_kernel_route(rows, compact)
        return use_exact

    def _advise_exact_kernel_dropped(self, why):
        """momwire#2498: "auto" engaged the exact kernel at construction, so
        the short-segment advisory stayed silent, and this fill drops it.
        Where the mesh has a segment under the advisory's floor, say so by
        name (`ExactKernelNotApplied`, a `ShortSegments`), once: the kernel
        is False from here on, so no later fill reaches this again."""
        from . import _wire_spec

        found = _wire_spec.short_segment_wires(
            self.wires_polylines, self.n_per_edge_per_wire, self._radius_per_wire
        )
        if not found:
            return
        family = type(self).__name__
        labels = getattr(self, "_wire_labels", None)
        warnings.warn(
            _wire_spec.ExactKernelNotApplied(
                f"{family}: exact_kernel='auto' engaged the exact ring kernel and "
                f"this fill does not serve it ({why}), so it keeps the thin-wire "
                f"kernel. " + _wire_spec.short_segment_message(family, found, labels)
            ),
            stacklevel=4,
        )
