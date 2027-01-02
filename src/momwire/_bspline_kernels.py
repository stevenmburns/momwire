"""Polynomial-moment integrals for the B-spline Galerkin MoM.

Two flavours of same-edge moment integrals are exposed:

  * `_seg_seg_static_moments`: closed-form static-kernel piece
        S_pq[i, j] = ∫∫ (s-α_i)^p (s'-A_j)^q / (4π √((s-s')²+a²)) ds' ds
    for p, q ∈ {0, ..., max_d}, on every (i, j) pair of an edge's N segments.
    The closed form handles the log singularity on the (i, i) diagonal that
    Gauss-Legendre quadrature converges on only logarithmically. It is
    `_bspline_static_far.J_static_stable`, imported below under the name
    `J_static_moment`: momwire#808 re-derived the same-edge family in a
    cancellation-free grouping, so the sympy dump in
    `_bspline_static_moments.py` is no longer what this kernel evaluates
    (`_bspline_ek_moments` still builds on it).

  * `_seg_seg_reg_moments`: smooth-kernel piece
        R_pq[i, j] = ∫∫ (s-α_i)^p (s'-A_j)^q · (exp(-jkR)-1)/(4π R) ds' ds
    by per-segment Gauss-Legendre quadrature on the bounded difference
    (exp(-jkR) - 1)/R (limit -jk at R = 0 — with k COMPLEX too, see the
    in-medium section below; the limit is the analytic continuation and the
    magnitude bound is |k|, not k).

The full moment is S_pq + R_pq on same-edge pairs; for cross-edge / cross-
wire pairs (not in this first-cut single-wire scope) the unregularized
GL quadrature on G = exp(-jkR)/(4π R) is fine because R ≥ a there.

For the tent basis (degree 1) this is bit-for-bit equivalent to the retired
TriangularSolver's same-edge kernels (verified end-to-end: the two solvers
agreed to solve-order roundoff on knot-fed meshes — tests/test_tent_parity.py
pins the values), i.e. equivalent to the
existing `_seg_seg_static_all` + `_seg_seg_reg_all` kernels; the new
module is just the generalization to higher polynomial moments.

THE EXTENDED THIN-WIRE KERNEL (momwire#249)
-------------------------------------------
Everything above is NEC's *reduced* kernel: the source current is a filament
on the wire axis and the conductor's girth survives only as the a²
regularization of R. Passing `ek=` (an `_EK` spec) switches the eligible
segment pairs to NEC's *extended* kernel, Eq 89 of the LLNL theory manual:

    G_ek = (e^{-jkR}/4πR)·(1 + T1·C2 − T2·C1)
    C1 = 1 + jkR    C2 = 3·C1 − (kR)²    T1 = b²ρ²/(4R⁴)    T2 = b²/(2R²)

which is the O(b²) truncation of the azimuthal average of the free-space
Green's function over a source tube of radius b, seen from an observer a
distance ρ off the source axis.

momwire extends EVERY pair (`_ek_axis_groups`, since momwire#1368; before it
only coaxial equal-radius pairs, and Z jumped at the first bend angle and
radius ratio). The observer is placed on its own wire's surface, ρ = a_obs,
which is also the radius regularising R = √(ζ² + a²) — *the same R the
reduced kernel already computes* — and the source tube is b = a_src, so
Eq 89 is a scalar multiplicative factor of R and the two radii
(`_ek_factor(R, a, k, b)`), symmetric in i ↔ j at equal radii, → 1 as
a, b → 0, and the pre-#1368 factor to the bit at b = a. Where b > ρ the
observer can sit inside the source tube (a radius-step junction's thin
wire); NEC-2 swaps ρ and b there (its IRA arm). The Galerkin fills floor the
factor's R at b instead (`_ek_factor_floored`), which tracked NEC-5's step
response more closely on bs2 than the swap and is the identity wherever
b <= ρ.

The factor rides through the existing static/regular split unchanged:

    G_ek,static = (1/4π)·[ 1/R − a²/(2R³) + 3a⁴/(4R⁵) ]      (k → 0)
    G_ek,reg    = (1/4π)·[ (e^{-jkR} − 1)·fac + extra ] / R

`extra = fac − fac_static` is spelled out term by term (`_ek_reg_extra`) so
that no term is a difference of near-equal quantities, and so that a = 0
reduces it to exactly the pre-existing expression rather than to something
that merely rounds to it. The static half's new O(a²) piece is one generated
closed-form family, `D_ek_moment` — one integrand, never 1/R³ and 1/R⁵
separately (see scripts/derive_bspline_static_moments.py for the
cancellation this avoids). The remainder is bounded by |k| on R ≥ a — in
MODULUS, so the statement carries over verbatim to the complex k of the
in-medium kernel below (momwire#553 U1 re-measured `sup_{R≥a} |4π·G_reg|/|k|`
over Δ/a ∈ [0.5, 100]: **1.0000** for the reduced remainder and **1.0000**
for the EK one, at real k₀ and at every #553 SPEC k_m; the pre-#553 note here
said "≈ 3.5k", the same class, just loose). It is resolved by the existing
Gauss–Legendre rule at unchanged `n_qp` (measured: the EK remainder's
quadrature error is within 2–8× the reduced remainder's).

Two honest limits, both measured (momwire#249 design §1.3, §3):

  * EK does NOT fix the self term. The exact tube kernel diverges
    logarithmically as ζ → 0 while EK saturates at 1.25/a, so the diagonal
    MOMENT is only ~10× better than reduced, not the ~10³× the pointwise
    O(a⁴) order suggests.
  * Below Δ/a ≈ 1 EK stops improving the moments, and by Δ/a ≈ 0.5 it is
    *worse* than the reduced kernel on the nearest-neighbour moment. This is
    an engine-free confirmation of the Δ/a ≥ 2 floor #248 established from
    the divergence side.

C++ TWINS (momwire#270)
-----------------------
#249 landed EK as numpy only: every C++ dispatch was guarded by `ek is None`.
#270 adds the accelerated twins, one entry point at a time, each behind its
own `_HAVE_*` capability flag so an older extension still degrades to numpy.
Landed so far (unit 1, the SAME-EDGE kernels):

    _seg_seg_static_moments (uniform edge)  seg_seg_static_moments_bspline_uniform_ek
    _seg_seg_reg_moments_from_geometry      seg_seg_reg_moments_bspline_swept_ek
    ...        _from_geometry_swept         seg_seg_reg_moments_bspline_swept_ek

Unit 2 adds the OFF-EDGE pair: `seg_seg_full_moments_bspline_ek` and
`seg_seg_full_moments_bspline_swept_ek`. Off-edge eligibility is a property
of the (i, j) SEGMENT PAIR rather than of the whole block, so these two
twins additionally take the per-segment coaxial-and-equal-radius group
labels (`group_i`, `group_j`, int64 arrays) that `_ek_pair_mask` consumes on
the numpy side, and apply NEC Eq 89's coaxial factor pair by pair instead of
block-wide.

The EK-off path is untouched, byte for byte: the twins are separate symbols
(and, in C++, separate template instantiations), so the reduced kernels'
signatures and arithmetic are unchanged rather than merely believed to be.
Cross-backend EK comparisons are meaningful only at tolerance — the C++
reduction order is not the einsum's, and the closed forms differ in the last
bits between `np.arcsinh` and `std::asinh` (measured ~1e-15 relative, the same
class the reduced kernels have always had).
"""

import contextlib
import contextvars
import os
from collections import namedtuple
from concurrent.futures import ThreadPoolExecutor

from functools import lru_cache

import numpy as np
from ._vec3 import dot3, norm3

from ._bspline_static_moments import MAX_D as _BSPLINE_MOMENTS_MAX_D
from ._bspline_ek_moments import D_ek_moment
from ._bspline_static_far import J_static_stable as J_static_moment
from ._quadrature import leggauss
from ._stable import expm1_neg_jkR as _expm1_neg_jkR

from ._accel import acc as _acc
from ._accel import SAME_EDGE_MAX_N_QP as _SAME_EDGE_MAX_N_QP
from ._accel import serves_n_qp as _serves_n_qp


def _upow(u, p):
    """``u ** p`` for a Python int ``p``, the same bits on every CPU.

    numpy computes ``u ** 0`` / ``** 1`` / ``** 2`` without its ``power``
    loop (its scalar fast paths), and those stay as written. From 3 up it
    calls ``power``, which takes a vectorised AVX-512 route on an AVX-512
    CPU that rounds differently from libm's ``pow`` (momwire#1517);
    ``np.float_power`` is libm's everywhere, which is what ``power`` gives
    on every AVX2 machine.
    """
    return u**p if p < 3 else np.float_power(u, p)


_HAVE_BSPLINE_ACCEL = _acc is not None and hasattr(_acc, "seg_seg_full_moments_bspline")
_HAVE_BSPLINE_STATIC_ACCEL = _acc is not None and hasattr(
    _acc, "seg_seg_static_moments_bspline_uniform"
)
_HAVE_BSPLINE_REG_SWEPT_ACCEL = _acc is not None and hasattr(
    _acc, "seg_seg_reg_moments_bspline_swept"
)
_HAVE_BSPLINE_OFFEDGE_SWEPT_ACCEL = _acc is not None and hasattr(
    _acc, "seg_seg_full_moments_bspline_swept"
)
# momwire#1441 step 0a: the windowed same-edge correction's three elementwise
# numpy steps (the Toeplitz gather, the regular part's distance table, the
# `(A_st + A_reg) - J` combine), in parallel C++. At 8 threads they were most
# of the half of a bs2 free-space solve that ran on one thread. Each is numpy's
# own arithmetic in numpy's order, so it is bit-identical at any thread count.
# `_SAME_EDGE_GLUE_ACCEL = False` takes the numpy spellings, the reference the
# C++ is gated against (tests/test_same_edge_glue_1441.py); tests flip it,
# nothing else should.
_SAME_EDGE_GLUE_ACCEL = True
_HAVE_SAME_EDGE_GLUE_ACCEL = _acc is not None and all(
    hasattr(_acc, f)
    for f in ("toeplitz_gather_rows", "reg_distance_table", "same_edge_corr_combine")
)
# The extended-kernel twins of the two SAME-EDGE kernels (momwire#270 unit 1).
# Separate capability flags, following the module's existing one-flag-per-
# symbol pattern: an extension built before #270 lacks these symbols and the
# EK path then falls back to numpy rather than failing to import.
_HAVE_BSPLINE_STATIC_EK_ACCEL = _acc is not None and hasattr(
    _acc, "seg_seg_static_moments_bspline_uniform_ek"
)
_HAVE_BSPLINE_REG_SWEPT_EK_ACCEL = _acc is not None and hasattr(
    _acc, "seg_seg_reg_moments_bspline_swept_ek"
)
# The extended-kernel twins of the two OFF-EDGE kernels (momwire#270 unit 2).
_HAVE_BSPLINE_OFFEDGE_EK_ACCEL = _acc is not None and hasattr(
    _acc, "seg_seg_full_moments_bspline_ek"
)
_HAVE_BSPLINE_OFFEDGE_SWEPT_EK_ACCEL = _acc is not None and hasattr(
    _acc, "seg_seg_full_moments_bspline_swept_ek"
)
# momwire#1362: the EK off-edge kernel on the pair-order ladder. Absent it, an
# EK block with a ladder takes the numpy twin, as a reduced one does.
_HAVE_BSPLINE_OFFEDGE_EK_TIERED_ACCEL = _acc is not None and hasattr(
    _acc, "seg_seg_full_moments_bspline_ek_tiered"
)
# momwire#1362: the swept EK twin on the same ladder. Absent it, a laddered
# EK sweep stacks the single-k EK fill per k, which serves the ladder.
_HAVE_BSPLINE_OFFEDGE_SWEPT_EK_TIERED_ACCEL = _acc is not None and hasattr(
    _acc, "seg_seg_full_moments_bspline_swept_ek_tiered"
)

# Currently the C++ accelerator has explicit instantiations for D in {1, 2}.
# Extend by adding `seg_seg_full_moments_bspline_kernel<3>(...)` and a switch
# case in src/momwire/_accelerators.cpp.
_HAVE_BSPLINE_OFFEDGE_CPLX_ACCEL = _acc is not None and hasattr(
    _acc, "seg_seg_full_moments_bspline_cplx"
)
# momwire#906: the distance-adaptive (ladder) twins of the plain off-edge
# kernel, real and complex k. Absent both, a ladder is still honoured — by the
# numpy twin, which is the reference the C++ gate compares against.
_HAVE_BSPLINE_OFFEDGE_TIERED_ACCEL = _acc is not None and hasattr(
    _acc, "seg_seg_full_moments_bspline_tiered"
)
_HAVE_BSPLINE_OFFEDGE_CPLX_TIERED_ACCEL = _acc is not None and hasattr(
    _acc, "seg_seg_full_moments_bspline_cplx_tiered"
)
# momwire#1752 L4: the same-edge smooth-kernel moments at a complex k. Read
# at call time, so a test can take the numpy reference by setting it False.
_HAVE_BSPLINE_REG_CPLX_ACCEL = _acc is not None and hasattr(
    _acc, "seg_seg_reg_moments_bspline_cplx"
)
# READ FROM THE BINARY, not restated here (momwire#999 step 3). The extension
# module exports the degree its dispatch actually covers, so this cannot drift
# from the kernels the way it did between #883 and #999: #883 raised the
# generated tables to 3, this constant stayed at 2, and the whole degree-3 half
# of the C++ families sat in the shipped .so with nothing able to call it.
#
# The default is 2 rather than 3 on purpose. An .so built before #999 does not
# export the attribute AND genuinely stops at 2, so the fallback has to be the
# old ceiling; defaulting to `MAX_D_SUPPORTED` would route degree 3 into a
# dispatch that throws.
_BSPLINE_ACCEL_MAX_D = getattr(_acc, "BSPLINE_MOMENT_MAX_D", 2) if _acc else 0

# What the generated tables actually cover, read from the generated file rather
# than restated (momwire#883): re-running the deriver with a larger MAX_D is
# then the whole of extending the basis axis.
MAX_D_SUPPORTED = _BSPLINE_MOMENTS_MAX_D


# ----------------------------------------------------------------------
# THE IN-MEDIUM KERNEL: complex k (momwire#553 unit 1)
# ----------------------------------------------------------------------
#
# A segment pair buried in a lossy medium sees the same thin-wire kernel,
# analytically continued to the medium's complex wavenumber
# k_m = k₀·√ε̃, ε̃ = ε_r − jσ/(ωε₀). King & Smith (1981) eqs. (3.1)/(3.5)
# state this outright for the tubular kernel: the functional form is
# unchanged at complex k — no new terms appear — and their k = β − jα with
# e^{+jωt} is momwire's convention already, so k_m enters where k stood.
# What continues with it:
#
#   * the static extraction. King & Smith §7.4 (eqs. 4.1–4.5) puts the
#     kernel's whole coincidence singularity in its REAL part, ~1/R, and
#     that part is k-INDEPENDENT — so `_seg_seg_static_moments` and
#     `D_ek_moment` are k-free closed forms that stay valid verbatim, and
#     the complex-k content lives entirely in the smooth remainder's
#     series 1/R − jk − k²R/2 + jk³R²/6 + … with complex coefficients.
#     `_seg_seg_static_moments` therefore takes no k and needs no widening.
#   * the small-argument expansions. There are none written out here: the
#     remainder is evaluated as the single complex exponential, so the only
#     "expansion" is IEEE's own `exp`.
#   * the extended kernel. `_ek_factor`/`_ek_reg_extra`/`_ek_reg_kernel`
#     are already written in terms of `kr = k·R` and `1j`, so they continue
#     without a character changing (gated, not assumed).
#
# The named TRAP is King & Smith (3.20b,c): a lossy-medium kernel split
# into e^{−αR}cos(βR)/R and e^{−αR}sin(βR)/R. Any code path carrying
# cos(kR)/sin(kR) with a REAL k does NOT generalize by substituting |k|.
# momwire's B-spline fill carries no such split (audited at #553 U1: zero
# occurrences of a trig-of-kR spelling in `_bspline_kernels`,
# `_bspline_static_moments`, `_bspline_ek_moments`), which is exactly why
# the continuation is a dispatch change rather than a rewrite.
#
# DISPATCH RULE — `np.iscomplexobj(k)`, and nothing else.
# One predicate for scalars and for swept k arrays alike (a Python
# `complex`, a `np.complex128`, and a complex-dtype array all answer True;
# a Python float, a `np.float64` and a float64 array all answer False), so
# there is no second spelling to drift. A complex k routes to the numpy
# twins, bypassing every `_HAVE_*` accelerator flag: the C++ kernels take
# `double k` and would truncate. Real k is untouched — same branch, same
# arithmetic, same bytes. A complex k whose imaginary part happens to be
# zero takes the complex (numpy) path by dtype, not by value; it agrees
# with the real path to rounding, and pinning bytes across dtypes is not
# something this module promises anywhere.
#
# CONVENTION — asserted, never repaired. With e^{+jωt}, Im k ≤ 0 is what
# makes e^{−jkR} decay; the opposite branch of the square root gives a
# kernel that grows with distance. `_complex_k` raises rather than
# conjugating, because the branch choice belongs where k_m is DERIVED from
# ε̃ (the precedent is `_sommerfeld._d12`, which conjugates k1 at the point
# of derivation). A conjugation here would silently rescue a caller that
# built the wrong k and leave every other quantity on the wrong branch.
#
# QUADRATURE — `n_qp` does NOT escalate in the medium, and that is a
# measurement (#553 U1 gate G-U1-7), not a hope. The GL rule's difficulty is
# set by |k|·h, and at EQUAL |k|·h the in-medium remainder costs what the
# free-space one costs: n_qp=4 relative error over |k|h ∈ [0.05, 5],
# reduced kernel at Δ/a = 24, is 1.6e-04 → 2.3e-02 at real k₀ and
# 1.6e-04 → 2.7e-02 at the worst SPEC k_m (soil B / 7 MHz, |k_m|/k₀ = 8.92)
# — a spread of ≤1.15×, in both directions. The EK remainder is two to three
# decades below that throughout (worst 3.4e-04 at |k|h = 5), so it never
# sets the rule. What DOES change in the medium is h: a deck meshed against
# the free-space wavelength runs at |k_m|h = |n|·|k₀|h — 8.9× the panel
# phase at soil B / 7 MHz, i.e. ~0.70 rad on a 20-per-quarter-λ₀ mesh,
# where n_qp=4 reads 2.5e-03 instead of 2.5e-04. That is the under-meshing
# U4 fixes by judging segment length against λ_m; it is a MESHING defect,
# not a quadrature-order one, and escalating n_qp here would paper over it.
# (It also could not live here: `n_qp` sizes the k-INDEPENDENT geometry
# `_seg_seg_reg_geometry` builds, which by design never sees k.)
_IM_K_CONVENTION = "e^{+jwt} requires Im k <= 0 so that e^{-jkR} decays"


def _complex_k(k):
    """The complex-k dispatch predicate, plus the convention guard.

    Returns True when `k` (scalar or array) is complex-typed, in which case
    the caller must take the numpy path. Raises when any component has
    Im k > 0 — the growing-exponential branch, which no kernel here will
    evaluate.
    """
    if not np.iscomplexobj(k):
        return False
    if np.any(np.asarray(k).imag > 0.0):
        raise ValueError(
            f"complex k with Im k > 0: {_IM_K_CONVENTION}. Take the other "
            "branch of k_m = k0*sqrt(eps_tilde) where k_m is derived (the "
            "precedent is _sommerfeld._d12's conjugation of k1); this "
            "kernel will not conjugate for you."
        )
    return True


def _refuse_complex_k(k, what):
    """Named refusal for the fill paths momwire#553 unit 1 does NOT widen.

    Unit 1 continues the B-spline moment kernels' numpy twins to complex k
    and nothing else. Every other assembler that could be handed a `k`
    refuses by name here rather than truncating it to its real part, which
    is what `float(k)` / `dtype=float` would have done.
    """
    if np.iscomplexobj(k):
        raise ValueError(
            f"{what} does not serve complex k (an in-medium wavenumber "
            "k_m = k0*sqrt(eps_tilde)): momwire#553 unit 1 widens only the "
            "B-spline moment kernels' numpy path."
        )


def _k_array_asarray(k_array):
    """`np.asarray` for a swept-k vector that cannot silently truncate.

    `np.asarray(k_array, dtype=float)` on a complex array does not raise —
    numpy drops the imaginary part with a ComplexWarning that is a warning,
    not an error, and warnings are filtered. That is the silent-truncation
    class momwire#553 unit 1 kills: complex in, complex out (the numpy
    swept twins serve it); real in, float64 out exactly as before.
    """
    if np.iscomplexobj(k_array):
        return np.asarray(k_array, dtype=np.complex128)
    return np.asarray(k_array, dtype=np.float64)


def _k_scalar(k):
    """One element of a swept-k vector, as the scalar the single-k entry
    points take. `float` for a real k — the pre-#553 spelling and the same
    value — `complex` for an in-medium one, where `float` would raise."""
    if np.iscomplexobj(k):
        return complex(k)
    return float(k)


def _normalize_row_radius(a, n_rows):
    """Normalize the off-edge kernel's `a` argument: scalar, or a per-
    OBSERVER-row (N_i,) array (per-wire radius, stevenmburns/momwire#147).

    Returns a float when the radius is uniform (including a uniform array —
    keeps the scalar code paths bit-identical and C++-servable), else the
    validated (N_i,) float64 array.
    """
    a_arr = np.asarray(a, dtype=np.float64)
    if a_arr.ndim == 0:
        return float(a_arr)
    if a_arr.shape != (n_rows,):
        raise ValueError(
            f"a: expected a scalar or a per-observer-row length-{n_rows} "
            f"array, got shape {a_arr.shape}"
        )
    if np.all(a_arr == a_arr[0]):
        return float(a_arr[0])
    return a_arr


# The extended-kernel spec threaded through every kernel entry point.
#
#   a        EK regularization radius (Eq 89's ρ), or None to use the kernel
#            call's own `a` — the observer row's radius in bs2/SG, the
#            source column's in razor. None is the normal spelling; an
#            explicit value is an override for callers that regularize with
#            something else.
#   group_i  per-observer-segment axis-group labels, or None meaning "every
#            row of this block is eligible" (the same-edge case: one edge is
#            one straight run of one wire at one radius, so its segments are
#            coaxial and equal-radius by construction).
#   group_j  per-source-segment labels, same convention.
#
# A pair is extended iff `group_i[i] == group_j[j]`, which is symmetric in
# (i, j) by construction — the Galerkin symmetry gate stays live as an error
# detector rather than being burnt by the gating rule (momwire#249 §4.1).
# Since momwire#1368 the factor takes two radii (`_ek_factor`): `b_i` / `b_j`
# are the per-observer / per-source-segment SOURCE-TUBE radii b of NEC Eq 89
# where a solver needs them, None meaning "b = the kernel's own radius `a`"
# (the equal-radius factor). bs2 and SG regularise R by the observer's radius
# and carry b per source (`b_j`); razor regularises R by the source's radius
# and takes the transposed spelling, b per observer (`b_i`).
_EK = namedtuple("_EK", "a group_i group_j b_i b_j", defaults=(None, None))


def _ek_radius(ek, a):
    """The radius entering the EK factor for a kernel call regularized by `a`."""
    return a if ek.a is None else ek.a


def _ek_factor(R, a, k, b=None):
    """NEC Eq 89's `1 + T1·C2 − T2·C1` in its two-radius form (momwire#1368).

    The observer sits on its OWN wire's surface, so NEC's ρ_eval is the
    observer's radius `a` — the same radius that regularises R — and the
    source tube has its own radius `b` (default `a`):

        T1 = b²a²/(4R⁴),   T2 = b²/(2R²).

    At b = a this is the equal-radius factor every pair took before #1368,
    term for term and to the bit (`b·b` is `a·a`). Exactly 1.0 at a = b = 0,
    in IEEE and not merely in the limit.
    """
    # Multi-step spelling throughout (momwire#205): a one-expression complex
    # product with a dead operand changes rounding above numpy's
    # temporary-elision threshold, making the fill depend on block size.
    r2 = R * R
    r4 = r2 * r2
    kr = k * R
    kr2 = kr * kr
    a2 = a * a
    b2 = a2 if b is None else b * b
    a4 = b2 * a2
    c1 = 1.0 + 1j * kr
    c2 = 3.0 * c1 - kr2
    t1 = 0.25 * a4 / r4
    t2 = 0.5 * b2 / r2
    fac = t1 * c2
    fac = fac - t2 * c1
    fac = fac + 1.0
    return fac


def _ek_factor_floored(R, a, k, b=None):
    """`_ek_factor` with its R no closer than the source tube's surface,
    R_f = max(R, b) (momwire#1368), for the Galerkin fills whose quadrature
    can put an observer inside the tube — only at a radius-step junction,
    the thin wire's nodes within b of the fat wire. There Eq 89's b²/R²
    exceeds 1 and the expansion it is no longer holds: bs2 on the raw factor
    diverged under refinement at 5:1 (+0.24+0.12j → −0.20−1.16j Ω of EK
    response at 20:1, Δ/a 18 → 3.6, where NEC-5 reads +0.26+0.19j). With the
    floor it is bounded and monotone and tracks NEC-5's step response. It
    never bites where b ≤ a (R ≥ a always), so an equal-radius pair takes
    `_ek_factor` itself, to the bit."""
    if b is None:
        return _ek_factor(R, a, k)
    return _ek_factor(np.maximum(R, b), a, k, b)


def _ek_reg_extra(R, a, k, b=None):
    """`fac − fac_static` = T1·(C2 − 3) − T2·(C1 − 1), written out.

    The k → 0 limit of `_ek_factor` is `fac_static = 1 − a²/(2R²) +
    3a⁴/(4R⁴)`, whose moments the generated `D_ek_moment` family carries in
    closed form. What is left for the Gauss–Legendre remainder is this
    difference — spelled as the two surviving terms rather than as a
    subtraction of near-equal factors, so it is exactly `0.0` at a = 0 and
    the remainder collapses term by term onto the reduced kernel's. `b` is
    the source tube's radius, as in `_ek_factor`.
    """
    r2 = R * R
    r4 = r2 * r2
    kr = k * R
    kr2 = kr * kr
    a2 = a * a
    b2 = a2 if b is None else b * b
    a4 = b2 * a2
    t1 = 0.25 * a4 / r4
    t2 = 0.5 * b2 / r2
    # C2 - 3 = 3jkR - (kR)²  and  C1 - 1 = jkR.
    extra = t1 * (3j * kr - kr2)
    extra = extra - t2 * (1j * kr)
    return extra


def _ek_axis_groups(seg_l, seg_r, tangents, seg_a, tol=1e-6):
    """Per-segment extended-kernel eligibility labels: since momwire#1368,
    ONE label for every segment, so every pair is extended.

    A pair is extended iff its two labels match (`_ek_pair_mask`, and the
    same test inside every C++ EK kernel), so a single label is the rule
    "extend every pair, whatever its geometry and radii". The radii enter
    the factor itself instead, in NEC Eq 89's two-radius form
    (`_ek_factor(R, a, k, b)`: ρ = the observer's radius, b = the source
    tube's), which is the equal-radius factor at equal radii.

    Why (Steve's decisions on momwire#1368, measurements on #1367/#1368):
    the rule this replaced — coaxial AND equal radius — switched kernel at
    the first non-zero bend angle and at the first radius ratio above 1, so
    Z jumped there (bs2 +0.12+0.23j Ω at a 0.05° bend on a 50 mm wire; razor
    +0.08+0.17j Ω at a 1.0001:1 step), where licensed NEC-4.2 and NEC-5 move
    by print resolution. Extending every pair is continuous in geometry, and
    on razor2p — NEC-5's formulation twin — it reproduces NEC-5's bend
    response (≤ 0.013 Ω at 90°) and, with the two-radius factor, its
    radius-step response (≤ 0.016 Ω at every ratio to 20:1, angle and mesh
    measured). The coaxial factor of R applied to a non-coaxial pair is
    itself an approximation, within 0.06 Ω of NEC-5 at 45° and Δ/a = 3.6.

    The labels stay an argument of every kernel, and `>= 0` stays their
    convention, so a future "never extend" marker needs no kernel change.
    `seg_l`, `seg_r`, `tangents`, `seg_a` and `tol` are accepted for the
    callers' sake and no longer read. Returns an (N,) int64 array of zeros.
    """
    del seg_r, tangents, seg_a, tol
    return np.zeros(np.asarray(seg_l).shape[0], dtype=np.int64)


def _ek_axis_groups_coaxial(seg_l, seg_r, tangents, seg_a, tol=1e-6):
    """Per-segment coaxial-and-equal-radius eligibility labels: the rule every
    solver used before momwire#1368, kept for `SinusoidalGalerkinSolver`'s
    DIRECT fill alone (its end-bracket correction, momwire#299, is built on
    it, and that fill is not symmetric under the continuous rule — see
    `SinusoidalGalerkinSolver._ek_axis_labels`). Everything else extends
    every pair (`_ek_axis_groups`).

    Two segments share a label iff they lie on the SAME LINE and have the
    same radius, using NEC's own thresholds:

      * `|t_i · t_j| ≥ 1 − tol` — nec2-1.2.1.2.f:2040-2041, including the
        ABS() there, so an antiparallel collinear pair still counts;
      * `|a_i/a_j − 1| ≤ tol` — f.2042-2043;
      * perpendicular offset between the two axes `≤ tol·a` — momwire's own
        addition. NEC never needs it because its collinearity test is
        applied only to segments already known to share an endpoint; a
        Galerkin fill asks the question of arbitrary pairs, where parallel
        is not the same as coaxial.

    NEC's per-END gating (`SinusoidalSolver._ek_gating`, IND1/IND2) is
    deliberately NOT reused. It reads per-segment neighbour tables the
    B-spline geometry never builds, per-end brackets do not exist in a
    quadrature fill, and a per-source-segment decision would make
    `G(i, j) ≠ G(j, i)` and burn the Galerkin symmetry gate. Against NEC's
    codes this rule:

      IND = 1 (free end)                agrees — coaxial observers extend
      IND = 0 (collinear junction)      agrees — same line, same radius
      IND = 0 (perpendicular ground)    agrees via the image: the mirrored
                                        source of a vertical monopole is
                                        coaxial with, and of equal radius
                                        to, the real wire
      IND = 2 (bend, radius step,       agrees where both ends are reduced;
               K ≥ 3 junction)          strictly MORE conservative on the
                                        cross-arm pairs NEC still extends
                                        (≤ 0.27 % of Z at Δ/a = 2, MEASURED
                                        — momwire#272)

    #249 §4.3 estimated that last cost at "~1 % at Δ/a = 2, and O(h) in the
    refinement limit". momwire#272 measured it by forcing this function to a
    single label — which extends EVERY pair, strictly more than NEC's per-end
    gating does — and diffing against the shipped rule, so the reading is an
    upper bound with no cross-solver noise in it (the straight-wire control
    reads 0.00000 %, by construction: nothing is declined there). Both halves
    of the estimate came back changed:

      the size    ≤ 0.27 % (bent) / 0.21 % (K=3) at Δ/a = 2, four times inside
                  the 1 % the estimate named, and falling to 0.004 % by Δ/a = 25
      the order   O(a), NOT O(h). Refining six-fold at FIXED radius — the only
                  sweep in which h moves and a/λ does not — moves the bound by
                  a few percent of itself, while the radius sweep moves it
                  60-fold. The cost is set by how fat the wire is, not by how
                  finely it is meshed, and it cannot be refined away.

    The practical reading is unchanged, and better: the rule is vindicated at
    any radius a thin-wire code is valid for. Only the variable was wrong.

    seg_l, seg_r: (N, 3) segment endpoints. tangents: (N, 3) unit tangents.
    seg_a: (N,) per-segment radii. Returns an (N,) int64 label array; every
    label is ≥ 0 (a segment is always coaxial with itself), the ≥ 0
    convention leaving room for a future "never extend" marker.

    Labels are first-match: segment i takes the first representative (in
    order of creation) it matches, else becomes the next one. Computed one
    representative at a time: the lowest open segment opens the next group
    (no earlier representative matched it), and is tested against every
    open segment at once, each element by the same arithmetic as testing
    that segment against it, so the labels are the one-segment-at-a-time
    rule's to the bit. Cost is G vectorised passes over the open segments,
    G the number of groups: 1 on a straight wire, small on most decks, N on
    a curved wire (momwire#2508: the bend pair test's labels were a Python
    pass per segment).
    """
    seg_l = np.asarray(seg_l, dtype=np.float64)
    seg_r = np.asarray(seg_r, dtype=np.float64)
    tangents = np.asarray(tangents, dtype=np.float64)
    seg_a = np.asarray(seg_a, dtype=np.float64)
    n = seg_l.shape[0]
    centers = 0.5 * (seg_l + seg_r)

    labels = np.full(n, -1, dtype=np.int64)
    open_ = np.arange(n)
    group = 0
    while open_.size:
        r, rest = open_[0], open_[1:]
        labels[r] = group
        # `dot3`, not `@` (numpy's BLAS FMA chain): one fixed order a C++
        # replay of the exact-kernel plan matches (momwire#1479).
        collinear = np.abs(dot3(tangents[r][None, :], tangents[rest])) >= 1.0 - tol
        same_a = np.abs(seg_a[rest] / seg_a[r] - 1.0) <= tol
        # Perpendicular component of the center-to-center offset,
        # resolved in each open segment's own axis frame.
        dvec = centers[rest] - centers[r][None, :]
        axial = dot3(dvec, tangents[rest])
        perp = dvec - axial[:, None] * tangents[rest]
        coaxial = norm3(perp) <= tol * seg_a[r]
        hit = collinear & same_a & coaxial
        labels[rest[hit]] = group
        open_ = rest[~hit]
        group += 1
    return labels


def _ek_coaxial_line_labels(seg_l, seg_r, tangents, seg_a, tol=1e-6):
    """Per-segment coaxial LINE labels, at any radius: the first pass of the
    exact-kernel correction's labels (`_ek_coaxial_group_labels` refines it
    by radius), momwire#2565.

    `_ek_axis_groups_coaxial`'s first-match rule with the radius test
    dropped and the perpendicular tolerance taken per pair against the
    LARGER of the two radii, tol·max(a_r, a_i): a thin pair is held to its
    own radius, a pair across a step to the fat side's, whatever else the
    deck holds. On a deck of one radius it is `_ek_axis_groups_coaxial`, in
    the same arithmetic, to the bit.

    The reference radius is the pair's and not the deck's. The rule this
    replaces took tol·max(a) over the whole deck, so a fat wire anywhere
    loosened every line while the one-radius groups stayed at tol·a: a
    straight thin wire written as rounded pieces a few nm off one line came
    out one line and several groups, and its equal-radius pairs reached the
    two-radius kernel, whose graded chunks start at |a1 - a2| = 0
    (momwire#2565).

    The C++ twin is `razor::coaxial_labels` (`_razor_exact_core.cpp`), the
    same passes in the same `dot3` order.
    """
    seg_l = np.asarray(seg_l, dtype=np.float64)
    seg_r = np.asarray(seg_r, dtype=np.float64)
    tangents = np.asarray(tangents, dtype=np.float64)
    seg_a = np.asarray(seg_a, dtype=np.float64)
    n = seg_l.shape[0]
    centers = 0.5 * (seg_l + seg_r)

    line = np.full(n, -1, dtype=np.int64)
    open_ = np.arange(n)
    group = 0
    while open_.size:
        r, rest = open_[0], open_[1:]
        line[r] = group
        collinear = np.abs(dot3(tangents[r][None, :], tangents[rest])) >= 1.0 - tol
        dvec = centers[rest] - centers[r][None, :]
        axial = dot3(dvec, tangents[rest])
        perp = dvec - axial[:, None] * tangents[rest]
        coaxial = norm3(perp) <= tol * np.maximum(seg_a[rest], seg_a[r])
        hit = collinear & coaxial
        line[rest[hit]] = group
        open_ = rest[~hit]
        group += 1
    return line


def _ek_coaxial_group_labels(line, seg_a, tol=1e-6):
    """Per-segment one-radius group labels: `line` (`_ek_coaxial_line_labels`)
    split by radius, first match first, `|a_i/a_r - 1| <= tol` as
    `_ek_axis_groups_coaxial`'s radius test. Groups are numbered by their
    lowest segment, as that function's are.

    A group never straddles two lines, and two segments of one line with the
    same radius are always in one group (each tests the same representatives
    in the same order), so a line's cross-radius pairs never pair equal
    radii. That is the two-radius kernel's precondition (a1 != a2), held by
    construction (momwire#2565)."""
    line = np.asarray(line, dtype=np.int64)
    seg_a = np.asarray(seg_a, dtype=np.float64)
    labels = np.full(line.shape[0], -1, dtype=np.int64)
    open_ = np.arange(line.shape[0])
    group = 0
    while open_.size:
        r, rest = open_[0], open_[1:]
        labels[r] = group
        hit = (line[rest] == line[r]) & (np.abs(seg_a[rest] / seg_a[r] - 1.0) <= tol)
        labels[rest[hit]] = group
        open_ = rest[~hit]
        group += 1
    return labels


def _ek_pair_mask(ek, n_i, n_j):
    """The (N_i, N_j) boolean "extend this pair" mask of an `_EK` spec."""
    if ek.group_i is None or ek.group_j is None:
        return np.ones((n_i, n_j), dtype=bool)
    gi = np.asarray(ek.group_i)
    gj = np.asarray(ek.group_j)
    return (gi[:, None] == gj[None, :]) & (gi[:, None] >= 0)


@lru_cache(maxsize=8)
def _static_toeplitz_table(h, a, N, max_d, a_ek):
    """The (NM, NM, 2N-1) closed-form table, memoised across observer windows.

    Windowing the same-edge static block (momwire#968) calls this once per
    window, and the TABLE is the work: without the cache a 9-window edge
    rebuilt 9 x (max_d+1)^2 x (2N-1) sympy-derived closed forms and ran 3.7x
    slower across the edge than the single square call. With it, 1.7x — the
    remainder being the per-window gather, which is a copy.

    Keyed on the scalars it is a pure function of; `maxsize=8` because a solve
    touches one edge geometry at a time and a stale entry costs 576 kB at
    N = 4001. `a_ek` is None on the reduced kernel.
    """
    if a_ek is None:
        return _acc.seg_seg_static_moments_bspline_uniform_table(
            float(h), float(a), int(N), int(max_d)
        )
    return _acc.seg_seg_static_moments_bspline_uniform_ek_table(
        float(h), float(a), int(N), int(max_d), float(a_ek)
    )


def _toeplitz_gather(table, N, r0, r1):
    """Rows [r0, r1) of the (NM, NM, N, N) gather of a (NM, NM, 2N-1) table.

    `v[p, q, i, j] = table[p, q, j - i + (N - 1)]`, which is a COPY and not a
    computation — so a window is the square answer's sub-block bit for bit,
    and the whole cost of the windowed static path is this indexing rather
    than a rebuilt table (momwire#968).
    """
    if _SAME_EDGE_GLUE_ACCEL and _HAVE_SAME_EDGE_GLUE_ACCEL:
        return _acc.toeplitz_gather_rows(table, int(N), int(r0), int(r1))
    idx = np.arange(N)[None, :] - np.arange(r0, r1)[:, None] + (N - 1)
    return np.ascontiguousarray(table[:, :, idx])


def _cancel_ptr(cancel):
    """The raw flag address the C++ kernels poll, or 0 for "no cancellation".

    Mirrors `_Cancelable._cancel_flag`; taken as an argument here because these
    are module functions rather than solver methods.
    """
    return cancel.ptr if cancel is not None else 0


def _static_is_toeplitz(seg_endpoints):
    """Whether `_seg_seg_static_moments` serves this edge from its Toeplitz
    table (a uniform edge), so that its (i, j) entry depends on j - i alone:
    the test that method branches on, shared with the exact-kernel base
    dedup (momwire#1421), which folds the table into its diagonals."""
    h_seg = np.diff(np.asarray(seg_endpoints, dtype=np.float64))
    return h_seg.size >= 1 and bool(
        np.allclose(h_seg, h_seg[0], rtol=1e-12, atol=1e-15)
    )


def _seg_seg_static_moments(
    seg_endpoints, a, max_d, *, ek=None, rows=None, cancel=None
):
    """Closed-form same-edge static-kernel moment integrals.

    seg_endpoints: (N+1,) array of arc lengths along a single straight edge.
    `cancel`: an optional `CancelToken`. The O(N^2) gather inside the C++
    entry is the window a knob change waits out -- 85% of the call at N=801,
    96% at N=3201, and the whole call grows quadratically (107 ms at N=3201,
    420 ms at N=6401), so it polls. The numpy branches below poll too, per
    house policy: a fallback that cannot be cancelled is a fallback that
    hangs the app on the geometries the accelerator declines.
    Returns J_static of shape (max_d+1, max_d+1, N, N), with the 1/(4π)
    prefactor folded in.

    Fast path: when the edge segments are uniform-h, J_pq[i, j] depends only
    on (j-i)·h (the integrand is translation-invariant in the arc-length
    direction along the straight edge), so the (N, N) matrix is Toeplitz —
    2N-1 unique values per moment instead of N². At N=21 this is ~10× faster
    than the dense evaluation; at N=81 it's ~40×.

    `ek`: an `_EK` spec turns on the extended kernel's static correction,
    `D_ek_moment`, added moment by moment. A same-edge block is eligible in
    its entirety (one edge is one straight run of one wire at one radius),
    so the spec's group labels are not consulted here. `D` is
    translation-invariant along the edge exactly as `J_static_moment` is, so
    the Toeplitz gather serves it unchanged — in numpy and, since #270, in the
    C++ twin `seg_seg_static_moments_bspline_uniform_ek`, which builds the same
    2N-1 table with `J + D` in each entry. NON-uniform edges take the dense
    numpy branch above under both kernels; there is no C++ path for them.
    """
    if max_d > MAX_D_SUPPORTED:
        raise NotImplementedError(
            f"max_d={max_d}: only {MAX_D_SUPPORTED} pre-derived. Run "
            "scripts/derive_bspline_static_moments.py with a larger MAX_D."
        )
    sl = np.ascontiguousarray(seg_endpoints[:-1], dtype=np.float64)
    sr = np.ascontiguousarray(seg_endpoints[1:], dtype=np.float64)
    N = len(sl)
    h_seg = sr - sl
    n_d = max_d + 1
    inv4pi = 1.0 / (4 * np.pi)

    r0, r1 = (0, N) if rows is None else rows.indices(N)[:2]
    n_row = max(0, r1 - r0)

    uniform = _static_is_toeplitz(seg_endpoints)
    if not uniform:
        alpha = sl[r0:r1, None]
        beta = sr[r0:r1, None]
        A = sl[None, :]
        B = sr[None, :]
        out = np.empty((n_d, n_d, n_row, N), dtype=np.float64)
        for p in range(n_d):
            for q in range(n_d):
                if cancel is not None:
                    cancel.raise_if_cancelled()
                vals = J_static_moment(p, q, alpha, beta, A, B, a)
                if ek is not None:
                    vals = vals + D_ek_moment(
                        p, q, alpha, beta, A, B, _ek_radius(ek, a)
                    )
                out[p, q] = vals * inv4pi
        return out

    # Uniform-h fast paths
    h = float(h_seg[0])
    if _HAVE_BSPLINE_STATIC_ACCEL and max_d <= _BSPLINE_ACCEL_MAX_D and ek is None:
        # C++ inlined sympy-derived closed forms. Measured against the numpy
        # twin on a uniform edge at max_d=2, after momwire#1006 hoisted the far
        # series' delta-independent coefficients out of the offset loop:
        #
        #     N=81   0.93 ms vs 65.8 ms   71x
        #     N=401  4.53 ms vs 117.4 ms  26x
        #     N=801  13.9 ms vs 214.7 ms  15x
        #
        # The ratio FALLS with N because numpy's cost is dominated by a fixed
        # per-op dispatch charge over very large expressions, which amortises,
        # while the C++ table build is O(N). It no longer crosses: before
        # #1006 this branch was a PESSIMISATION above N ~ 400 (0.73x at 801)
        # and nothing measured which side of that line an edge was on.
        #
        # The comment here used to read "~50x faster than numpy" with no N
        # attached, which was true at small N, false at large N, and gave no
        # way to tell the difference.
        if rows is None:
            return _acc.seg_seg_static_moments_bspline_uniform(
                float(h), float(a), int(N), int(max_d), _cancel_ptr(cancel)
            )
        return _toeplitz_gather(
            _static_toeplitz_table(float(h), float(a), int(N), int(max_d), None),
            N,
            r0,
            r1,
        )
    if (
        ek is not None
        and _HAVE_BSPLINE_STATIC_EK_ACCEL
        and max_d <= _BSPLINE_ACCEL_MAX_D
    ):
        # The EK twin (momwire#270): same Toeplitz table, each entry J + D.
        # Only the UNIFORM edge reaches here — a non-uniform edge returned
        # above on the numpy dense path, which the C++ kernel does not serve
        # for either kernel flavour.
        if rows is None:
            return _acc.seg_seg_static_moments_bspline_uniform_ek(
                float(h),
                float(a),
                int(N),
                int(max_d),
                float(_ek_radius(ek, a)),
                _cancel_ptr(cancel),
            )
        return _toeplitz_gather(
            _static_toeplitz_table(
                float(h), float(a), int(N), int(max_d), float(_ek_radius(ek, a))
            ),
            N,
            r0,
            r1,
        )

    # numpy Toeplitz fallback: J_pq[i, j] = vals_pq[j - i + (N - 1)]
    delta = np.arange(-(N - 1), N, dtype=np.float64)
    alpha = np.zeros_like(delta)
    beta = np.full_like(delta, h)
    A = delta * h
    B = (delta + 1.0) * h
    j_minus_i = np.arange(N)[None, :] - np.arange(r0, r1)[:, None]
    gather_idx = j_minus_i + (N - 1)
    out = np.empty((n_d, n_d, n_row, N), dtype=np.float64)
    for p in range(n_d):
        for q in range(n_d):
            vals = J_static_moment(p, q, alpha, beta, A, B, a)
            if ek is not None:
                vals = vals + D_ek_moment(p, q, alpha, beta, A, B, _ek_radius(ek, a))
            vals = vals * inv4pi
            out[p, q] = vals[gather_idx]
    return out


def _seg_seg_static_moments_window(seg_endpoints, a, max_d, rows, cols, *, ek=None):
    """`_seg_seg_static_moments(...)[:, :, rows, cols]` for observer rows
    `rows` and source columns `cols` (index arrays into one edge): on a
    uniform edge read straight off the Toeplitz table the windowed static
    path gathers from (a copy, the same doubles), else the windowed rows'
    columns. bs2's same-edge class values (momwire#2063 step 3)."""
    rows = np.asarray(rows, dtype=np.int64)
    cols = np.asarray(cols, dtype=np.int64)
    seg_endpoints = np.asarray(seg_endpoints, dtype=np.float64)
    N = len(seg_endpoints) - 1
    if max_d <= _BSPLINE_ACCEL_MAX_D and _static_is_toeplitz(seg_endpoints):
        a_ek = None if ek is None else float(_ek_radius(ek, a))
        if (ek is None and _HAVE_BSPLINE_STATIC_ACCEL) or (
            ek is not None and _HAVE_BSPLINE_STATIC_EK_ACCEL
        ):
            h = float(np.diff(seg_endpoints)[0])
            table = _static_toeplitz_table(h, float(a), int(N), int(max_d), a_ek)
            return np.ascontiguousarray(
                table[:, :, cols[None, :] - rows[:, None] + (N - 1)]
            )
    lo, hi = int(rows.min()), int(rows.max()) + 1
    block = _seg_seg_static_moments(seg_endpoints, a, max_d, ek=ek, rows=slice(lo, hi))
    return np.ascontiguousarray(block[:, :, (rows - lo)[:, None], cols[None, :]])


def _seg_seg_reg_geometry(
    seg_endpoints, a, max_d, n_qp, *, ek=None, rows=None, dense=False
):
    """k-independent precompute for `_seg_seg_reg_moments`.

    Everything in the smooth-kernel moment integral except the `exp(-jkR)`
    phase: the pair-distance table R and the weight-folded local-coordinate
    powers. Hoisting this out of a swept-k loop turns the per-k same-edge
    work into a single `exp(-jkR)` + einsum (see
    `_seg_seg_reg_moments_from_geometry`). Bounded memory — one edge's
    (N·n_qp, N·n_qp) R table at a time, same as the per-k path.

    A uniform edge of `_REG_TOEPLITZ_MIN_N` segments or more returns the
    Toeplitz form (momwire#1809): one row of offsets, no (N·n_qp)² table.
    `dense=True` asks for the table anyway, for a caller (or an oracle) that
    reads ``R`` and ``wu_pow`` itself.

    Returns a dict consumed by `_seg_seg_reg_moments_from_geometry`. The
    extended-kernel spec rides in that dict rather than in the per-k call
    signature: `a` is k-independent geometry, so the EK-aware remainder needs
    nothing per k that the reduced one does not (momwire#249 §5, the
    swept-path row).
    """
    if not dense and _REG_TOEPLITZ.get() and _static_is_toeplitz(seg_endpoints):
        N = len(seg_endpoints) - 1
        if N >= _REG_TOEPLITZ_MIN_N:
            # A window (`rows=`, momwire#968) is served from the same table as
            # the whole block, so the two stay equal bit for bit.
            return _seg_seg_reg_geometry_toeplitz(
                float(seg_endpoints[1] - seg_endpoints[0]),
                N,
                a,
                max_d,
                n_qp,
                ek=ek,
                rows=None if rows is None else rows.indices(N)[:2],
            )
    gl_xi, gl_w = leggauss(n_qp)
    t01 = 0.5 * (gl_xi + 1.0)
    w01 = 0.5 * gl_w

    sl = seg_endpoints[:-1]
    h_seg = seg_endpoints[1:] - sl
    N = len(sl)

    s_q = sl[:, None] + t01[None, :] * h_seg[:, None]  # (N, n_qp) global arc
    u_q = (t01[None, :] * h_seg[:, None]) * np.ones((N, 1))  # (N, n_qp) local
    w_q = (w01[None, :] * h_seg[:, None]) * np.ones((N, 1))

    s_flat = s_q.ravel()
    # `rows` (momwire#968) takes ONE OBSERVER WINDOW: R becomes
    # (n_row·n_qp, N·n_qp) and the dict carries a row-side `wu_row` beside the
    # column-side `wu_pow`. That is the whole rectangular contract — the
    # observer and source axes were always independent in the kernel.
    r0, r1 = (0, N) if rows is None else rows.indices(N)[:2]
    s_row = s_flat if rows is None else s_q[r0:r1].ravel()
    # IN PLACE (momwire#966). The readable spelling —
    #     diff = s_flat[:, None] - s_flat[None, :]
    #     R = np.sqrt(diff * diff + a * a)
    # — holds THREE (N·n_qp, N·n_qp) float64 arrays at once: `diff`, the
    # squared temporary, and the result. At one edge of 4,001 segments that
    # is 3 x 2,049 MB. Every step below is elementwise on an array nothing
    # else references, and `diff` is dead after the sqrt, so the whole
    # expression collapses onto one buffer. Bit-identical: the operations and
    # their order are unchanged, only their destination.
    if _SAME_EDGE_GLUE_ACCEL and _HAVE_SAME_EDGE_GLUE_ACCEL:
        # The same four steps per element, in parallel (momwire#1441).
        R = _acc.reg_distance_table(
            np.ascontiguousarray(s_row, dtype=np.float64),
            np.ascontiguousarray(s_flat, dtype=np.float64),
            a * a,
        )
    else:
        R = s_row[:, None] - s_flat[None, :]
        R *= R
        R += a * a
        np.sqrt(R, out=R)

    # u^p evaluated at every quadrature node, weight-folded
    # (max_d+1, N, n_qp)
    u_pow = np.stack([_upow(u_q, p) for p in range(max_d + 1)], axis=0)
    wu_pow = w_q[None, :, :] * u_pow

    geo = {"R": R, "wu_pow": wu_pow, "N": N, "n_qp": n_qp, "a": a, "ek": ek}
    if rows is not None:
        # `wu_pow` stays the COLUMN side so every existing reader keeps its
        # meaning; the row side is additive. `_seg_seg_reg_moments_from_geometry`
        # dispatches on the presence of `wu_row`, so a whole-edge dict takes the
        # square kernel exactly as before.
        geo["wu_row"] = np.ascontiguousarray(wu_pow[:, r0:r1, :])
        geo["n_row"] = max(0, r1 - r0)
    return geo


# momwire#1809 (offset reuse): on a uniform straight edge the smooth kernel
# (e^{-jkR} - 1)/(4πR) depends on the pair only through j - i, exactly as the
# static part does (`_static_is_toeplitz`), so the (N, N) block of every moment
# is Toeplitz: 2N - 1 distinct entries, not N². They are one row of a uniform
# edge of 2N - 1 segments, its centre segment against all of them, which is a
# one-row window of the ordinary geometry (`rows=`), so the same kernels serve
# it.
#
# Opt-in (momwire#1809): `BSplineSolver(pair_reuse=True)` sets this for its
# own fills (`offset_reuse_scope`; the keyword was `offset_reuse` before
# momwire#2063 step 4). Off, the dense table below is the fill as it always
# was, bit for bit -- the default path, and the standalone executable's
# without the switch.
_REG_TOEPLITZ = contextvars.ContextVar("momwire_reg_toeplitz", default=False)


@contextlib.contextmanager
def offset_reuse_scope(on):
    """Fill uniform edges' same-edge reg moments by offset inside the block."""
    token = _REG_TOEPLITZ.set(bool(on))
    try:
        yield
    finally:
        _REG_TOEPLITZ.reset(token)


# Below this many segments the dense table is cheaper (measured: 0.68x at 8,
# 1.65x at 16, 9x at 64, 16x at 128 on one reg block).
_REG_TOEPLITZ_MIN_N = 12
# Edges whose reg geometry took the Toeplitz form in this process: a gate's
# evidence that the route ran (an untaken route agrees trivially).
REG_TOEPLITZ_EDGES = 0


def _seg_seg_reg_geometry_toeplitz(h, N, a, max_d, n_qp, *, ek=None, rows=None):
    """The Toeplitz form of `_seg_seg_reg_geometry` for a uniform edge of N
    segments of length `h`: the geometry of one observer row (the centre of a
    2N - 1 segment edge, arc 0..h) against every offset -(N-1)..N-1. `rows`
    is an observer window ``(r0, r1)``, or None for the whole block."""
    offsets = np.arange(-(N - 1), N + 1, dtype=np.float64) * h
    row = _seg_seg_reg_geometry(
        offsets, a, max_d, n_qp, ek=ek, rows=slice(N - 1, N), dense=True
    )
    r0, r1 = (0, N) if rows is None else rows
    global REG_TOEPLITZ_EDGES
    REG_TOEPLITZ_EDGES += 1
    return {
        "toeplitz": True,
        "row": row,
        "N": N,
        "r0": r0,
        "r1": r1,
        "n_qp": n_qp,
        "a": a,
        "ek": ek,
    }


def _toeplitz_reg_gather(table, geo):
    """(..., n_d, n_d, 1, 2N-1) offset table -> (..., n_d, n_d, r1-r0, N)
    block, entry (i, j) taken from offset j - i."""
    N, r0, r1 = geo["N"], geo["r0"], geo["r1"]
    # A strided view, no copy: windows w[k, j] = t[k + j], so row i of the
    # block is window N - 1 - i. Read-only; every consumer copies or adds it
    # into its own block.
    t = np.ascontiguousarray(table[..., 0, :])
    w = np.lib.stride_tricks.sliding_window_view(t, N, axis=-1)
    return w[..., ::-1, :][..., r0:r1, :]


def _seg_seg_reg_nodes(seg_endpoints, max_d, n_qp):
    """(s_q, wu_pow): one edge's quadrature nodes in arc length, (N, n_qp),
    and weight-folded local powers, (max_d+1, N, n_qp) -- the O(N) half of
    `_seg_seg_reg_geometry`, element for element its arithmetic, for a caller
    that pairs the segments itself (`_seg_seg_reg_geometry_pairs`)."""
    gl_xi, gl_w = leggauss(n_qp)
    t01 = 0.5 * (gl_xi + 1.0)
    w01 = 0.5 * gl_w
    sl = seg_endpoints[:-1]
    h_seg = seg_endpoints[1:] - sl
    N = len(sl)
    s_q = sl[:, None] + t01[None, :] * h_seg[:, None]
    u_q = (t01[None, :] * h_seg[:, None]) * np.ones((N, 1))
    w_q = (w01[None, :] * h_seg[:, None]) * np.ones((N, 1))
    u_pow = np.stack([_upow(u_q, p) for p in range(max_d + 1)], axis=0)
    return s_q, w_q[None, :, :] * u_pow


def _seg_seg_reg_geometry_pairs(nodes, a, n_qp, rows, cols, *, ek=None):
    """`_seg_seg_reg_geometry` for observer segments `rows` against source
    segments `cols` (index arrays into one edge), from that edge's
    `_seg_seg_reg_nodes`: the windowed dict `_seg_seg_reg_moments_from_geometry`
    takes, R built by the same in-place steps. Every R entry and power is the
    one the square table holds for that pair, so a pair's moment does not
    depend on which other pairs share the call (the exact-kernel base dedup,
    momwire#1421, evaluates its representative pairs this way)."""
    s_q, wu_pow = nodes
    R = s_q[rows].ravel()[:, None] - s_q[cols].ravel()[None, :]
    R *= R
    R += a * a
    np.sqrt(R, out=R)
    return {
        "R": R,
        "wu_pow": np.ascontiguousarray(wu_pow[:, cols, :]),
        "N": len(cols),
        "n_qp": n_qp,
        "a": a,
        "ek": ek,
        "wu_row": np.ascontiguousarray(wu_pow[:, rows, :]),
        "n_row": len(rows),
    }


def _ek_reg_kernel(R, a, k):
    """`[(e^{-jkR} − 1)·fac + extra] / (4πR)` — the EK smooth-kernel piece.

    At a = 0 this is the reduced `(e^{-jkR} − 1)/(4πR)` term by term, not
    merely to rounding: `fac` is exactly 1.0 and `extra` exactly 0.0.
    """
    # Multi-step (momwire#205), same discipline as `_ek_factor`. The `- 1` is
    # `_expm1_neg_jkR`'s bracket rather than a literal subtraction
    # (momwire#799), which is the reduced branch's rewrite followed one for
    # one — the EK remainder IS that object with a factor on it.
    fac = _ek_factor(R, a, k)
    extra = _ek_reg_extra(R, a, k)
    phase = _expm1_neg_jkR(k, R)
    num = phase * fac
    num = num + extra
    return num / (4 * np.pi * R)


# momwire#1290: the in-medium (complex-k) same-edge kernel has no C++ twin,
# and its numpy spelling ran on one core: 0.7 s of bs2 buried x16 and 2.8 s
# of invl x32 (Haswell), in `expm1_neg_jkR` and the einsum. Both now run in
# pieces on a thread pool (numpy releases the GIL inside a ufunc or einsum
# loop), as numpy's own arithmetic on every element:
#
# * the kernel table is elementwise, cut at fixed multiples of
#   `_REG_CPLX_PIECE` elements of the flattened table. A piece is a multiple
#   of every SIMD width and starts at the same alignment as the whole table,
#   so each element takes the same lane of the same loop as in one call;
# * the einsum is cut along its OUTPUT segment axis i into fixed pieces of
#   `_REG_CPLX_ROWS` segments (never one: an extent-1 axis is one numpy's
#   iterator may drop). An output entry's sum runs over (q, r) only, in the
#   order the iterator takes from the operands' strides, which a slice along
#   i does not change.
#
# The pieces are fixed sizes, so the answer does not depend on the thread
# count. False takes the whole-array calls, the reference the pieces are
# gated against as uint64 (tests/test_reg_cplx_pieces_1290.py); tests flip
# it, nothing else should.
_REG_CPLX_PIECES = True
_REG_CPLX_PIECE = 1 << 16
_REG_CPLX_ROWS = 16


@lru_cache(maxsize=1)
def _reg_cplx_pool():
    """The pieces' pool, built on first use: as many workers as this process
    may run on, held to OMP_NUM_THREADS where the caller pinned one."""
    try:
        n = len(os.sched_getaffinity(0))
    except AttributeError:
        n = os.cpu_count() or 1
    try:
        n = min(n, int(os.environ.get("OMP_NUM_THREADS", "") or n))
    except ValueError:
        pass
    return ThreadPoolExecutor(max_workers=max(1, n))


def _reg_cplx_G(k, R):
    """`(e^{-jkR} - 1) / (4πR)` over the R table, elementwise."""
    if not _REG_CPLX_PIECES or R.size <= _REG_CPLX_PIECE or not R.flags.c_contiguous:
        return _expm1_neg_jkR(k, R) / (4 * np.pi * R)
    flat = R.reshape(-1)
    out = np.empty(flat.shape, dtype=np.complex128)

    def piece(lo):
        r = flat[lo : lo + _REG_CPLX_PIECE]
        out[lo : lo + _REG_CPLX_PIECE] = _expm1_neg_jkR(k, r) / (4 * np.pi * r)

    list(_reg_cplx_pool().map(piece, range(0, flat.size, _REG_CPLX_PIECE)))
    return out.reshape(R.shape)


def _reg_cplx_einsum(wu_row, G_block, wu_pow):
    """`einsum("piq,iqjr,Pjr->pPij", ...)`, in pieces along i."""
    n_row = G_block.shape[0]
    if not _REG_CPLX_PIECES or n_row < 2 * _REG_CPLX_ROWS:
        return np.einsum("piq,iqjr,Pjr->pPij", wu_row, G_block, wu_pow)
    n_d = wu_row.shape[0]
    out = np.empty((n_d, wu_pow.shape[0], n_row, G_block.shape[2]), dtype=np.complex128)
    # Piece starts at multiples of _REG_CPLX_ROWS; a last piece of one row
    # joins the one before it.
    starts = list(range(0, n_row, _REG_CPLX_ROWS))
    if n_row - starts[-1] < 2:
        starts.pop()
    bounds = list(zip(starts, starts[1:] + [n_row]))

    def piece(b):
        lo, hi = b
        out[:, :, lo:hi, :] = np.einsum(
            "piq,iqjr,Pjr->pPij", wu_row[:, lo:hi], G_block[lo:hi], wu_pow
        )

    list(_reg_cplx_pool().map(piece, bounds))
    return out


def _seg_seg_reg_moments_from_geometry(geo, k):
    """Per-k smooth-kernel moment block from a `_seg_seg_reg_geometry` dict.

    `k` may be the in-medium complex wavenumber (momwire#553 unit 1); the
    geometry dict is k-independent and so serves both. A complex k takes
    the numpy branches below — the C++ twins are `double`-typed.
    """
    if geo.get("toeplitz"):
        return _toeplitz_reg_gather(
            _seg_seg_reg_moments_from_geometry(geo["row"], k), geo
        )
    R = geo["R"]
    wu_pow = geo["wu_pow"]
    N = geo["N"]
    n_qp = geo["n_qp"]
    ek = geo.get("ek")
    # momwire#968: a windowed geometry carries a distinct row side. Absent it,
    # every branch below is the pre-#968 square call, unchanged — which is what
    # keeps the shipped path bit-identical and gated by the banked oracle.
    wu_row = geo.get("wu_row")
    windowed = wu_row is not None
    n_row = geo.get("n_row", N)
    in_medium = _complex_k(k)
    # Single-k case (the non-swept compute_impedance): the same streaming C++
    # kernel serves it with a length-1 k axis, which we squeeze back off. This
    # is the ~65% of a single d=2 solve that the numpy einsum below otherwise
    # dominates. Bit-close (different reduction order); numpy stays the fallback.
    # The same-edge kernel keeps its OWN ceiling: momwire#762 tiled the six
    # off-edge kernels, not this one, which takes R from a precomputed array
    # and reduces through a nested wu*wu product rather than a flat wuwu row.
    # Without this term `n_qp_pair_same_edge > 8` RAISED rather than falling
    # back — the site momwire#769 missed, because its refusal is worded
    # differently from the off-edge kernels' and a grep for those found it not.
    _se_serves = _serves_n_qp(
        n_qp,
        "same-edge reg",
        eligible=(_HAVE_BSPLINE_REG_SWEPT_ACCEL or _HAVE_BSPLINE_REG_SWEPT_EK_ACCEL)
        and not in_medium,
        cap=_SAME_EDGE_MAX_N_QP,
    )
    if _HAVE_BSPLINE_REG_SWEPT_ACCEL and ek is None and not in_medium and _se_serves:
        if windowed:
            return _acc.seg_seg_reg_moments_bspline_swept_window(
                np.ascontiguousarray(R, dtype=np.float64),
                np.ascontiguousarray(wu_row, dtype=np.float64),
                np.ascontiguousarray(wu_pow, dtype=np.float64),
                np.ascontiguousarray(np.asarray([k], dtype=np.float64)),
            )[0]
        return _acc.seg_seg_reg_moments_bspline_swept(
            np.ascontiguousarray(R, dtype=np.float64),
            np.ascontiguousarray(wu_pow, dtype=np.float64),
            np.ascontiguousarray(np.asarray([k], dtype=np.float64)),
        )[0]
    if (
        ek is not None
        and _HAVE_BSPLINE_REG_SWEPT_EK_ACCEL
        and not in_medium
        and _se_serves
    ):
        # The EK twin (momwire#270), same length-1 k axis. Whole-block
        # eligibility, as below — the C++ kernel takes no group labels.
        if windowed:
            return _acc.seg_seg_reg_moments_bspline_swept_ek_window(
                np.ascontiguousarray(R, dtype=np.float64),
                np.ascontiguousarray(wu_row, dtype=np.float64),
                np.ascontiguousarray(wu_pow, dtype=np.float64),
                np.ascontiguousarray(np.asarray([k], dtype=np.float64)),
                float(_ek_radius(ek, geo["a"])),
            )[0]
        return _acc.seg_seg_reg_moments_bspline_swept_ek(
            np.ascontiguousarray(R, dtype=np.float64),
            np.ascontiguousarray(wu_pow, dtype=np.float64),
            np.ascontiguousarray(np.asarray([k], dtype=np.float64)),
            float(_ek_radius(ek, geo["a"])),
        )[0]
    if ek is not None:
        # Whole-block eligibility, as in `_seg_seg_static_moments`: a
        # same-edge block is one straight run of one wire at one radius.
        G_ek = _ek_reg_kernel(R, _ek_radius(ek, geo["a"]), k)
        G_ek_block = G_ek.reshape(n_row, n_qp, N, n_qp)
        return np.einsum(
            "piq,iqjr,Pjr->pPij",
            wu_row if windowed else wu_pow,
            G_ek_block,
            wu_pow,
        )
    # (exp(-jkR) - 1) / (4π R). At R = a small, this is bounded → -jk/(4π) in
    # the a → 0, kR → 0 limit; no quadrature pathology. The remainder is
    # spelled cancellation-free (momwire#799) — the literal subtraction returns
    # its real part to an ABSOLUTE ε, which is 7e-11 relative at kR = 1e-3.
    if in_medium and not windowed and _HAVE_BSPLINE_REG_CPLX_ACCEL:
        # momwire#1752 L4: the kernel and the einsum below, in C++ and in
        # parallel, the same bytes (the executables' fill calls the same
        # kernel, so the exe audits hold the two to each other).
        return _acc.seg_seg_reg_moments_bspline_cplx(
            np.ascontiguousarray(R, dtype=np.float64),
            np.ascontiguousarray(wu_pow, dtype=np.float64),
            complex(k),
        )
    G_reg = _reg_cplx_G(k, R) if in_medium else _expm1_neg_jkR(k, R) / (4 * np.pi * R)
    G_block = G_reg.reshape(n_row, n_qp, N, n_qp)
    # J_reg[p, P, i, j] = sum_{q, r} wu_row[p, i, q] G[i, q, j, r] wu_pow[P, j, r]
    if in_medium:
        return _reg_cplx_einsum(wu_row if windowed else wu_pow, G_block, wu_pow)
    return np.einsum(
        "piq,iqjr,Pjr->pPij",
        wu_row if windowed else wu_pow,
        G_block,
        wu_pow,
    )


def _seg_seg_reg_moments_from_geometry_swept(geo, k_array, max_chunk_bytes=256 << 20):
    """Batched `_seg_seg_reg_moments_from_geometry` over a vector of k.

    Returns (n_k, max_d+1, max_d+1, N, N). The only k-dependent factor is the
    phase `exp(-jkR)`, so R and the weighted powers are reused across the
    whole sweep and the (q, r) quadrature reduction is done once per edge as a
    single batched einsum instead of n_k small ones.

    The (chunk, N·n_qp, N·n_qp) phase intermediate is the memory hot-spot, so
    k is processed in chunks sized to keep it under `max_chunk_bytes`. The
    returned moment block is n_qp² smaller than that intermediate, so storing
    it for the whole sweep is cheap relative to the per-k full-J the caller
    already materializes.
    """
    if geo.get("toeplitz"):
        # One O(N) row per k (the swept kernels take no window); the gather
        # makes each k's (N, N) block.
        rows = [
            _seg_seg_reg_moments_from_geometry(geo["row"], kk)
            for kk in _k_array_asarray(k_array)
        ]
        return _toeplitz_reg_gather(np.stack(rows), geo)
    R = geo["R"]
    wu_pow = geo["wu_pow"]
    N = geo["N"]
    n_qp = geo["n_qp"]
    n_d = wu_pow.shape[0]
    # NOT `np.asarray(k_array, dtype=float)`: that silently discards the
    # imaginary part of an in-medium sweep (momwire#553 unit 1).
    k_array = _k_array_asarray(k_array)
    n_k = k_array.shape[0]
    ek = geo.get("ek")
    in_medium = _complex_k(k_array)

    # Streaming C++ kernel: evaluates exp(-jkR) once per (iq, jr, k) and
    # accumulates straight into the (n_d, n_d) moment block, so it never
    # materializes the (chunk, N*n_qp, N*n_qp) phase intermediate this numpy
    # path has to chunk under max_chunk_bytes. Bit-close (different reduction
    # order) to the einsum below, which stays as the fallback.
    # The same-edge kernel keeps its OWN ceiling: momwire#762 tiled the six
    # off-edge kernels, not this one, which takes R from a precomputed array
    # and reduces through a nested wu*wu product rather than a flat wuwu row.
    # Without this term `n_qp_pair_same_edge > 8` RAISED rather than falling
    # back — the site momwire#769 missed, because its refusal is worded
    # differently from the off-edge kernels' and a grep for those found it not.
    _se_serves = _serves_n_qp(
        n_qp,
        "same-edge reg",
        eligible=(_HAVE_BSPLINE_REG_SWEPT_ACCEL or _HAVE_BSPLINE_REG_SWEPT_EK_ACCEL)
        and not in_medium,
        cap=_SAME_EDGE_MAX_N_QP,
    )
    if _HAVE_BSPLINE_REG_SWEPT_ACCEL and ek is None and not in_medium and _se_serves:
        return _acc.seg_seg_reg_moments_bspline_swept(
            np.ascontiguousarray(R, dtype=np.float64),
            np.ascontiguousarray(wu_pow, dtype=np.float64),
            np.ascontiguousarray(k_array, dtype=np.float64),
        )
    if (
        ek is not None
        and _HAVE_BSPLINE_REG_SWEPT_EK_ACCEL
        and not in_medium
        and _se_serves
    ):
        # The EK twin (momwire#270). It streams the same way, so the EK sweep
        # no longer materializes the chunked phase intermediate either.
        return _acc.seg_seg_reg_moments_bspline_swept_ek(
            np.ascontiguousarray(R, dtype=np.float64),
            np.ascontiguousarray(wu_pow, dtype=np.float64),
            np.ascontiguousarray(k_array, dtype=np.float64),
            float(_ek_radius(ek, geo["a"])),
        )

    out = np.empty((n_k, n_d, n_d, N, N), dtype=np.complex128)
    bytes_per_k = R.size * 16  # complex128 phase table for one k
    chunk = max(1, int(max_chunk_bytes // max(bytes_per_k, 1)))
    inv4pi_R = 1.0 / (4 * np.pi * R)
    a_ek = None if ek is None else _ek_radius(ek, geo["a"])
    for c0 in range(0, n_k, chunk):
        kk = k_array[c0 : c0 + chunk]
        if ek is None:
            G = _expm1_neg_jkR(kk[:, None, None], R[None, :, :]) * inv4pi_R[None, :, :]
        else:
            G = _ek_reg_kernel(R[None, :, :], a_ek, kk[:, None, None])
        G_block = G.reshape(kk.shape[0], N, n_qp, N, n_qp)
        out[c0 : c0 + chunk] = np.einsum(
            "piq,kiqjr,Pjr->kpPij", wu_pow, G_block, wu_pow, optimize=True
        )
    return out


def _seg_seg_reg_moments(seg_endpoints, a, k, max_d, n_qp, *, ek=None):
    """Smooth-kernel piece (exp(-jkR) - 1)/(4π R) over polynomial moments
    on every same-edge segment pair, via Gauss-Legendre quadrature.

    seg_endpoints: (N+1,) array of arc lengths along a single straight edge.
    `cancel`: an optional `CancelToken`. The O(N^2) gather inside the C++
    entry is the window a knob change waits out -- 85% of the call at N=801,
    96% at N=3201, and the whole call grows quadratically (107 ms at N=3201,
    420 ms at N=6401), so it polls. The numpy branches below poll too, per
    house policy: a fallback that cannot be cancelled is a fallback that
    hangs the app on the geometries the accelerator declines.
    a, k: regularization radius and wavenumber.
    max_d: maximum moment degree (inclusive).
    n_qp: Gauss-Legendre nodes per segment per axis.

    Returns J_reg of shape (max_d+1, max_d+1, N, N) complex.
    """
    geo = _seg_seg_reg_geometry(seg_endpoints, a, max_d, n_qp, ek=ek)
    return _seg_seg_reg_moments_from_geometry(geo, k)


# ----------------------------------------------------------------------
# THE PAIR-ORDER LADDER: distance-adaptive off-edge quadrature (momwire#906)
# ----------------------------------------------------------------------
#
# Every off-edge pair used to pay the same Gauss-Legendre grid, n_qp x n_qp,
# whether the two segments touch or sit a hundred lengths apart. The buried
# fill's order was then 32 (`BURIED_N_QP_PAIR`, momwire#760; 128 under the
# first rung since #1752, see `_buried_quadrature`), so a 654-segment
# radial screen spent 6.3 of its 11.3 s in two calls of this kernel.
#
# The study behind the ladder (issue #906) measured, per pair, the error of a
# lower order against the 32-point block relative to the block's per-moment
# max, binned by the pair's CENTRE DISTANCE OVER THE LONGER SEGMENT — an O(1)
# quantity a kernel computes from what it already holds:
#
#     ratio bin   share    @8        @4
#     [1.5, 2)    0.3 %    2e-13     2e-7
#     [2, 4)      1.1 %    9e-14     2e-7
#     [4, 16)     11 %     6e-16     6e-10
#     [16, inf)   87 %     2e-16     3e-14
#
# and a synthetic two-segment grid (four geometries, real and complex k, kL
# from 0.03 to 1.0) says WHY: the order-8 threshold is a pure 1/R-curvature
# effect, independent of electrical length (<= 3e-15 beyond three lengths,
# 1e-12 at two, 5e-10 at 1.5, at every kL); the order-4 tier is PHASE-limited
# past ratio 8 — at ratio 16 it reads 2e-12 for kL <= 0.1, 1.3e-11 at 0.3,
# 1.3e-9 at 0.6, 3e-8 at 1.0. Hence the per-call guard below: a tier under
# order 8 is dropped when the block's longest segment exceeds kL = 0.5, which
# keeps every served pair at <= 1e-9 relative.
#
# A ladder is a tuple of (ratio, n_qp) with ratios strictly ascending and
# orders strictly descending below the base order; pair order = the highest
# tier whose threshold the pair meets, else the base. Four ladders reproduce
# the uniform-32 buried-screen Z to every printed digit (issue #906).

_LADDER_PHASE_LIMITED_BELOW = 8
_LADDER_PHASE_KL_CEILING = 0.5


def _normalize_ladder(ladder, n_qp):
    """Validate a pair-order ladder against its base order.

    Returns a tuple of `(ratio, n_qp)` pairs. `None` and `()` both mean no
    ladder. Raises rather than reorders: a ladder that is not monotone is a
    typo, not a preference.
    """
    if ladder is None:
        return ()
    out = tuple((float(r), int(n)) for r, n in ladder)
    prev_r, prev_n = 0.0, int(n_qp)
    for r, n in out:
        if not r > prev_r:
            raise ValueError(
                f"pair-order ladder: ratio thresholds must strictly ascend "
                f"and exceed 0, got {out}"
            )
        if not 1 <= n < prev_n:
            raise ValueError(
                f"pair-order ladder: orders must strictly descend below the "
                f"base order {n_qp}, got {out}"
            )
        prev_r, prev_n = r, n
    return out


def _ladder_for_block(ladder, k, seg_l_i, seg_r_i, seg_l_j, seg_r_j):
    """The ladder a block may use: the phase-limited tiers are dropped when
    the block's longest segment is past `_LADDER_PHASE_KL_CEILING`."""
    if not ladder:
        return ()
    len_max = max(
        float(norm3(np.asarray(seg_r_i) - np.asarray(seg_l_i)).max()),
        float(norm3(np.asarray(seg_r_j) - np.asarray(seg_l_j)).max()),
    )
    if abs(k) * len_max <= _LADDER_PHASE_KL_CEILING:
        return ladder
    return tuple((r, n) for r, n in ladder if n >= _LADDER_PHASE_LIMITED_BELOW)


def _phase_row_mask(k, seg_l, seg_r):
    """Which segments are short enough for a phase-limited tier (#920).

    The guard is `|k| * max(L_i, L_j) <= ceiling` for a PAIR, and that
    factorizes: the pair passes exactly when BOTH its segments do. So the
    per-pair test is the outer product of one per-row mask with itself, which
    is what lets the block be split by index instead of masked per pair — no
    kernel change, and the split is exact rather than conservative.
    """
    lengths = norm3(np.asarray(seg_r) - np.asarray(seg_l))
    return lengths * abs(k) <= _LADDER_PHASE_KL_CEILING


def _phase_split_needed(ladder, k, seg_l_i, seg_r_i, seg_l_j, seg_r_j):
    """(rows_ok, cols_ok) when this block STRADDLES the guard, else None.

    None means every pair answers the guard the same way, so the block-level
    trim in `_ladder_for_block` is already exact and the fill runs as one
    call — which is every uniformly meshed deck, i.e. almost all of them.
    """
    if not ladder or all(n >= _LADDER_PHASE_LIMITED_BELOW for _r, n in ladder):
        return None
    rows_ok = _phase_row_mask(k, seg_l_i, seg_r_i)
    cols_ok = _phase_row_mask(k, seg_l_j, seg_r_j)
    if (rows_ok.all() and cols_ok.all()) or not (rows_ok.any() and cols_ok.any()):
        return None
    return rows_ok, cols_ok


def _ek_rows(labels, idx):
    """`labels[idx]`, or None for an unset (whole-block) label array: an EK
    spec's per-segment labels cut with the segments they label. A scalar
    (a uniform source-tube radius, momwire#1368) is its own cut."""
    if labels is None or np.ndim(labels) == 0:
        return labels
    return np.asarray(labels)[idx]


def _ek_cut(ek, rows=None, cols=None):
    """An `_EK` spec cut to a block's observer `rows` and source `cols`
    (None = all): the labels AND the per-segment tube radii (momwire#1368)
    travel with the segments they describe."""
    if ek is None:
        return None
    return ek._replace(
        group_i=ek.group_i if rows is None else _ek_rows(ek.group_i, rows),
        b_i=ek.b_i if rows is None else _ek_rows(ek.b_i, rows),
        group_j=ek.group_j if cols is None else _ek_rows(ek.group_j, cols),
        b_j=ek.b_j if cols is None else _ek_rows(ek.b_j, cols),
    )


# Source-radius runs that were consecutive columns and travelled as a slice
# (`_ek_src_runs`): a gate's evidence that the slice route ran.
EK_SRC_RUN_SLICES = 0


def _ek_src_runs(ek, a):
    """The source-tube radius runs of an off-edge EK block (momwire#1368):
    None when the block's sources all share one tube radius (then `ek` with
    that radius as a scalar `b_j`, or as it was), else a list of
    `(cols, b)` for the C++ kernels, which take one b per call.

    `cols` is a slice when the run is consecutive columns (every wire's
    segments are, so a deck whose radii change only between wires has
    nothing else), else the index array. The caller writes each run's block
    into the whole one through `cols`: a fancy index there is numpy's
    element-at-a-time scatter on one core, 0.28 s a frequency on a
    1,321-segment radial vertical (momwire#2187); a slice is a strided copy
    of whole rows. The same doubles land in the same places either way."""
    if ek is None or ek.b_j is None or np.ndim(ek.b_j) == 0:
        return None
    global EK_SRC_RUN_SLICES
    bj = np.asarray(ek.b_j, dtype=np.float64)
    runs = []
    for v in np.unique(bj):
        cols = np.flatnonzero(bj == v)  # ascending, so consecutive iff dense
        if int(cols[-1]) - int(cols[0]) + 1 == cols.size:
            cols = slice(int(cols[0]), int(cols[-1]) + 1)
            EK_SRC_RUN_SLICES += 1
        runs.append((cols, float(v)))
    return runs


def _ek_src_radius(ek):
    """The C++ EK kernels' `a_ek_src`: the block's one source-tube radius b,
    or -1.0 for "b = the observer's a_ek" (the equal-radius factor)."""
    if ek is None or ek.b_j is None:
        return -1.0
    return float(ek.b_j)


def _ek_b_numpy(ek, ndim_tail):
    """The numpy fills' per-source b, broadcast against an (N_i, q, N_j, r)
    table (`ndim_tail` = 1 for that layout), or None for b = a."""
    if ek is None or ek.b_j is None:
        return None
    if np.ndim(ek.b_j) == 0:
        return float(ek.b_j)
    bj = np.asarray(ek.b_j, dtype=np.float64)
    return bj.reshape((1, 1, -1) + (1,) * ndim_tail)


def _pair_ratio(seg_l_i, seg_r_i, seg_l_j, seg_r_j):
    """The ladder's selector: centre distance over the longer segment,
    shape (N_i, N_j). The C++ kernel computes the same quantity in place."""
    seg_l_i, seg_r_i = np.asarray(seg_l_i), np.asarray(seg_r_i)
    seg_l_j, seg_r_j = np.asarray(seg_l_j), np.asarray(seg_r_j)
    len_i = norm3(seg_r_i - seg_l_i)
    len_j = norm3(seg_r_j - seg_l_j)
    c_i = 0.5 * (seg_l_i + seg_r_i)
    c_j = 0.5 * (seg_l_j + seg_r_j)
    dist = norm3(c_i[:, None, :] - c_j[None, :, :])
    return dist / np.maximum(len_i[:, None], len_j[None, :])


def _gl01(n_qp):
    """Gauss-Legendre nodes and weights mapped to [0, 1]."""
    gl_xi, gl_w = leggauss(n_qp)
    return 0.5 * (gl_xi + 1.0), 0.5 * gl_w


def _ladder_arrays(n_qp, ladder):
    """The C++ ladder contract: concatenated nodes, weights, per-tier orders
    and thresholds, tier 0 being the base rule at threshold 0."""
    orders = [int(n_qp)] + [n for _, n in ladder]
    ratios = [0.0] + [r for r, _ in ladder]
    rules = [_gl01(n) for n in orders]
    return (
        np.ascontiguousarray(np.concatenate([t for t, _ in rules]), dtype=np.float64),
        np.ascontiguousarray(np.concatenate([w for _, w in rules]), dtype=np.float64),
        np.ascontiguousarray(orders, dtype=np.int64),
        np.ascontiguousarray(ratios, dtype=np.float64),
    )


def _seg_seg_full_moments_offedge(
    seg_l_i, seg_r_i, seg_l_j, seg_r_j, a, k, max_d, n_qp, *, ek=None, ladder=None
):
    """Full-kernel moment integrals on all segment pairs.

    Returns (max_d+1, max_d+1, N_i, N_j) complex. Uses the C++ accelerator
    when available and `max_d` is in the instantiation set; otherwise falls
    back to the pure-numpy reference.

    The same a² wire-radius regularization handles diagonals (i = j) where
    R could otherwise vanish, and touching segments at kink corners; the
    bspline solver overwrites the same-edge blocks with analytic_static +
    GL_reg afterwards, so the accuracy of this call only needs to be good
    on far / nearly-far pairs.

    `a` is a scalar, or a per-OBSERVER-row (N_i,) array for mixed per-wire
    radii (momwire#147): the regularization represents the boundary
    condition on the observing wire's surface, so each observer row uses
    its own wire's radius — the same observer-side convention the
    sinusoidal solver oracle-validated against NEC's EFLD. A mixed-radius
    array is served by the C++ kernel one constant-radius row-run at a
    time (segments are laid out wire-contiguously, so runs are few).

    `ek`: an `_EK` spec extends the kernel on the pairs its labels declare
    coaxial-and-equal-radius, `group_i[i] == group_j[j]`, and leaves every
    other pair reduced. Eligible pairs have equal radii by definition, so
    the per-observer-row `a` already IS the EK radius and the mixed-radius
    plumbing needs no change. Since momwire#270 unit 2 the C++ paths
    (including the constant-radius run-splitting) serve `ek` too, via the
    `seg_seg_full_moments_bspline_ek` twin — a spec with `group_i`/`group_j`
    unset (whole-block eligibility, the same-edge convention) still falls
    back to numpy here, since the off-edge twin transcribes the PAIR mask
    rather than the whole-block case.
    """
    a = _normalize_row_radius(a, np.asarray(seg_l_i).shape[0])

    # momwire#920: the phase guard is a PAIR property, but `_ladder_for_block`
    # can only answer it for a whole block, so one coarse segment used to
    # disable the ladder for every pair in the deck — measured at 1.51x on a
    # 400-segment loop that gained exactly that from the ladder.
    #
    # The guard factorizes (see `_phase_row_mask`), so the fix is an index
    # split rather than a per-pair mask inside the kernels: partition rows and
    # columns into short/long and recurse. Each sub-block is then uniform in
    # the guard, `_ladder_for_block` answers it exactly, and BOTH the C++ and
    # numpy tier selectors run unchanged. A deck whose segments all answer the
    # same way never reaches this and is bit-identical to before.
    _split = _phase_split_needed(
        _normalize_ladder(ladder, n_qp), k, seg_l_i, seg_r_i, seg_l_j, seg_r_j
    )
    if _split is not None:
        rows_ok, cols_ok = _split
        seg_l_i, seg_r_i = np.asarray(seg_l_i), np.asarray(seg_r_i)
        seg_l_j, seg_r_j = np.asarray(seg_l_j), np.asarray(seg_r_j)
        out = np.empty(
            (max_d + 1, max_d + 1, seg_l_i.shape[0], seg_l_j.shape[0]),
            dtype=np.complex128,
        )
        for ri in (np.flatnonzero(rows_ok), np.flatnonzero(~rows_ok)):
            if ri.size == 0:
                continue
            for cj in (np.flatnonzero(cols_ok), np.flatnonzero(~cols_ok)):
                if cj.size == 0:
                    continue
                out[:, :, ri[:, None], cj[None, :]] = _seg_seg_full_moments_offedge(
                    seg_l_i[ri],
                    seg_r_i[ri],
                    seg_l_j[cj],
                    seg_r_j[cj],
                    a[ri] if np.ndim(a) else a,
                    k,
                    max_d,
                    n_qp,
                    # The EK labels are per segment, so they are cut with the
                    # segments (momwire#1362: before the EK fill took the
                    # ladder no EK block reached this split).
                    ek=_ek_cut(ek, ri, cj),
                    ladder=ladder,
                )
        return out

    in_medium = _complex_k(k)
    t01, w01 = _gl01(n_qp)
    # momwire#906: the pair-order ladder, validated, then trimmed for THIS
    # block's electrical length. Since momwire#1362 it serves the extended
    # kernel too: the coaxial factor is applied at whatever order a pair runs
    # (C++ `seg_seg_full_moments_bspline_ek_tiered`, and the numpy twin below,
    # whose `_numpy_block` applies it per tier).
    ladder = _ladder_for_block(
        _normalize_ladder(ladder, n_qp), k, seg_l_i, seg_r_i, seg_l_j, seg_r_j
    )

    # `n_qp` belongs in these predicates for the same reason `max_d` does: it
    # is a shape the kernels do not serve, and the numpy path does
    # (momwire#769). Split from the rest so the warning can tell "the ceiling
    # moved this work" from "it was going to numpy anyway".
    # momwire#778: a complex (in-medium) k is served by the plain off-edge
    # kernel's COMPLEX_K instantiation, which factors exp(-jkR) into the real
    # decay exp(Im(k)*R) times the existing real-lane sincos. Only the PLAIN
    # kernel is widened so far — the EK and swept twins still take the numpy
    # route, which is why `_shape_ok_ek` below keeps its `not in_medium`.
    _cplx_ok = in_medium and _HAVE_BSPLINE_OFFEDGE_CPLX_ACCEL
    _shape_ok = (
        _HAVE_BSPLINE_ACCEL
        and max_d <= _BSPLINE_ACCEL_MAX_D
        and ek is None
        and (not in_medium or _cplx_ok)
    )
    _shape_ok_ek = (
        ek is not None
        and ek.group_i is not None
        and ek.group_j is not None
        and _HAVE_BSPLINE_OFFEDGE_EK_ACCEL
        and not in_medium
        # max_d=0 has no C++ template instantiation (only D in {1, 2} are
        # instantiated for either kernel flavour) — the reduced dispatch
        # above shares this floor too, just never exercises it: `ek is not
        # None` always forced numpy pre-#270-unit-2, so no caller ever hit
        # max_d=0 on the accel-eligible branch until this one.
        and 1 <= max_d <= _BSPLINE_ACCEL_MAX_D
    )
    _serves = _serves_n_qp(n_qp, "off-edge pair", eligible=_shape_ok or _shape_ok_ek)
    accel_ok = _shape_ok and _serves
    accel_ok_ek = _shape_ok_ek and _serves
    if (accel_ok or accel_ok_ek) and not np.ndim(a) == 0:
        # Mixed per-row radii on the C++ path: dispatch one call per
        # contiguous run of equal radius and stitch along the row axis.
        # Under EK, `group_i` is sliced the same way (momwire#270 unit 2):
        # eligible pairs already share a radius by construction, so a run
        # boundary — drawn purely from `a` — never splits a coaxial group.
        bounds = np.flatnonzero(np.diff(a)) + 1
        starts = np.concatenate(([0], bounds))
        stops = np.concatenate((bounds, [a.shape[0]]))
        return np.concatenate(
            [
                _seg_seg_full_moments_offedge(
                    seg_l_i[s:e],
                    seg_r_i[s:e],
                    seg_l_j,
                    seg_r_j,
                    float(a[s]),
                    k,
                    max_d,
                    n_qp,
                    ek=_ek_cut(ek, slice(s, e), None),
                    ladder=ladder,
                )
                for s, e in zip(starts, stops)
            ],
            axis=2,
        )
    # momwire#1368: the two-radius factor's source tube b, one value per C++
    # call. A block whose sources span several radii is split by radius into
    # column groups; every pair's arithmetic is its own, so the split moves
    # nothing but the bookkeeping.
    _src_runs = _ek_src_runs(ek, a) if accel_ok_ek else None
    if _src_runs is not None:
        out = np.empty(
            (max_d + 1, max_d + 1, np.asarray(seg_l_i).shape[0], len(ek.b_j)),
            dtype=np.complex128,
        )
        seg_l_j, seg_r_j = np.asarray(seg_l_j), np.asarray(seg_r_j)
        for cols, b in _src_runs:
            sub = _ek_cut(ek, None, cols)._replace(b_j=b)
            out[:, :, :, cols] = _seg_seg_full_moments_offedge(
                seg_l_i,
                seg_r_i,
                seg_l_j[cols],
                seg_r_j[cols],
                a,
                k,
                max_d,
                n_qp,
                ek=sub,
                ladder=ladder,
            )
        return out

    _tiered_accel = (
        _HAVE_BSPLINE_OFFEDGE_CPLX_TIERED_ACCEL
        if in_medium
        else _HAVE_BSPLINE_OFFEDGE_TIERED_ACCEL
    )
    if accel_ok and ladder and _tiered_accel:
        tier_t, tier_w, tier_n_qp, tier_ratio = _ladder_arrays(n_qp, ladder)
        _fn = (
            _acc.seg_seg_full_moments_bspline_cplx_tiered
            if in_medium
            else _acc.seg_seg_full_moments_bspline_tiered
        )
        return _fn(
            np.ascontiguousarray(seg_l_i, dtype=np.float64),
            np.ascontiguousarray(seg_r_i, dtype=np.float64),
            np.ascontiguousarray(seg_l_j, dtype=np.float64),
            np.ascontiguousarray(seg_r_j, dtype=np.float64),
            float(a) * float(a),
            complex(k) if in_medium else float(k),
            int(max_d),
            tier_t,
            tier_w,
            tier_n_qp,
            tier_ratio,
        )

    if accel_ok and not ladder:
        # `float(k)` would silently truncate an in-medium wavenumber, which is
        # the whole hazard class momwire#553 U1 named — so the complex branch
        # is a different ENTRY POINT taking `complex(k)`, not a widened arg.
        _fn = (
            _acc.seg_seg_full_moments_bspline_cplx
            if in_medium
            else _acc.seg_seg_full_moments_bspline
        )
        return _fn(
            np.ascontiguousarray(seg_l_i, dtype=np.float64),
            np.ascontiguousarray(seg_r_i, dtype=np.float64),
            np.ascontiguousarray(seg_l_j, dtype=np.float64),
            np.ascontiguousarray(seg_r_j, dtype=np.float64),
            float(a) * float(a),
            complex(k) if in_medium else float(k),
            int(max_d),
            np.ascontiguousarray(t01, dtype=np.float64),
            np.ascontiguousarray(w01, dtype=np.float64),
        )

    if accel_ok_ek and ladder and _HAVE_BSPLINE_OFFEDGE_EK_TIERED_ACCEL:
        tier_t, tier_w, tier_n_qp, tier_ratio = _ladder_arrays(n_qp, ladder)
        return _acc.seg_seg_full_moments_bspline_ek_tiered(
            np.ascontiguousarray(seg_l_i, dtype=np.float64),
            np.ascontiguousarray(seg_r_i, dtype=np.float64),
            np.ascontiguousarray(seg_l_j, dtype=np.float64),
            np.ascontiguousarray(seg_r_j, dtype=np.float64),
            float(a) * float(a),
            float(k),
            int(max_d),
            tier_t,
            tier_w,
            tier_n_qp,
            tier_ratio,
            np.ascontiguousarray(ek.group_i, dtype=np.int64),
            np.ascontiguousarray(ek.group_j, dtype=np.int64),
            float(_ek_radius(ek, a)),
            a_ek_src=_ek_src_radius(ek),
        )

    if accel_ok_ek and not ladder:
        # The C++ EK twin (momwire#270 unit 2): the reduced kernel's own
        # geometry contract, plus the per-segment group labels and the
        # plain (unsquared) EK radius — `a` here is already scalar (the
        # mixed-radius branch above recurses one constant-radius run at a
        # time before reaching this point).
        return _acc.seg_seg_full_moments_bspline_ek(
            np.ascontiguousarray(seg_l_i, dtype=np.float64),
            np.ascontiguousarray(seg_r_i, dtype=np.float64),
            np.ascontiguousarray(seg_l_j, dtype=np.float64),
            np.ascontiguousarray(seg_r_j, dtype=np.float64),
            float(a) * float(a),
            float(k),
            int(max_d),
            np.ascontiguousarray(t01, dtype=np.float64),
            np.ascontiguousarray(w01, dtype=np.float64),
            np.ascontiguousarray(ek.group_i, dtype=np.int64),
            np.ascontiguousarray(ek.group_j, dtype=np.int64),
            float(_ek_radius(ek, a)),
            a_ek_src=_ek_src_radius(ek),
        )

    def _numpy_block(t01, w01):
        len_i = norm3(seg_r_i - seg_l_i)
        len_j = norm3(seg_r_j - seg_l_j)

        pos_i = (1 - t01[None, :, None]) * seg_l_i[:, None, :] + t01[
            None, :, None
        ] * seg_r_i[:, None, :]
        pos_j = (1 - t01[None, :, None]) * seg_l_j[:, None, :] + t01[
            None, :, None
        ] * seg_r_j[:, None, :]

        u_i = t01[None, :] * len_i[:, None]
        u_j = t01[None, :] * len_j[:, None]
        w_i = w01[None, :] * len_i[:, None]
        w_j = w01[None, :] * len_j[:, None]

        diff = pos_i[:, :, None, None, :] - pos_j[None, None, :, :, :]
        a2 = a * a if np.ndim(a) == 0 else (a * a)[:, None, None, None]
        R = np.sqrt((diff * diff).sum(-1) + a2)
        G = np.exp(-1j * k * R) / (4 * np.pi * R)
        if ek is not None:
            a_ek = _ek_radius(ek, a)
            a_b = a_ek if np.ndim(a_ek) == 0 else a_ek[:, None, None, None]
            mask = _ek_pair_mask(ek, R.shape[0], R.shape[2])
            b = _ek_b_numpy(ek, 1)
            fac = np.where(
                mask[:, None, :, None], _ek_factor_floored(R, a_b, k, b), 1.0
            )
            G = G * fac

        u_pow_i = np.stack([_upow(u_i, p) for p in range(max_d + 1)], axis=0)
        u_pow_j = np.stack([_upow(u_j, p) for p in range(max_d + 1)], axis=0)
        wu_i = w_i[None, :, :] * u_pow_i
        wu_j = w_j[None, :, :] * u_pow_j

        return np.einsum("piq,iqjr,Pjr->pPij", wu_i, G, wu_j)

    block = _numpy_block(t01, w01)
    if not ladder:
        return block
    # The numpy twin of the tiered kernel: one block per tier, the pair's
    # order chosen by the same ratio the C++ selector computes in place.
    ratio = _pair_ratio(seg_l_i, seg_r_i, seg_l_j, seg_r_j)
    for r, n in ladder:
        tier_block = _numpy_block(*_gl01(n))
        block = np.where(ratio[None, None] >= r, tier_block, block)
    return block


def _seg_seg_full_moments_offedge_swept(
    seg_l_i, seg_r_i, seg_l_j, seg_r_j, a, k_array, max_d, n_qp, *, ek=None, ladder=None
):
    """Batched-over-k `_seg_seg_full_moments_offedge`.

    Returns (n_k, max_d+1, max_d+1, N_i, N_j) complex. The per-(i,j) geometry
    is k-independent, so the C++ kernel builds it once and reuses it across the
    whole sweep — the off-edge analog of the swept reg-moment kernel. Lets
    `compute_impedance_swept` build the all-pairs off-edge moments in one call
    instead of one single-k call per frequency. Falls back to stacking the
    single-k path when the accelerator is unavailable.

    `a` is a scalar or a per-observer-row (N_i,) array — same contract and
    per-run C++ dispatch as `_seg_seg_full_moments_offedge` (axis 3 here).
    `ek` likewise: same spec and the same per-run dispatch; since
    momwire#270 unit 2 a spec with concrete `group_i`/`group_j` reaches the
    batched `seg_seg_full_moments_bspline_swept_ek` twin instead of falling
    back to stacking single-k calls. A spec with unset group labels (or no
    C++ EK twin available) still falls back to that stack.

    `ladder` (momwire#1362) is the pair-order ladder, served under `ek` only:
    the reduced sweep has never taken one and is left exactly as it was.
    Each k gets the order the single-k fill would give the same pair at that
    k -- the per-pair phase guard (momwire#920) is answered per k, the k
    that answer it alike share one batched call, and a block that straddles
    the guard is split by index exactly as `_seg_seg_full_moments_offedge`
    splits it -- so a laddered EK sweep's moments are the single-k EK fill's
    at every k.
    """
    # NOT `np.asarray(k_array, dtype=np.float64)` — see `_k_array_asarray`.
    k_array = _k_array_asarray(k_array)
    in_medium = _complex_k(k_array)
    a = _normalize_row_radius(a, np.asarray(seg_l_i).shape[0])
    ladder = _normalize_ladder(ladder, n_qp) if ek is not None else ()
    if ladder:
        laddered = _offedge_swept_ladder_split(
            seg_l_i, seg_r_i, seg_l_j, seg_r_j, a, k_array, max_d, n_qp, ek, ladder
        )
        if laddered is not None:
            return laddered
    _shape_ok = (
        _HAVE_BSPLINE_OFFEDGE_SWEPT_ACCEL
        and max_d <= _BSPLINE_ACCEL_MAX_D
        and ek is None
        and not in_medium
    )
    _shape_ok_ek = (
        ek is not None
        and ek.group_i is not None
        and ek.group_j is not None
        and _HAVE_BSPLINE_OFFEDGE_SWEPT_EK_ACCEL
        and not in_medium
        # Same max_d=0 floor as the single-k twin above.
        and 1 <= max_d <= _BSPLINE_ACCEL_MAX_D
    )
    _serves = _serves_n_qp(
        n_qp, "swept off-edge pair", eligible=_shape_ok or _shape_ok_ek
    )
    accel_ok = _shape_ok and _serves
    accel_ok_ek = _shape_ok_ek and _serves
    if (accel_ok or accel_ok_ek) and not np.ndim(a) == 0:
        bounds = np.flatnonzero(np.diff(a)) + 1
        starts = np.concatenate(([0], bounds))
        stops = np.concatenate((bounds, [a.shape[0]]))
        return np.concatenate(
            [
                _seg_seg_full_moments_offedge_swept(
                    seg_l_i[s:e],
                    seg_r_i[s:e],
                    seg_l_j,
                    seg_r_j,
                    float(a[s]),
                    k_array,
                    max_d,
                    n_qp,
                    ek=_ek_cut(ek, slice(s, e), None),
                    ladder=ladder,
                )
                for s, e in zip(starts, stops)
            ],
            axis=3,
        )
    # momwire#1368: one source-tube radius per C++ call, as the single-k twin.
    _src_runs = _ek_src_runs(ek, a) if accel_ok_ek else None
    if _src_runs is not None:
        out = np.empty(
            (
                k_array.shape[0],
                max_d + 1,
                max_d + 1,
                np.asarray(seg_l_i).shape[0],
                len(ek.b_j),
            ),
            dtype=np.complex128,
        )
        seg_l_j, seg_r_j = np.asarray(seg_l_j), np.asarray(seg_r_j)
        for cols, b in _src_runs:
            out[..., cols] = _seg_seg_full_moments_offedge_swept(
                seg_l_i,
                seg_r_i,
                seg_l_j[cols],
                seg_r_j[cols],
                a,
                k_array,
                max_d,
                n_qp,
                ek=_ek_cut(ek, None, cols)._replace(b_j=b),
                ladder=ladder,
            )
        return out
    if accel_ok:
        gl_xi, gl_w = leggauss(n_qp)
        t01 = 0.5 * (gl_xi + 1.0)
        w01 = 0.5 * gl_w
        return _acc.seg_seg_full_moments_bspline_swept(
            np.ascontiguousarray(seg_l_i, dtype=np.float64),
            np.ascontiguousarray(seg_r_i, dtype=np.float64),
            np.ascontiguousarray(seg_l_j, dtype=np.float64),
            np.ascontiguousarray(seg_r_j, dtype=np.float64),
            float(a) * float(a),
            np.ascontiguousarray(k_array),
            int(max_d),
            np.ascontiguousarray(t01, dtype=np.float64),
            np.ascontiguousarray(w01, dtype=np.float64),
        )
    if accel_ok_ek and ladder and _HAVE_BSPLINE_OFFEDGE_SWEPT_EK_TIERED_ACCEL:
        # Every k here answers the phase guard alike for every pair (the
        # split above), so one trim serves the call.
        trimmed = _ladder_for_block(
            ladder, k_array[0], seg_l_i, seg_r_i, seg_l_j, seg_r_j
        )
        tier_t, tier_w, tier_n_qp, tier_ratio = _ladder_arrays(n_qp, trimmed)
        return _acc.seg_seg_full_moments_bspline_swept_ek_tiered(
            np.ascontiguousarray(seg_l_i, dtype=np.float64),
            np.ascontiguousarray(seg_r_i, dtype=np.float64),
            np.ascontiguousarray(seg_l_j, dtype=np.float64),
            np.ascontiguousarray(seg_r_j, dtype=np.float64),
            float(a) * float(a),
            np.ascontiguousarray(k_array),
            int(max_d),
            tier_t,
            tier_w,
            tier_n_qp,
            tier_ratio,
            np.ascontiguousarray(ek.group_i, dtype=np.int64),
            np.ascontiguousarray(ek.group_j, dtype=np.int64),
            float(_ek_radius(ek, a)),
            a_ek_src=_ek_src_radius(ek),
        )
    if accel_ok_ek and not ladder:
        gl_xi, gl_w = leggauss(n_qp)
        t01 = 0.5 * (gl_xi + 1.0)
        w01 = 0.5 * gl_w
        return _acc.seg_seg_full_moments_bspline_swept_ek(
            np.ascontiguousarray(seg_l_i, dtype=np.float64),
            np.ascontiguousarray(seg_r_i, dtype=np.float64),
            np.ascontiguousarray(seg_l_j, dtype=np.float64),
            np.ascontiguousarray(seg_r_j, dtype=np.float64),
            float(a) * float(a),
            np.ascontiguousarray(k_array),
            int(max_d),
            np.ascontiguousarray(t01, dtype=np.float64),
            np.ascontiguousarray(w01, dtype=np.float64),
            np.ascontiguousarray(ek.group_i, dtype=np.int64),
            np.ascontiguousarray(ek.group_j, dtype=np.int64),
            float(_ek_radius(ek, a)),
            a_ek_src=_ek_src_radius(ek),
        )
    return np.stack(
        [
            _seg_seg_full_moments_offedge(
                seg_l_i,
                seg_r_i,
                seg_l_j,
                seg_r_j,
                a,
                # `float(k)` pre-#553; `_k_scalar` returns the identical
                # float for a real sweep and a `complex` for an in-medium
                # one, where `float()` would raise TypeError.
                _k_scalar(k),
                max_d,
                n_qp,
                ek=ek,
                ladder=ladder or None,
            )
            for k in k_array
        ],
        axis=0,
    )


def _offedge_swept_ladder_split(
    seg_l_i, seg_r_i, seg_l_j, seg_r_j, a, k_array, max_d, n_qp, ek, ladder
):
    """The phase-guard partition of a laddered EK sweep (momwire#1362), or
    None when the block needs none.

    The single-k fill answers the per-pair guard (momwire#920) at ITS k: a
    pair passes when both segments have |k| L <= the ceiling. Over a sweep
    the answer can change with k, so the k are grouped by the (row, column)
    masks they produce and each group is one recursive call; within a group
    a block that straddles the guard is split by index, as the single-k
    fill splits it, with the EK labels sliced alongside the segments. What
    is left is a block every pair of which answers the guard alike at every
    k it serves, which `_ladder_for_block` trims exactly.
    """
    if all(n >= _LADDER_PHASE_LIMITED_BELOW for _r, n in ladder):
        return None
    seg_l_i, seg_r_i = np.asarray(seg_l_i), np.asarray(seg_r_i)
    seg_l_j, seg_r_j = np.asarray(seg_l_j), np.asarray(seg_r_j)
    keys = {}
    for kk, k in enumerate(k_array):
        rows_ok = _phase_row_mask(k, seg_l_i, seg_r_i)
        cols_ok = _phase_row_mask(k, seg_l_j, seg_r_j)
        keys.setdefault((rows_ok.tobytes(), cols_ok.tobytes()), []).append(kk)
    nm = max_d + 1
    shape = (k_array.shape[0], nm, nm, seg_l_i.shape[0], seg_l_j.shape[0])
    if len(keys) > 1:
        out = np.empty(shape, dtype=np.complex128)
        for idx in keys.values():
            out[idx] = _seg_seg_full_moments_offedge_swept(
                seg_l_i,
                seg_r_i,
                seg_l_j,
                seg_r_j,
                a,
                k_array[idx],
                max_d,
                n_qp,
                ek=ek,
                ladder=ladder,
            )
        return out
    split = _phase_split_needed(ladder, k_array[0], seg_l_i, seg_r_i, seg_l_j, seg_r_j)
    if split is None:
        return None
    rows_ok, cols_ok = split
    out = np.empty(shape, dtype=np.complex128)
    for ri in (np.flatnonzero(rows_ok), np.flatnonzero(~rows_ok)):
        if ri.size == 0:
            continue
        for cj in (np.flatnonzero(cols_ok), np.flatnonzero(~cols_ok)):
            if cj.size == 0:
                continue
            out[:, :, :, ri[:, None], cj[None, :]] = (
                _seg_seg_full_moments_offedge_swept(
                    seg_l_i[ri],
                    seg_r_i[ri],
                    seg_l_j[cj],
                    seg_r_j[cj],
                    a[ri] if np.ndim(a) else a,
                    k_array,
                    max_d,
                    n_qp,
                    ek=_ek_cut(ek, ri, cj),
                    ladder=ladder,
                )
            )
    return out


def _same_edge_corr(A_st_w, A_reg_w, J_win):
    """`(A_st_w + A_reg_w) - J_win`, the same-edge correction's combine.

    In parallel C++ where the operands have the types it is written for (real
    static moments, complex regular part and off-edge block), which is every
    caller today; numpy otherwise, and as the reference (momwire#1441).
    """
    if (
        _SAME_EDGE_GLUE_ACCEL
        and _HAVE_SAME_EDGE_GLUE_ACCEL
        and A_st_w.dtype == np.float64
        and A_reg_w.dtype == np.complex128
        and J_win.dtype == np.complex128
        and A_st_w.shape == A_reg_w.shape == J_win.shape
    ):
        return _acc.same_edge_corr_combine(A_st_w, A_reg_w, J_win)
    return (A_st_w + A_reg_w) - J_win
