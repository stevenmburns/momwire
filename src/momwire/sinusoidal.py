"""NEC2-style sinusoidal-basis MoM for wires (Section III of the NEC2
Theory Manual, Burke & Poggio 1981 — see `docs/sinusoidal_basis_design.md`).

This is an OPTIONAL solver alongside `BSplineSolver` (the default). The
sinusoidal basis is what NEC2 / PyNEC / nec2c use; reproducing it in momwire
lets us isolate which parts of NEC's pulse-basis convergence behaviour are
intrinsic to the basis itself versus its kernel / source / junction
treatment.

Scope (deliberately narrow):
  * Free space, PEC-image ground (`ground_z`), NEC-style reflection-
    coefficient finite ground (`ground_z` + `ground_eps`, matching NEC's
    IPERF=0 approximation), or Sommerfeld/Norton finite ground
    (`ground_model="sommerfeld"`, the same C2-image + interpolated
    smooth-remainder decomposition BSplineSolver uses — see
    docs/sommerfeld-everywhere-plan.md Phase 2).
  * Thin-wire kernel (Eqs 73-79), no extended thin-wire / current-element.
  * Delta-gap "applied-E" source (Eq 187) on a single basis function.
  * Per-wire radius (stevenmburns/momwire#147): `wire_radius` is a scalar
    or a length-n_wires sequence. Mixed radii follow NEC2's per-segment
    convention — the basis end-condition constants use each segment's own
    radius (nec2c TBF), and the thin-wire kernel keeps the source current
    a filament on the source axis while enforcing the boundary condition
    on the OBSERVER segment's surface (EFLD's rh = sqrt(rho² + a_obs²)).
    The scalar-radius C++ field-tensor kernels serve mixed radii one
    constant-radius observer-row run at a time (`_radius_runs`).
  * Free wire ends use the X_i = 0 zero-current condition (the more
    physical J_1/J_0 end-cap condition is negligible for thin wires).
    A wire end lying IN an active ground plane is instead ground-
    connected (#151): NEC's tbf ground path — the plane side's P-sum
    gains the segment's own atom and the image-side extension folds
    back onto the segment with the sin term mirrored, so basis + image
    carry current continuously through the plane. Junctions AT the
    plane follow NEC's conect(): each member is ground-connected
    independently, with no inter-wire junction entries.
"""

import cmath
import contextlib
import math
import time
import warnings
from collections import namedtuple
from dataclasses import dataclass


import numpy as np

from . import (
    _below_interface,
    _crossing_fill,
    _features,
    _fill_report,
    _feed_snap,
    _field_ground,
    _ground_mirror,
    _ground_refl,
    _ground_spec,
    _medium_spec,
    _mirror_symmetry,
    _near_interface,
    _nec2_end_cap,
    _nec2_far_approx,
    _near_surface,
    _rotational_symmetry,
    _schedule,
    _sinusoidal_nec4,
    _sommerfeld,
    _sommerfeld_below,
    _sommerfeld_transmitted,
    _wire_loading,
    _wire_spec,
)
from . import _mesh_walk
from ._identity_memo import IdentityMemo, frozen_tuple
from . import bspline as _bspline
from . import _lapack
from .bspline import SINGULAR_ENRICHMENT_NEVER
from ._accel import acc as _acc
from ._cancel import _Cancelable
from ._capabilities import Capabilities
from ._element_currents import _ElementCurrents
from ._port_solution import (
    PortSolution,
    _SweptPortSolutions,
    port_impedances,
    refuse_undriven,
)
from ._quadrature import leggauss
from ._stable import asinh_diff
from ._stable import expm1_neg_j as _expm1_neg_j
from ._stable import expm1_neg_j_from_half as _expm1_neg_j_from_half
from ._vec3 import norm3

# The geometry tables of the structure last solved, held by the
# identity of its prepared mesh's frozen polylines (`_identity_memo`) so a
# solver per FR step of one deck builds them once. Two entries: the deck being
# served and, in a resident daemon, the one before it. Entries hold strong
# references to their polylines, so an id in a key is never another array's.
_GEOMETRY_MEMO = IdentityMemo(size=2)

_HAVE_FIELD_TENSOR = _acc is not None and hasattr(_acc, "sinusoidal_field_tensor")
# The opt-in `nec2_far_approx` (NEC-2's interaction approximation): the
# reduced kernels with the far pairs lumped, and the overlay every other
# kernel's tensors take (`_sinusoidal_far_core.cpp`).
_HAVE_FIELD_TENSOR_FAR = _acc is not None and hasattr(
    _acc, "sinusoidal_field_tensor_far"
)
# momwire#1222: the complex-k twin of `sinusoidal_field_tensor`, both shape
# sets, per-observer radius. What the point-matched buried serve fills with.
_HAVE_FIELD_TENSOR_CPLX = _acc is not None and hasattr(
    _acc, "sinusoidal_field_tensor_cplx"
)
# momwire#1849 (the opt-in feature `point_cplx_staged`): the complex twin's
# folded tensor on the complex Galerkin fill's staged rows.
_HAVE_POINT_CPLX_STAGED = _acc is not None and hasattr(
    _acc, "point_field_tensor_cplx_staged"
)
_HAVE_FIELD_TENSOR_REFL = _acc is not None and hasattr(
    _acc, "sinusoidal_field_tensor_refl"
)
# momwire#258 changed both extended-kernel entry points' signatures: EKSCX's
# IRA is now decided per source-observer PAIR inside the kernel, so they no
# longer take the build-wide `want_swapped` scalar #245 passed. A stale
# extension still EXPORTS both symbols under the old arity, and calling one
# with the new argument list is a TypeError rather than a graceful fallback —
# so presence of the symbol is no longer enough to claim the capability. The
# module-level flag below is what says "this build speaks the per-pair
# signature"; without it the EK paths take the numpy reference, which carries
# the same per-pair fix.
_EK_IRA_PER_PAIR = _acc is not None and bool(getattr(_acc, "ek_ira_per_pair", False))
# momwire#1644: the NEC-4 dialect's kernel (`_sinusoidal_nec4`).
_HAVE_FIELD_TENSOR_NEC4 = _acc is not None and hasattr(
    _acc, "sinusoidal_field_tensor_nec4"
)
_HAVE_FIELD_TENSOR_EK = (
    _acc is not None
    and hasattr(_acc, "sinusoidal_field_tensor_ek")
    and _EK_IRA_PER_PAIR
)
_HAVE_FIELD_TENSOR_EK_REFL = (
    _acc is not None
    and hasattr(_acc, "sinusoidal_field_tensor_ek_refl")
    and _EK_IRA_PER_PAIR
)
# momwire#1905 item 2: the four real-k tensors above take `a_rows`, one
# observer radius per row, so mixed per-wire radii are one call instead of
# one per constant-radius run (`_radius_runs`) and a concatenate of the
# parts. Row m is the scalar call's arithmetic at a = a_rows[m], to the bit:
# the kernels read the radius only as its square, per row, and the runs'
# scalar is the same double (`float(a_seg[s])`).
_HAVE_A_ROWS = _acc is not None and bool(
    getattr(_acc, "sin_field_tensor_a_rows_1905", False)
)

_EULER_GAMMA = 0.5772156649015329

# Degenerate-geometry guard for the #282 contact-charge kernel: a
# collocation point sitting exactly ON the contact node (a zero-length
# segment) would otherwise divide by zero building p̂.
_CONTACT_TINY = 1e-30

# Threshold for dense vs sparse assembly in `_assemble_Z`. Below this N
# the BLAS overhead on a tiny matrix loses to dense matmul; above it the
# O(N³) zgemm cost on a mostly-zero matrix loses to CSC sparse matmul.
# Measured crossover on Kaby Lake R / OpenBLAS-pthreads ≈ 60.
_DENSE_ASSEMBLY_THRESHOLD = 60

# kΔ below which `_assemble_Z` switches to the well-scaled shape set
# {1, sin kξ, cos kξ − 1} instead of NEC's literal {1, sin kξ, cos kξ}
# (stevenmburns/momwire#606).
#
# The two are the same fill in exact arithmetic. In float64 the literal one
# forms `Φ_c @ M_A + Φ_co @ M_C` where A ≈ −C and Φ_co → Φ_c as k → 0, so an
# O((kΔ)²) answer comes out of O(1) terms: a relative error of ~8ε/(kΔ)²,
# measured at exactly that scaling over four decades on the #606 deck.
#
# The threshold is set where that error crosses ~1e-9, because 1e-9 is where
# the OTHER factor starts to matter: an electrically tiny structure carries
# cond(Z) ≳ 1e7 (measured 8.6e7 on the #606 deck), and 1e-9 × 1e8 is a
# percent. Solving 8ε/(kΔ)² = 1e-9 gives kΔ = 1.3e-3; rounded to 1.5e-3.
#
# Deliberately NOT set at the merely-visible boundary. A half-wave dipole at
# N=801 sits at kΔ = 3.8e-3 and carries the 1.2e-10 fill error #203 measured
# and accepted; its cond is ~1e4, so that error is worth 1e-6 in the answer
# and the literal spelling is fine. Pulling such a deck onto the well-scaled
# path would cost it the C++ kernel — 70 % of a single-k solve at N ≳ 80 —
# to fix digits nothing was reading.
#
# Above the threshold nothing changes: the literal path keeps NEC's spelling
# and the C++ kernels, and is bit-identical to the pre-#606 fill. Below it the
# well-scaled path costs the accelerator (the kernels transcribe literal-cos
# only), which is affordable exactly where it is engaged — electrically tiny
# structures are small-N by construction.
_WELL_SCALED_KD = 1.5e-3

# Complex entries per observer chunk of the Sommerfeld remainder evaluator
# (`_field_tensor_sommerfeld_remainder`): the grid interpolation's block is
# (rows, N·n_qp_sommerfeld), so this caps it at 8 MB whatever the mesh.
# Named rather than inline since momwire#332 unit D gave the evaluator a
# streaming outlet — the chunk is now the granularity a consumer reduces at,
# so a gate has to be able to shrink it. Value unchanged.
_REMAINDER_CHUNK_ELEMS = 1 << 19

# momwire#1224: the replay's source-node reduction ("snq,mnq->smn") in C++,
# in einsum's own arithmetic (equal as uint64 where numpy's einsum is the
# unfused scalar loop, as on x86-64 wheels), threaded over observer rows.
# False keeps numpy's einsum, the reference it is gated against. Tests flip
# it; nothing else should.
_REPLAY_REDUCE_ACCEL = _acc is not None and hasattr(_acc, "remainder_shape_reduce")

# The extended-kernel payload `_field_components_bcast` takes on its GALERKIN
# path (momwire#246), as distinct from the point-matched path's plain
# `(src_a, ind1, ind2)` triple:
#
#   src_a     the source segments' radius — the `a` of NEC Eq 89's factor,
#             broadcastable against the field tables;
#   eligible  a boolean mask, broadcastable the same way, that is True on the
#             pairs the SYMMETRIC pair rule extends (coaxial + equal radius,
#             momwire#249 §4), or None meaning "every pair in this block".
#
# The two payloads are different types on purpose: the point-matched triple
# carries NEC's PER-END IND1/IND2 gating codes, which have no meaning under a
# pair rule (per-end gating is not symmetric in i↔j, and ‖G−Gᵀ‖/‖G‖ is a
# load-bearing invariant of the Galerkin fill). Handing either payload to the
# other path raises rather than silently serving the wrong tables.
#
# `n_panels` picks the delta quadrature's density (see `_ek_delta_rule`): 1,
# the default, is the FAR tier, and the Galerkin near-pair path raises it.
_EKPairs = namedtuple("_EKPairs", "src_a eligible n_panels", defaults=(1,))

# Gauss-Legendre nodes per panel for the EK delta quadrature (momwire#246).
#
# The delta kernel is analytic on the integration path — its nearest
# singularity is the reduced kernel's own ζ = ±jρ, off the real axis by a full
# wire radius, and at ζ = 0 itself it is merely ¼·G_red(a). But "off the real
# axis by ρ" is the whole story only once the path is measured in units of ρ:
# in ξ the feature is a spike of WIDTH ρ inside a segment of half-length H, so
# a plain rule's accuracy is set by ρ/H and collapses on exactly the pairs a
# fill cares most about — the self pair and its neighbours, where the observer
# sits ON the source segment. `_folded_ek_delta_fields` therefore integrates in
# the sinh-mapped variable ζ = ρ·sinh t, in which R = ρ·cosh t and the spike is
# O(1) wide whatever ρ/H is; what is left is a bounded interval whose half
# width grows only like ln(2H/ρ), covered by splitting it into `n_panels`
# equal panels of this many nodes each.
_N_QP_EK_DELTA = 16

# Panels for the NEAR tier — the pairs whose observer can sit on or beside the
# source segment. One panel per unit of mapped half-width is what the measured
# box needs (Δ/a from 1 to 500 at ≤2e-10 of the reduced const field, 8 panels);
# far pairs, whose mapped interval is short and holds no spike at all, are
# converged on one panel and take the default.
_N_PANEL_EK_DELTA_NEAR = 8

# Reused by `_reject_junction_ports` (the raise) and `capabilities.refusals`
# below — one message, not a copy in each.
_JUNCTION_PORTS_REFUSAL = (
    "junction_ports are not supported on SinusoidalSolver: the "
    "sinusoidal basis enforces KCL identically, so a node-current "
    "port is outside its span (momwire#177; same limitation as "
    "NEC-2). Use BSplineSolver, or do what NEC requires: mesh a "
    "short bridge wire across the gap and gap-feed it"
)

# `_build_geometry`'s blanket below-the-plane sentence (momwire#792). No
# class in this family reaches it since momwire#1222 — both serve a buried
# deck (`_serves_buried`) and refuse what they cannot fill by the narrower
# names `_medium_spec.wire_media` and `_wire_media` raise — so it is declared
# on no capability row. It stays for a subclass that switches the serve off,
# which is what the scan's `_serves_buried()` guard is for.
_BURIED_REFUSAL = (
    "{cls} has no buried fill. The momwire#553 buried serve - a direct, an "
    "image and a Sommerfeld-remainder block evaluated in the lower medium at "
    "k_m = k0*sqrt(eps_tilde) - is written for BSplineSolver's testing side "
    "only, and this family has no in-medium kernel at all: every fill here "
    "takes the free-space wavenumber and reaches the ground through an image "
    "or a reflection weight above the interface. A wire below the plane is a "
    "LEGAL deck - solve it with BSplineSolver over ground_model='sommerfeld' "
    "- or raise the wire clear of the plane"
)

# momwire#1222 (#1220 stage 1): the point-matched lane serves wholly-buried
# and DETACHED decks; a buried wire JOINED to an above one in the plane is the
# crossing node, which is #1220 stage 2. Named, with the routes that serve it.
_CROSSING_JUNCTION_REFUSAL = (
    "SinusoidalSolver serves wires wholly below the interface and DETACHED "
    "decks (above and buried wires with no junction in the plane), but not yet "
    "a junction joining the two media: the point-matched crossing node needs "
    "its own basis condition (I continuous, I'_above = I'_below/eps_tilde), "
    "which is momwire#1220 stage 2. Solve this deck with "
    "SinusoidalGalerkinSolver or BSplineSolver, which both serve the crossing "
    "junction, or leave the buried wires detached"
)

# #1220 stage 2's scope (momwire#1223, decision 6): the point-matched
# crossing node serves ONE two-member crossing per deck until the multi-node
# and hub decks are measured. Named, with the routes that serve them.
_CROSSING_MULTI_NODE_REFUSAL = (
    "SinusoidalSolver serves one crossing node per deck (momwire#1223 stage 2); "
    "a deck with several has not been measured on the point-matched lane yet. "
    "Solve it with SinusoidalGalerkinSolver or BSplineSolver, which serve it"
)
_CROSSING_HUB_REFUSAL = (
    "SinusoidalSolver serves a crossing node joining exactly two members, one "
    "above and one below the interface (momwire#1223 stage 2); a buried hub has "
    "not been measured on the point-matched lane yet. Solve it with "
    "SinusoidalGalerkinSolver or BSplineSolver, which serve it"
)
# momwire#1223 option A (Steve, 2026-09-27): the imposed node condition
# I'_above = I'_below/eps~ is the quasi-static charge match for a crossing
# NORMAL to the plane. SG, which imposes nothing, converges to that ratio on a
# rod and to a larger one as the node leans. Measured against B-spline and SG
# at n = 321 (the two agree to 0.002 %), the point-matched R offset from the
# rod tracks the SUM of the two members' tilts off the normal, not either one:
# -0.2 % at 15 deg, -0.6..-0.8 % at 30, -1.4..-1.9 % at 45, -3.2..-3.8 % at
# 60 (a straight wire tilted 30 deg through the plane among them), and it
# shrinks only slowly under refinement. So the lane serves a node whose tilts
# sum to at most this; past it the deck is refused by name and routed to the
# lanes whose node slope emerges from the solution.
_CROSSING_TILT_SUM_MAX_DEG = 30.0
_CROSSING_OBLIQUE_REFUSAL = (
    "SinusoidalSolver serves a crossing node whose two members' tilts off the "
    f"interface normal sum to at most {_CROSSING_TILT_SUM_MAX_DEG:g} degrees "
    "(momwire#1223 stage 2): its imposed node condition, I'_above = "
    "I'_below/eps_tilde, is the charge match for a wire crossing the plane "
    "normally, and a node that leans converges to a different slope ratio, "
    "leaving an impedance error that grows with the lean and does not refine "
    "away. Solve it with SinusoidalGalerkinSolver or BSplineSolver, whose node "
    "slope emerges from the solution"
)
# momwire#1630: the TWO-RADIUS crossing node (one radius above the interface,
# another below) is served by SG and bspline on the U5 rule, and refused here
# by measurement, not by omission. On a 1-radial buried hub at 14 MHz, soil
# 13/0.005, every response to a radius change is measured against NEC-5 (the
# node's own gap cancels in the difference): thickening the vertical 1 -> 19 mm
# moves NEC-5 by -6.8+7.9j ohm, SG by -7.2+8.3j and this lane by -54.7+34.4j;
# thinning the buried wires 1 -> 0.25 mm moves NEC-5 by +19.9-6.7j, SG by
# +20.1-7.0j and this lane by -2.4+1.2j. No placement of the cross rows' radius
# puts it right (`scratch/1630-two-radius/`). The cause sits below the
# crossing: this lane's ordinary radius-STEP junction misses NEC in free space
# too (a 0.5/1 mm step dipole: -8.9j / -1.2j ohm at 20 / 40 segments a half,
# against NEC-4.2's -28.1j / -26.6j and NEC-5's -34.7j; momwire#1632), and
# the crossing's two-k recipe is built on it. NEC-4.2 cannot adjudicate the node either: its
# crossing junction is discontinuous in the radius ratio (1.1 mm on 1 mm moves
# its X by -340 ohm where NEC-5 moves 0.5).
_CROSSING_TWO_RADIUS_REFUSAL = (
    "SinusoidalSolver does not serve a TWO-RADIUS crossing node (one wire "
    "radius above the interface and another below, momwire#1630): measured "
    "against NEC-5, this lane's impedance responds to the node's radii with "
    "the physics swapped -- the buried wires' radius barely moves it and the "
    "above wire's moves it several times too far -- because its radius-step "
    "junction misses NEC even in free space (momwire#1632). Solve it with "
    "SinusoidalGalerkinSolver or BSplineSolver, which serve the two-radius "
    "node and track NEC-5's radius response to under 0.5 ohm, or give every "
    "wire one radius"
)
# No pair-count cap on the point-matched crossing block (momwire#1224 perf
# item 5). Stage 2 refused past 4 M observer x source-node pairs per
# direction because its route held every pair's kernels at once; the cap
# outlived that route (invl x32, 15.1 M pairs a direction, solved bit-
# identically with it lifted). What the block holds now, per direction: one
# observer chunk's working set (`_POINT_CHUNK_PAIRS`), the values of the
# unique rows live in the current evaluation tile (`_POINT_TILE_PAIRS`), and
# per-grid bookkeeping that still scales with the grid -- 4 B of pair id per
# pair and ~40 B per unique row (the rows themselves and their tile slots).
# A direction has at most N^2/4 pairs, so that is at most ~1 B + ~10 B per
# entry of the 16 B-per-entry Z the fill already holds, and the work is
# O(pairs) like the fill's. A cap would bound nothing Z does not; measured
# at invl x32 the process peak is 1.3 GB against Z's 0.55 GB.

# No node_gaps kwarg exists on this solver at all (unlike BSplineSolver /
# SinusoidalGalerkinSolver) — passing one is a plain TypeError, not a
# NotImplementedError, so there is no raise to reuse this from.
_NODE_GAPS_REFUSAL = (
    "node_gaps are not accepted by SinusoidalSolver: the point-matched "
    "basis has no node-gap treatment (see SinusoidalGalerkinSolver or "
    "BSplineSolver, which both do)"
)

# `_build_geometry` resolves a `feeds` arclength to the nearest segment
# CENTRE, so a caller that names a knot is answered half a segment away
# without anything being raised (momwire#611).  There is no constructor
# refusal to reuse this from, because the snap is not an error in this
# family's own terms: the segment gap IS the point gap at the only
# resolution collocation has (`_reject_point_feed_model`, momwire#212).
#
# What it is not is the KNOT gap a node-addressing dialect asks for, and
# under point matching there is nothing to offer instead.  TWO DIFFERENT
# failures live here and it is worth keeping them apart, because only one
# of them is this cell's:
#
#   * a zero-width gap AT a match point — `feed_model="point"` on this
#     class — is δ(s_m − s₀) with s₀ = s_m, so δ·δ and the pairing is
#     undefined.  That is `_reject_point_feed_model`'s (momwire#212).
#   * a zero-width gap at a KNOT is not at a match point at all: the match
#     points ARE the segment centres and a knot is a segment boundary, so
#     E_app(s_m) = V·δ(s_m − s₀) = 0 in EVERY row and the RHS is the
#     unexcited problem.  That is momwire#177's observation — the one
#     `SinusoidalGalerkinSolver._node_cut_vectors` quotes as "point-samples
#     to nothing at any collocation point" — and it is this cell's.
#
# Either way the refusal is PERMANENT for this class, but a reader who is
# told δ·δ will go looking for a regularization, and #212 §17 already ran
# every one of those to its dead end.  Zero rows are not a regularization
# problem; they are the absence of an excitation.
#
# The Galerkin subclass overrides this with its own (momwire#648), because
# its pairing collapses the same delta to −V·f_i(s₀) and only the plumbing
# is missing.
_KNOT_FEEDS_REFUSAL = (
    "knot feeds are not served by SinusoidalSolver: a delta gap in this "
    "family lands on the nearest segment CENTRE, so a source named at a "
    "knot is solved half a segment away from where it was asked for. "
    "Point matching admits no gap at a knot to offer instead — the match "
    "points are the segment centres, so a delta at a knot point-samples to "
    "nothing in every row and the RHS is the unexcited problem "
    "(momwire#177). Use BSplineSolver or RazorSolver, whose gaps land on "
    "the knot named"
)


# momwire#995: the fill's operating point is (k, eta), and both are ARGUMENTS.
# Filling at an in-medium (complex) k while the closed forms read AIR's eta is
# wrong by |eta_0/eta_m| (4.27x at soil A / 7 MHz) and solves to a plausible
# number, which is how #980 D2's below quadrant came out 3.4x wrong. So a
# complex k with no eta is refused rather than defaulted.
_ETA_REQUIRED = (
    "a sinusoidal fill at a complex (in-medium) wavenumber must be handed that "
    "medium's wave impedance as `eta=` (momwire#995): the default is the "
    "solver's own free-space eta, and filling at k_m with it is wrong by "
    "|eta_0/eta_m| with no failure"
)


# Observer columns per product in `_reduce_phi_band`'s sparse regime
# (momwire#1290). A tile's transposed Φ rows and its products are N × 32
# complex (1.4 MB at N = 2816), so the transpose, the three products and the
# sum stay in cache instead of streaming Φ-sized arrays through memory.
# Measured on Haswell, free-space 8-dipole array, N = 2816, whole solve:
# 8 columns 1.17 s, 16 1.16, 24-32 1.03-1.05, 48 1.10, 64 1.14; the
# whole-band scipy spelling 1.59 s. The value moves no bits (see
# `_reduce_phi_band`); it is a speed knob only.
_REDUCE_TILE = 32


# The sparse-regime reduction in C++ (`reduce_phi_band`, momwire#1905) when
# the accelerator carries it: scipy's `csr_matvecs` order, element by element,
# threaded over observer rows. False routes every call through the scipy
# tiles below, the reference the kernel is gated against bit for bit
# (tests/test_sin_phi_reduce_1905.py).
_PHI_REDUCE_ACCEL = True
# Every platform. On x86-64 the kernel is scipy's arithmetic to the bit
# (scipy's complex multiply-add is unfused there). On arm64 scipy's build
# contracts it to FMA and the kernel, compiled with -ffp-contract=off, does
# not, so the two differ at round-off; the gates there hold a tolerance and
# report the measured drift (tests/phi_reduce_drift.py, PR #1909).
_HAVE_PHI_REDUCE_ACCEL = _acc is not None and bool(
    getattr(_acc, "phi_reduce_1905", False)
)


# momwire#2069: the fill's rows with the contraction fused into the kernel
# (`_acc.sinusoidal_fill_rows`), where the band would take the real-k C++
# kernel at the literal shapes and `reduce_phi_band`'s sparse route: free
# space or a PEC image, either kernel. Each observer row's Φ is computed into
# one thread's buffer and contracted there, in `reduce_phi_band`'s order, so
# no Φ band exists and Z's bits are the two-pass fill's
# (`SinusoidalSolver._fused_fill_rows`). False takes the two-pass fill, the
# reference the fused one is gated against bit for bit
# (tests/test_sin_fill_rows_2069.py).
_FILL_ROWS_ACCEL = True
_HAVE_FILL_ROWS = _acc is not None and bool(getattr(_acc, "sin_fill_rows_2069", False))
# momwire#2082 step 1: the same rows with `nec2_far_approx` on (the kernel's
# `far_r`), the bits of the two-pass far route (`_far_field_tensor`'s
# `sinusoidal_field_tensor_far`, then `reduce_phi_band`). The reduced kernel
# only; under the extended kernel the far pairs are overlaid on the shipped
# tensors (`_far_overlay`), which keeps the two-pass band.
_HAVE_FILL_ROWS_FAR = _acc is not None and bool(
    getattr(_acc, "sin_fill_rows_far_2082", False)
)


def _phi_reduce_takes(Phi, Ms, out):
    """Whether `_acc.reduce_phi_band` can take this band: complex128 rows
    that are contiguous, CSC Ms with complex128 data whose shape matches."""
    import scipy.sparse

    if not (_PHI_REDUCE_ACCEL and _HAVE_PHI_REDUCE_ACCEL):
        return False
    if out.ndim != 2 or out.dtype != np.complex128:
        return False
    n, cols = out.shape
    if cols > 1 and out.strides[1] != 16:
        return False
    for P, M in zip(Phi, Ms):
        if P.ndim != 2 or P.dtype != np.complex128 or P.shape[0] != n:
            return False
        if P.shape[1] > 1 and P.strides[1] != 16:
            return False
        if not isinstance(M, scipy.sparse.csc_matrix) or M.dtype != np.complex128:
            return False
        if M.shape != (P.shape[1], cols):
            return False
    return True


def _reduce_phi_rows_in_place(Phi, Ms, band):
    """`Φ₀@M₀ + Φ₁@M₁ + Φ₂@M₂`, `(x = A; x += B; x += C)`, written into
    `Phi[0]`'s storage band by band of `band` observer rows; returns that
    array, which is then Z (momwire#1224).

    A band is the same bits as the same rows of the whole product because
    `_reduce_phi_band`'s every output element is its own reduction over
    its column's stored entries, with nothing on that path depending on
    how many observer rows ride along (argued there). A band is therefore
    a residency change, not a reassociation — the argument `_assemble_Z`
    makes for its fill chunks, which is bit-equal at every chunk size in
    the sparse regime.

    Writing into Φ₀: a tile's product has copied its Φ₀ rows before it is
    written back, and no later tile or band reads them, so the rows are
    free once their own product exists. The whole reduction thus runs
    beside the three Φ alone, instead of beside two more Z.

    A DENSE `Ms[i]` (N < `_DENSE_ASSEMBLY_THRESHOLD`) goes to BLAS zgemm,
    whose k-blocking can follow the row count; the caller passes
    `band = N` there, which is the whole-matrix call unchanged.
    """
    out = Phi[0]
    n = out.shape[0]
    for r0 in range(0, n, band):
        r1 = min(r0 + band, n)
        _reduce_phi_band([P[r0:r1] for P in Phi], Ms, out[r0:r1])
    return out


def _reduce_tiles(n):
    """`_REDUCE_TILE`-column tiles over `n` observer rows, as (start, stop),
    none ONE row wide unless `n` is: scipy routes a one-column operand to
    `csr_matvec`, not `csr_matvecs`, so a one-row tile would change which
    routine sums its elements. A ragged last row joins the tile before it,
    and a tile is never asked to be narrower than 2."""
    starts = list(range(0, n, max(2, _REDUCE_TILE)))
    if n > 1 and n - starts[-1] == 1:
        starts.pop()
    return zip(starts, starts[1:] + [n])


def _reduce_phi_band(Phi, Ms, out):
    """`out[...] = Φ₀@M₀; out += Φ₁@M₁; out += Φ₂@M₂` over one band of
    observer rows — the one spelling `_assemble_Z`,
    `_reduce_phi_rows_in_place` and the fused mixed fill
    (`_assemble_Z_mixed`) reduce with, so they cannot drift apart. `out`
    may be `Phi[0]` itself: each tile's rows are copied out of it before
    they are written back.

    Above the dense threshold each `Ms[i]` is a `scipy.sparse.csc_matrix`,
    and `ndarray @ csc` is scipy's `(Mᵀ @ Φᵀ)ᵀ`: `Mᵀ` is CSR over the same
    arrays, `Φᵀ` is copied C-ordered, and `csr_matvecs` walks Mᵀ's rows
    doing `y[j, :] += a · x[n, :]` over the vector axis — which is Φ's
    OBSERVER axis — into a zeroed result. So each output element is its own
    zero plus its column's stored entries in CSR order, one multiply-add
    each, and nothing depends on how many observer columns ride along.

    That routine is what runs here, called on `Mᵀ` directly, per tile of
    `_REDUCE_TILE` observer rows (momwire#1290): the same function on the
    same operands in the same order, so each product element is scipy's to
    the bit — no reduction is rewritten, and no other library's summation
    or FMA contraction is introduced. A tile is a narrower vector axis,
    which every band height already is; that the axis's width moves no bits
    is what the banded-fill gates hold on each CI platform. What changes is
    only where the data lives. The three products are summed `(A + B) + C`
    in the tile's transposed space — elementwise adds, the same IEEE
    operations as `out = A; out += B; out += C` — and the sum is written
    back transposed once. The whole-band spelling made a Φ-sized transposed
    copy per product (`ravel`), a Φ-sized result, and a strided assignment
    plus two strided `+=` into `out`: 0.67 s of a 1.40 s profiled solve at
    N = 2816 on Haswell, against 0.22 s for the tiles.

    When the accelerator carries it (momwire#1905), the sparse regime runs
    as `_acc.reduce_phi_band` instead: the same arithmetic, written out —
    each output element a zero plus its column's stored entries in stored
    order, one unfused `complex_wrapper` multiply-add each, then
    `(A + B) + C` — over all observer rows at once, threaded over them. A
    row reads only its own Φ rows, and its sums are buffered before they are
    written, so `out` may still be `Phi[0]`. The tiles above are only where
    scipy's operands live, so the kernel needs none; they remain the route
    for anything it cannot take (`_phi_reduce_takes`) and when the
    accelerator is absent. scipy's tiles ran on one thread: 0.44 s of a
    0.79 s fill at 8 threads on the 4,392-segment ELT whip.

    A DENSE `Ms[i]` (N < `_DENSE_ASSEMBLY_THRESHOLD`) goes to BLAS zgemm,
    whose k-blocking follows the operand shape, so it is reduced whole
    band, exactly as written above.
    """
    import scipy.sparse

    if not scipy.sparse.issparse(Ms[0]):
        out[...] = Phi[0] @ Ms[0]
        out += Phi[1] @ Ms[1]
        out += Phi[2] @ Ms[2]
        return out
    if _phi_reduce_takes(Phi, Ms, out):
        args = []
        for M in Ms:
            args += [M.indptr, M.indices, M.data]
        _acc.reduce_phi_band(out, Phi[0], Phi[1], Phi[2], *args)
        return out
    MT = [M.T for M in Ms]  # CSR views over the CSC arrays, no copy
    for a, b in _reduce_tiles(out.shape[0]):
        R = MT[0] @ np.ascontiguousarray(Phi[0][a:b].T)
        R += MT[1] @ np.ascontiguousarray(Phi[1][a:b].T)
        R += MT[2] @ np.ascontiguousarray(Phi[2][a:b].T)
        out[a:b] = R.T
    return out


def _complex_k(k):
    """Whether `k` is an in-medium (complex) wavenumber — momwire#980.

    A buried segment's basis and fields live at k_m = k₀·√ε̃, Im k_m ≤ 0. The
    numpy closed forms are analytic in k and serve it unchanged once the
    real-only casts are gone (this is the seam the #980 spike measured: SG at
    k_m against bspline's infinite-medium solve to 6e-9 at N=161). The C++
    kernels take `double k`, so every accelerator gate on the fill path also
    asks this and takes the numpy reference path for a complex k, exactly as
    it does when the accelerator is absent — `float(k)` on a complex raises
    rather than truncating, so a gate that forgot would fail loudly, not
    silently.
    """
    return bool(np.iscomplexobj(k))


def _sin_minus_arg(u):
    """sin(u) − u to full relative precision.

    The literal difference loses everything below u²/6 relative, which is the
    whole answer for the segment half-angles this solver works at (u = kΔ/2 ≈
    1.9e-3 at N=801 on the half-wave dipole → ε·6/u² = 3.6e-10 relative). The
    Taylor series has no cancellation at all — every term is smaller than the
    last — so it is exact where the subtraction is worst; above u ≈ 0.1 the
    subtraction costs at most 6ε/u² = 1.3e-13 and the series would need more
    terms, so that is where the two swap.
    """
    u = np.asarray(u)  # complex-safe (#980): float in, float64 out unchanged
    u2 = u * u
    series = (
        -(u * u2)
        / 6.0
        * (1.0 - u2 / 20.0 * (1.0 - u2 / 42.0 * (1.0 - u2 / 72.0 * (1.0 - u2 / 110.0))))
    )
    return np.where(np.abs(u) < 0.1, series, np.sin(u) - u)


def _abs_shape_integrals(k, h):
    """The |I|² family's integrals over ξ ∈ [−h/2, h/2], each to full
    relative precision, for real or complex k (momwire#1323):

        (∫(cos kξ − 1), ∫|sin kξ|², ∫|cos kξ − 1|², ∫|cos kξ|²).

    They are the conjugated siblings of
    `sinusoidal_galerkin._loading_integrals`, for the power readouts. With
    G(c) = ∫(cos cξ − 1) dξ = h·T(ch/2), T(u) = sin(u)/u − 1 = S(u)/u
    (`_sin_minus_arg`, so nothing is subtracted), and k ± k̄ = 2 Re k, 2j Im k:

        ∫|sin kξ|²       = ½·[G(k − k̄) − G(k + k̄)]
        ∫|cos kξ|²       = h + ½·[G(k − k̄) + G(k + k̄)]
        ∫|cos kξ − 1|²   = ½·[G(k − k̄) + G(k + k̄)] − 2·Re G(k)

    G(k − k̄) ≥ 0 and G(k + k̄) ≤ 0, so the first is a sum of same-signed
    terms. The last still cancels -- every G is O(|k|²h³) and the answer
    O(|k|⁴h⁵) -- so below |k|h/2 = 0.25 it is its own double Taylor series,

        h·Σ_{m,n≥1} (−1)^{m+n} z^m z̄^n / ((2m)!·(2n)!·(2(m+n) + 1)),
        z = (kh/2)²,

        cut at m, n ≤ 7 (the first omitted term is under 1e-20 of the sum
    there). At real k these are `_loading_integrals`' three, and h/2 +
    sin(kh)/2k.
    """
    k = np.asarray(k, dtype=np.complex128)
    h = np.asarray(h, dtype=np.float64)

    def g_of(c):
        u = 0.5 * c * h
        u2 = u * u
        series = (
            -u2
            / 6.0
            * (
                1.0
                - u2 / 20.0 * (1.0 - u2 / 42.0 * (1.0 - u2 / 72.0 * (1.0 - u2 / 110.0)))
            )
        )
        safe = np.where(u == 0, 1.0, u)
        return h * np.where(np.abs(u) < 0.1, series, _sin_minus_arg(u) / safe)

    g_k = g_of(k)
    g_d = np.real(g_of(k - np.conj(k)))
    g_s = np.real(g_of(k + np.conj(k)))
    i_ss = 0.5 * (g_d - g_s)
    i_cc = h + 0.5 * (g_d + g_s)
    z = (0.5 * k * h) ** 2
    zc = np.conj(z)
    series = np.zeros(np.broadcast(k, h).shape, dtype=np.float64)
    zm = np.ones_like(z)
    for m in range(1, 8):
        zm = zm * z
        zn = np.ones_like(z)
        for n in range(1, 8):
            zn = zn * zc
            series = series + np.real(zm * zn) * (
                (-1) ** (m + n)
                / (math.factorial(2 * m) * math.factorial(2 * n) * (2 * (m + n) + 1))
            )
    literal = 0.5 * (g_d + g_s) - 2.0 * np.real(g_k)
    i_gg = np.where(np.abs(0.5 * k * h) < 0.25, h * series, literal)
    return g_k, i_ss, i_gg, i_cc


def _recip_sin_gap(kd):
    """1/sin(kΔ) − 1/(2 sin(kΔ/2)) to full relative precision (momwire#606).

    This difference is the whole of `A + C` on a neighbour entry, and on the
    ground-junction extension that reuses the same shape. Both terms are
    O(1/kΔ) and they agree to O(kΔ), so the literal subtraction returns an
    answer of size ~kΔ/8 out of terms of size 1/kΔ — a relative error of
    ~8ε/(kΔ)², which is 44000 % at kΔ = 1e-5 (issue #606's ladder).

    The half-angle identity sin kΔ = 2 sin(kΔ/2) cos(kΔ/2) collapses it to

        1/sin kΔ − 1/(2 sin(kΔ/2))
            = [1/cos(kΔ/2) − 1] / (2 sin(kΔ/2))
            = sin²(kΔ/4) / (sin(kΔ/2) cos(kΔ/2))

    in which no term is larger than the answer, so it is correct to a
    relative ε at every kΔ this solver meets. Same trick, and same reason, as
    `_sin_minus_arg` and `_asinh_minus_arg` above: never subtract two things
    that are about to agree.
    """
    kd = np.asarray(kd)  # complex-safe (#980)
    s4 = np.sin(0.25 * kd)
    return s4 * s4 / (np.sin(0.5 * kd) * np.cos(0.5 * kd))


def _asinh_minus_arg(x):
    """asinh(x) − x to full relative precision (momwire#205).

    Substituting x = sinh t turns the answer into −(sinh t − t), whose series
    converges factorially — nine terms cover |t| ≤ 1 to below ε, where the
    asinh series itself would need ~28 — and t = asinh(x) is exactly what
    libm gives to a relative ε. Perturbing t by ε·t moves sinh t − t ≈ t³/6 by
    (t²/2)·εt = 3ε of itself, so routing through t costs nothing.

    Above |t| = 1 the plain subtraction is already accurate (the answer is
    within a factor 6 of sinh t there) and is used instead.
    """
    t = np.asarray(np.arcsinh(x))  # complex-safe (#980)
    t2 = t * t
    series = (
        (t * t2)
        / 6.0
        * (
            1.0
            + t2
            / 20.0
            * (
                1.0
                + t2
                / 42.0
                * (1.0 + t2 / 72.0 * (1.0 + t2 / 110.0 * (1.0 + t2 / 156.0)))
            )
        )
    )
    return np.where(np.abs(t) < 1.0, -series, -(np.sinh(t) - t))


def _basis_value(sigAC, B, sigC, k, xi):
    """The three-term basis current at local arc ξ, on the well-scaled shape
    set {1, sin kξ, cos kξ − 1} (stevenmburns/momwire#203):

        f(ξ) = σ(A+C) + B·sin(kξ) − 2σC·sin²(kξ/2)

    — identically the NEC form σA + B·sin(kξ) + σC·cos(kξ), rearranged so that
    no term is larger than the result. In the literal spelling σA and σC·cos
    are O(1) and cancel to O((kΔ)²/8), which costs ε·8/(kΔ)² relative — 3e-13
    at N=41 but 1.2e-10 at N=801 and rising like N², because the basis is
    normalized to its own segment-centre current A+C. Here σ(A+C) is supplied
    by `_basis_coefs` and cos kξ − 1 is spelled −2sin²(kξ/2), so both
    cancellations happen where they are exact and f comes out to full relative
    precision.

    `AC` is a per-branch CLOSED FORM, not the float sum `A + C`
    (stevenmburns/momwire#606). It used to be that sum, described here as
    "correctly rounded to the sum" — true, and not enough: the sum of two
    rounded values is not the rounded value of the sum, and with A and C each
    O(1) carrying an absolute ε against an O((kΔ)²) answer the summed spelling
    is 1 % wrong at kΔ = 2.1e-4 and has no correct digits at all by 1e-5. This
    function was always the accurate SPELLING; #606 is what made the
    coefficient it is handed accurate too.

    Every argument broadcasts: callers supply coefficient columns and an arc
    array in whatever pairing they already hold.
    """
    half = np.sin(0.5 * k * xi)
    return sigAC + B * np.sin(k * xi) - 2.0 * sigC * (half * half)


def _same_k(a, b):
    """Cache-key equality for a scalar k or a per-segment k array."""
    if np.ndim(a) != np.ndim(b):
        return False
    if np.ndim(a) == 0:
        return a == b
    return np.shape(a) == np.shape(b) and bool(np.array_equal(a, b))


def _edge_weight(a_const, k, basis, seg):
    """The neighbour constant of each junction edge under the two-k recipe
    (momwire#1223): NEC's a_j on an edge within one medium, and
    ``w = a_i·k_j/k_i`` on an edge that crosses the interface.

    Why that `w`: an extension entry on neighbour j carries slope w·Q·k_j at
    the node and the basis's own segment i carries a_i·Q·k_i, so the ratio
    of the two sides' slopes is w·k_j/(a_i·k_i). Setting it to k_j²/k_i²
    imposes I'_above = I'_below/eps~ (eps~ = k_m²/k_p²), the decided "correct"
    node condition; the edge's P atom takes the same w, so the self value at
    the node still equals the inflow and the current is continuous. It is
    radius-free by decision (the condition is on the current, which carries
    no radius), and at eps~ = 1 it is the ordinary junction exactly.

    `a_const` and `k` are per segment; `basis`/`seg` index an edge list.
    """
    a_i = a_const[basis]
    k_i = k[basis]
    k_j = k[seg]
    return np.where(k_i != k_j, a_i * k_j / k_i, a_const[seg])


def _entry_k(seg_view, s, e, k):
    """The k entries `s:e` of `seg_view` were built at: their own
    `k_entry` on a mixed deck's stitched view, else the scalar `k`.

    A mixed deck is solved OUTSIDE `_operating_medium` (two k are live), so
    the `k` a drive or readout is handed there is air's. Writing a buried
    entry's shapes at it evaluates a different function from the one the
    fill tested (momwire#1159) — invisible at a segment centre, where every
    k-dependent shape vanishes, and live at a knot gap (`feed_xi` = ±h/2),
    under the segment gap's `sin u − u`, and at a node port's member ends.
    A single-medium view carries no `k_entry`, so this returns `k` itself
    and every shipped path keeps its arithmetic bit for bit.
    """
    k_entry = seg_view.get("k_entry")
    return k if k_entry is None else np.asarray(k_entry)[s:e]


_COINCIDENT_CROSSING_MEMBERS_REFUSAL = (
    "crossing junction {j} joins members whose node-adjacent edges are "
    "geometrically COINCIDENT (wires {a} and {b} run the same path within one "
    "wire radius): this family cannot solve that deck. The thin-wire kernel "
    "regularizes a pair at zero separation to the wire radius, which is what "
    "it does for a segment against ITSELF, so coincident members contribute "
    "near-identical rows and columns and the matrix is ill-conditioned rather "
    "than wrong in any one entry. Measured in FREE SPACE, no ground and no "
    "junction at all, on N coincident wires each carrying its own distinct "
    "arm: max|alpha| runs 2.3 / 41 / 184 for N = 1 / 2 / 4 against "
    "BSplineSolver's 2.0e-3 / 4.0e-3 / 9.0e-3, and over a Sommerfeld ground "
    "the same deck reaches 8.4e32. So this is a property of the family, not "
    "of the crossing serve, and it is refused here because a crossing "
    "junction is where the spelling that provokes it is natural: writing each "
    "radial of a buried screen as far-end -> hub -> RISE gives every radial "
    "the same rise. Respell the screen with ONE rise and the radials joined "
    "to it at depth (the buried-hub spelling, which this serve covers and "
    "which agrees with BSplineSolver to 8.4e-03 on a 12-radial screen), or "
    "run each radial straight from its far end to the node so no two members "
    "share a path."
)


class SinusoidalBasisSampler:
    """`_crossing_fill.BasisSampler` for the NEC three-term basis (momwire#980
    step B): what the crossing trunk reads of this solver's basis, as data.

    Built from `_basis_coefs`' `seg_view` — the CSR-by-segment table of
    (basis, A, B, C, AC, σ) entries — so it carries exactly the coefficients
    the fill and the readouts use, in the well-scaled shape set
    {1, sin kξ, cos kξ − 1} (#203/#606). The trunk's arc coordinate is `u ∈
    [0, h]` from `seg_l`; the shape set is written in ξ from the segment
    CENTRE, so ξ = u − h/2 and

        f  = σ·AC + B·sin kξ − 2σC·sin²(kξ/2)
        f' = k·(B·cos kξ − σC·sin kξ)

    — `_basis_value` and `_evaluate_basis_slope_at_points`' derivative, one
    entry at a time instead of summed over α. The samples are complex128
    because the coefficients are stored complex; at a real k their imaginary
    parts are exactly zero, and every consumer of the axis dict is
    dtype-agnostic (the #980 spike ran the same trunk at complex k_m).

    Each (segment, basis) pair is one CSR entry, so a segment's rows are
    unique — asserted, since `_basis_samples` asserts the same for wings.
    `samples` returns F / Fd as `csr_array` built from that structure, never
    dense (momwire#1224 C1).
    """

    def __init__(self, seg_view, k, seg_h, n_basis):
        self.k = k
        self.n_basis = int(n_basis)
        self._h = np.asarray(seg_h, dtype=float)
        self._starts = np.asarray(seg_view["starts"], dtype=np.int64)
        self._jbasis = np.asarray(seg_view["jbasis"], dtype=np.int64)
        sig = np.asarray(seg_view["sigma"]).astype(np.complex128)
        self._sigAC = sig * seg_view["AC"]
        self._B = np.asarray(seg_view["B"], dtype=np.complex128)
        self._sigC = sig * seg_view["C"]
        # Per-ENTRY k (momwire#980 D2/D3). A MIXED view's coefficients follow
        # each segment's medium, and so must the sin/cos the shape set is
        # written in: an entry built at k_m and evaluated at k_p is a
        # different function, and `ends`, `F` and `Fd` would then describe
        # three of them. `axis_data` samples BOTH axes through ONE basis
        # object, so this cannot be fixed by handing the below axis its own
        # sampler — the fill re-enters `axis_data` itself for the coarse
        # axes. Carrying k where the coefficients are carried is the same
        # move `_stitch_basis_coefs` makes, one level down.
        #
        # Absent on a single-medium view, where the scalar k is the whole
        # truth and every shipped path keeps the identical arithmetic.
        k_entry = seg_view.get("k_entry")
        self._k = np.asarray(k) if k_entry is None else np.asarray(k_entry)
        self._k_per_entry = k_entry is not None

    def _entries(self, seg):
        s, e = int(self._starts[seg]), int(self._starts[seg + 1])
        rows = self._jbasis[s:e]
        if np.unique(rows).shape[0] != rows.shape[0]:
            raise AssertionError(f"segment {seg} carries a basis in two entries")
        return slice(s, e), rows

    def _value_and_slope(self, sl, xi):
        """(value, derivative) of every entry in `sl` at the arcs `xi`
        (from the segment centre): (n_entries, n_xi) each."""
        sigAC, B, sigC = self._sigAC[sl, None], self._B[sl, None], self._sigC[sl, None]
        k = self._k[sl, None] if self._k_per_entry else self._k
        f = _basis_value(sigAC, B, sigC, k, xi[None, :])
        fd = k * (B * np.cos(k * xi[None, :]) - sigC * np.sin(k * xi[None, :]))
        return f, fd

    def samples(self, seg_runs, u_phys):
        import scipy.sparse

        n_nodes = u_phys.shape[0]
        shape = (self.n_basis, n_nodes)
        seg_rows: dict[int, np.ndarray] = {}
        row_parts, col_parts, f_parts, fd_parts = [], [], [], []
        for g, (s0, cnt) in seg_runs.items():
            sl, rows = self._entries(g)
            if rows.size == 0:
                continue
            xi = u_phys[s0 : s0 + cnt] - 0.5 * self._h[g]
            f, fd = self._value_and_slope(sl, xi)
            # (entry, node) rectangle of this segment, row-major like f / fd.
            row_parts.append(np.repeat(rows, cnt))
            col_parts.append(np.tile(np.arange(s0, s0 + cnt), rows.size))
            f_parts.append(f.ravel())
            fd_parts.append(fd.ravel())
            seg_rows[int(g)] = np.sort(rows)
        if not row_parts:
            empty = scipy.sparse.csr_array(shape, dtype=np.complex128)
            return empty, empty.copy(), seg_rows
        row = np.concatenate(row_parts)
        col = np.concatenate(col_parts)
        # SPARSE, built from the structure (momwire#1224 C1), the way
        # `_basis_samples` is (#1109): the dense (n_basis, n_nodes) complex
        # pair was 918 MiB at invl x16. It set the traced peak there, but the
        # point rows sit only ~90 MiB below it, so the peak falls by that
        # much, and by nothing at x32 (`designed_rows` owns it). Every
        # value is `_value_and_slope`'s own, so the bytes are the dense
        # build's. Two things keep the CSR EQUAL to `csr_array(dense)`:
        # COO -> CSR sums duplicates (none: a segment's rows are unique and
        # segments own disjoint node runs) and leaves canonical, ascending
        # column order; and `eliminate_zeros` drops the exact-zero entries
        # the dense conversion never stored. Unlike `_basis_samples`, which
        # KEEPS explicit zeros, this sampler drops them to stay
        # bit-identical to the dense path this replaces.
        out = []
        for parts in (f_parts, fd_parts):
            M = scipy.sparse.csr_array((np.concatenate(parts), (row, col)), shape=shape)
            M.eliminate_zeros()
            out.append(M)
        return out[0], out[1], seg_rows

    def end_values(self, gseg, u):
        fv = np.zeros(self.n_basis, dtype=np.complex128)
        sl, rows = self._entries(gseg)
        if rows.size:
            xi = np.array([float(u) - 0.5 * self._h[gseg]])
            fv[rows] = self._value_and_slope(sl, xi)[0][:, 0]
        return fv


@dataclass(frozen=True)
class _SegmentBasis:
    """Opaque `PortSolution.basis` payload for the segment-basis families.

    The per-solve context needed to read a coefficient column: the geometry
    tables, the segment view (`starts`/`jbasis`/`sigma`/`A`/`B`/`C`, the thing
    `_feed_segment_current` and the Galerkin readouts index), and the
    wavenumber they were built at. Private on purpose — #232 hands consumers
    an OPAQUE handle, not an interface; nothing outside this family should
    unpack it, and nothing here promises it survives the next solve.
    """

    geom: dict
    seg_view: dict
    k: float


# The testing x feed_model coupling (momwire#212), hoisted out of the raise so
# `_couplings.py` can reference the prose rather than retype it — the same shape
# `bspline._BURIED_*_REFUSAL` and `_EK_STEPPED_RADIUS_JUNCTION_REFUSAL` already
# use. No behaviour change: the raise below carries this string verbatim.
_POINT_FEED_MODEL_REFUSAL = (
    "feed_model='point' is not supported on SinusoidalSolver: a "
    "zero-width gap has no collocation RHS — the drive is E_app "
    "sampled AT a match point and the source is a delta there, so "
    "the pairing is undefined (momwire#212). Under point matching "
    "NEC's segment gap already is the zero-width gap at the mesh's "
    "own resolution. For the zero-width source use "
    "SinusoidalGalerkinSolver(feed_model='point'), whose test "
    "integral is what makes a delta source admissible"
)


# momwire#1644: `SinusoidalSolver(junction_rule=...)`. "nec2" is NEC-2's log
# rule (the default, bit for bit what this lane always did); "nec42" is NEC-4.2's
# junction treatment: the junction-charge solve, the NEC-4 kernel and end caps.
_JUNCTION_RULES = ("nec2", "nec42")

_JUNCTION_RULE_GALERKIN_REFUSAL = (
    "junction_rule='nec42' is the point-matched lane's NEC-4 dialect "
    "option (momwire#1644); SinusoidalGalerkinSolver's junctions are its own "
    "and take no charge rule"
)


class RadiusStepJunction(UserWarning):
    """Wires of different radius meet at a junction, on the point-matched
    `SinusoidalSolver` (momwire#1632). Raised once per solver, at
    construction. Advisory only: nothing is remeshed, refused or changed.

    This lane follows NEC-2 at a radius step, and that includes NEC-2's
    known weakness there (the tapered-element problem): it mostly ignores
    the step, and more so as the mesh is refined. Measured on #1632's
    stepped dipole (a 6 m dipole at 14 MHz, a 0.5 mm half joined to a 1 mm
    half), the step's effect on Z, Z(step) - Z(both 1 mm), in ohms:

        ======================  ==============  ==============
        engine                  20 seg/half     40 seg/half
        ======================  ==============  ==============
        NEC-2 (PyNEC)           -0.59 - 8.90j   -0.77 - 1.21j
        SinusoidalSolver        -0.59 - 8.86j   -0.76 - 1.16j
        SinusoidalGalerkin      -0.02 - 33.42j  -0.00 - 34.02j
        NEC-5                   +0.03 - 34.69j  +0.03 - 34.80j
        ======================  ==============  ==============

    So the lane is NEC-2-faithful here, by decision (Steve, 10-22): the
    NEC-2 slot and momwire-nec2c are meant to match nec2c.
    `SinusoidalGalerkinSolver` and `BSplineSolver` give the converged answer
    and do not raise this.

    On the NEC-4 dialect (`junction_rule="nec42"`: the NEC-4.2 slot and
    momwire-nec42-sinusoidal) the lane takes NEC-4's junction solve instead
    (momwire#1644) and this advisory is not raised for a step it serves: in
    air, over a perfect ground and over the Sommerfeld ground. It still is
    for a step it does not -- under a reflection-coefficient ground, with a
    wire below the interface, at a junction in the ground plane -- where the
    lane keeps NEC-2's rule, and the message says so.

    The test is the one `SinusoidalGalerkinSolver`'s extended-kernel step
    refusal uses: two members of one junction whose per-wire radii differ,
    compared exactly (radii only disagree when the caller gave them per wire).
    """


_RADIUS_STEP_NAMED = 4


def radius_step_junctions(junctions, radius_per_wire):
    """``[(junction index, sorted member wires, smallest radius, largest
    radius)]`` for every junction whose members do not share one radius."""
    found = []
    for j, members in enumerate(junctions):
        wires = sorted({int(w) for w, _end in members})
        radii = [float(radius_per_wire[w]) for w in wires]
        if len(set(radii)) > 1:
            found.append((j, wires, min(radii), max(radii)))
    return found


def _step_names(wires, wire_labels):
    """``(noun, names)`` for the wires of one step: the deck's own tags when
    every wire has them, else the solver's wire indices, called that."""
    if wire_labels is not None and all(wire_labels[w] is not None for w in wires):
        tags = sorted({t for w in wires for t in wire_labels[w]})
        return "wires", tags
    return "wire indices", list(wires)


def radius_step_message(family, found, nec4_dialect=False, wire_labels=None):
    """The advisory sentence for `radius_step_junctions`' result.
    `nec4_dialect`: the solver asked for the NEC-4 junction and these steps
    are ones it does not serve.

    `wire_labels` (momwire#2088): per solver wire, the deck's own tags (a
    sequence of ints, or None for a wire with none). With them the message
    names the deck's wires, which is what a reader can find; without, it
    names the solver's zero-based wire INDICES and says so, since a Python
    caller built the wire list and knows that order."""
    named = []
    for _j, wires, a_lo, a_hi in found[:_RADIUS_STEP_NAMED]:
        noun, names = _step_names(wires, wire_labels)
        who = (
            " and ".join(str(w) for w in names)
            if len(names) <= 2
            else ", ".join(str(w) for w in names)
        )
        named.append(f"{noun} {who} ({a_lo * 1e3:.3g} mm to {a_hi * 1e3:.3g} mm)")
    more = len(found) - _RADIUS_STEP_NAMED
    if more > 0:
        named.append(f"and {more} more")
    where = (
        f"wires of different radius meet at a junction: {named[0]}"
        if len(found) == 1
        else f"wires of different radius meet at {len(found)} junctions: "
        + "; ".join(named)
    )
    why = (
        " NEC-4.2's junction solve, which this dialect takes in air and over a "
        "perfect or Sommerfeld ground, does not reach here (a "
        "reflection-coefficient ground, a wire below the interface, or a "
        "junction in the ground plane), so"
        if nec4_dialect
        else ""
    )
    return (
        f"{family}: {where}.{why} At a change of wire radius this basis follows "
        "NEC-2, including NEC-2's known weakness there: it underestimates the "
        "effect of the step, and more so as the mesh is refined. Basis "
        "sg or bspline gives the converged answer "
        "(momwire#1632, momwire#1644)."
    )


def advise_radius_step(
    family, junctions, radius_per_wire, served=None, wire_labels=None
):
    """Warn `RadiusStepJunction` once when any junction joins two radii.
    Called from the point-matched constructor once the junctions are final.

    `served`, when given, is the set of junction indices the NEC-4 dialect's
    junction solve serves (momwire#1644); those are not NEC-2 steps and are
    left out, and what remains is named with the NEC-4 dialect's reason."""
    found = radius_step_junctions(junctions, radius_per_wire)
    if served is not None:
        found = [f for f in found if f[0] not in served]
    if found:
        warnings.warn(
            radius_step_message(
                family,
                found,
                nec4_dialect=served is not None,
                wire_labels=wire_labels,
            ),
            RadiusStepJunction,
            stacklevel=3,
        )


class ExtendedKernelBend(UserWarning):
    """The extended kernel meets a bend whose segments are shorter than two
    wire radii, on the point-matched `SinusoidalSolver` (momwire#1636). Raised
    once per solver, at construction, beside `RadiusStepJunction`. Advisory
    only: nothing is remeshed, refused or changed.

    This lane's extended kernel at a free-space bend is NEC-2's. Below
    delta/a of about 2 at the bend its answer leaves the converged one
    (`SinusoidalGalerkinSolver`'s and `BSplineSolver`'s) as the mesh is
    refined, and NEC-2's own extended kernel leaves it the same way. Measured
    against PyNEC on #1636's L-wire (a 19 mm, 5 m vertical and a 5.2 m leg
    from the same point, fed beside the bend, 14 MHz), this lane's extended
    kernel is within 0.04 to 0.09 ohm of NEC-2's from 8 to 16 times the base
    mesh, and 1.5 ohm (x12, delta/a 0.73) from BSplineSolver's; an acute V and
    a 135 degree bend read alike. So the lane is NEC-2-faithful here, by the
    decision #1632 made for the radius step, and says so.

    A bend is two wires of a two-member junction, or one wire's own vertex,
    that turn by at least `BEND_MIN_TURN_DEG`: a gentler turn is a curve, not
    a corner (a tessellated arc has a vertex at every segment). The segments
    tested are the ones beside it, against the wire's radius, under the same
    floor as `ShortSegments`. Silent without `extended_kernel`, and on
    `SinusoidalGalerkinSolver`, which never reaches the check.

    A bend under the reduced kernel is not this advisory's: the reduced
    kernel tracks NEC-2 there to 0.02-0.13 ohm. The check reads the geometry
    and the mesh alone, not the ground: #1636 measured free space, and leaves
    a buried bend deferred (NEC-2 has no buried wire to adjudicate it), so
    on a buried deck the advisory is a hint, not a measurement."""


# A turn gentler than this is a curve, not a corner. Measured 12-06 on #1636's
# L-wire at turns of 0 (a straight wire), 5, 10, 20 and 30 degrees: from bs2,
# the lane's extended kernel drifts 0.35 to 0.98 ohm at delta/a 2.2 to 0.55
# on a straight wire and 2.8 to 3.1 ohm at x16 (delta/a 0.55) on every turn
# from 5 degrees up (docs/sinusoidal_basis_design.md has the table). 5 is the
# smallest turn measured, so it is the cutoff; below it is unmeasured.
BEND_MIN_TURN_DEG = 5.0
_BEND_NAMED = 4


def _away_direction(polyline, end):
    """Unit vector along a wire's first (or last) edge, pointing away from
    the node at that end."""
    pl = np.asarray(polyline, dtype=float)
    v = pl[1] - pl[0] if end == "start" else pl[-2] - pl[-1]
    return v / float(np.linalg.norm(v))


def _end_segment(polyline, npe, end):
    """Length of the segment at a wire's first (or last) end."""
    pl = np.asarray(polyline, dtype=float)
    k = 0 if end == "start" else -1
    edge = pl[k + 1] - pl[k] if end == "start" else pl[-1] - pl[-2]
    return float(np.linalg.norm(edge)) / float(npe[0] if end == "start" else npe[-1])


def extended_kernel_bends(polylines, n_per_edge_per_wire, radius_per_wire, junctions):
    """``[(sorted wires, smallest delta/a at the bend)]`` for every bend (see
    `ExtendedKernelBend`) whose segments beside it are under the
    `ShortSegments` floor, in wire order."""
    floor = _wire_spec.SHORT_SEGMENT_FLOOR * (1.0 - _wire_spec._SHORT_SEGMENT_SLACK)
    # a hair of slack so a turn of exactly the cutoff is a bend
    cos_limit = np.cos(np.radians(BEND_MIN_TURN_DEG)) + 1e-12
    found = []
    for w, (pl, npe) in enumerate(zip(polylines, n_per_edge_per_wire)):
        pl = np.asarray(pl, dtype=float)
        a = float(radius_per_wire[w])
        if a <= 0.0:
            continue
        for v in range(1, pl.shape[0] - 1):
            t0, t1 = pl[v] - pl[v - 1], pl[v + 1] - pl[v]
            cos_turn = float(np.dot(t0, t1)) / float(
                np.linalg.norm(t0) * np.linalg.norm(t1)
            )
            if cos_turn > cos_limit:
                continue
            ratio = (
                min(
                    float(np.linalg.norm(t0)) / float(npe[v - 1]),
                    float(np.linalg.norm(t1)) / float(npe[v]),
                )
                / a
            )
            if ratio < floor:
                found.append(([w], ratio))
    for members in junctions:
        if len(members) != 2:
            continue
        (w0, e0), (w1, e1) = ((int(w), end) for w, end in members)
        if w0 == w1:
            continue
        u0 = _away_direction(polylines[w0], e0)
        u1 = _away_direction(polylines[w1], e1)
        # straight through is u0 = -u1; the turn is the angle off that
        if float(np.dot(u0, -u1)) > cos_limit:
            continue
        ratio = min(
            _end_segment(polylines[w0], n_per_edge_per_wire[w0], e0)
            / float(radius_per_wire[w0]),
            _end_segment(polylines[w1], n_per_edge_per_wire[w1], e1)
            / float(radius_per_wire[w1]),
        )
        if ratio < floor:
            found.append((sorted((w0, w1)), ratio))
    found.sort(key=lambda f: f[0])
    return found


def extended_kernel_bend_message(family, found, wire_labels=None):
    """The advisory sentence for `extended_kernel_bends`' result. Names the
    deck's own tags with `wire_labels`, as `radius_step_message` does."""
    named = []
    for wires, ratio in found[:_BEND_NAMED]:
        noun, names = _wire_spec.wires_phrase(wire_labels, wires)
        who = " and ".join(str(n) for n in names)
        named.append(f"{noun} {who} (delta/a {ratio:.2g})")
    more = len(found) - _BEND_NAMED
    if more > 0:
        named.append(f"and {more} more")
    return (
        f"{family}: the extended kernel meets a bend with segments under two "
        f"wire radii: {'; '.join(named)}. Below delta/a of about 2 at a bend "
        "this basis follows NEC-2's own extended kernel, and its answer leaves "
        "the converged one as the mesh is refined (about an ohm from "
        "bspline's on a 19 mm L-wire at delta/a 0.7); NEC-2 moves the same way, "
        "to within 0.1 ohm. Basis sg or bspline gives the converged answer "
        "(momwire#1636)."
    )


def advise_extended_kernel_bend(
    family,
    polylines,
    n_per_edge_per_wire,
    radius_per_wire,
    junctions,
    extended_kernel,
    wire_labels=None,
):
    """Warn `ExtendedKernelBend` once when the extended kernel is on and a
    bend's mesh is under delta/a of two. Called from the point-matched
    constructor once the junctions are final."""
    if not extended_kernel:
        return
    found = extended_kernel_bends(
        polylines, n_per_edge_per_wire, radius_per_wire, junctions
    )
    if found:
        warnings.warn(
            extended_kernel_bend_message(family, found, wire_labels),
            ExtendedKernelBend,
            stacklevel=3,
        )


class SinusoidalSolver(
    _fill_report.FillReport, _ElementCurrents, _SweptPortSolutions, _Cancelable
):
    """NEC2's three-term (const + sin + cos) basis on each segment, with
    end-condition coefficients closed-form per Eqs 25-64.

    Constructor takes the same `wires` / `n_per_edge_per_wire` / `junctions`
    interface as `BSplineSolver` for drop-in comparison.

    `feed_model`
        Which SOURCE a delta-gap feed applies. Accepted for signature parity
        with `SinusoidalGalerkinSolver` (momwire#192), but `"segment"` — NEC's
        E_app = V/Δ_m over the whole feed segment, Eq 187 — is the only value
        this solver can carry, and `"point"` is refused with the derivation in
        `_reject_point_feed_model`. The short form: the feed-model axis is a
        property of the TESTING, not of the basis, because a zero-width gap
        has no collocation RHS at all, and under point matching the segment
        gap already IS the zero-width gap at the mesh's own resolution
        (momwire#212, report §17).

    `rotational_symmetry`
        The sector (block-circulant) route, opt-in (momwire#1912):
        `BSplineSolver`'s (momwire#1029, #1897) on this basis. False changes
        nothing. None (the default) defers to MOMWIRE_X_ROTATIONAL_SYMMETRY
        (momwire#1338), unset is False; on, a deck the route serves takes it
        and any other is solved densely, the reason in
        `rotational_symmetry_declined`. True asks for a deck that is N copies of
        one sector about a vertical axis, whose port set the rotation maps
        onto itself: the fill is then ONE sector's match points (and the
        axial wires') against every source, and the solve the (m + p)
        harmonic-0 block, plus each other harmonic's m x m block when a
        port off the axis needs it. Served on `compute_impedance`,
        `compute_port_solution` / `compute_y_matrix` and their swept forms,
        in free space or one ground medium. A deck that is not that shape is
        refused at construction, naming the condition (`_rotational_check`).

    `partial_rotational_symmetry`
        The same route for a deck that is only partly symmetric
        (momwire#2238), opt-in. None (the default) defers to
        MOMWIRE_X_PARTIAL_ROTATIONAL_SYMMETRY, unset is False. On, the route
        reads the deck as N rotated sectors or as its group of rotations and
        vertical mirrors (a flat head over a radial field) and takes the
        reading whose fill is smallest, a tie to the rotated sectors. The
        sub-structure split is bs2's
        alone. The variable solves a deck neither reading serves densely and
        says why; True refuses it, and asks for the route even with
        `rotational_symmetry=False`. False is exactly `rotational_symmetry`'s
        route alone.
    """

    # momwire#1333: coincident wires joined to DIFFERENT wires are kept as
    # written, not merged, and this family's answer for them is decided by
    # rounding: the split rise fan read 32.75 - 342.05j ohm on Skylake and
    # -158.42 ohm, deterministically, on some CI runners' CPUs. So it refuses
    # them by this sentence (the Galerkin subclass says the same of its fill).
    _KEPT_COINCIDENT_REFUSAL = (
        "this family cannot solve coincident conductors: its answer for them "
        "depends on the CPU's rounding (momwire#1333). Solve the deck with "
        "BSplineSolver, or join both copies to the same wires at each end so "
        "they merge as one"
    )

    eps = 8.8541878188e-12
    mu = 1.25663706127e-6

    # momwire#1644: this family takes a dialect's condition on charge at a
    # junction (`junction_rule`, `DeckModel.junction_rule`): NEC-2's basis
    # on the nec2 dialect, NEC-4's on the nec4 one. `build_solver` reads the
    # flag; `SinusoidalGalerkinSolver` clears it (its junction is its own).
    takes_junction_rule = True

    # This family's name in the feature registry (`_features.SOLVERS`,
    # `Feature.solvers`): which features it honours (momwire#1980).
    FEATURE_SOLVER = "sinusoidal"

    # momwire#396: every ground, wire loading and the extended kernel are
    # served (this is NEC2's own basis); junction_ports and node_gaps are
    # not (`_reject_junction_ports`; node_gaps has no kwarg here at all).
    # Per-wire radii are served (momwire#147); singular enrichment doesn't
    # exist on this family (no kwarg — same TypeError shape as node_gaps).
    #
    # `knot_feeds` is the axis with no raise behind it (momwire#611): the
    # snap to a segment centre is silent, which is exactly why the row has
    # to carry it. See `_KNOT_FEEDS_REFUSAL`.
    #
    # momwire#282 stage 1 withdrew one combination inside the served ground
    # column: ground CONTACT under `ground_model="refl-coef"`. Same key,
    # same prose and same reasoning as `BSplineSolver`'s and `RazorSolver`'s
    # — contact is not a declared axis anywhere, so it is a combination key.
    # momwire#624 left this the ONLY contact refusal in the tree: razor's
    # broader `"contact+finite_ground"`, which was the pattern this comment
    # used to point at, went when its Sommerfeld half was served.
    capabilities = Capabilities(
        # Compositional row (antennaknobs#1006): NEC-2's three-term basis,
        # point matched. The Galerkin sibling replaces `testing` only.
        axes={
            "basis": ("sinusoidal-3term",),
            "testing": ("point-matching",),
            "charge_support": ("basis-implied",),
            "kernel": ("reduced", "extended"),
            "quadrature": ("converged",),
            # Default first. "sector" is the opt-in `rotational_symmetry=True`
            # route (momwire#1912), BSplineSolver's (momwire#1029) on this
            # basis. The Galerkin subclass replaces the cell: it does not
            # serve the route.
            "solve_strategy": ("dense", "sector"),
            "feed_model": ("segment-gap",),
        },
        grounds=frozenset({"pec", "refl-coef", "sommerfeld"}),
        wire_loading=True,
        extended_kernel=True,
        junction_ports=False,
        node_gaps=False,
        knot_feeds=False,
        # momwire#673: this family snaps to the segment CENTRE grid, which is
        # exactly the grid `nec2` names -- so the axis it fails on the node
        # side is the one it serves here. The two cells are mirrors, not
        # opposites.
        centre_feeds=True,
        per_wire_radius=True,
        singular_enrichment=False,
        # Contact at a wire END is served (`ground_minus` / `ground_plus`);
        # the refl-coef row inside that column is the combination below.
        # Buried is served since momwire#1222 (wholly below and detached);
        # what a buried deck still refuses has its own combination key, each
        # with the sentence actually raised.
        buried=True,
        contact=True,
        refusals={
            "buried+pec": _medium_spec.BURIED_PEC_REFUSAL,
            "buried+refl-coef": _medium_spec.BURIED_REFL_REFUSAL,
            "buried+crossing": _medium_spec.CROSSING_REFUSAL,
            "buried+contact": _medium_spec.CONTACT_WITH_BURIED_REFUSAL,
            "buried+crossing_multi_node": _CROSSING_MULTI_NODE_REFUSAL,
            "buried+crossing_hub": _CROSSING_HUB_REFUSAL,
            "buried+crossing_oblique": _CROSSING_OBLIQUE_REFUSAL,
            "buried+crossing_two_radius": _CROSSING_TWO_RADIUS_REFUSAL,
            # Still a refusal on this point-matched lane, deferred to
            # momwire#1636: its subclass SinusoidalGalerkinSolver serves the
            # combination in part since momwire#1626, but here the crossing
            # node's source end would take NEC's gating code 2, which this
            # lane's extended kernel handles as it handles a bend -- measured
            # to drift from bs2's partial kernel below Delta/a ~ 1 (2.4 ohm at
            # 1.1, 20 ohm at 0.55 on a 19 mm vertical into a buried rod).
            "buried+extended_kernel": _below_interface.BURIED_EXTENDED_KERNEL_REFUSAL,
            "junction_ports": _JUNCTION_PORTS_REFUSAL,
            "node_gaps": _NODE_GAPS_REFUSAL,
            "knot_feeds": _KNOT_FEEDS_REFUSAL,
            "contact+refl-coef": _ground_spec.CONTACT_UNDER_REFL_COEF_REFUSAL,
            "singular_enrichment": SINGULAR_ENRICHMENT_NEVER.format(
                cls="SinusoidalSolver"
            ),
        },
    )

    def __init__(
        self,
        *,
        wires,
        n_per_edge_per_wire=None,
        feed_wire_index=0,
        feed_arclength=None,
        feeds=None,
        feed_model="segment",
        wavelength=22,
        halfdriver_factor=0.962,
        wire_radius=0.0005,
        nsegs=101,
        ground_z=None,
        ground_eps=None,
        ground_model="refl-coef",
        n_qp_sommerfeld=3,
        junctions=None,
        junction_ports=None,
        n_qp_const=8,
        extended_kernel=False,
        wire_conductivity=None,
        insulation_radius=None,
        insulation_eps_r=None,
        insulation_loss_tangent=None,
        distributed_rlc=None,
        swept_mem_mb=256,
        cancel=None,
        junction_rule="nec2",
        transmitted_anchors=None,
        point_cplx_staged=None,
        pair_reuse=None,
        rotational_symmetry=None,
        partial_rotational_symmetry=None,
        nec2_end_cap=None,
        nec2_far_approx=None,
        nec2_far_approx_range=None,
        wire_labels=None,
        mixed_lu=None,
    ):
        # momwire#1644: which condition on charge a junction's basis functions
        # take. "nec2" (the default) is NEC-2's log rule at every segment end,
        # bit for bit what this lane always did; "nec42" is NEC-4.2's junction
        # (`_nec4_junction`, `_sinusoidal_nec4`), the NEC-4 dialect's default
        # through `momwire.deck` and overridable there. Checked first,
        # so a typo is refused before any other work.
        if junction_rule not in _JUNCTION_RULES:
            raise ValueError(
                "junction_rule must be one of "
                f"{', '.join(repr(r) for r in _JUNCTION_RULES)}, "
                f"got {junction_rule!r}"
            )
        if junction_rule != "nec2" and hasattr(self, "_node_drive_declared"):
            raise NotImplementedError(_JUNCTION_RULE_GALERKIN_REFUSAL)
        self.junction_rule = junction_rule
        # momwire#1042: a wire listed twice is solved once. Dropped here,
        # before anything reads a wire index, and every wire-indexed argument
        # remapped; the per-wire readouts re-expand through `_wire_dedup`.
        (
            wires,
            n_per_edge_per_wire,
            _per_wire,
            _sites,
            junctions,
            self._wire_dedup,
        ) = _wire_spec.drop_duplicated_wires(
            type(self).__name__,
            list(wires) if wires is not None else [],
            n_per_edge_per_wire,
            per_wire={
                "wire_radius": wire_radius,
                "wire_conductivity": wire_conductivity,
                "insulation_radius": insulation_radius,
                "insulation_eps_r": insulation_eps_r,
                "insulation_loss_tangent": insulation_loss_tangent,
                "distributed_rlc": distributed_rlc,
            },
            sites={
                "feeds": feeds,
                "feed_wire_index": [(feed_wire_index,)] if feeds is None else [],
            },
            junctions=junctions,
            junction_refs=tuple(junction_ports or ()),
            wire_labels=wire_labels,
            tag_refusals=False,
            refuse_reason=(
                "node_ports or node_gaps are declared"
                if getattr(self, "_node_drive_declared", False)
                else None
            ),
            coincident_refusal=type(self)._KEPT_COINCIDENT_REFUSAL,
        )
        wire_radius = _per_wire["wire_radius"]
        wire_conductivity = _per_wire["wire_conductivity"]
        insulation_radius = _per_wire["insulation_radius"]
        insulation_eps_r = _per_wire["insulation_eps_r"]
        insulation_loss_tangent = _per_wire["insulation_loss_tangent"]
        distributed_rlc = _per_wire["distributed_rlc"]
        feeds = _sites["feeds"]
        if feeds is None:
            feed_wire_index = _sites["feed_wire_index"][0][0]
        if junction_ports:
            self._reject_junction_ports()
        if feed_model not in ("segment", "point"):
            raise ValueError(
                f"feed_model must be 'segment' or 'point', got {feed_model!r}"
            )
        if feed_model == "point":
            self._reject_point_feed_model()
        self.feed_model = feed_model
        # NEC's EK card (momwire#233). False — the default, and what every
        # momwire solver did before #233 — is NEC's reduced ("thin-wire")
        # kernel: the source current is a filament on the wire axis and the
        # only trace of the conductor's girth is the a² regularization of ρ
        # (`rho_eval` below). True is NEC's EXTENDED thin-wire kernel, Eqs
        # 84-98 of the theory manual: the current is a uniform tube of
        # surface current at ρ' = a and the kernel is its circumferential
        # average, expanded to O(a²). The two agree to O((a/R)²), which is
        # invisible at ordinary Δ/a and worth tens of percent below Δ/a ≈ 1.
        # NEC's `EK`/`EK 0` maps to True, `EK -1` to False.
        #
        # Cost: since momwire#245 the point-matched fill has its own C++ entry
        # point for EK (`sinusoidal_field_tensor_ek`, EKSCX), so True costs
        # ~1.2× the EK-OFF fill rather than the ~8.5× the numpy reference did
        # at N=801, and nothing (N, N, n_qp_const)-sized is materialized. The
        # numpy kernel remains the reference and the fallback. momwire#259
        # finished the sweep: the reflection-coefficient image block
        # (`ground_eps` without `ground_model="sommerfeld"`) has its own
        # EKSCX + Fresnel-dyad entry point too
        # (`sinusoidal_field_tensor_ek_refl`), so NO block of a point-matched
        # sinusoidal fill still falls to numpy under EK — free space, the PEC
        # image, the Fresnel image and Sommerfeld's C₂-scaled image all ride a
        # C++ EK kernel. (Sommerfeld's smooth interpolated REMAINDER is numpy
        # + its own kernels either way; it is a grid-dyad term, not a
        # thin-wire kernel, so EK does not apply to it at all.)
        self.extended_kernel = bool(extended_kernel)
        self._cached_ek_gating: tuple | None = None
        self._cached_nec4_live: tuple | None = None
        self._cancel = cancel
        # Every feature the running family honours is resolved here, once
        # (`_features.bind`, momwire#1980), and read off `bound` below. The
        # family is the instance's (`FEATURE_SOLVER`): the Galerkin subclass
        # runs this constructor and honours fewer, which `bind` leaves off.
        bound = _features.bind(
            self,
            self.FEATURE_SOLVER,
            transmitted_anchors=transmitted_anchors,
            point_cplx_staged=point_cplx_staged,
            pair_reuse=None if pair_reuse is None else bool(pair_reuse),
            nec2_end_cap=nec2_end_cap,
            nec2_far_approx=nec2_far_approx,
            mixed_lu=mixed_lu,
            rotational_symmetry=(
                None if rotational_symmetry is None else bool(rotational_symmetry)
            ),
            partial_rotational_symmetry=(
                None
                if partial_rotational_symmetry is None
                else bool(partial_rotational_symmetry)
            ),
        )
        self._rotational_bound = bound["rotational_symmetry"]
        self._partial_rotational_bound = bound["partial_rotational_symmetry"]
        # momwire#2125: the dense port solve by complex64 LU and complex128
        # refinement, falling back to the ordinary factor (`_lapack`'s
        # `mixed_lu_scope`). Off is the flag-off solve, bit for bit.
        self._mixed_lu = bound["mixed_lu"]
        # momwire#2033: NEC-2's free-end condition, a compatibility option
        # that changes the answer on purpose. None defers to
        # MOMWIRE_X_NEC2_END_CAP; off is the zero-current end, bit for bit.
        self._nec2_end_cap = bound["nec2_end_cap"]
        # The NEC-2 drop-in launcher's default (`_nec2_end_cap.launcher_
        # default`): on when neither the keyword nor the variable asked, and
        # SOFT -- settled once, at the first basis view, by
        # `_settle_nec2_end_cap`, which takes it off a deck an explicit
        # request would refuse and keeps the reason here.
        self._nec2_end_cap_soft = False
        self.nec2_end_cap_withdrawn: str | None = None
        if (
            not self._nec2_end_cap
            and _features.requested("nec2_end_cap", nec2_end_cap) is None
            and _features.honours("nec2_end_cap", self.FEATURE_SOLVER)
            and _nec2_end_cap.launcher_default_on()
        ):
            self._nec2_end_cap = self._nec2_end_cap_soft = True
            self.features_bound["nec2_end_cap"] = True
        # momwire#1847: the below->above grid from frequency anchors, so a
        # sweep shares it. None defers to MOMWIRE_X_TRANSMITTED_ANCHORS
        # (`_features`, reach 1); off is the exact grid, bit for bit.
        self._transmitted_anchors = bound["transmitted_anchors"]
        # momwire#1849: a buried class's own block (complex k, folded shape)
        # on the staged complex rows. None defers to
        # MOMWIRE_X_POINT_CPLX_STAGED (`_features`, reach 1, native); off is
        # `sinusoidal_field_tensor_cplx`, bit for bit.
        self._point_cplx_staged = bound["point_cplx_staged"]
        # momwire#1911: `pair_reuse` (bspline's feature, #1809) on the
        # point-matched fill: each congruent pair's field tensors once
        # (`_sin_pair_reuse`). This fill finds its own classes, so any truthy
        # value is on, a front end's bspline hint included; "verify" also
        # checks a sample of each band against the direct kernel. None defers
        # to MOMWIRE_X_PAIR_REUSE; off is the fill, bit for bit.
        self._pair_reuse_verify = isinstance(pair_reuse, str) and (
            pair_reuse == "verify"
        )
        self._pair_reuse_on = bound["pair_reuse"]
        self._pair_reuse_from_registry = pair_reuse is None  # momwire#2186
        # NEC-2's interaction approximation (`_nec2_far_approx`): an
        # approximate, opt-in fill. None defers to MOMWIRE_X_NEC2_FAR_APPROX
        # (`_features`, reach 1, native); off is the fill, bit for bit, and
        # `nec2_far_approx_range` (wavelengths; a deck's KH card) is then
        # unread. On, the range defaults to NEC-2's own, 1 wavelength.
        self._nec2_far_approx = bound["nec2_far_approx"]
        self._far_suspended = False
        self.nec2_far_approx_range = (
            _nec2_far_approx.check_range(
                _nec2_far_approx.DEFAULT_RANGE
                if nec2_far_approx_range is None
                else nec2_far_approx_range
            )
            if self._nec2_far_approx
            else None
        )
        if self._nec2_far_approx and self.junction_rule != "nec2":
            raise ValueError(_nec2_far_approx.NEC4_RULE_REFUSAL)
        self._sin_reuse_plans: dict = {}
        # Why the last fill did not reuse (None when it did, or was not asked),
        # the last fill's census per block, and verify's worst agreement.
        self.pair_reuse_declined = None
        self.pair_reuse_census: dict = {}
        self.pair_reuse_verify_max = 0.0
        self.wavelength = wavelength
        self.halfdriver_factor = halfdriver_factor
        self.wire_radius = wire_radius
        self.nsegs = nsegs
        self.ground_z = ground_z
        # Finite ground via NEC-style reflection-coefficient weighting of
        # the image field (docs/refl-coef-ground-plan.md Phase 6). None →
        # PEC image (today's behavior). A complex ε̃ or (eps_r, sigma)
        # tuple → Fresnel-weighted image; needs ground_z. Unlike
        # BSplineSolver there is deliberately NO `ground_phi_mode` knob:
        # the sinusoidal solver is field-based — Eqs 76-79 give the TOTAL
        # E-field of each source shape, vector- and scalar-potential
        # contributions already merged — so NEC's field dyad applies
        # exactly and no image-charge (Φ-term) weighting split exists to
        # approximate. One place the merge is NOT free is a wire end lying
        # IN the plane: the end charge each shape's field carries there is
        # ρ-weighted on the image side and not on the wire's, and the
        # residual is a point charge on the plane. It cannot be reweighted
        # in place for want of that same split, so it is subtracted whole —
        # see `_contact_charge_kernel` (momwire#282). That subtraction now
        # runs only under `ground_model="sommerfeld"`: momwire#282 stage 1
        # refused contact under the reflection-coefficient ground, so the
        # ρ-weighted branch of `_contact_charge_kernel` is reachable from
        # this constructor no longer. The branch stays because the kernel is
        # also the derivation's own statement of what the charge IS.
        if ground_eps is not None and ground_z is None:
            raise ValueError("ground_eps requires ground_z to be set")
        self.ground_eps = ground_eps
        # Finite-ground physics model, mirroring BSplineSolver: the
        # default "refl-coef" keeps every existing result bit-exact;
        # "sommerfeld" swaps the Fresnel field dyad for NEC's exact
        # decomposition — constant C2 = (eps-1)/(eps+1) on the PEC image
        # tensor (the C++ field-tensor kernel keeps serving it, a scalar
        # commutes with the projection) plus the smooth interpolated
        # remainder (`_field_tensor_sommerfeld_remainder`).
        if ground_model not in ("refl-coef", "sommerfeld"):
            raise ValueError(
                "ground_model must be 'refl-coef' or 'sommerfeld', "
                f"got {ground_model!r}"
            )
        if ground_model == "sommerfeld" and ground_eps is None:
            raise ValueError("ground_model='sommerfeld' requires ground_eps")
        self.ground_model = ground_model
        self.n_qp_sommerfeld = n_qp_sommerfeld
        # Fill-transient budget, same name/semantics/default as
        # `BSplineSolver`: MB the assembly may hold in Φ windows on top of
        # Z itself. `_assemble_Z` divides it by the per-observer-row cost
        # of the blocks the ground model switches on (momwire#332); the
        # peak is then O(budget) instead of the 6-12x Z the whole-matrix
        # field-tensor residency cost.
        self.swept_mem_mb = int(swept_mem_mb)
        if self.swept_mem_mb < 1:
            raise ValueError(f"swept_mem_mb must be >= 1, got {swept_mem_mb}")

        self.c = 1 / np.sqrt(self.eps * self.mu)
        self.freq = self.c / self.wavelength
        self.omega = 2 * np.pi * self.freq
        self.k = self.omega / self.c
        self.eta = float(np.sqrt(self.mu / self.eps))
        self.halfdriver = self.halfdriver_factor * self.wavelength / 4
        # Gauss-Legendre nodes for the const-source self-integral are
        # k-independent; cache by n_qp so sweep loops don't pay for
        # repeated leggauss() calls.
        self._leggauss_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        # `compute_impedance(...)` and `currents_at_knots(alpha)` are almost
        # always called as a pair from the UI; both internally rebuild geom
        # and basis-coefs from scratch (~5 ms/step on N=21 hentenna). The
        # geometry is purely a function of (wires, n_per_edge, junctions),
        # which are immutable after __init__; the basis-coefs are a function
        # of (geom, k, wire_radius). Cache both so the second call reuses
        # the work the first call already did. _basis_coefs validates the
        # cache by identity-checking the geom dict + value-comparing k and
        # a radius key (the scalar radius, or the per-wire array's bytes)
        # — so `compute_impedance_swept` (which mutates self.k in a loop)
        # still rebuilds basis-coefs per k, but reuses geom.
        self._cached_geometry: dict | None = None
        self._cached_basis: tuple[dict, float, float | bytes, list] | None = None
        # k-independent specular-ray tables for the `ground_eps` weighted
        # image (a `_field_ground.PairTables`: cos θ, p̂ components,
        # tangent·p̂ projections), cached per geometry object — same
        # identity-check pattern as _cached_basis / bspline's
        # `_image_refl_prep`. ρ_v/ρ_h are NOT cached: they depend on ε̃(ω)
        # and are recomputed per frequency by `PairTables.weights`. Since
        # momwire#332 unit B the point-matched fill no longer reads this
        # cache — it builds its own per-band tables via `_image_refl_band`
        # instead — so what is left resident here is only what
        # `SinusoidalGalerkinSolver` still asks `_image_refl_prep` for.
        self._cached_image_refl_prep: tuple | None = None
        # Per-instance medium-label memo (momwire#980 D1), the same slot
        # bspline and razor keep for the same reason: geometry and the three
        # ground kwargs are frozen after construction, so the labels are
        # computed once. Deliberately NOT hoisted into `_below_interface` —
        # the module is functions over data and holds no solver state.
        self._cached_wire_media: tuple | None = None
        # The medium the CURRENT solve runs in, set by `_operating_medium`
        # for the duration of one solve. `None` outside it, which is what
        # keeps every non-buried path structurally unchanged.
        self._active_medium = None
        self._active_r1_below = None

        if not wires:
            raise ValueError("wires must be non-empty")
        # momwire#2222: a buried wire's free end in the plane ends in the soil
        # (`_medium_spec.soil_free_ends`), before anything reads the geometry.
        wires, self.soil_ends = _medium_spec.soil_free_ends(wires, self.ground_z)
        self.wires_polylines = [np.asarray(w, dtype=float) for w in wires]
        for i, pl in enumerate(self.wires_polylines):
            if pl.ndim != 2 or pl.shape[0] < 2 or pl.shape[1] != 3:
                raise ValueError(f"wire {i}: polyline must be (M, 3) with M >= 2")

        # momwire#282 stage 1: ground CONTACT under the reflection-
        # coefficient ground is refused, at construction. Same condition,
        # same prose and same place in the constructor as `BSplineSolver`'s
        # — this is a statement about the GROUND, which both trunks share,
        # and not about either basis. The #282 contact-charge correction
        # (`_contact_charge_correction`) is what made this row answerable on
        # this trunk at all; it is unaffected, and keeps serving contact
        # under `ground_model="sommerfeld"`.
        if self.ground_eps is not None and self.ground_model == "refl-coef":
            touching = _ground_spec.contact_ends(self.wires_polylines, self.ground_z)
            if touching:
                where = ", ".join(f"wire {w} {kind}" for w, kind in touching)
                raise NotImplementedError(
                    f"{where} lies in the ground plane: "
                    f"{_ground_spec.CONTACT_UNDER_REFL_COEF_REFUSAL}"
                )

        n_w = len(self.wires_polylines)

        # Per-wire conductor radius (stevenmburns/momwire#147): a scalar
        # applies to every wire; a length-n_wires sequence gives each wire
        # (polyline) its own radius, mapped to segments via _wire_of_seg.
        # `_uniform_radius` is the scalar fast path — it keeps the
        # historical scalar code paths (and the single-`a` C++ kernels)
        # bit-identical whenever all wires share one radius, including
        # when that radius arrived as a uniform array.
        self._radius_per_wire, self._uniform_radius = _wire_spec.normalize_wire_radius(
            wire_radius, n_w
        )

        # Distributed series wire impedance (stevenmburns/momwire#131,
        # sinusoidal support #134): finite conductivity and/or a dielectric
        # jacket, same normalize/validate contract as BSplineSolver. This
        # solver is point-matched (NEC collocation), so the loading enters
        # as NEC's impedance boundary condition at the match points —
        # E_scat(n) − Z'_w·I(n) = −E_app(n) — a sparse subtraction of
        # Z'·(basis current at segment centre) in `_assemble_Z`, NOT the
        # Galerkin overlap the BSpline family uses. `wire_loss_power` DOES
        # use the closed-form ∫|I|² overlaps (a physical integral is basis-
        # scheme-independent).
        _wire_loading.configure_loading(
            self,
            n_w,
            wire_conductivity,
            insulation_radius,
            insulation_eps_r,
            distributed_rlc,
            insulation_loss_tangent,
        )

        if n_per_edge_per_wire is None:
            n_per_edge_per_wire = [None] * n_w
        if len(n_per_edge_per_wire) != n_w:
            raise ValueError(
                f"n_per_edge_per_wire length {len(n_per_edge_per_wire)} "
                f"!= number of wires {n_w}"
            )

        self.n_per_edge_per_wire = []
        for i, (pl, npe) in enumerate(zip(self.wires_polylines, n_per_edge_per_wire)):
            n_edges_w = pl.shape[0] - 1
            if npe is None:
                npe = self.nsegs
            if np.isscalar(npe):
                npe = [int(npe)] * n_edges_w
            npe = list(npe)
            if len(npe) != n_edges_w:
                raise ValueError(
                    f"wire {i}: n_per_edge length {len(npe)} "
                    f"!= number of edges {n_edges_w}"
                )
            self.n_per_edge_per_wire.append(npe)

        if feeds is None:
            if not (0 <= feed_wire_index < n_w):
                raise ValueError(f"feed_wire_index {feed_wire_index} out of range")
            self.feeds = [(int(feed_wire_index), feed_arclength, 1.0 + 0.0j)]
        else:
            # feeds=[] is legal only when the model is driven entirely through
            # junction ports (issue #172's rule, mirrored from BSplineSolver)
            # or through node ports/gaps (#182/#305) — the Galerkin subclass
            # declares those BEFORE super().__init__ runs, via the attribute,
            # because this base's signature never learns the port kwargs.
            if (
                len(feeds) == 0
                and not junction_ports
                and not getattr(self, "_node_drive_declared", False)
            ):
                raise ValueError("feeds must contain at least one entry")
            norm = []
            for i, f in enumerate(feeds):
                if len(f) != 3:
                    raise ValueError(
                        f"feeds[{i}]: expected (wire_index, arclength, voltage), got {f!r}"
                    )
                w_i, arc_i, v_i = f
                if not (0 <= w_i < n_w):
                    raise ValueError(
                        f"feeds[{i}]: wire_index {w_i} out of range [0, {n_w})"
                    )
                arc_i = None if arc_i is None else float(arc_i)
                norm.append((int(w_i), arc_i, complex(v_i)))
            self.feeds = norm

        self.feed_wire_index = self.feeds[0][0] if self.feeds else None
        self.feed_arclength = self.feeds[0][1] if self.feeds else None
        self.n_qp_const = n_qp_const

        # momwire#429 rank 8: the spec, its inference and its validation are
        # `_wire_spec.normalize_junctions` -- one owner, because a node-gap
        # port names a MEMBER of a group and every family has to agree with
        # every other about what the members are.
        self.junctions = _wire_spec.normalize_junctions(
            junctions, self.wires_polylines, self.n_per_edge_per_wire
        )

        self.junction_ports = self._normalize_junction_ports(junction_ports)
        # Sin-Galerkin advises at the end of its own constructor, once its
        # node ports and node gaps exist.
        if not hasattr(self, "_node_drive_declared"):
            # momwire#1378: any segment under two radii, anywhere (not only at a gap).
            # Advisory, once per solver, on the final mesh.
            _wire_spec.advise_short_segments(
                type(self).__name__,
                self.wires_polylines,
                self.n_per_edge_per_wire,
                self._radius_per_wire,
            )
            # momwire#959 (a stopgap until #1330): segments below the radius AT A
            # GAP leave the delta-gap model unreliable. Advisory, once per solver.
            _wire_spec.advise_gap_mesh_floor(
                type(self).__name__,
                self.wires_polylines,
                self.n_per_edge_per_wire,
                self._radius_per_wire,
                self.extended_kernel,
                _wire_spec.solver_gaps(self, junctions_are_gaps=self.extended_kernel),
                gap_model="segment",
            )
            # momwire#1632: wires of different radius meeting at a junction.
            # The point-matched lane only (Sin-Galerkin never reaches this
            # block), because it is this lane that follows NEC-2 there.
            #
            # momwire#2088: `wire_labels` is the deck's own name for each INPUT
            # wire (its GW tags), from `momwire.deck`; the Python API has none
            # and the advisory then says wire INDICES. Restricted to the wires
            # actually solved, as the junctions it is read against are.
            advise_radius_step(
                type(self).__name__,
                self.junctions,
                self._radius_per_wire,
                served=self._nec4_served_junctions(),
                wire_labels=(
                    None
                    if wire_labels is None
                    else self._wire_dedup.to_solved(wire_labels)
                    if self._wire_dedup is not None
                    else list(wire_labels)
                ),
            )
        # momwire#2111: the deck's tags per SOLVED wire, which the sector
        # route's refusals and advisory name; None through the Python API.
        self._wire_labels = (
            None
            if wire_labels is None
            else self._wire_dedup.to_solved(wire_labels)
            if self._wire_dedup is not None
            else list(wire_labels)
        )
        if not hasattr(self, "_node_drive_declared"):
            # momwire#1636: the extended kernel at a bend under delta/a = 2,
            # beside the radius-step advisory above: the point-matched lane
            # only, because it is this lane that follows NEC-2 there.
            advise_extended_kernel_bend(
                type(self).__name__,
                self.wires_polylines,
                self.n_per_edge_per_wire,
                self._radius_per_wire,
                self.junctions,
                self.extended_kernel,
                wire_labels=self._wire_labels,
            )
        # momwire#1912: the opt-in sector (block-circulant) route, as on
        # `BSplineSolver` (momwire#1029). LAST, because the check reads the
        # normalized junctions, feeds and loading above, and it refuses AT
        # CONSTRUCTION. `None` is the whole of the default path: no attribute
        # the dense fill or solve reads changes, and no route code runs.
        self._rotational_map = None
        self._rotational_copy_spread = None
        # momwire#1338: the keyword insists (a deck the route does not serve
        # is refused); None defers to MOMWIRE_X_ROTATIONAL_SYMMETRY, which
        # takes the route where it serves and otherwise declines, naming why
        # (`rotational_symmetry_declined`). The Galerkin subclass does not
        # honour the variable (`_features`), so there only the keyword asks.
        self.rotational_symmetry, self._rotational_map = _rotational_symmetry.resolve(
            self,
            rotational_symmetry,
            self._rotational_bound,
            self._rotational_check,
            partial=(
                None
                if partial_rotational_symmetry is None
                else bool(partial_rotational_symmetry)
            ),
            partial_bound=self._partial_rotational_bound,
            # The split is bs2's alone (momwire#2238 step 2).
            readings=("harmonic", "mirror"),
        )

    def _rotational_ground_kind(self):
        """The ground's name for the rotational-symmetry rule — the same
        seam, and the same answers, as `BSplineSolver`'s: every ground this
        family names is invariant under rotation about a vertical axis."""
        if self.ground_z is None:
            return "free"
        if self.ground_eps is None:
            return "pec"
        return self.ground_model

    def _rotational_check(self):
        """The §3 rule (`_rotational_symmetry.sector_map`) plus the scope of
        THIS family's route (momwire#1912), each refused by name before any
        fill.

        Served: every point-matched fill this family has — free space, a PEC
        or reflection-coefficient image, a Sommerfeld half-space with the
        deck above it, touching it, wholly inside it, or on both sides of it
        (the mixed fill, crossing node included: #1029's buried screen). Not
        yet: the Galerkin subclass (its own fill and testing) and the NEC-4
        dialect's junction (its cap columns are a whole-matrix pass)."""
        RS = _rotational_symmetry
        if hasattr(self, "_node_drive_declared"):
            raise RS.RotationalSymmetryRefused(
                f"rotational symmetry: {type(self).__name__} does not serve "
                "the sector route yet (momwire#1912 serves the point-matched "
                "SinusoidalSolver). Drop rotational_symmetry=True to solve "
                "this deck densely."
            )
        if self.junction_rule != "nec2":
            raise RS.RotationalSymmetryRefused(
                "rotational symmetry: the NEC-4 junction rule "
                f"(junction_rule={self.junction_rule!r}) is not served on the "
                "sector route yet; its cap columns are filled over the whole "
                "matrix. Drop rotational_symmetry=True to solve this deck "
                "densely."
            )
        smap = RS.sector_map(self)
        if smap.split is not None:
            # momwire#2238 step 2 is bs2 first: no point-matched split yet.
            raise RS.RotationalSymmetryRefused(
                "rotational symmetry: sub-structure split: the split is not "
                f"served on {type(self).__name__} yet (bs2 only). Drop "
                "rotational_symmetry=True to solve this deck densely."
            )
        return smap

    def _rotational_segments(self, geom):
        """`(sectors, axial, rows, row_of, D)`: the route's segment groups,
        the observer rows its fill holds (sector 0's and the axial group's,
        sorted), where each lives in the row-compact fill, and the reversed-
        member signs (None when no member runs backwards)."""
        RS = _rotational_symmetry
        n = int(geom["n_segs"])
        first = geom["wire_first"]
        sectors, axial = RS.segment_groups(self, first, n)
        rows = np.union1d(sectors[0], axial).astype(np.int64)
        row_of = np.full(n, -1, dtype=np.int64)
        row_of[rows] = np.arange(rows.size, dtype=np.int64)
        return sectors, axial, rows, row_of, RS.segment_signs(self, first, n)

    def _rotational_fill(self, geom, rows):
        """`(G, seg_view, k_solve)`: the row-compact point-matched fill of
        `rows` against every source, inside the solve's medium, the view it
        was filled through, and the wavenumber that view is read at (a
        wholly-buried solve's k_m, as on the dense path)."""
        with self._operating_medium(geom) as medium:
            _fill_report.note_sector_rows(self, rows.size, geom["n_segs"])
            G, seg_view = self._assemble_Z(
                geom, self.k, self._medium_eta(medium), obs_rows=rows
            )
            return G, seg_view, self.k

    def _compute_impedance_rotational(self):
        """`compute_impedance` on the sector route (momwire#1912): one fill
        of sector 0's rows and the axial rows against every source, one
        (m + p) harmonic-0 solve, the coefficients in the dense ordering."""
        RS = _rotational_symmetry
        if self._rotational_map.group is not None:
            return _mirror_symmetry.sin_compute_impedance(self)
        geom = self._build_geometry()
        sectors, axial, rows, row_of, D = self._rotational_segments(geom)
        v, voltages = self._feed_drive_vector(geom)
        if D is not None:
            v = D * v
        no_kcl = np.zeros((0, int(geom["n_segs"])), dtype=np.float64)
        # The drive guard BEFORE the fill, as bspline's (momwire#1029 2b).
        RS.check_drive(v, no_kcl, sectors)
        self._checkpoint()  # after geometry and drive, before the one-sector fill
        G, seg_view, _k = self._rotational_fill(geom, rows)
        if D is not None:
            G *= D[None, :]
        self._checkpoint()  # before the harmonic-0 solve
        alpha = RS.solve(self, G, v, no_kcl, sectors, axial, row_of=row_of)
        del G
        if D is not None:
            alpha = D * alpha
        # No LU of the whole G exists on the route, so nothing is stashed for
        # the wire-loading adjoint oracle; a stale one would be a wrong answer.
        self.Z_factors = None
        return self._feed_impedances(alpha, geom, seg_view, voltages), alpha

    def _compute_port_solution_rotational(self):
        """`compute_port_solution` on the sector route (momwire#1912): every
        port from the one row-compact fill, through the harmonics its columns
        need (`harmonic_blocks` / `solve_ports`, with no constraint rows —
        this basis carries its junction conditions in its coefficients)."""
        RS = _rotational_symmetry
        if self._rotational_map.group is not None:
            Y, alphas, geom, seg_view, k_solve = (
                _mirror_symmetry.sin_compute_port_solution(self)
            )
            return PortSolution(
                y=Y,
                coeffs=alphas,
                port_currents=Y,
                basis=_SegmentBasis(geom=geom, seg_view=seg_view, k=k_solve),
            )
        geom = self._build_geometry()
        sectors, axial, rows, row_of, D = self._rotational_segments(geom)
        n_segs = int(geom["n_segs"])
        feed_segs = geom["feed_segs"]
        n_ports = len(feed_segs)
        B = np.zeros((n_segs, n_ports), dtype=np.complex128)
        for j, fi in enumerate(feed_segs):
            B[fi, j] = -1.0 / geom["seg_h"][fi]
        Bt = B if D is None else D[:, None] * B
        no_kcl = np.zeros((0, n_segs), dtype=np.float64)
        harmonics = RS.harmonics_needed(Bt, no_kcl, sectors)
        self._checkpoint()  # after geometry and ports, before the one-sector fill
        G, seg_view, k_solve = self._rotational_fill(geom, rows)
        if D is not None:
            G *= D[None, :]
        blocks = RS.harmonic_blocks(self, G, sectors, axial, harmonics, row_of=row_of)
        del G
        self._checkpoint()  # before the harmonic solves
        alphas = RS.solve_ports(blocks, Bt, no_kcl, sectors, axial)
        if D is not None:
            alphas = D[:, None] * alphas
        Y = np.zeros((n_ports, n_ports), dtype=np.complex128)
        for j in range(n_ports):
            for i, fi in enumerate(feed_segs):
                Y[i, j] = self._feed_segment_current(alphas[:, j], seg_view, fi)
        return PortSolution(
            y=Y,
            coeffs=alphas,
            port_currents=Y,  # the same object: the readout IS the Y matrix
            basis=_SegmentBasis(geom=geom, seg_view=seg_view, k=k_solve),
        )

    def _nec4_served_junctions(self):
        """The junctions the NEC-4 junction solve will take, decided at
        construction for the radius-step advisory (momwire#1644): None when
        the option is off, else every ungrounded junction -- or none at all
        under a reflection-coefficient ground or with a wire below the
        interface, where `_nec4_live` keeps NEC-2's basis."""
        if self.junction_rule != "nec42":
            return None
        if self.ground_eps is not None and self.ground_model != "sommerfeld":
            return frozenset()
        gz = self.ground_z
        served = set()
        for j, members in enumerate(self.junctions):
            w0, end0 = members[0]
            pl = np.asarray(self.wires_polylines[w0], dtype=np.float64)
            if gz is not None:
                if any(
                    float(np.min(np.asarray(q, dtype=np.float64)[:, 2]))
                    < gz
                    - _ground_spec.ground_touch_tol(np.asarray(q, dtype=np.float64))
                    for q in self.wires_polylines
                ):
                    return frozenset()
                pt = pl[0] if end0 == "start" else pl[-1]
                if abs(pt[2] - gz) <= _ground_spec.ground_touch_tol(pl):
                    continue
            served.add(j)
        return frozenset(served)

    def _reject_junction_ports(self):
        """Refuse `junction_ports=` on the point-matched solver.

        Not a plumbing gap — the basis excludes the port (issue #177, where
        the full derivation lives so it isn't redone). Junction continuity
        here is enforced INSIDE the sinusoidal basis via the N⁻/N⁺ neighbour
        tables, so every basis function satisfies KCL at every junction as an
        algebraic identity (measured residuals ~1e-13 on a 3-way star) — the
        span simply contains no current with nonzero net inflow at a node, at
        any mesh density. Relaxing a junction's neighbour entries yields I = 0
        free ends, and a KCL row added on top would enforce 0 = 0. A real port
        needs Galerkin (segment-integrated) test rows the entire
        point-collocation field stack doesn't provide — NEC-2 has the same
        limitation for the same reason (its EX/NT/TL port is a segment-centre
        delta gap; a node-localized EMF samples to a zero RHS).

        `SinusoidalGalerkinSolver` overrides this to a no-op so the port
        basis column CAN be built and measured there — but its solves refuse
        too, for a second and stronger reason #177 did not anticipate
        (momwire#182 M5: the port basis's node charge is priced at the
        wire radius by this family's field kernel). See that class.
        """
        raise NotImplementedError(_JUNCTION_PORTS_REFUSAL)

    def _reject_point_feed_model(self):
        """Refuse `feed_model="point"` on the point-matched solver.

        Not a plumbing gap and not an RHS formula nobody has written down yet
        — the pairing that RHS *is* does not exist. Collocation tests with
        δ(s − s_m), so row m's drive is ⟨δ_m, E_app⟩ = E_app(s_m), defined
        only where E_app is a FUNCTION. The zero-width gap's applied field is
        the distribution E_app = V·δ(s − s0), and δ·δ is not one: there is no
        number to put in the feed row, and 0 in every other row is the
        unexcited problem. `SinusoidalGalerkinSolver` carries the same source
        only because its pairing ⟨f_i, E_app⟩ tests against a continuous f_i,
        on which the delta collapses to the drive column −V·f_i(s0)
        (momwire#192). The feed-model axis is a property of the TESTING.

        Every regularization of the delta collapses into one of two dead ends.
        Replace δ by a nascent delta g_w of unit integral and width w, and
        sample: v_m = −V·g_w(s_m − s0). Measured on the canonical 0.962 λ/2
        dipole over N = 41…641 (momwire#212, report §17):

          **w ≪ h.** Every match point but the feed's sees ~0 while the feed
          row sees −V·g_w(0) ≈ −V/w, so the RHS is the segment-gap RHS scaled
          by h/w, and Z — homogeneous of degree −1 in the RHS — comes out
          (w/h)·Z_segment. Collocation reads the source's WIDTH off the feed
          row's amplitude and cannot tell a narrow gap from a small voltage,
          so a sub-mesh width is returned as a fraction of a volt. The only
          width this model already owns is the wire radius: the b → a limit of
          the magnetic frill, i.e. a delta ring of magnetic current at ρ = a,
          whose on-axis field E_z = (V a²/2)(1 + jkR)e^{−jkR}/R³ with
          R = √(d² + a²) is smooth, finite everywhere, integrates to V, and
          has no free parameter left (the textbook frill's entire content is
          its b/a — exactly the modeling parameter a zero-width gap may not
          introduce). Evaluated in this solver's own kernel convention — ring
          on the surface, observation on the axis, which reproduces the
          source-filament / BC-on-surface separation √(d² + a²) the fill
          already uses — it has w = 2a, and a/h ≤ 3.0e-2 across the whole
          ladder. Measured: the sampled RHS is the segment-gap RHS times
          h/2a to ≤2.8e-5 relative, and Z DOUBLES at every mesh doubling
          (0.270 → 0.533 → 1.059 → 2.112 → 4.218 Ω at N = 41…641) rather than
          stabilizing. Not the segment gap's log walk — a linear one.

          **w ≳ h.** The source is mesh-resolved and collocation is consistent
          again, but w is then a modeling parameter, and the smallest one the
          mesh resolves is w = h — which IS NEC's segment gap. Confirmed from
          the other side: the exact cell average of the zero-width field above
          reproduces the segment gap's −V/h to 6.0e-8…1.4e-6 of |Z| on the
          same ladder, four decades inside the (a/h)² bound.

        So under collocation the segment gap is not a rival source model to
        the point gap — it is the point gap, rendered at the only resolution
        collocation has. There is nothing left to opt into, which is why this
        is a refusal rather than a second default.

        A Hallén-style particular-solution forcing term is the one remaining
        escape and is rejected on scope: it needs the infinite-wire kernel's
        Fourier inversion to get J_p, J_p satisfies neither this basis's end
        conditions nor its junction tables, and moving the unknown changes
        what "the basis" means — which would break the one-axis-at-a-time
        discipline the whole instrument exists to keep.
        """
        raise NotImplementedError(_POINT_FEED_MODEL_REFUSAL)

    def _normalize_junction_ports(self, junction_ports):
        """Validate `junction_ports=` into a list of (junction_index, voltage).

        Same rules as `BSplineSolver` (issue #172): entries may be a plain
        int (voltage 0) or a (index, voltage) pair; indices must be in range
        and may not repeat. Returns [] when there are none, which is the only
        outcome the point-matched solver ever reaches — it raises in
        `_reject_junction_ports` first.
        """
        if not junction_ports:
            return []
        out = []
        seen = set()
        for p in junction_ports:
            j_idx, volt = (p, 0.0 + 0.0j) if np.isscalar(p) else p
            j_idx = int(j_idx)
            if not (0 <= j_idx < len(self.junctions)):
                raise ValueError(
                    f"junction_ports: junction index {j_idx} out of range "
                    f"[0, {len(self.junctions)})"
                )
            if j_idx in seen:
                raise ValueError(f"junction_ports: junction {j_idx} listed twice")
            seen.add(j_idx)
            out.append((j_idx, complex(volt)))
        return out

    def _fill_eta(self, k, eta):
        """The wave impedance a fill at wavenumber `k` runs with (momwire#995).

        `eta` is the caller's, and every production path passes it alongside
        `k`. `None` means "the solver's own", which is only ever right at a
        REAL k — free space, whose eta does not depend on frequency. At a
        complex k it would be air's eta in a lossy medium, so that is refused
        (`_ETA_REQUIRED`) rather than answered.
        """
        if eta is not None:
            return eta
        if _complex_k(k):
            raise ValueError(_ETA_REQUIRED)
        return self.eta

    def _leggauss_cached(self, n: int) -> tuple[np.ndarray, np.ndarray]:
        cached = self._leggauss_cache.get(n)
        if cached is not None:
            return cached
        gx, gw = (np.array(a, dtype=np.float64) for a in leggauss(n))
        self._leggauss_cache[n] = (gx, gw)
        return gx, gw

    # ------------------------------------------------------------------
    # Geometry build
    # ------------------------------------------------------------------

    def _n_extra_cols(self):
        """Basis columns beyond the one-per-segment expansion. None on this
        family; SG adds its junction ports and crossing wings."""
        return 0

    def _crossing_node_in_basis(self):
        """Whether this family imposes the crossing node's condition in the
        basis (momwire#1223). The point-matched lane does: I continuous and
        I'_above = I'_below/eps~, through `_basis_coefs`' two-k recipe on
        ordinary junction edges. SG does not: its node is C0 and the
        condition emerges from its Galerkin wings and corner."""
        return True

    def _is_crossing(self, geom):
        """Does this deck have a junction that CROSSES the interface?

        Asked BEFORE `_is_mixed`, because a crossing deck is mixed too and
        the two want opposite things from the cross pair: D2 builds a
        transmitted grid, and a crossing deck must never have one. Measured
        rather than argued — a crossing deck sent down D2's route is refused
        by the theta-floor cost law ("observer elevation of 0.07594 deg,
        below the 0.1445 deg this transmitted grid can pay for"), because
        its wires touch the plane. `serve_plan(crossing=True)` skips that
        section for the same reason: the cross pair is `_crossing_fill`'s
        designed DIRECT evaluation and no grid is ever built for it.
        """
        return bool(self._crossing_junction_indices())

    def _seg_offsets(self, geom):
        """bspline's `seg_offsets` from this trunk's `wire_first`/`wire_last`.

        Derived and asserted contiguous rather than kept as a second
        segment-labelling rule — the same contract `_below_segments` holds.
        """
        first = np.asarray(geom["wire_first"], dtype=np.int64)
        last = np.asarray(geom["wire_last"], dtype=np.int64)
        offsets = np.append(first, int(geom["n_segs"]))
        if not np.array_equal(last + 1, offsets[1:]):
            raise AssertionError("wire segment spans are not contiguous")
        return offsets

    def _crossing_context(self, geom, seg_view, medium):
        """What the crossing fill reads off this solver, as data.

        The basis arrives as a `SinusoidalBasisSampler` rather than as
        polynomials — the fill never sees the solver, and since momwire#980
        step B any `BasisSampler` serves. The sampler is built at the
        ABOVE medium's k because `axis_data` samples both axes through one
        basis object; each wing's own coefficients already carry its medium,
        because `seg_view` is D2's per-segment stitch and no basis spans the
        interface once the node is C0.

        A TWO-RADIUS node (momwire#1630, SG only: `_refuse_crossing_scope`)
        carries `a_above` / `a_below`, with `a_wire` their minimum, as
        bspline's context does: the axes are graded at the finer radius and
        the two-radius blocks pick the radius the U5 rule names.
        """
        two = self._two_radius_crossing()
        return _crossing_fill.CrossingContext(
            basis=SinusoidalBasisSampler(
                seg_view,
                medium.k_p,
                geom["seg_h"],
                int(geom["n_segs"]) + self._n_extra_cols(),
            ),
            geom=_crossing_fill.AxisGeometry(
                np.asarray(geom["seg_l"]),
                np.asarray(geom["seg_r"]),
                np.asarray(geom["seg_h"]),
                np.asarray(geom["seg_tangents"]),
                self._seg_offsets(geom),
            ),
            medium=medium,
            ground_z=float(self.ground_z),
            a_wire=float(self._radius_per_wire[0]) if two is None else min(two),
            omega=self.omega,
            mu=self.mu,
            eps=self.eps,
            a_above=None if two is None else two[0],
            a_below=None if two is None else two[1],
            # momwire#2192: the far buried wires' line tests at their own radius
            wire_radius=None
            if two is None
            else tuple(float(r) for r in self._radius_per_wire),
            cancel=self._cancel,
        )

    def _two_radius_crossing(self):
        """`(a_above, a_below)` for a served TWO-RADIUS crossing deck, else
        None (momwire#1630) — `_below_interface.two_radius_crossing` over this
        deck's validated crossing junctions, bspline's reading of the rule."""
        radii = np.asarray(self._radius_per_wire, dtype=float)
        if float(radii.max()) - float(radii.min()) <= 0.0:
            return None
        crossing = self._crossing_junction_indices()
        if not crossing:
            return None
        return _below_interface.two_radius_crossing(
            self._wire_media(), radii, crossing, self.junctions
        )

    def _crossing_junction_indices(self):
        """Junctions that CROSS the interface (momwire#980 D3), by index.

        Answered through `_below_interface`, so this trunk's scope check and
        its refusals are bspline's — one radius per side of the interface (the
        two-radius node, momwire#1630), the buried hub, crossing nodes at least
        `MIN_CROSSING_NODE_SEPARATION_M` apart — rather than a second reading
        of the same rules. Empty whenever the deck has no lower medium, which keeps every
        shipped path on the base's empty answer.

        A crossing junction's members must NOT take the grounded-junction
        self-image atom: that atom is the contact physics for a wire meeting
        its OWN image, and at a crossing node the partner is a real wire in
        the other medium whose interface content the crossing fill's corner
        already carries. Taking it would price the node twice.
        """
        # momwire#1223 U1: hoisted from SG with the base's answer kept. A
        # family that does not serve a crossing junction (the point-matched
        # lane until stage 2 lifts it) takes the empty set, as it always has:
        # its crossing decks are refused by name in `_wire_media`, and this
        # method must not reach that refusal, or the ones in
        # `crossing_junctions`, earlier than it used to.
        if not self._serves_crossing():
            return frozenset()
        if self.ground_z is None or not self._lower_medium() or not self.junctions:
            return frozenset()
        crossing = _below_interface.crossing_junctions(
            self._wire_media(),
            self.junctions,
            self._grounded_junctions(),
            self.wires_polylines,
            self.ground_z,
            self._radius_per_wire,
            two_radius=True,
        )
        self._refuse_coincident_crossing_members(crossing)
        self._refuse_crossing_scope(crossing)
        return crossing

    def _node_adjacent_edge(self, w, end):
        """The member's node-adjacent polyline edge, node vertex FIRST."""
        pl = np.asarray(self.wires_polylines[w], dtype=float)
        return (pl[0], pl[1]) if end == "start" else (pl[-1], pl[-2])

    def _refuse_crossing_scope(self, crossing):
        """Stage 2's coverage on the point-matched lane (momwire#1223,
        decision 6): one crossing node per deck, joining exactly two members,
        at one wire radius (momwire#1630, `_CROSSING_TWO_RADIUS_REFUSAL`).
        SG serves every crossing geometry and overrides this away."""
        radii = np.asarray(self._radius_per_wire, dtype=float)
        if crossing and float(radii.max()) - float(radii.min()) > 0.0:
            raise NotImplementedError(
                f"crossing junction {crossing[0]} joins wires of different "
                f"radii: {_CROSSING_TWO_RADIUS_REFUSAL}"
            )
        if len(crossing) > 1:
            raise NotImplementedError(
                f"{len(crossing)} crossing junctions: {_CROSSING_MULTI_NODE_REFUSAL}"
            )
        for j in crossing:
            if len(self.junctions[j]) != 2:
                raise NotImplementedError(
                    f"crossing junction {j} joins {len(self.junctions[j])} members: "
                    f"{_CROSSING_HUB_REFUSAL}"
                )
        self._refuse_oblique_crossing(crossing)

    def _refuse_oblique_crossing(self, crossing):
        """Option A's scope (momwire#1223): the node's two members' tilts off
        the interface normal sum to at most `_CROSSING_TILT_SUM_MAX_DEG`. A
        scope on what the lane SERVES, not on its machinery: the two-k recipe
        and the point-observer blocks hold their identities at any angle, and
        their unit gates reach an oblique node by overriding this away."""
        for j in crossing:
            tilts = [self._node_edge_tilt_deg(w, end) for w, end in self.junctions[j]]
            if sum(tilts) > _CROSSING_TILT_SUM_MAX_DEG + 1e-9:
                each = " + ".join(f"{t:.1f}" for t in tilts)
                raise NotImplementedError(
                    f"crossing junction {j}: its members' tilts off the interface "
                    f"normal sum to {sum(tilts):.1f} degrees ({each}): "
                    f"{_CROSSING_OBLIQUE_REFUSAL}"
                )

    def _node_edge_tilt_deg(self, w, end):
        """Angle between a member's node-adjacent edge and the interface
        normal (0 for a vertical member, 90 for one lying in the plane)."""
        node, nxt = self._node_adjacent_edge(w, end)
        d = np.asarray(nxt, dtype=float) - np.asarray(node, dtype=float)
        cos = abs(d[2]) / float(norm3(d))
        return float(np.degrees(np.arccos(min(1.0, cos))))

    def _refuse_coincident_crossing_members(self, crossing):
        """Refuse a crossing junction whose members run the same path.

        Geometry only, and asked of the POLYLINES rather than the mesh: two
        members are coincident when both endpoints of their node-adjacent
        edges agree to within one wire radius, which is the separation below
        which the thin-wire kernel stops distinguishing them at all.

        `BSplineSolver` serves this spelling, so the refusal lives here rather
        than in `_below_interface.crossing_junctions`, which both families
        share.
        """
        if not crossing:
            return
        radii = np.asarray(self._radius_per_wire, dtype=float)
        for j in crossing:
            members = list(self.junctions[j])
            edges = [self._node_adjacent_edge(w, e) for w, e in members]
            for i in range(len(edges)):
                for jj in range(i + 1, len(edges)):
                    (n0, f0), (n1, f1) = edges[i], edges[jj]
                    # The PAIR's own radius (momwire#1630): at a two-radius
                    # node the deck's largest radius is the above wire's, and
                    # judging two thin buried legs by it calls legs 10 mm
                    # apart under a 19 mm mast "coincident". One radius per
                    # deck reads exactly as before.
                    a = max(radii[members[i][0]], radii[members[jj][0]])
                    if norm3(n0 - n1) <= a and norm3(f0 - f1) <= a:
                        raise NotImplementedError(
                            _COINCIDENT_CROSSING_MEMBERS_REFUSAL.format(
                                j=j, a=members[i][0], b=members[jj][0]
                            )
                        )

    def _grounded_junctions(self):
        """Junctions whose shared point lies in the plane — their KCL row is
        dropped, because current may flow into the ground stake."""
        return _below_interface.grounded_junctions(
            self.wires_polylines, self.ground_z, self.junctions
        )

    def _junction_members(self, geom, j_idx):
        """(segment index, σ) for every wire-end at junction `j_idx`.

        σ is the sign the extension shape below is stamped with: +1 when the
        junction node is at the member segment's natural end-2 (`seg_r`), −1
        when it is at end-1 (`seg_l`) — the same L/R rule `_build_geometry`
        applies to a real N⁻ neighbour. Under the current-shape convention
        I(s) = σA + B·sin(ks) + σC·cos(ks) that sign is exactly what makes
        the shape's current flow INTO the node in both orientations.
        """
        members = []
        for w, end in self.junctions[j_idx]:
            if end == "start":
                members.append((geom["wire_first"][w], -1))
            else:
                members.append((geom["wire_last"][w], +1))
        return members

    def _serves_buried(self):
        """Whether THIS solver can fill a deck below the interface.

        True since momwire#1222 (#1220 stage 1): the point-matched lane fills
        a wholly-buried deck at k_m and a MIXED (detached) deck per class,
        and SG has since #980. So `_build_geometry`'s blanket refusal is
        lifted for the family, and every narrower question is answered by
        name one level down, where the reason is known: `_medium_spec.
        wire_media` for a buried wire over a ground with no lower medium, a
        mid-span crossing and contact-with-buried, and `_wire_media` for a
        crossing JUNCTION on a family that has no crossing serve.
        """
        return True

    @_wire_spec.reads_input_wires("placements")
    def feed_placements(self):
        """Where each entry of ``feeds`` lands, as one
        :class:`~momwire.FeedPlacement` per feed, in order (momwire#1059).

        A segment gap is its segment, so the centre of the segment the snap
        chose is reported; a request between two centres reports the half-cell
        move the smaller-arclength rule made. `SinusoidalGalerkinSolver` under
        ``feed_model="point"`` reports the point it actually drives instead.
        """
        exact = self._feed_placed_at_request()
        return tuple(
            _feed_snap.FeedPlacement(w, requested, clamped if exact else centre)
            for w, requested, clamped, centre in self._build_geometry()["feed_sites"]
        )

    def _feed_placed_at_request(self):
        """False: point-matched testing drives a whole segment (the point gap
        is refused here, momwire#212), so a feed sits at its segment's centre."""
        return False

    def _geometry_memo_key(self):
        """``(frozen polylines, extra)`` for :data:`_GEOMETRY_MEMO`, or None
        when this solver's geometry is not safe to share.

        The tables are a function of the structure, never of k: the wires
        (the very arrays of a prepared mesh, recognised by identity, so a
        solver built from any other arrays never hits), their segment counts,
        the junction groups, where the feeds sit and how they snap, the ground
        plane's height and the junction rule. The class is in the key because
        the snap and the crossing rules are the family's. A deck that sets a
        finite ground, a lower medium or any per-wire loading is left alone:
        the crossing test and the feed snap's mirror test read those, and a
        multi-frequency deck is the case that pays, not these.
        """
        if self.ground_eps is not None:
            return None
        for name in (
            "wire_conductivity",
            "insulation_radius",
            "insulation_eps_r",
            "insulation_loss_tangent",
            "distributed_rlc",
        ):
            if getattr(self, name, None) is not None:
                return None
        arrays = frozen_tuple(self.wires_polylines)
        if arrays is None:
            return None
        try:
            extra = (
                type(self),
                tuple(map(tuple, self.n_per_edge_per_wire)),
                tuple(map(tuple, self.junctions)),
                tuple((int(w), arc) for w, arc, _v in self.feeds),
                self.feed_model,
                self.ground_z,
                self.junction_rule,
                np.asarray(self._radius_per_wire, dtype=np.float64).tobytes(),
            )
            hash(extra)
        except (AttributeError, TypeError, ValueError):
            return None
        return arrays, extra

    def _build_geometry(self):
        """The geometry tables (:meth:`_build_geometry_fresh`), shared by every
        solver of one prepared mesh: a deck solves one structure at every
        frequency and the tables do not know the frequency, so the second
        solver takes the first's. Only a solver whose inputs
        :meth:`_geometry_memo_key` can name shares; any other builds its own,
        as it always did. A hit is the very dict a fresh build returns, its
        arrays made read-only so a solver that wrote to them would fail where
        it wrote rather than change another solver's answer."""
        if self._cached_geometry is not None:
            return self._cached_geometry
        key = self._geometry_memo_key()
        if key is None:
            return self._build_geometry_fresh()
        geom = _GEOMETRY_MEMO.get(key[0], key[1], self._build_geometry_frozen)
        self._cached_geometry = geom
        return geom

    def _build_geometry_frozen(self):
        """:meth:`_build_geometry_fresh`, its arrays read-only (see there)."""
        geom = self._build_geometry_fresh()
        for value in geom.values():
            if isinstance(value, np.ndarray):
                value.setflags(write=False)
        return geom

    def _build_geometry_fresh(self):
        """Discretize wires into segments and build the N^-/N^+ neighbor
        tables for every segment, with arc-flip σ signs.

        For a segment n at the head of a wire-segment sequence whose
        natural arc direction matches NEC's convention (segment's `end-2` =
        `seg_r` is at the junction node when treated as an N^- neighbour
        of another basis), σ = +1. When the natural tangent is reversed
        relative to NEC's expected arc, σ = -1.
        """
        if self._cached_geometry is not None:
            return self._cached_geometry
        # Every edge of every wire at once (momwire#1916 part D): the per-edge
        # loop this replaces ran ~6 numpy calls per edge, 0.03 s a solver on
        # the ELT whip's 4,067 edges. Same operations, element for element:
        # `norm3`'s length, `vec / len` for the tangent, `len / n_e` for the
        # step, numpy's `linspace(0, 1, n_e + 1)` (`i * (1 / n_e)`, its last
        # point 1.0) for the fractions, then `p0 + frac * vec`.
        # The edge count is the polyline's; its segment counts are read up
        # to it, as the loop's `npe_list[e_idx]` did.
        counts, edges_per_wire = _mesh_walk.edge_counts(
            [
                [npe[e] for e in range(pl.shape[0] - 1)]
                for pl, npe in zip(self.wires_polylines, self.n_per_edge_per_wire)
            ]
        )
        p0, p1 = _mesh_walk.edge_endpoints(self.wires_polylines, edges_per_wire)
        vec = p1 - p0
        edge_len = norm3(vec) if vec.shape[0] else np.zeros(0)
        short = np.flatnonzero(edge_len < 1e-15)
        if short.size:
            e = int(short[0])
            w_of = np.repeat(np.arange(edges_per_wire.size), edges_per_wire)
            w_idx = int(w_of[e])
            e_idx = e - int(np.sum(edges_per_wire[:w_idx]))
            raise ValueError(f"wire {w_idx} edge {e_idx} has zero length")
        tan = vec / edge_len[:, None]
        h_e = edge_len / counts.astype(np.float64)
        n_segs = int(counts.sum())
        edge_of_seg = np.repeat(np.arange(counts.size, dtype=np.int64), counts)
        seg_start = np.zeros(counts.size + 1, dtype=np.int64)
        np.cumsum(counts, out=seg_start[1:])
        i_in_edge = np.arange(n_segs, dtype=np.int64) - seg_start[:-1][edge_of_seg]
        step = 1.0 / counts.astype(np.float64)
        frac_l = i_in_edge.astype(np.float64) * step[edge_of_seg]
        i_r = i_in_edge + 1
        frac_r = np.where(
            i_r == counts[edge_of_seg],
            1.0,
            i_r.astype(np.float64) * step[edge_of_seg],
        )
        seg_l = p0[edge_of_seg] + frac_l[:, None] * vec[edge_of_seg]
        seg_r = p0[edge_of_seg] + frac_r[:, None] * vec[edge_of_seg]
        seg_c = 0.5 * (seg_l + seg_r)
        seg_t = tan[edge_of_seg]
        seg_h = h_e[edge_of_seg]
        segs_per_wire = np.zeros(edges_per_wire.size, dtype=np.int64)
        if counts.size:
            np.add.at(
                segs_per_wire,
                np.repeat(np.arange(edges_per_wire.size), edges_per_wire),
                counts,
            )
        ends = np.cumsum(segs_per_wire)
        wire_first_seg: list[int] = (ends - segs_per_wire).tolist()
        wire_last_seg: list[int] = (ends - 1).tolist()
        n_segs = seg_l.shape[0]

        # Per-segment N^- / N^+ neighbours — built directly as flat arrays
        # (nm_basis, nm_seg, nm_sigma and the np_ trio), where each entry
        # k is a single (basis i, neighbour seg j, σ) triple. No
        # list-of-lists intermediate, no per-seg Python append loop.
        #
        # nm_basis[k] = i  → basis i has a N⁻ neighbour at seg j
        #   nm_seg[k] = j     ("j's NEC end-2 coincides with i's end-1")
        # nm_sigma[k] = σ.   In-wire connections use σ = +1; junction
        # connections use ±1 per the L/R side rule below.
        nm_basis_chunks: list[np.ndarray] = []
        nm_seg_chunks: list[np.ndarray] = []
        nm_sigma_chunks: list[np.ndarray] = []
        np_basis_chunks: list[np.ndarray] = []
        np_seg_chunks: list[np.ndarray] = []
        np_sigma_chunks: list[np.ndarray] = []

        # In-wire neighbours: per wire, segs [first+1..last] each get nm
        # = (i-1, +1) and segs [first..last-1] each get np = (i+1, +1): every
        # segment but a wire's first (last), in order, as one array each.
        not_first = np.ones(n_segs, dtype=bool)
        not_last = np.ones(n_segs, dtype=bool)
        if n_segs:
            not_first[np.asarray(wire_first_seg, dtype=np.int64)] = False
            not_last[np.asarray(wire_last_seg, dtype=np.int64)] = False
        nm_b = np.flatnonzero(not_first).astype(np.int64)
        np_b = np.flatnonzero(not_last).astype(np.int64)
        if nm_b.size:
            nm_basis_chunks.append(nm_b)
            nm_seg_chunks.append(nm_b - 1)
            nm_sigma_chunks.append(np.ones(nm_b.size, dtype=np.int8))
            np_basis_chunks.append(np_b)
            np_seg_chunks.append(np_b + 1)
            np_sigma_chunks.append(np.ones(np_b.size, dtype=np.int8))

        # Junctions AT the ground plane (#151): NEC's conect() connects a
        # ground-touching end to ground ONLY — it never searches for real
        # partners there (`icon1[i] = i; jump = TRUE` in nec2c). So a
        # grounded junction emits NO inter-wire neighbour entries: each
        # member is independently ground-connected (self-image basis), and
        # the members couple through the plane via their images.
        grounded_junctions = set()
        gz = self.ground_z
        if gz is not None:
            for j_i, jn in enumerate(self.junctions):
                w0, end0 = jn[0]
                pl0 = np.asarray(self.wires_polylines[w0], dtype=np.float64)
                pt = pl0[0] if end0 == "start" else pl0[-1]
                if abs(pt[2] - gz) <= _ground_spec.ground_touch_tol(pl0):
                    grounded_junctions.add(j_i)
        # A CROSSING junction is grounded too (its node is in the plane), and
        # the family decides what it becomes (momwire#1223): SG leaves it the
        # C0 node its wings and corner complete; the point-matched lane
        # imposes the node condition IN THE BASIS, so there it is an ordinary
        # junction with neighbour edges, and `_basis_coefs`' two-k recipe
        # weights the edges that cross the interface. Empty on the base until
        # stage 2 lifts its crossing refusal (`_serves_crossing`).
        crossing_j = (
            self._crossing_junction_indices() if grounded_junctions else frozenset()
        )
        edges_at = crossing_j if self._crossing_node_in_basis() else frozenset()

        # Junction neighbours: small Python loop (junctions count is O(1)
        # in geometry size — 2-4 junctions on typical antennas, with K=2-6
        # members each producing K(K-1) edges). Append to per-junction
        # Python lists, then convert to numpy once.
        junc_nm_basis: list[int] = []
        junc_nm_seg: list[int] = []
        junc_nm_sigma: list[int] = []
        junc_np_basis: list[int] = []
        junc_np_seg: list[int] = []
        junc_np_sigma: list[int] = []
        for j_i, jn in enumerate(self.junctions):
            if j_i in grounded_junctions and j_i not in edges_at:
                continue
            # (segment_idx, which_end_of_segment_is_at_node) for every
            # wire-end at this junction.
            members = []
            for w, end in jn:
                if end == "start":
                    seg_idx = wire_first_seg[w]
                    end_side = "L"  # seg_l of this segment is at node
                else:
                    seg_idx = wire_last_seg[w]
                    end_side = "R"  # seg_r of this segment is at node
                members.append((seg_idx, end_side))
            # Every (i, j) pair with i != j contributes one edge from i's
            # perspective — N^- or N^+ depending on i's side at the node.
            for a_idx in range(len(members)):
                i_seg, i_side = members[a_idx]
                for b_idx in range(len(members)):
                    if b_idx == a_idx:
                        continue
                    j_seg, j_side = members[b_idx]
                    if i_side == "L":
                        # j is in N^-(i). σ = +1 if j's natural seg_r is at
                        # the node (j_side == "R"), else −1.
                        sigma = +1 if j_side == "R" else -1
                        junc_nm_basis.append(i_seg)
                        junc_nm_seg.append(j_seg)
                        junc_nm_sigma.append(sigma)
                    else:
                        # j is in N^+(i). σ = +1 if j's natural seg_l is at
                        # the node (j_side == "L"), else −1.
                        sigma = +1 if j_side == "L" else -1
                        junc_np_basis.append(i_seg)
                        junc_np_seg.append(j_seg)
                        junc_np_sigma.append(sigma)
        if junc_nm_basis:
            nm_basis_chunks.append(np.asarray(junc_nm_basis, dtype=np.int64))
            nm_seg_chunks.append(np.asarray(junc_nm_seg, dtype=np.int64))
            nm_sigma_chunks.append(np.asarray(junc_nm_sigma, dtype=np.int8))
        if junc_np_basis:
            np_basis_chunks.append(np.asarray(junc_np_basis, dtype=np.int64))
            np_seg_chunks.append(np.asarray(junc_np_seg, dtype=np.int64))
            np_sigma_chunks.append(np.asarray(junc_np_sigma, dtype=np.int8))

        # Per-feed segment index: for each feed, the segment on its wire
        # whose center is closest to the requested arclength (default:
        # midpoint of the wire). Primary feed kept as `feed_seg` for
        # back-compat with single-feed callers / fields.
        #
        # `feed_xi` is what is LEFT OVER — the requested arclength's offset
        # from that segment's centre, in metres, signed along the wire's arc.
        # A caller that names a segment centre gets 0 and nothing changes; a
        # caller that names a KNOT gets ±h/2 (momwire#648).
        #
        # The distinction only reaches the fill under `feed_model="point"`,
        # and that is not an implementation limit but what the two source
        # models ARE: a segment gap is E_app spread over one segment, so its
        # position is that segment and there is no sub-segment offset to
        # honour. A zero-width gap is a point, and a point can be anywhere.
        # `SinusoidalGalerkinSolver._drive_columns` reads this; the segment
        # branch and the whole point-matched family ignore it.
        feed_segs = []
        feed_xi = []
        # (wire, requested, clamped, centre) per feed, for `feed_placements`:
        # the request as named (None resolved to the midpoint), the arclength
        # the point gap uses, and the centre of the segment the snap chose.
        feed_sites = []
        for w_f, arc_req, _v in self.feeds:
            first = wire_first_seg[w_f]
            last = wire_last_seg[w_f]
            feed_h_w = seg_h[first : last + 1]
            feed_arc_centers = np.cumsum(feed_h_w) - 0.5 * feed_h_w
            total_arc = float(np.sum(feed_h_w))
            feed_arc = arc_req if arc_req is not None else 0.5 * total_arc
            feed_arc = min(max(feed_arc, 0.0), total_arc)
            pick, _margin = _feed_snap.snap(
                feed_arc_centers,
                feed_arc,
                total_arc=total_arc,
                family=type(self).__name__,
                wire=w_f,
                # A point gap carries the remainder in `feed_xi` and sits
                # where it was asked whichever centre won, so only a
                # grid-locked feed has a tie that moves the port (#1262).
                mirror=None
                if self.feed_model == "point"
                else (lambda a, b, w=w_f: _feed_snap.mirror_images(self, w, a, b)),
            )
            feed_segs.append(first + pick)
            feed_xi.append(float(feed_arc - feed_arc_centers[pick]))
            feed_sites.append(
                (
                    int(w_f),
                    float(arc_req) if arc_req is not None else 0.5 * total_arc,
                    float(feed_arc),
                    float(feed_arc_centers[pick]),
                )
            )
        # None with feeds=[] — legal only under junction-port drive (#172).
        feed_seg = feed_segs[0] if feed_segs else None

        # Concatenate the in-wire + junction chunks into the final flat
        # neighbour arrays. Empty geometries (e.g. a single-segment wire
        # with no junctions) get length-zero arrays of the right dtype.
        def _cat(chunks: list[np.ndarray], dtype: np.dtype) -> np.ndarray:
            return np.concatenate(chunks) if chunks else np.empty(0, dtype=dtype)

        nm_basis = _cat(nm_basis_chunks, np.int64)
        nm_seg = _cat(nm_seg_chunks, np.int64)
        nm_sigma = _cat(nm_sigma_chunks, np.int8)
        np_basis = _cat(np_basis_chunks, np.int64)
        np_seg = _cat(np_seg_chunks, np.int64)
        np_sigma = _cat(np_sigma_chunks, np.int8)
        # Per-seg neighbour counts via bincount — no Python loop.
        nm_count = np.bincount(nm_basis, minlength=n_segs).astype(np.int64)
        np_count = np.bincount(np_basis, minlength=n_segs).astype(np.int64)

        # Ground-junction flags (#151): a wire endpoint lying in an active
        # ground plane is electrically connected to its own image — NEC2's
        # "connected to ground" condition. Mark the end segment's plane
        # side so _basis_coefs swaps the free-end X=0 branch for the
        # interior branch with a self-image P-sum atom. end-1 (seg_l at
        # the plane) is the N⁻ side, end-2 (seg_r) the N⁺ side.
        ground_minus = np.zeros(n_segs, dtype=bool)
        ground_plus = np.zeros(n_segs, dtype=bool)
        # The crossing node's C0 ends (momwire#980 D3): interior branch, no
        # atom. Kept as their own arrays rather than folded into the ground
        # ones so that "which branch, and does it carry an atom" stays two
        # separate questions in `_basis_coefs`.
        crossing_minus = np.zeros(n_segs, dtype=bool)
        crossing_plus = np.zeros(n_segs, dtype=bool)
        gz = self.ground_z
        if gz is not None:
            junctioned = set()
            for jn in self.junctions:
                for w, end in jn:
                    junctioned.add((w, end))
            for w_idx, pl in enumerate(self.wires_polylines):
                pl_arr = np.asarray(pl, dtype=np.float64)
                tol = _ground_spec.ground_touch_tol(pl_arr)
                if float(pl_arr[:, 2].min()) < gz - tol and not self._serves_buried():
                    raise ValueError(
                        f"wire {w_idx} dips below the ground plane "
                        f"(min z = {pl_arr[:, 2].min():.6g} < ground_z = "
                        f"{gz:g}): " + _BURIED_REFUSAL.format(cls=type(self).__name__)
                    )
                start_touch = abs(pl_arr[0, 2] - gz) <= tol
                end_touch = abs(pl_arr[-1, 2] - gz) <= tol
                if start_touch and (w_idx, "start") not in junctioned:
                    ground_minus[wire_first_seg[w_idx]] = True
                if end_touch and (w_idx, "end") not in junctioned:
                    ground_plus[wire_last_seg[w_idx]] = True
            # A segment lying IN the plane (both ends at gz) is degenerate
            # over a conducting ground — its image cancels it.
            in_plane = (np.abs(seg_l[:, 2] - gz) + np.abs(seg_r[:, 2] - gz)) <= (
                2e-6 * np.maximum(seg_h, 1e-30)
            )
            if in_plane.any():
                raise ValueError(
                    "segment(s) lying in the ground plane (both endpoints at "
                    "ground_z) — degenerate over a conducting ground"
                )
            # Grounded junction: per NEC's conect(), each member wire-end
            # is ground-connected INSTEAD of inter-connected (its junction
            # entries were skipped above) — the members couple through
            # their images.
            for j_i in grounded_junctions:
                if j_i in edges_at:
                    # The point-matched crossing node: an ordinary junction,
                    # its members connected by the edges emitted above.
                    continue
                # A CROSSING junction (momwire#980 D3) takes the interior
                # value-1 normalisation with NO P-sum atom: no coupling to a
                # partner (its junction entries were skipped above, like every
                # grounded junction) and no self-image atom either, because
                # the partner is a real wire in the other medium rather than
                # this one's mirror. That is "the ordinary recipe minus the
                # coupling" — the C0 node the crossing fill's by-parts and
                # corner terms are written to complete.
                target = crossing_minus if j_i in crossing_j else ground_minus
                target_p = crossing_plus if j_i in crossing_j else ground_plus
                for w, end in self.junctions[j_i]:
                    if end == "start":
                        target[wire_first_seg[w]] = True
                    else:
                        target_p[wire_last_seg[w]] = True

        self._cached_geometry = {
            "seg_l": seg_l,
            "seg_r": seg_r,
            "seg_centers": seg_c,
            "seg_tangents": seg_t,
            "seg_h": seg_h,
            "n_segs": n_segs,
            "nm_basis": nm_basis,
            "nm_seg": nm_seg,
            "nm_sigma": nm_sigma,
            "np_basis": np_basis,
            "np_seg": np_seg,
            "np_sigma": np_sigma,
            "nm_count": nm_count,
            "np_count": np_count,
            "wire_first": wire_first_seg,
            "wire_last": wire_last_seg,
            "feed_seg": feed_seg,
            "feed_segs": feed_segs,
            "feed_xi": feed_xi,
            "feed_sites": feed_sites,
            "ground_minus": ground_minus,
            "crossing_minus": crossing_minus,
            "crossing_plus": crossing_plus,
            "ground_plus": ground_plus,
            # Junctions whose node lies in the ground plane: their members are
            # ground-connected INSTEAD of inter-connected, so they emit no
            # neighbour entries. Published because a junction port cannot live
            # on one (its node voltage is pinned by the image) — see
            # `SinusoidalGalerkinSolver._junction_port_view`.
            "grounded_junctions": frozenset(grounded_junctions),
        }
        return self._cached_geometry

    # ------------------------------------------------------------------
    # Basis-function coefficient computation
    # ------------------------------------------------------------------

    def _basis_coefs(self, geom, k):
        """Per-basis closed-form (A, B, C, σ) coefficients on every
        supporting segment, following Eqs 43-64 of the NEC2 Theory Manual.

        Returns a CSR-by-segment `seg_view` dict:

            seg_view["starts"][s:s+2] → range of entries for segment s in
                the flat per-segment arrays below.
            seg_view["jbasis"][k]     → which basis contributes entry k.
            seg_view["A"/"B"/"C"][k]  → that basis's coefficient on seg.
            seg_view["AC"][k]         → A + C, in closed form (see below).
            seg_view["sigma"][k]      → σ sign relative to NEC arc.

        `AC` is A + C — the entry's current at the segment CENTRE, and the
        coefficient the well-scaled shape set {1, sin kξ, cos kξ − 1} puts on
        the constant shape. It is published rather than left to each consumer
        because A ≈ −C to O((kΔ)²) on every entry type (self: A = −1 against
        C → 1; N± neighbour: C/A = −cos(kΔ/2)), so `σA + B·sin kξ + σC·cos kξ`
        evaluates a quantity of size ~(kΔ)²/8 from terms of size 1 — a
        relative error of ~ε·8/(kΔ)², which is 1.2e-10 at N=801 on the
        half-wave dipole and grows like N² (stevenmburns/momwire#203).

        `AC` is built from a per-branch CLOSED FORM, never from `A + C`
        (stevenmburns/momwire#606). Adding the two float64 coefficients is
        correctly rounded *to the sum*, but the sum of two rounded values is
        not the rounded value of the sum: `A` and `C` are each O(1) carrying
        an absolute ~ε, so their float sum carries ~ε absolute against a true
        value of O((kΔ)²). That is a relative error of 1 % at kΔ = 2.1e-4 and
        44000 % at kΔ = 1e-5 — the summed spelling has no correct digits in
        the regime it exists to serve. Each branch instead uses an identity
        in which no term is larger than the answer: `_recip_sin_gap` for the
        neighbour and ground-extension entries, the D-collected numerator for
        the interior self entry, and a sum-to-product `cos(kΔ/2) − cos(kΔ)`
        for the free-end entries. All three are exact to a relative ε.

        Writing the entries directly into seg-major position during the
        main per-basis loop (instead of building a list-of-lists `basis`
        and then transposing it) avoids a second Python pass over ~1700
        entries — the path that was costing ~1.2 ms/step at N=21 hentenna.
        It also lets `_assemble_Z`'s flat-array fill become vectorized
        numpy (np.repeat + element-wise multiply) rather than a Python
        scatter loop.

        Reciprocity lets us compute `starts[]` upfront from the geometry
        alone, without a first pass to count: a segment s appears as a
        support entry of basis s itself (the self entry) plus once per
        basis i in `nm[s] ∪ np_[s]` — i.e. once for every neighbour of s.
        So entries_per_seg[s] = 1 + len(nm[s]) + len(np_[s]). Each basis
        i contributes 1 + len(nm[i]) + len(np_[i]) entries on its own
        support, so the *basis-major* count is the same value indexed
        differently. We only need the seg-major layout for downstream
        consumers, so that's all we materialise.
        """
        # Uniform radius keeps the historical scalar path (bit-exact);
        # mixed radii promote `a` to a per-segment array — each segment
        # inherits its wire's radius. The cache key is the scalar for the
        # uniform case, the radius array's bytes otherwise.
        if self._uniform_radius is not None:
            a = a_key = self._uniform_radius
        else:
            a = self._seg_radius(geom)
            a_key = self._radius_per_wire.tobytes()
        if self._nec2_end_cap_soft:
            self._settle_nec2_end_cap()
        # `k` is the solve's scalar wavenumber, or (momwire#1223) one per
        # SEGMENT for a crossing deck, whose two sides run at k_p and k_m.
        per_seg_k = np.ndim(k) == 1
        if per_seg_k:
            k = np.asarray(k, dtype=np.complex128)
        cached = self._cached_basis
        if (
            cached is not None
            and cached[0] is geom
            and _same_k(cached[1], k)
            and cached[2] == a_key
        ):
            return cached[3]
        seg_h = geom["seg_h"]
        n_segs = geom["n_segs"]
        nm_basis = geom["nm_basis"]
        nm_seg = geom["nm_seg"]
        nm_sigma = geom["nm_sigma"]
        np_basis = geom["np_basis"]
        np_seg = geom["np_seg"]
        np_sigma = geom["np_sigma"]
        nm_count = geom["nm_count"]
        np_count = geom["np_count"]

        # momwire#1644: the NEC-4 dialect's junction solve, where it solves a
        # node. Every other deck falls through to NEC-2's basis below, so the
        # option is bit-identical wherever it changes nothing.
        if not per_seg_k and not _complex_k(k) and self._nec4_live(geom):
            factors = self._nec4_end_factors(geom, k, a)
            if factors is not None:
                # momwire#2033: this route has its own end cap, so NEC-2's
                # could not act here, and line 2 would claim that it had.
                if self._nec2_end_cap and _nec2_end_cap.has_free_end(geom):
                    raise ValueError(_nec2_end_cap.NEC4_JUNCTION_REFUSAL)
                x_end = _sinusoidal_nec4.end_cap_x(geom, k, self._seg_radius(geom))
                seg_view = _sinusoidal_nec4.basis_coefs_per_end(
                    geom, k, *factors, x_end
                )
                self._cached_basis = (geom, k, a_key, seg_view)
                return seg_view

        ka = k * a
        # a_i± from Eq 25: 1/(ln(2/(k·a)) − γ) per segment (scalar when the
        # radius is uniform). Mixed radii follow NEC2's TBF convention —
        # each segment's log-constant uses that segment's OWN radius: the
        # self formulas below (D, Q±, B_i0, C_i0 and the end branches) take
        # a_const at the basis's segment, while the P sums and the N±
        # neighbour coefficient entries take it at the NEIGHBOUR's segment
        # (nec2c computes aj from bi[jcox] for every connected segment and
        # resets aj = ap = the self constant before the Q/D formulas).
        a_const = 1.0 / (np.log(2.0 / ka) - _EULER_GAMMA)

        # momwire#2033: NEC-2's free ends, where the option is on and the deck
        # has one. A deck with no free end falls through, bit for bit.
        if self._nec2_end_cap and _nec2_end_cap.has_free_end(geom):
            if per_seg_k or _complex_k(k):
                raise ValueError(_nec2_end_cap.BELOW_INTERFACE_REFUSAL)
            seg_view = _nec2_end_cap.basis_view(
                geom, k, a_const, self._seg_radius(geom)
            )
            self._cached_basis = (geom, k, a_key, seg_view)
            return seg_view

        # Pre-compute every per-segment trig in one vectorized pass.
        kd_arr = k * np.asarray(seg_h, dtype=np.float64)
        sin_kd = np.sin(kd_arr)
        cos_kd = np.cos(kd_arr)
        sin_kd_2 = np.sin(0.5 * kd_arr)
        cos_kd_2 = np.cos(0.5 * kd_arr)
        sin_kd_4 = np.sin(0.25 * kd_arr)
        # 1/sin(kΔ) − 1/(2 sin(kΔ/2)), cancellation-free (#606). This IS
        # `A + C` on every neighbour entry (up to its a·Q factor) and on the
        # ground-junction extension, which is the same shape folded back.
        recip_gap = _recip_sin_gap(kd_arr)
        # P-sum atoms: (1-cos(kd_j))/sin(kd_j) * a_const for N⁻; flip sign
        # for N⁺. Spelled as its exact identity tan(kΔ/2) (momwire#799): the
        # literal quotient computes a numerator of size kΔ²/2 out of terms of
        # size 1, which is 1.9e-12 relative at the kΔ = 3.8e-3 of an
        # 801-segment half-wave dipole and grows as 1/kΔ². Same argument, and
        # the same regime, as `_recip_sin_gap` (momwire#606) two doors down.
        P_minus_atom = (sin_kd_2 / cos_kd_2) * a_const

        # Per-basis P_minus[i] = Σ_{j ∈ N⁻(i)} atom[j], via scatter-sum on
        # the flat nm arrays. Same for P_plus[i] over N⁺.
        P_minus_arr = np.zeros(n_segs, dtype=P_minus_atom.dtype)  # cplx at k_m (#980)
        P_plus_arr = np.zeros(n_segs, dtype=P_minus_atom.dtype)
        if per_seg_k:
            # The two-k recipe (momwire#1223): each edge's neighbour constant
            # is `w`, and the atom is w·tan(k_jΔ_j/2) at the neighbour's own k.
            w_nm = _edge_weight(a_const, k, nm_basis, nm_seg)
            w_np = _edge_weight(a_const, k, np_basis, np_seg)
            tan_half = sin_kd_2 / cos_kd_2
            np.add.at(P_minus_arr, nm_basis, w_nm * tan_half[nm_seg])
            np.add.at(P_plus_arr, np_basis, -w_np * tan_half[np_seg])
        else:
            np.add.at(P_minus_arr, nm_basis, P_minus_atom[nm_seg])
            np.add.at(P_plus_arr, np_basis, -P_minus_atom[np_seg])

        # Ground junction (#151): an end at the ground plane is connected
        # to its own image — same length, same radius — so the plane side's
        # P-sum gains the segment's own atom and the segment takes the
        # interior (connected) branch instead of the free-end X=0 one. No
        # entry lands in the nm/np extension tables: the image side's
        # current is supplied by the ground image blocks, which mirror the
        # whole real expansion.
        ground_minus = geom["ground_minus"]
        ground_plus = geom["ground_plus"]
        if ground_minus.any():
            P_minus_arr = P_minus_arr + np.where(ground_minus, P_minus_atom, 0.0)
        if ground_plus.any():
            P_plus_arr = P_plus_arr - np.where(ground_plus, P_minus_atom, 0.0)

        # Per-basis (A_i0, B_i0, C_i0, Q_minus, Q_plus) as N-vectors,
        # following Eqs 43-64. The 4-way branch on (has_minus, has_plus)
        # is masked: compute the interior formula everywhere, then patch
        # the rare end / isolated branches via boolean masks. For a
        # hentenna (closed loop) every segment is interior; for a dipole
        # the wire-tip segments hit only_minus / only_plus.
        # A CROSSING end takes the interior branch — value-1 at the node,
        # not the free-end X = 0 — but contributes NO P-sum atom above, so
        # its slope is free. That pair of facts IS the C0 node (momwire#980
        # D3): "the ordinary recipe minus the coupling", with continuity and
        # the AGARD slope left for the crossing fill's by-parts and corner
        # to determine, exactly as bspline's knot multiplicity leaves them.
        crossing_minus = geom.get("crossing_minus")
        crossing_plus = geom.get("crossing_plus")
        if crossing_minus is None:
            crossing_minus = np.zeros(n_segs, dtype=bool)
            crossing_plus = np.zeros(n_segs, dtype=bool)
        has_minus = (nm_count > 0) | ground_minus | crossing_minus
        has_plus = (np_count > 0) | ground_plus | crossing_plus
        both = has_minus & has_plus

        # Interior branch (Eqs 49-53). Compute everywhere using a_minus =
        # a_plus = a_const; mask out below where the branch doesn't apply.
        D = (P_minus_arr * P_plus_arr + a_const * a_const) * sin_kd + (
            P_minus_arr - P_plus_arr
        ) * a_const * cos_kd
        # Guard the denominator: replace 0 with 1 so the (masked-away)
        # bogus result is finite. Real divide-by-zero in the interior
        # branch would be a degenerate geometry (kd_i = nπ) we don't
        # support anyway.
        D_safe = np.where(D != 0, D, 1.0)
        sin_kd_safe = np.where(sin_kd != 0, sin_kd, 1.0)
        # 1 − cos kΔ = 2 sin²(kΔ/2), exactly (momwire#799). Both numerators
        # are a difference of two O(a·kΔ²) terms, so the O(kΔ²) half arriving
        # with only an ABSOLUTE ε would set the whole quotient's accuracy.
        one_m_cos_kd = 2.0 * sin_kd_2 * sin_kd_2
        Q_minus_arr = (a_const * one_m_cos_kd - P_plus_arr * sin_kd) / D_safe
        Q_plus_arr = (-a_const * one_m_cos_kd - P_minus_arr * sin_kd) / D_safe
        A_i0_arr = np.full(n_segs, -1.0)
        B_i0_arr = a_const * (Q_minus_arr + Q_plus_arr) * sin_kd_2 / sin_kd_safe
        C_i0_arr = a_const * (Q_minus_arr - Q_plus_arr) * cos_kd_2 / sin_kd_safe
        # `A + C` on the interior self entry, cancellation-free (#606).
        # A = −1 and C → 1 as k → 0, so the literal sum is a 1−1 subtraction
        # returning O((kΔ)²) — 44000 % wrong at kΔ = 1e-5. Substituting
        # C = a(Q⁻−Q⁺)/(2 sin(kΔ/2)) and the interior Q's, then collecting
        # over the common denominator D, every surviving term carries an
        # explicit sin²(kΔ/4) or S² factor and the O(1) pieces are gone:
        #
        #   A + C = [4a²S·sin²(kΔ/4) − 2a·ΔP·sin²(kΔ/4)
        #            − 2·S·C₂·P⁻P⁺ + 2a·ΔP·S²] / D
        #
        # with S = sin(kΔ/2), C₂ = cos(kΔ/2), ΔP = P⁻ − P⁺. Numerator and
        # denominator are O((kΔ)³) and O(kΔ), giving the O((kΔ)²) answer at
        # a relative ε instead of an absolute one.
        _dP = P_minus_arr - P_plus_arr
        _s4sq = sin_kd_4 * sin_kd_4
        AC_i0_arr = (
            4.0 * a_const * a_const * sin_kd_2 * _s4sq
            - 2.0 * a_const * _dP * _s4sq
            - 2.0 * sin_kd_2 * cos_kd_2 * P_minus_arr * P_plus_arr
            + 2.0 * a_const * _dP * sin_kd_2 * sin_kd_2
        ) / D_safe

        # Only-plus / only-minus / isolated branches: skip the work
        # entirely when none of them apply (the common case).
        only_plus = has_plus & ~has_minus
        only_minus = has_minus & ~has_plus
        iso = ~has_minus & ~has_plus
        if only_plus.any() or only_minus.any() or iso.any():
            # End segment with free end at end-1 (Eqs 54-57). X = 0.
            denom_x = cos_kd
            denom_x_safe = np.where(denom_x != 0, denom_x, 1.0)
            qpe1_denom = a_const * sin_kd - P_plus_arr * cos_kd
            qpe1_denom_safe = np.where(qpe1_denom != 0, qpe1_denom, 1.0)
            Q_plus_e1 = -one_m_cos_kd / qpe1_denom_safe
            B_e1 = (sin_kd_2 + a_const * Q_plus_e1 * cos_kd_2) / denom_x_safe
            C_e1 = (cos_kd_2 + a_const * Q_plus_e1 * sin_kd_2) / denom_x_safe

            # End segment with free end at end-2 (Eqs 58-61). X = 0.
            qme2_denom = a_const * sin_kd + P_minus_arr * cos_kd
            qme2_denom_safe = np.where(qme2_denom != 0, qme2_denom, 1.0)
            Q_minus_e2 = one_m_cos_kd / qme2_denom_safe
            B_e2 = (-sin_kd_2 + a_const * Q_minus_e2 * cos_kd_2) / denom_x_safe
            C_e2 = (cos_kd_2 - a_const * Q_minus_e2 * sin_kd_2) / denom_x_safe

            # Isolated single segment (Eq 64). X = 0 → A = -1, B = 0,
            # C = 1/cos(kΔ/2).
            cos_kd_2_safe = np.where(cos_kd_2 != 0, cos_kd_2, 1.0)
            C_iso = 1.0 / cos_kd_2_safe

            Q_minus_arr = np.where(only_plus | iso, 0.0, Q_minus_arr)
            Q_minus_arr = np.where(only_minus, Q_minus_e2, Q_minus_arr)
            Q_plus_arr = np.where(only_minus | iso, 0.0, Q_plus_arr)
            Q_plus_arr = np.where(only_plus, Q_plus_e1, Q_plus_arr)
            B_i0_arr = np.where(only_plus, B_e1, B_i0_arr)
            B_i0_arr = np.where(only_minus, B_e2, B_i0_arr)
            B_i0_arr = np.where(iso, 0.0, B_i0_arr)
            C_i0_arr = np.where(only_plus, C_e1, C_i0_arr)
            C_i0_arr = np.where(only_minus, C_e2, C_i0_arr)
            C_i0_arr = np.where(iso, C_iso, C_i0_arr)
            # A_i0 = -1 in every branch — no patch needed.
            #
            # `A + C` on the same three branches, cancellation-free (#606).
            # With A = −1 and C = (cos(kΔ/2) ± a·Q·sin(kΔ/2))/cos(kΔ), the
            # O(1) part of the sum is cos(kΔ/2) − cos(kΔ), which the
            # sum-to-product identity turns into 2·sin(3kΔ/4)·sin(kΔ/4) —
            # explicitly O((kΔ)²), no subtraction. The Q-terms are already
            # O((kΔ)²) themselves (Q_e ~ (1−cos kΔ)/… ), so nothing here is
            # bigger than the answer.
            _cos_gap_e = 2.0 * np.sin(0.75 * kd_arr) * sin_kd_4
            AC_e1 = (_cos_gap_e + a_const * Q_plus_e1 * sin_kd_2) / denom_x_safe
            AC_e2 = (_cos_gap_e - a_const * Q_minus_e2 * sin_kd_2) / denom_x_safe
            # Isolated (Eq 64): A + C = 1/cos(kΔ/2) − 1 = 2sin²(kΔ/4)/cos(kΔ/2).
            AC_iso = 2.0 * _s4sq / cos_kd_2_safe
            AC_i0_arr = np.where(only_plus, AC_e1, AC_i0_arr)
            AC_i0_arr = np.where(only_minus, AC_e2, AC_i0_arr)
            AC_i0_arr = np.where(iso, AC_iso, AC_i0_arr)
        # `both` mask is unused: the interior formula already lives there.
        del both

        # Ground junction (#151), part 2: the connected-side EXTENSION.
        # For a real neighbour the Q-scaled Eqs 43-48 shape lands on the
        # neighbour segment; for a ground connection the "neighbour" is the
        # segment's own image, and nec2c's tbf folds that extension back
        # onto the segment itself with the sin term mirrored (s → −s, so
        # B → −B; `segj.bx[jsnox] = -segj.bx[jsnox]` in tbf). The folded
        # entry targets the same (basis, seg) pair as the self entry — and
        # downstream scatter is assignment, not add — so merge it into the
        # self coefficients. Basis + its image then forms the intended
        # continuous through-plane current.
        # (the ground "neighbour" is the segment itself, so the neighbour
        # a-constant is its own — works for scalar and per-segment alike)
        # The extension's own A/C pair is the neighbour shape, so its
        # contribution to `A + C` is the same `recip_gap` identity (#606) —
        # not the difference of the two patches applied above.
        if ground_minus.any():
            Qg = np.where(ground_minus, Q_minus_arr, 0.0)
            A_i0_arr = A_i0_arr + a_const * Qg / sin_kd_safe
            B_i0_arr = B_i0_arr - a_const * Qg / (2.0 * cos_kd_2)
            C_i0_arr = C_i0_arr - a_const * Qg / (2.0 * sin_kd_2)
            AC_i0_arr = AC_i0_arr + a_const * Qg * recip_gap
        if ground_plus.any():
            Qg = np.where(ground_plus, Q_plus_arr, 0.0)
            A_i0_arr = A_i0_arr - a_const * Qg / sin_kd_safe
            B_i0_arr = B_i0_arr - a_const * Qg / (2.0 * cos_kd_2)
            C_i0_arr = C_i0_arr + a_const * Qg / (2.0 * sin_kd_2)
            AC_i0_arr = AC_i0_arr - a_const * Qg * recip_gap

        # Build the flat entry arrays. Three blocks (self, N⁻, N⁺), each
        # produced with one set of vectorized array ops:
        #
        # Self entries: basis = arange(n_segs), seg = arange(n_segs).
        self_seg = np.arange(n_segs, dtype=np.int64)

        # N⁻ neighbour entries (Eqs 43-45). Basis i contributes at seg j
        # (the j-side neighbour) using Q_minus[i] for the magnitude and the
        # NEIGHBOUR segment's a-constant (a_const[nm_seg], per TBF).
        if per_seg_k:
            a_nm, a_np = w_nm, w_np
        else:
            a_nm = a_const if np.ndim(a_const) == 0 else a_const[nm_seg]
            a_np = a_const if np.ndim(a_const) == 0 else a_const[np_seg]
        nm_Q = Q_minus_arr[nm_basis]
        nm_A = a_nm * nm_Q / sin_kd[nm_seg]
        nm_B = a_nm * nm_Q / (2.0 * cos_kd_2[nm_seg])
        nm_C = -a_nm * nm_Q / (2.0 * sin_kd_2[nm_seg])
        # A + C = a·Q·[1/sin(kΔ) − 1/(2 sin(kΔ/2))] — the identity, not the
        # subtraction (#606).
        nm_AC = a_nm * nm_Q * recip_gap[nm_seg]

        # N⁺ neighbour entries (Eqs 46-48).
        np_Q = Q_plus_arr[np_basis]
        np_A = -a_np * np_Q / sin_kd[np_seg]
        np_B = a_np * np_Q / (2.0 * cos_kd_2[np_seg])
        np_C = a_np * np_Q / (2.0 * sin_kd_2[np_seg])
        np_AC = -a_np * np_Q * recip_gap[np_seg]

        # Concatenate the three blocks and sort by seg-target to get CSR.
        # Within-seg ordering is unconstrained — every downstream consumer
        # (M_{A,B,C} scatter assignment, I_feed reduction,
        # _evaluate_basis_at_points scatter-add) is order-invariant
        # because each (basis, seg) coordinate pair is unique (a basis
        # contributes to a given seg at most once: as self, as N⁻
        # neighbour, or as N⁺ neighbour, never two of those).
        all_seg = np.concatenate([self_seg, nm_seg, np_seg])
        all_basis = np.concatenate([self_seg, nm_basis, np_basis])
        all_A = np.concatenate([A_i0_arr, nm_A, np_A]).astype(np.complex128)
        all_B = np.concatenate([B_i0_arr, nm_B, np_B]).astype(np.complex128)
        all_C = np.concatenate([C_i0_arr, nm_C, np_C]).astype(np.complex128)
        all_AC = np.concatenate([AC_i0_arr, nm_AC, np_AC]).astype(np.complex128)
        # Self entries have σ=+1; neighbour σ comes from geometry.
        self_sigma = np.ones(n_segs, dtype=np.int8)
        all_sigma = np.concatenate([self_sigma, nm_sigma, np_sigma])

        order = np.argsort(all_seg, kind="stable")
        counts = np.ones(n_segs, dtype=np.int64) + nm_count + np_count
        starts = np.empty(n_segs + 1, dtype=np.int64)
        starts[0] = 0
        np.cumsum(counts, out=starts[1:])

        A_ord, C_ord = all_A[order], all_C[order]
        seg_view = {
            "starts": starts,
            "jbasis": all_basis[order],
            "A": A_ord,
            "B": all_B[order],
            "C": C_ord,
            "AC": all_AC[order],
            "sigma": all_sigma[order],
        }
        if per_seg_k:
            # Each entry's shape is written at its own segment's k, which is
            # what `_readout_view`, the evaluators and the sampler read.
            seg_view["k_entry"] = k[all_seg[order]]
        self._cached_basis = (geom, k, a_key, seg_view)
        return seg_view

    def _settle_nec2_end_cap(self):
        """Settle the launcher's soft default once, before any basis view is
        built, on the solver's whole geometry: off, with the reason kept on
        `nec2_end_cap_withdrawn`, where an explicit request would refuse.

        The two refusals in `_basis_coefs` are a free end on a deck the NEC-4
        junction solves, and a free end with a complex or per-segment `k`.
        The second is exactly a deck with a segment below the interface: its
        basis is built at the lower medium's k_m, complex-typed whatever the
        soil, and only a crossing deck builds the per-segment one. Deciding
        it here rather than at the refusal keeps a mixed deck's air view from
        being built with the cap before its buried view refuses."""
        self._nec2_end_cap_soft = False
        geom = self._build_geometry()
        if not _nec2_end_cap.has_free_end(geom):
            return
        if self._nec4_live(geom):
            reason = _nec2_end_cap.NEC4_JUNCTION_REFUSAL
        elif self.ground_z is not None and self._below_segments(geom).any():
            reason = _nec2_end_cap.BELOW_INTERFACE_REFUSAL
        else:
            return
        self._nec2_end_cap = False
        self.features_bound["nec2_end_cap"] = False
        self.nec2_end_cap_withdrawn = reason

    def _nec4_live(self, geom):
        """Whether this solve takes the NEC-4 junction (momwire#1644): the
        option is set, the deck has a node the rule solves, and the deck is
        in air over free space, a PEC plane or the Sommerfeld ground. Every
        other deck -- no solved node, a reflection-coefficient ground, a wire
        below the interface -- keeps NEC-2's basis and kernel, bit for bit.
        Decided once per geometry; the junction solve's factors and the
        NEC-4 kernel go together or not at all."""
        if self.junction_rule != "nec42":
            return False
        cached = self._cached_nec4_live
        if cached is not None and cached[0] is geom:
            return cached[1]
        live = bool(
            _sinusoidal_nec4.solved_nodes(
                self.junctions, self._radius_per_wire, geom["grounded_junctions"]
            )
        )
        if live and self.ground_eps is not None and self.ground_model != "sommerfeld":
            live = False
        if live and self.ground_z is not None and self._lower_medium():
            live = not bool(self._below_segments(geom).any())
        self._cached_nec4_live = (geom, live)
        return live

    def _nec4_end_factors(self, geom, k, a):
        """`(a_minus, a_plus)` per segment from the NEC-4 junction solve, or
        None when this deck has no node the rule solves (momwire#1644)."""
        nodes = _sinusoidal_nec4.solved_nodes(
            self.junctions, self._radius_per_wire, geom["grounded_junctions"]
        )
        if not nodes:
            return None
        a_const = 1.0 / (np.log(2.0 / (k * a)) - _EULER_GAMMA)
        return _sinusoidal_nec4.end_factors(
            geom, k, a_const, self.junctions, self._radius_per_wire, nodes
        )

    def _evaluate_basis_at_points(self, seg_view, eval_seg, eval_s, alpha):
        """Vectorized evaluation of Σ_j α_j · f_{j, seg}(s_local) at an
        array of (segment, s_local) pairs.

        Replaces the per-knot `eval_at` Python closure: 342 individual
        calls per N=21 hentenna step (1.5 ms/step of Python frame +
        per-segment list iteration) collapse to one sin/cos call over
        n_eval points, one ragged gather, and one scatter-add.

        Parameters
        ----------
        seg_view : dict
            CSR-format inverse index from `_basis_coefs`.
        eval_seg : (n_eval,) int64
            Segment index per evaluation point.
        eval_s : (n_eval,) float64
            Local arc from each segment's centre.
        alpha : (n_basis,) complex128
            Basis amplitudes (from the EFIE solve).

        Returns
        -------
        (n_eval,) complex128
        """
        n_eval = eval_seg.shape[0]
        gathered = self._basis_entry_gather(seg_view, eval_seg)
        if gathered is None:
            return np.zeros(n_eval, dtype=np.complex128)
        entry_eval_idx, entry_global = gathered
        if "k_entry" in seg_view:
            # A buried or mixed deck's view (`_readout_view`): each entry's
            # shapes at its OWN k. A view without it keeps the body below, so
            # every deck in air reads bit for bit as before.
            k_e = np.asarray(seg_view["k_entry"])[entry_global]
            s_e = np.asarray(eval_s)[entry_eval_idx]
            sig = np.asarray(seg_view["sigma"])[entry_global]
            f = _basis_value(
                sig * np.asarray(seg_view["AC"])[entry_global],
                np.asarray(seg_view["B"])[entry_global],
                sig * np.asarray(seg_view["C"])[entry_global],
                k_e,
                s_e,
            )
            out = np.zeros(n_eval, dtype=np.complex128)
            np.add.at(out, entry_eval_idx, alpha[seg_view["jbasis"][entry_global]] * f)
            return out
        # Precompute trig at each eval point.
        sin_ks = np.sin(self.k * eval_s)
        # cos(kξ) − 1 = −2sin²(kξ/2), to a relative ε rather than an absolute
        # one — the literal subtraction loses everything below (kξ)²/2 (#606).
        _half_ks = np.sin(0.5 * self.k * eval_s)
        cosm1_ks = -2.0 * _half_ks * _half_ks
        jb = seg_view["jbasis"][entry_global]
        AC_e = seg_view["AC"][entry_global]
        B_e = seg_view["B"][entry_global]
        C_e = seg_view["C"][entry_global]
        sigma_e = seg_view["sigma"][entry_global]
        sin_e = sin_ks[entry_eval_idx]
        cosm1_e = cosm1_ks[entry_eval_idx]
        # σ·AC + B·sin kξ + σC·(cos kξ − 1) — the well-scaled spelling of
        # σA + B·sin kξ + σC·cos kξ (#606). Identical in exact arithmetic;
        # here it is the one whose terms are not larger than its answer.
        contrib = alpha[jb] * (sigma_e * AC_e + B_e * sin_e + sigma_e * C_e * cosm1_e)
        I_out = np.zeros(n_eval, dtype=np.complex128)
        np.add.at(I_out, entry_eval_idx, contrib)
        return I_out

    @staticmethod
    def _basis_entry_gather(seg_view, eval_seg):
        """CSR expansion of an evaluation set: which entries each point sums.

        Returns ``(entry_eval_idx, entry_global)`` — one row per (eval point,
        supporting basis entry) pair, mapping back to the point and forward
        into `seg_view`'s flat arrays — or ``None`` when there is nothing to
        sum (no points, or no entry on any of their segments).

        Pure index arithmetic, and shared by the value and the SLOPE
        evaluators because it is the same walk over the same support
        (momwire#611). The two differ only in the shape they put on each
        entry, which is the whole of what a derivative changes; keeping one
        gather means a change to the support cannot reach one reader and
        miss the other.
        """
        n_eval = eval_seg.shape[0]
        if n_eval == 0:
            return None
        starts = seg_view["starts"]
        starts_at = starts[eval_seg]  # (n_eval,)
        lengths = starts[eval_seg + 1] - starts_at  # entries per eval
        n_entries = int(lengths.sum())
        if n_entries == 0:
            return None
        # For each eval i with `lengths[i]` entries, produce that many
        # entry-level rows. `entry_eval_idx` maps each row back to its source
        # eval; `entry_global` gathers from `seg_view`.
        entry_eval_idx = np.repeat(np.arange(n_eval, dtype=np.int64), lengths)
        # within-segment offset of each entry within its eval's block:
        # arange(n_entries) - cumulative-start-per-eval-block
        cum_starts = np.empty(n_eval, dtype=np.int64)
        cum_starts[0] = 0
        if n_eval > 1:
            np.cumsum(lengths[:-1], out=cum_starts[1:])
        within = np.arange(n_entries, dtype=np.int64) - np.repeat(cum_starts, lengths)
        entry_global = np.repeat(starts_at, lengths) + within
        return entry_eval_idx, entry_global

    def _evaluate_basis_slope_at_points(self, seg_view, eval_seg, eval_s, alpha):
        """Vectorized ``Σ_j α_j · f'_{j, seg}(s_local)`` — the derivative twin
        of :meth:`_evaluate_basis_at_points`, same arguments, same shape out.

        Differentiating the well-scaled shape set {1, sin kξ, cos kξ − 1}
        term by term,

            f  = σ(A+C) + B·sin kξ + σC·(cos kξ − 1)
            f' = k·[ B·cos kξ − σC·sin kξ ]

        and the constant shape's coefficient — `AC`, the one momwire#606 had
        to rebuild in a per-branch closed form because A ≈ −C to O((kΔ)²)
        made the float sum worthless below kΔ ≈ 1e-4 — DIFFERENTIATES AWAY.
        So the cancellation that governs the value's accuracy is simply not
        in this expression: no term here is larger than the answer, and no
        well-scaled respelling is needed to keep it. Measured against a
        central difference of :meth:`currents_at_knots` on a dipole at
        N = 11…641 and k·Δ from 2.9e-1 down to 4.9e-8, the agreement is flat
        at ~1e-11 relative — the difference quotient's own floor — with no
        walk in either N or k·Δ (`test_sinusoidal_current_slopes.py`).

        ``cos kξ`` is evaluated literally rather than as ``1 + (cos kξ − 1)``:
        it tends to 1, not to 0, so there is nothing to cancel and the
        rearrangement would only cost an operation.
        """
        n_eval = eval_seg.shape[0]
        gathered = self._basis_entry_gather(seg_view, eval_seg)
        if gathered is None:
            return np.zeros(n_eval, dtype=np.complex128)
        entry_eval_idx, entry_global = gathered
        if "k_entry" in seg_view:
            # f' = k·(B·cos kξ − σC·sin kξ) at each entry's own k.
            k_e = np.asarray(seg_view["k_entry"])[entry_global]
            s_e = np.asarray(eval_s)[entry_eval_idx]
            sig = np.asarray(seg_view["sigma"])[entry_global]
            B_e = np.asarray(seg_view["B"])[entry_global]
            C_e = np.asarray(seg_view["C"])[entry_global]
            fd = k_e * (B_e * np.cos(k_e * s_e) - sig * C_e * np.sin(k_e * s_e))
            out = np.zeros(n_eval, dtype=np.complex128)
            np.add.at(out, entry_eval_idx, alpha[seg_view["jbasis"][entry_global]] * fd)
            return out
        sin_ks = np.sin(self.k * eval_s)
        cos_ks = np.cos(self.k * eval_s)
        jb = seg_view["jbasis"][entry_global]
        B_e = seg_view["B"][entry_global]
        C_e = seg_view["C"][entry_global]
        sigma_e = seg_view["sigma"][entry_global]
        sin_e = sin_ks[entry_eval_idx]
        cos_e = cos_ks[entry_eval_idx]
        contrib = alpha[jb] * self.k * (B_e * cos_e - sigma_e * C_e * sin_e)
        out = np.zeros(n_eval, dtype=np.complex128)
        np.add.at(out, entry_eval_idx, contrib)
        return out

    # ------------------------------------------------------------------
    # Field of elementary current segments (Eqs 76-79)
    # ------------------------------------------------------------------

    def _field_tensor(
        self,
        geom,
        k,
        src_centers=None,
        src_tangents=None,
        obs_rows=None,
        cos_shape="cos",
        eta=None,
    ):
        """Tangential-field tensor Φ of shape (3, N, N) where
        Φ[0, m, n] = ŝ_m · E^const_n(at center of m's surface),
        Φ[1, m, n] = ŝ_m · E^sin_n(at center of m's surface),
        Φ[2, m, n] = ŝ_m · E^cos_n(at center of m's surface).

        `cos_shape` selects the third shape exactly as
        `_field_components_bcast` documents: `"cos"` (the literal NEC shape)
        or `"cos-1"` (the well-scaled `cos kξ − 1`, momwire#205/#606). The
        C++ kernels transcribe the literal-cos closed forms ONLY, so a
        `"cos-1"` request takes the numpy reference path below regardless of
        accelerator availability — stated as a branch here rather than left
        to the kernel, which would otherwise hand back literal-cos tables for
        a folded-shape request (the same silent-wrong-answer trap momwire#246
        closed on the EK payload).

        The source's local frame is centered on segment n with z-axis
        along n's natural tangent. The "sin"/"cos" sources are
        sin(k·z'_local)/cos(k·z'_local) with z'_local measured from n's
        center along n's natural tangent. σ accounting is the caller's
        job — the tensor is in NATURAL-arc convention.

        `src_centers` / `src_tangents` default to the geometry's segment
        centers and tangents (free-space build). The PEC image build
        passes mirrored versions so the same tensor formula computes
        the image-source field at the original observer points.

        `obs_rows = (i0, i1)` restricts the OBSERVER axis to one row band,
        returning (3, i1-i0, N); the source axis is always whole. Every
        kernel below is already rectangular in the observer count — the
        mixed-radius path has dispatched per observer-row run since #147 —
        so a band costs exactly the pairs it names and nothing is
        recomputed across bands. `_assemble_Z` chunks on this to keep the
        fill's peak at one band rather than the whole tensor (#332).

        Hot path uses the C++ accelerator `sinusoidal_field_tensor` (the
        70% bottleneck of single-k solves at N≳80), or
        `sinusoidal_field_tensor_ek` when `extended_kernel` is set — the
        EKSCX transcription of momwire#245, which additionally takes the
        source radius and the per-end gating codes as (N,) tables. The
        pure-numpy formulation (`_field_components` + the tangential
        projection below) is kept as the reference for both, and as the
        fallback when the accelerator isn't available. Either C++ kernel
        takes a single scalar radius —
        the OBSERVER segment's (necpp EFLD) — so mixed per-wire radii
        dispatch one call per constant-radius observer-row run
        (stevenmburns/momwire#147). The
        reflection-coefficient finite-ground image block bypasses this
        method — see `_field_tensor_image_refl`, which applies the Fresnel
        field dyad pre-projection through its own kernel pair
        (`sinusoidal_field_tensor_refl` / `sinusoidal_field_tensor_ek_refl`).
        The PEC and Sommerfeld image blocks do NOT bypass it: both go
        through `_field_tensor_image`, so they ride whichever kernel this
        method picks.
        """
        eta = self._fill_eta(k, eta)
        seg_c = geom["seg_centers"]  # (N, 3) — observer centers
        seg_t = geom["seg_tangents"]  # (N, 3) — observer tangents
        seg_h = geom["seg_h"]  # (N,) full lengths

        src_c = src_centers if src_centers is not None else seg_c
        src_t = src_tangents if src_tangents is not None else seg_t
        # `slice(None)` — not `slice(0, N)` — on the whole-tensor call, so
        # the unchunked marshalling is byte-for-byte the pre-#332 one.
        win = slice(None) if obs_rows is None else slice(*obs_rows)

        # momwire#1644: the NEC-4 dialect's junction takes NEC-4's kernel with
        # it (`_sinusoidal_nec4`), whatever `extended_kernel` says -- NEC-4
        # has one thin-wire kernel and no EK. Literal cos only (`_assemble_Z`
        # asks for nothing else while it is live).
        if self._nec4_live(geom):
            return self._nec4_field_tensor(geom, k, src_c, src_t, win, eta)

        # The opt-in `nec2_far_approx`: its own branch, before any shipped
        # one, so that with it off nothing below is touched.
        if self._nec2_far_approx and not self._far_suspended:
            return self._far_field_tensor(
                geom, k, src_c, src_t, obs_rows, cos_shape, eta
            )

        # `extended_kernel=True` has had its own C++ entry point since
        # momwire#245 — EKSCX rather than EKSC, taking the SOURCE radius and
        # the per-end gating codes as (N,) tables alongside the observer-side
        # scalar radius. It is dispatched first, and separately, so the EK-OFF
        # marshalling below is untouched by it (which is what keeps the
        # default bit-exact; see the #233 off-path armor).
        literal_cos = cos_shape == "cos"
        if (
            _HAVE_FIELD_TENSOR_EK
            and self.extended_kernel
            and literal_cos
            and not _complex_k(k)
        ):
            gx, gw = self._leggauss_cached(self.n_qp_const)
            # Both tables are indexed by SOURCE segment, and the image build
            # mirrors the source geometry without reordering it, so the same
            # (N,) arrays serve both passes — which is also what NEC does,
            # EFLD passing one IND1/IND2 pair through both passes of its
            # KSYMP image loop (nec2-1.2.1.2.f:2914-2971).
            ind1, ind2 = self._ek_gating(geom)
            src_a = np.ascontiguousarray(self._seg_radius(geom), dtype=np.float64)

            def _call_ek(rows, a, **a_rows):
                return _acc.sinusoidal_field_tensor_ek(
                    np.ascontiguousarray(seg_c[rows], dtype=np.float64),
                    np.ascontiguousarray(seg_t[rows], dtype=np.float64),
                    np.ascontiguousarray(src_c, dtype=np.float64),
                    np.ascontiguousarray(src_t, dtype=np.float64),
                    np.ascontiguousarray(seg_h, dtype=np.float64),
                    float(a),
                    float(k),
                    float(eta),
                    np.ascontiguousarray(gx, dtype=np.float64),
                    np.ascontiguousarray(gw, dtype=np.float64),
                    src_a,
                    np.ascontiguousarray(ind1, dtype=np.int8),
                    np.ascontiguousarray(ind2, dtype=np.int8),
                    self._cancel_flag,
                    **a_rows,
                )

            # The observer radius is EFLD's `ai`, the observer segment's:
            # one scalar for a uniform deck; mixed radii take it per row
            # (`a_rows`), or, from an older accelerator, one call per
            # constant-radius run of observer rows.
            if self._uniform_radius is not None:
                return _call_ek(win, self._uniform_radius)
            if _HAVE_A_ROWS:
                return _call_ek(win, 0.0, **self._a_rows_kw(geom, win))
            parts = [
                _call_ek(slice(s, e), a)
                for s, e, a in self._radius_runs(geom, obs_rows)
            ]
            return tuple(
                np.concatenate([p[i] for p in parts], axis=0) for i in range(3)
            )

        # The reduced-kernel C++ kernels transcribe EKSC only, so an EK-ON
        # solve reaches this branch only when the accelerator is unavailable —
        # in which case it takes the numpy reference path below, same as an
        # EK-OFF solve would.
        if (
            _HAVE_FIELD_TENSOR
            and not self.extended_kernel
            and literal_cos
            and not _complex_k(k)
        ):
            gx, gw = self._leggauss_cached(self.n_qp_const)

            def _call(rows, a, **a_rows):
                return _acc.sinusoidal_field_tensor(
                    np.ascontiguousarray(seg_c[rows], dtype=np.float64),
                    np.ascontiguousarray(seg_t[rows], dtype=np.float64),
                    np.ascontiguousarray(src_c, dtype=np.float64),
                    np.ascontiguousarray(src_t, dtype=np.float64),
                    np.ascontiguousarray(seg_h, dtype=np.float64),
                    float(a),
                    float(k),
                    float(eta),
                    np.ascontiguousarray(gx, dtype=np.float64),
                    np.ascontiguousarray(gw, dtype=np.float64),
                    self._cancel_flag,
                    **a_rows,
                )

            if self._uniform_radius is not None:
                return _call(win, self._uniform_radius)
            # Mixed radii, one call: row m at its own radius (`a_rows`).
            if _HAVE_A_ROWS:
                return _call(win, 0.0, **self._a_rows_kw(geom, win))
            # An older accelerator takes one scalar radius (the OBSERVER
            # segment's, necpp's EFLD convention), so dispatch one call per
            # contiguous constant-radius run of observer rows and stitch —
            # segments are wire-contiguous, so runs are few (same pattern as
            # the bspline kernels, #147).
            parts = [
                _call(slice(s, e), a) for s, e, a in self._radius_runs(geom, obs_rows)
            ]
            return tuple(
                np.concatenate([p[i] for p in parts], axis=0) for i in range(3)
            )

        # An IN-MEDIUM k (momwire#1222): the complex twin, which serves both
        # shape sets and takes a per-observer radius, so neither the `cos-1`
        # carve-out nor the radius runs above apply. No extended kernel below
        # the interface (refused by name upstream), so it has no EK twin.
        if (
            _HAVE_FIELD_TENSOR_CPLX
            and _complex_k(k)
            and not self.extended_kernel
            and cos_shape in ("cos", "cos-1")
        ):
            gx, gw = self._leggauss_cached(self.n_qp_const)
            obs_c = np.ascontiguousarray(seg_c[win], dtype=np.float64)
            a_obs = (
                np.full(obs_c.shape[0], float(self._uniform_radius))
                if self._uniform_radius is not None
                else np.ascontiguousarray(self._seg_radius(geom)[win], dtype=np.float64)
            )
            if self._point_cplx_staged and _HAVE_POINT_CPLX_STAGED:
                return _acc.point_field_tensor_cplx_staged(
                    obs_c,
                    np.ascontiguousarray(seg_t[win], dtype=np.float64),
                    a_obs,
                    np.ascontiguousarray(src_c, dtype=np.float64),
                    np.ascontiguousarray(src_t, dtype=np.float64),
                    np.ascontiguousarray(seg_h, dtype=np.float64),
                    complex(k),
                    complex(eta),
                    gx,
                    gw,
                    cos_shape == "cos-1",
                    self._cancel_flag,
                )
            return _acc.sinusoidal_field_tensor_cplx(
                obs_c,
                np.ascontiguousarray(seg_t[win], dtype=np.float64),
                a_obs,
                np.ascontiguousarray(src_c, dtype=np.float64),
                np.ascontiguousarray(src_t, dtype=np.float64),
                np.ascontiguousarray(seg_h, dtype=np.float64),
                complex(k),
                complex(eta),
                gx,
                gw,
                cos_shape == "cos-1",
                self._cancel_flag,
            )

        # numpy fallback: unprojected per-shape (E_z, E_ρ) components,
        # then project tangentially onto the observer:
        #   E_t = td · E_z + rho_proj · E_ρ  (NEC's ρ-projection rule).
        cm = self._field_components(
            geom,
            k,
            src_centers=src_c,
            src_tangents=src_t,
            cos_shape=cos_shape,
            eta=eta,
            **self._obs_window_kwargs(geom, obs_rows),
        )
        td = cm["td"]
        rho_proj_factor = cm["rho_proj_factor"]
        Phi_const = td * cm["Ez_const"] + rho_proj_factor * cm["Erho_const"]
        Phi_sin = td * cm["Ez_sin"] + rho_proj_factor * cm["Erho_sin"]
        Phi_cos = td * cm["Ez_cos"] + rho_proj_factor * cm["Erho_cos"]
        return Phi_const, Phi_sin, Phi_cos

    def _far_range_m(self, k):
        """`nec2_far_approx`'s range in metres at the fill's k: NEC-2's
        wavelengths are the operating frequency's free-space ones."""
        if _complex_k(k):
            raise ValueError(_nec2_far_approx.BELOW_INTERFACE_REFUSAL)
        return _nec2_far_approx.range_metres(self.nec2_far_approx_range, k)

    def _shipped_tensor(self, fn, *args, **kwargs):
        """`fn` (a field-tensor method) as the shipped fill computes it, with
        `nec2_far_approx` held off for the call."""
        self._far_suspended = True
        try:
            return fn(*args, **kwargs)
        finally:
            self._far_suspended = False

    def _far_field_tensor(self, geom, k, src_c, src_t, obs_rows, cos_shape, eta):
        """`_field_tensor` with NEC-2's interaction approximation
        (`_nec2_far_approx`): a pair whose segment centres are more than the
        range apart takes the lumped source's field. The reduced kernel at
        the literal shapes has its own C++ twin, which skips the far pairs'
        integrals (the speed); every other kernel's tensors are computed as
        shipped and their far pairs overwritten (`_far_overlay`)."""
        far_r = self._far_range_m(k)
        if _HAVE_FIELD_TENSOR_FAR and not self.extended_kernel and cos_shape == "cos":
            seg_c = geom["seg_centers"]
            seg_t = geom["seg_tangents"]
            seg_h = geom["seg_h"]
            win = slice(None) if obs_rows is None else slice(*obs_rows)
            gx, gw = self._leggauss_cached(self.n_qp_const)

            def _call(rows, a):
                return _acc.sinusoidal_field_tensor_far(
                    np.ascontiguousarray(seg_c[rows], dtype=np.float64),
                    np.ascontiguousarray(seg_t[rows], dtype=np.float64),
                    np.ascontiguousarray(src_c, dtype=np.float64),
                    np.ascontiguousarray(src_t, dtype=np.float64),
                    np.ascontiguousarray(seg_h, dtype=np.float64),
                    float(a),
                    float(k),
                    float(eta),
                    np.ascontiguousarray(gx, dtype=np.float64),
                    np.ascontiguousarray(gw, dtype=np.float64),
                    far_r,
                    self._cancel_flag,
                )

            if self._uniform_radius is not None:
                return _call(win, self._uniform_radius)
            parts = [
                _call(slice(s, e), a) for s, e, a in self._radius_runs(geom, obs_rows)
            ]
            return tuple(
                np.concatenate([p[i] for p in parts], axis=0) for i in range(3)
            )
        base = self._shipped_tensor(
            self._field_tensor,
            geom,
            k,
            src_centers=src_c,
            src_tangents=src_t,
            obs_rows=obs_rows,
            cos_shape=cos_shape,
            eta=eta,
        )
        return self._far_overlay(
            base, geom, k, eta, src_c, src_t, obs_rows, cos_shape, far_r
        )

    def _far_overlay(
        self, base, geom, k, eta, src_c, src_t, obs_rows, cos_shape, far_r, refl=None
    ):
        """`base`, a shipped kernel's three tensors on observer rows
        `obs_rows` against sources `src_c`/`src_t`, with the far pairs'
        lumped values written over them (`sinusoidal_far_overlay`). `refl`
        is a reflection-coefficient image's (tables, eps_t): the lumped field
        then takes the same Fresnel dyad."""
        if not _HAVE_FIELD_TENSOR_FAR:
            raise RuntimeError(
                "nec2_far_approx needs the C++ accelerator, which is not loaded"
            )
        seg_c = geom["seg_centers"]
        seg_t = geom["seg_tangents"]
        seg_h = np.ascontiguousarray(geom["seg_h"], dtype=np.float64)
        win = slice(None) if obs_rows is None else slice(*obs_rows)
        obs_c = seg_c[win]
        obs_t = seg_t[win]
        i0 = 0 if obs_rows is None else obs_rows[0]
        empty = np.zeros((0, 0))
        if refl is None:
            tabs, eps_t = None, 0j
        else:
            tabs, eps_t = refl

        def _call(rel, a):
            t = (
                (empty,) * 5
                if tabs is None
                else tuple(np.ascontiguousarray(x[rel], dtype=np.float64) for x in tabs)
            )
            return _acc.sinusoidal_far_overlay(
                *(np.ascontiguousarray(p[rel]) for p in base),
                np.ascontiguousarray(obs_c[rel], dtype=np.float64),
                np.ascontiguousarray(obs_t[rel], dtype=np.float64),
                np.ascontiguousarray(src_c, dtype=np.float64),
                np.ascontiguousarray(src_t, dtype=np.float64),
                seg_h,
                float(a),
                float(k),
                float(eta),
                tabs is not None,
                cos_shape == "cos-1",
                *t,
                complex(eps_t),
                far_r,
                self._cancel_flag,
            )

        if self._uniform_radius is not None:
            return _call(slice(None), self._uniform_radius)
        parts = [
            _call(slice(s - i0, e - i0), a)
            for s, e, a in self._radius_runs(geom, obs_rows)
        ]
        return tuple(np.concatenate([p[i] for p in parts], axis=0) for i in range(3))

    def _nec4_field_tensor(self, geom, k, src_c, src_t, win, eta):
        """`_field_tensor` under the NEC-4 kernel (momwire#1644), on the
        observer rows `win`: the C++ `sinusoidal_field_tensor_nec4` when the
        accelerator is loaded, `_sinusoidal_nec4.nec4_field_components`
        otherwise (the reference). The source radius rides per segment."""
        seg_c = geom["seg_centers"]
        seg_t = geom["seg_tangents"]
        seg_h = np.asarray(geom["seg_h"], dtype=np.float64)
        src_a = np.ascontiguousarray(self._seg_radius(geom), dtype=np.float64)
        gx, gw = self._leggauss_cached(self.n_qp_const)
        if _HAVE_FIELD_TENSOR_NEC4:
            return _acc.sinusoidal_field_tensor_nec4(
                np.ascontiguousarray(seg_c[win], dtype=np.float64),
                np.ascontiguousarray(seg_t[win], dtype=np.float64),
                np.ascontiguousarray(src_c, dtype=np.float64),
                np.ascontiguousarray(src_t, dtype=np.float64),
                seg_h,
                src_a,
                float(k),
                float(eta),
                np.ascontiguousarray(gx, dtype=np.float64),
                np.ascontiguousarray(gw, dtype=np.float64),
                self._cancel_flag,
            )
        return _sinusoidal_nec4.nec4_field_components(
            float(k),
            float(eta),
            np.asarray(seg_c[win], dtype=np.float64),
            np.asarray(seg_t[win], dtype=np.float64),
            np.asarray(src_c, dtype=np.float64),
            np.asarray(src_t, dtype=np.float64),
            0.5 * seg_h,
            src_a,
            gx,
            gw,
        )

    # ---- NEC's extended thin-wire kernel (EK card), momwire#233 -----------
    #
    # Theory manual Eqs 84-98 (Burke & Poggio Part I, pp. 30-34). The reduced
    # kernel treats the segment current as a filament on the wire axis and
    # keeps the observer on the wire surface, so the source-observer distance
    # never falls below a; that is Eq 84's R = sqrt((z-z')² + a²), and it is
    # what every momwire solver computes. The EXTENDED kernel instead keeps
    # the current as a uniform tube of surface current at ρ' = a and averages
    # the free-space Green's function over the circumference (Eq 85). Eqs
    # 86-88 expand that average in a Taylor series about the axial filament
    # and truncate at second order, which is exact to O(a²/R²) and — crucially
    # — reintroduces the ρ' ≠ 0 terms the reduced kernel drops. Eq 89 is the
    # resulting scalar kernel and Eqs 90-98 are its z- and ρ-derivatives, the
    # six per-end quantities the field expressions consume.
    #
    # NEC's implementation of all of this is `GXX` (nec2-1.2.1.2.f:4857-4897),
    # which stands in for the reduced-kernel `GX` (f.4842-4852) at ONE END of
    # ONE SOURCE SEGMENT at a time, and `EKSCX` (f.3170-3234), which is
    # `EKSC` (f.3124-3166) with GX swapped for GXX per end plus a correction
    # to the constant-current term. momwire's `_field_components_bcast` is
    # algebraically EKSC rearranged into per-endpoint brackets (verified term
    # by term — see `test_extended_kernel_zero_radius_limit_is_the_reduced
    # _kernel`), so the extended kernel drops into the same slots.

    def _ek_gating(self, geom):
        """Per-source-segment extended-kernel end gating — NEC's IND1/IND2.

        NEC does NOT apply the extended kernel unconditionally. Once per
        SOURCE segment it asks, separately for each end, whether the segment's
        sinusoidal current really continues straight through that end into an
        identical conductor; only then is the O(a²) surface-current expansion
        legitimate there. The decision lives in the matrix fill, not in the
        kernel: nec2-1.2.1.2.f lines 2019-2053 (repeated verbatim at
        6197-6224 and 7217-7244 for the other two fill routines), guarded by
        `IF( IEXK.EQ.0) GOTO 16` at f.2019. The three codes it produces are
        consumed by EKSCX at f.3193 (`IF( INX1.EQ.2) GOTO 3`) and f.3199,
        which route the end to the reduced GX for code 2 and to the extended
        GXX for codes 0 and 1:

          IND = 1  Free end — ICONn(J) == 0 (f.2032 / f.2049). Nothing is
                   attached, so nothing can violate the expansion; NEC
                   extends.
          IND = 0  Either (a) a simple two-segment junction whose partner is
                   collinear to |t·t'| >= 0.999999 (f.2040-2041) AND of equal
                   radius to |a'/a - 1| <= 1e-6 (f.2042-2043), or (b) a
                   ground-plane contact, ICONn(J) == J, by a segment
                   perpendicular to the plane — NEC's CABJ²+SABJ² <= 1e-8
                   test at f.2026-2027 / f.2043-2044 — where the image
                   continues the wire straight through.
          IND = 2  Everything else: a bend, a radius step, a non-perpendicular
                   ground contact, or a multi-way junction. The last is
                   implicit: NEC threads 3+ segments meeting at a node onto a
                   circular ICON chain, so the reciprocal test at f.2025
                   (`IF(-ICON1(IPR).NE.J)`) / f.2031 (`IF(ICON2(IPR).NE.J)`)
                   fails for every member as soon as K >= 3.

        momwire's N⁻/N⁺ neighbour tables carry exactly this information. End 1
        is the N⁻ side and end 2 the N⁺ side (`nm_seg[k]` is documented as
        "j's NEC end-2 coincides with i's end-1", so the arc orientation
        matches NEC's ICON1/ICON2 convention). A neighbour count of exactly 1
        is precisely NEC's reciprocal-ICON test: momwire emits K(K-1) edges at
        a K-member junction, so K == 2 leaves count 1 on both members and
        K >= 3 leaves count >= 2 — the case NEC's chain rejects.

        Returns `(ind1, ind2)`, int8 arrays of shape (N,) holding NEC's codes.
        """
        geom_key = self._cached_ek_gating
        if geom_key is not None and geom_key[0] is geom:
            return geom_key[1], geom_key[2]

        n = geom["n_segs"]
        t = geom["seg_tangents"]  # (N, 3) unit tangents, NEC arc order
        rad = self._seg_radius(geom)  # (N,)
        # NEC's CABJ² + SABJ² is the squared HORIZONTAL projection of the
        # segment tangent (f.2026): the ground plane is z = const, so a
        # segment is perpendicular to it exactly when t_x² + t_y² vanishes.
        horiz = t[:, 0] * t[:, 0] + t[:, 1] * t[:, 1]
        perpendicular_to_plane = horiz <= 1e-8

        inds = []
        for count, basis, seg, ground in (
            (geom["nm_count"], geom["nm_basis"], geom["nm_seg"], geom["ground_minus"]),
            (geom["np_count"], geom["np_basis"], geom["np_seg"], geom["ground_plus"]),
        ):
            # Default IND = 2: reduced kernel at this end unless proven safe.
            ind = np.full(n, 2, dtype=np.int8)
            # Free end (f.2032): no neighbour entry AND no ground contact.
            ind[(count == 0) & ~ground] = 1
            # Ground contact (f.2026-2029): NEC's ICON == J self-connection.
            # momwire records it as a `ground_minus`/`ground_plus` flag and
            # emits no neighbour edge, so it never collides with the branch
            # below.
            ind[ground & perpendicular_to_plane] = 0
            # Simple two-segment junction: collinear AND equal radius.
            single = np.flatnonzero(count == 1)
            if single.size:
                # count == 1 means exactly one table entry names this basis,
                # so a last-write-wins scatter resolves the neighbour.
                nbr = np.empty(n, dtype=np.int64)
                nbr[basis] = seg
                j = nbr[single]
                # ABS() at f.2040: σ = ±1 records whether the neighbour's
                # natural tangent is arc-flipped, and NEC likewise compares
                # magnitudes, so an antiparallel collinear pair still counts.
                dot = np.abs(np.einsum("id,id->i", t[single], t[j]))
                ok = (dot >= 0.999999) & (np.abs(rad[j] / rad[single] - 1.0) <= 1e-6)
                ind[single[ok]] = 0
            inds.append(ind)

        self._cached_ek_gating = (geom, inds[0], inds[1])
        return inds[0], inds[1]

    @staticmethod
    def _ek_end_gxx(k, zz, rh, b, want_swapped):
        """NEC's GXX (f.4857-4897): extended-kernel segment-end contributions.

        `zz` is NEC's ZZ — the axial distance from the observer to this END of
        the source segment, signed as NEC signs it (Z2 = H - z, Z1 = -(H + z)).
        `rh` is the radial distance and `b` the radius entering the O(a²)
        terms; EKSCX has already ordered them so that `rh >= b` (see
        `_extended_kernel_fields`). `want_swapped` selects EKSCX's IRA == 1
        arm — the case where the observation point lies INSIDE the source
        conductor's radius and the roles of "distance" and "radius" trade
        places (f.4886-4896). It is PER PAIR: NEC sets IRA inside EKSCX, once
        per segment pair (f.3186-3192), so a boolean array broadcastable
        against `rh` selects the arm elementwise. Before momwire#258 this was
        one scalar for the whole fill, and a single observation point inside a
        source conductor put every other pair on the IRA==1 formula evaluated
        with ITS unswapped (rh, b) — not the physics for those pairs, and
        visible wherever the ρ-projection does not vanish.

        A scalar `False` (or `True`) is still accepted and takes a single arm
        with no `np.where`: `_extended_kernel_fields` passes `False` whenever
        no pair swaps, which is every uniform-radius deck, and that is the
        spelling whose rounding the #233 ladder is frozen against.

        Returns the six quantities EKSCX consumes, in NEC's argument order:
        `(G1, G1P, G2, G2P, G3, GZP)` — respectively the extended scalar
        kernel (Eq 89), its z-derivative, the ρ-kernel and its ρ- and
        z-derivatives (Eqs 90-96), and the reduced-kernel z-derivative that
        only the constant-current correction term uses.
        """
        # Multi-step spelling throughout (momwire#205, momwire#392): a complex
        # product whose RIGHT operand is a dead temporary is elided into an
        # in-place multiply above numpy's 256 KB threshold, and the in-place
        # loop rounds differently — which would make the fill depend on block
        # size. Every such operand is bound to a name first.
        r2 = zz * zz + rh * rh
        r = np.sqrt(r2)
        kr = k * r
        kr2 = kr * kr
        # C1, C2, C3 of f.4869-4871 — the polynomial coefficients of the
        # second-order Taylor terms of Eqs 86-88.
        c1 = 1.0 + 1j * kr
        c2 = 3.0 * c1 - kr2
        c3 = (6.0 + 1j * kr) * kr2 - 15.0 * c1
        a2 = b * b
        # T1, T2 of f.4867-4868: the two O(a²) shape factors of Eq 89.
        rh2 = rh * rh
        r4 = r2 * r2
        t1 = 0.25 * a2 * rh2 / r4
        t2 = 0.5 * a2 / r2
        gz = np.exp(-1j * kr) / r  # reduced kernel e^{-jkR}/R
        # Eq 89: the circumferentially averaged kernel, ρ-flavoured (G2) and
        # z-flavoured (G1, which carries the extra -T2·C1 term).
        f2 = 1.0 + t1 * c2
        g2 = gz * f2
        g1 = g2 - t2 * c1 * gz
        gzr = gz / r2
        f2p = t1 * c3 - c1
        g2p = gzr * f2p
        gzp_t = t2 * c2 * gzr
        g3 = g2p + gzp_t
        g1p = g3 * zz
        # GZP: the plain reduced-kernel z-derivative. It is a-independent and
        # only enters EKSCX's constant-current term, scaled by (ka/2)².
        gzp_out = -zz * c1 * gzr

        def _ira1():
            # IRA == 1 (f.4886-4896): observation point inside the conductor.
            t2b = 0.5 * b
            g2_s = -t2b * c1 * gzr
            g2p_s = t2b * gzr * c2 / r2
            g3_s = rh2 * g2p_s - b * gzr * c1
            return g2_s, g2p_s * zz, g3_s

        def _ira0():
            # IRA == 0 (f.4879-4885), the ordinary case. `rh` is never zero in
            # momwire — it is at least the observer radius — so NEC's
            # RH < 1e-10 guard at f.4881 is unreachable here.
            return g2 / rh, g2p * zz / rh, (g3 + gzp_t) * rh

        if np.ndim(want_swapped) == 0:
            # One arm for the whole call. This is the pre-#258 spelling and it
            # is kept for the (overwhelmingly common) uniform-radius case,
            # where no pair can swap: it is the rounding the #233 ladder is
            # frozen against, and it does not pay for a second arm.
            g2_out, g2p_out, g3_out = _ira1() if want_swapped else _ira0()
        else:
            # Per pair (f.3186-3192). Both arms are finite everywhere on this
            # grid — the IRA==0 divisions are by `rh`, the LARGER of the two
            # lengths, which is never zero — so evaluating both and selecting
            # elementwise is safe; no masked evaluation is needed.
            g2_out, g2p_out, g3_out = tuple(
                np.where(want_swapped, s, o) for s, o in zip(_ira1(), _ira0())
            )
        return g1, g1p, g2_out, g2p_out, g3_out, gzp_out

    @staticmethod
    def _ek_end_gx(k, zz, rhx):
        """NEC's GX (f.4842-4852) repackaged into GXX's six-value contract.

        EKSCX's `INX == 2` arm (f.3195-3201, f.3201-3207) calls the REDUCED
        end routine and then rescales its two outputs into the same six slots
        GXX fills. Note it passes RHX — the ORIGINAL radial distance — not the
        possibly-swapped RH, and it zeroes GZP so the end contributes nothing
        to the constant-current correction.
        """
        r2 = zz * zz + rhx * rhx
        r = np.sqrt(r2)
        kr = k * r
        c1 = 1.0 + 1j * kr
        gz = np.exp(-1j * kr) / r
        gp = -c1 * gz / r2
        g1p = gp * zz
        return gz, g1p, gz / rhx, g1p / rhx, gp * rhx, np.zeros_like(gz)

    def _ek_rho_cos1_gap(self, k, z1, z2, rhx, rh, b, ind1, ind2, swap):
        """`X = Ψ(z₂) − Ψ(z₁)` for EKSCX's ρ-tables, cancellation-free (#614).

        `Ψ(ζ) = ζ·G2P + G2 + G3` on the six values `_ek_end_gxx`/`_ek_end_gx`
        return, and `X` is the combination EKSCX's `Erho_cos` and
        `Erho_const` differ by:

            Erho_cos − Erho_const
                = −con·[ X + D·(cos kH − 1) + (z₂G2₂ + z₁G2₁)·sin(kH)·k ]

        `X` is O((kΔ)²) — it has to be, since cos kξ → 1 makes the cos-shape
        ρ-field the const-shape one — but the literal combination is a sum of
        O(1) terms and bottoms out at ε: measured 8.8e-16 relative at
        kΔ = 1.9e-8, i.e. no correct digits, and floored at ~3e-13 absolute
        from kΔ = 1.9e-6 down. This is its closed form.

        The derivation, per END. With `r² = ζ² + rh²` the three returns group
        so that the `rh` powers cancel:

            Ψ = [r²·g2pᴸ + g2ᴸ + 2rh²·gzp_t] / rh
              = gz·[ (1 − c1) + t1·(c3 + 5·c2) ] / rh

        and both brackets collapse exactly: `1 − c1 = −j·kr`, while

            c3 + 5c2 = (6 + j·kr)kr² − 15c1 + 15c1 − 5kr² = kr²·c1

        leaving, since `gz·kr = k·e^{−jkr}`,

            Ψ_IRA0 = k·e^{−jkr}·(−j + t1·kr·c1) / rh.

        The other two arms fall out of the same algebra:

            Ψ_IRA1 = −½·b·k²·e^{−jkr} / r      (0.5c2 − 1.5c1 = −½kr²)
            Ψ_GX   = −j·k·e^{−jkr} / rhx       (the b → 0 limit)

        Only the `−j·k·e^{−jkr}` term is O(k) rather than O(k²), so only its
        difference between the two ends needs care — and there the exponential
        difference is spelled `e^{−jkr₁}·(e^{−jk(r₂−r₁)} − 1)` through
        `_expm1_neg_j`, with

            r₂ − r₁ = (z₂² − z₁²)/(r₁ + r₂) = −4·H·z/(r₁ + r₂)

        so neither the exponential nor the square-root difference is a
        subtraction of two quantities about to agree.

        That leading term always carries the `rhx` denominator, on every arm
        that has one: `IRA1` replaces `IRA0` exactly when `swap` is set, and
        `swap` is exactly when `rh` and `rhx` differ — so an `IRA0` end always
        has `rh == rhx`, and a `GX` end uses `rhx` by NEC's own choice
        (f.3195-3207). The two ends can therefore share one radius.
        """
        z1 = np.asarray(z1)
        z2 = np.asarray(z2)
        # GX/IRA0 radius (they coincide wherever both can occur; see above).
        r1 = np.sqrt(z1 * z1 + rhx * rhx)
        r2 = np.sqrt(z2 * z2 + rhx * rhx)
        e1 = np.exp(-1j * k * r1)
        e2 = np.exp(-1j * k * r2)

        ext1 = ind1 != 2
        ext2 = ind2 != 2
        # Which ends carry the O(k) leading term at all: everything but IRA1.
        lead1 = ~(ext1 & swap)
        lead2 = ~(ext2 & swap)

        # (z₂² − z₁²)/(r₁ + r₂) — exact, and free of the sqrt subtraction.
        dr = (z2 * z2 - z1 * z1) / (r1 + r2)
        both = lead1 & lead2
        # Paired: one stable expm1. Otherwise at most one term survives, so
        # the plain difference is already at the answer's size.
        d_lead_paired = e1 * _expm1_neg_j(k * dr)
        d_lead_plain = np.where(lead2, e2, 0.0) - np.where(lead1, e1, 0.0)
        d_lead = np.where(both, d_lead_paired, d_lead_plain)
        out = -1j * k * d_lead / rhx

        # The O(k²) remainder, per end, on whichever arm that end took.
        def _q(zz, rr, ee, ext):
            r2_ = rr * rr
            c1 = 1.0 + 1j * k * rr
            t1 = 0.25 * (b * b) * (rh * rh) / (r2_ * r2_)
            q_ira0 = (k * k) * rr * t1 * c1 * ee / rh
            q_ira1 = -0.5 * b * (k * k) * ee / rr
            q = np.where(swap, q_ira1, q_ira0)
            return np.where(ext, q, np.zeros_like(q))

        # IRA1's own radius is built on `rh`, not `rhx`; they differ only
        # where `swap`, which is exactly where IRA1 is the arm.
        r1h = np.where(swap, np.sqrt(z1 * z1 + rh * rh), r1)
        r2h = np.where(swap, np.sqrt(z2 * z2 + rh * rh), r2)
        e1h = np.where(swap, np.exp(-1j * k * r1h), e1)
        e2h = np.where(swap, np.exp(-1j * k * r2h), e2)
        out = out + _q(z2, r2h, e2h, ext2) - _q(z1, r1h, e1h, ext1)
        return out

    def _extended_kernel_fields(
        self, k, H, z_eval, rho_eval, src_a, ind1, ind2, cos_shape="cos", eta=None
    ):
        """NEC's EKSCX (f.3170-3234) — the extended-kernel field tables.

        Drop-in replacement for the reduced-kernel body of
        `_field_components_bcast`, returning the same six per-shape tables.

        `cos_shape` picks the third source shape exactly as
        `_field_components_bcast` documents. `"cos-1"` (momwire#614) is NOT a
        second kernel: it is the SAME G-quantities rearranged, because the
        folded shape is `cos kξ − 1` and EKSCX's own `cos` and `const` tables
        already carry both halves. Subtracting them ALGEBRAICALLY leaves only
        terms that are explicitly O((kΔ)²) —

            Ez:   (g1₂+g1₁)·ss·k, (g1p₂−g1p₁)·(cs−1),
                  k²(1−bk2)·int_G0, bk2·d_gzz
            Erho: X, D·(cs−1), (z₂G2₂+z₁G2₁)·ss·k

        — where `cs − 1` is spelled `−2sin²(kH/2)` and `X` comes from
        `_ek_rho_cos1_gap`'s closed form. Subtracting them NUMERICALLY does
        not work and is the trap this route exists to avoid: measured on a
        fat-wire deck, `(|cos|+|const|)/|cos−const|` is 4.3e8 at kΔ = 1.9e-4
        and 1.4e16 at 1.9e-8, so the difference of the two computed tables has
        no digits left exactly where the folded shape is wanted.

        `H` is the source HALF length, `z_eval` the observer's axial
        coordinate in the source frame, `rho_eval` the a-regularized radial
        distance (NEC's RHX out of EFLD), `src_a` the SOURCE segment's radius
        (NEC's BX = BI(J) — not the observer radius the reduced path
        regularizes with), and `ind1`/`ind2` the per-end gating codes from
        `_ek_gating`, broadcastable against the source axis.
        """
        if cos_shape not in ("cos", "cos-1"):
            raise ValueError(f"cos_shape must be 'cos' or 'cos-1', got {cos_shape!r}")
        # f.3186-3192: order the two lengths so RH is the larger. When the
        # observation point falls inside the source conductor the roles trade
        # and IRA is set; every downstream use of RH — including the INTX
        # integration radius and the (kB/2)² correction factor — sees the
        # ordered pair, not the raw one.
        #
        # Both the ordering AND the IRA arm it selects are PER PAIR, which is
        # where NEC sets them. Until momwire#258 only the ordering was: the
        # arm was `np.any(swap)`, one branch for the whole fill, so a single
        # observation point inside a source conductor put every pair on the
        # IRA==1 formula — evaluated with the unswapped (rh, b) of the pairs
        # that did not swap. That is masked on a collinear deck (the arm
        # rewrites only the ρ-flavoured slots and the ρ-projection vanishes
        # there) and worth ~20% of the tensor as soon as a skew member is
        # present.
        rhx = rho_eval
        swap = rhx < src_a
        any_swap = bool(np.any(swap))
        rh = (
            np.where(swap, src_a, rhx) if any_swap else np.broadcast_to(rhx, swap.shape)
        )
        b = (
            np.where(swap, rhx, src_a)
            if any_swap
            else np.broadcast_to(src_a, swap.shape)
        )

        # NEC's Z2 = SH - Z and Z1 = -(SH + Z); momwire's dz_i is -Z_i.
        z2 = H - z_eval
        z1 = -(H + z_eval)
        ss = np.sin(k * H)
        cs = np.cos(k * H)

        ends = []
        for zz, ind in ((z1, ind1), (z2, ind2)):
            zz = np.broadcast_to(zz, swap.shape)
            ext = np.broadcast_to(ind != 2, swap.shape)
            # `False` rather than the all-False mask when nothing swaps: same
            # answer, one arm instead of two, and bit-for-bit the pre-#258
            # spelling on every deck that never reached the arm.
            q_ext = self._ek_end_gxx(k, zz, rh, b, swap if any_swap else False)
            if ext.all():
                ends.append(q_ext)
                continue
            q_red = self._ek_end_gx(k, zz, rhx)
            ends.append(tuple(np.where(ext, e, r) for e, r in zip(q_ext, q_red)))
        (g1_1, g1p_1, g2_1, g2p_1, g3_1, gzz_1) = ends[0]
        (g1_2, g1p_2, g2_2, g2p_2, g3_2, gzz_2) = ends[1]

        # CON of f.3181 — NEC's DATA CONX/0., 4.771341189/ is jη/(4πk) with
        # NEC's k = 2π. Identical to `_field_components_bcast`'s `pref_z`.
        con = 1j * self._fill_eta(k, eta) / (4.0 * np.pi * k)

        # f.3213-3222, verbatim. These are algebraically the same brackets the
        # reduced path spells per endpoint; only the G-quantities changed.
        ez_sin = con * ((g1_2 - g1_1) * cs * k - (g1p_2 + g1p_1) * ss)
        ez_cos = -con * ((g1_2 + g1_1) * ss * k + (g1p_2 - g1p_1) * cs)
        erho_sin = -con * (
            (z2 * g2p_2 + z1 * g2p_1 + g2_2 + g2_1) * ss
            - (z2 * g2_2 - z1 * g2_1) * cs * k
        )
        erho_cos = -con * (
            (z2 * g2p_2 - z1 * g2p_1 + g2_2 - g2_1) * cs
            + (z2 * g2_2 + z1 * g2_1) * ss * k
        )
        erho_const = con * (g3_2 - g3_1)

        # f.3223-3227: the constant-current term. INTX integrates e^{-jkR}/R
        # along the segment at the ORDERED radius RH, and the extended kernel
        # scales that integral by (1 - (kB/2)²) while adding back a (kB/2)²
        # weighted reduced-kernel end difference — the O(a²) piece of Eq 98
        # that the ρ-expansion of the axial term leaves behind. Unlike the
        # per-end substitutions this factor is NOT gated: it applies whenever
        # EK is on, even when both ends fell back to GX.
        # `asinh_diff` on the ORDERED radius (momwire#799), the reduced
        # tensor's treatment verbatim. `rh` is not `rho_eval`, so the two end
        # distances are re-formed here rather than reused.
        u2 = H - z_eval
        u1 = -H - z_eval
        rh2 = rh * rh
        rr2 = np.sqrt(rh2 + u2 * u2)
        rr1 = np.sqrt(rh2 + u1 * u1)
        int_inv_r0 = asinh_diff(u1, u2, rh2, rr1, rr2)
        gx, gw = self._leggauss_cached(self.n_qp_const)
        z_qp = H[..., None] * gx
        dz_qp = z_eval[..., None] - z_qp
        r0_qp = np.sqrt(rh[..., None] ** 2 + dz_qp**2)
        # (e^{-jkr} - 1)/r, NOT G0 - 1/r: the literal difference of two
        # 1/r-sized terms returns its real part to an absolute ε, which is
        # 1.1e-12 relative at kr = 8e-3 and grows as 1/(kr)² (momwire#799).
        # Through the HALF phase, which is the form the C++ twin's phase table
        # already holds — same spelling in both lanes, not merely the same
        # value.
        reg_qp = _expm1_neg_j_from_half(-0.5 * k * r0_qp) / r0_qp
        int_G0 = int_inv_r0 + np.einsum("...q,q->...", reg_qp, gw) * H
        bk = k * b
        bk2 = 0.25 * bk * bk
        d_gzz = gzz_2 - gzz_1  # named: `bk2 * (…)` would otherwise elide (#392)
        ez_const = -con * (g1p_2 - g1p_1 + k * k * (1.0 - bk2) * int_G0 - bk2 * d_gzz)
        if cos_shape == "cos-1":
            # The folded shape, algebraically (momwire#614). `cs - 1` is the
            # only place a subtraction could hide, and it is spelled as its
            # half-angle square; every other term already carries an explicit
            # k², k·ss or bk2 factor.
            half_h = np.sin(0.5 * k * H)
            cs_m1 = -2.0 * half_h * half_h
            ez_cos = -con * (
                (g1_2 + g1_1) * ss * k
                + (g1p_2 - g1p_1) * cs_m1
                - k * k * (1.0 - bk2) * int_G0
                + bk2 * d_gzz
            )
            d_g2p = z2 * g2p_2 - z1 * g2p_1 + g2_2 - g2_1
            x_gap = self._ek_rho_cos1_gap(
                k, z1, z2, rhx, rh, b, ind1, ind2, swap if any_swap else False
            )
            erho_cos = -con * (x_gap + d_g2p * cs_m1 + (z2 * g2_2 + z1 * g2_1) * ss * k)
        return {
            "Erho_const": erho_const,
            "Ez_const": ez_const,
            "Erho_sin": erho_sin,
            "Ez_sin": ez_sin,
            "Erho_cos": erho_cos,
            "Ez_cos": ez_cos,
        }

    def _field_components(
        self,
        geom,
        k,
        src_centers=None,
        src_tangents=None,
        obs_centers=None,
        obs_tangents=None,
        obs_radius=None,
        cos_shape="cos",
        eta=None,
    ):
        """Pure-numpy unprojected field tables behind `_field_tensor`'s
        fallback path (Eqs 76-79 of the NEC2 Theory Manual).

        `cos_shape` is forwarded to `_field_components_bcast` unchanged —
        see its docstring for the two shapes and what each is for.

        Observers default to the geometry's segment centres (collocation).
        A Galerkin test caller (`SinusoidalGalerkinSolver`) overrides
        `obs_centers` / `obs_tangents` / `obs_radius` to evaluate the same
        closed-form source fields at Gauss quadrature points ALONG each test
        segment; the source side is unaffected (still the geometry's segments
        unless `src_*` is overridden by an image build). With M observers and
        N sources every returned table is (M, N).

        For each (observer m, source n) pair and each of the three source
        current shapes (const / sin / cos), computes the field scalars in
        the SOURCE's local cylindrical frame: E = E_z·t_src + E_ρ·ρ̂ with
        ρ̂ = rho_vec/rho_eval. Returns a dict of (M, N) tables:

            Erho_const, Ez_const, Erho_sin, Ez_sin, Erho_cos, Ez_cos —
                per-shape field scalars;
            td              : t_obs · t_src (E_z projection factor);
            rho_proj_factor : (rho_vec · t_obs)/rho_eval (E_ρ projection);
            rho_vec         : (M, N, 3) perpendicular from source axis to
                              the observer point;
            rho_eval        : radius-regularized |rho_vec|, ≥ a.

        `_field_tensor` consumes td/rho_proj_factor for the plain
        tangential projection; `_field_tensor_image_refl` also needs
        rho_vec/rho_eval to resolve E·p̂ for the Fresnel field dyad.
        """
        # Thin-wire surface offset: the OBSERVER segment's radius. NEC
        # keeps the source current a filament on the source axis and
        # enforces the boundary condition on the observing segment's
        # surface — nec2c/necpp pass ai = segment_radius[i] (the segment
        # the field is evaluated on) into EFLD, where it regularizes
        # rh = sqrt(rho² + ai²). Self terms therefore use the wire's own
        # radius, and mutual terms between wires of different radii use
        # the OBSERVER wire's radius. (The opposite source-radius
        # convention was tried first and refuted by the PyNEC oracle: the
        # mixed-radius delta grew with mesh refinement near junctions.)
        # Scalar on the uniform path; an (M, 1) per-observer column when
        # mixed. Observers are always the real segments — image builds
        # only mirror the SOURCE side — so this indexes geom directly.
        if obs_radius is not None:
            a = obs_radius
        elif self._uniform_radius is not None:
            a = self._uniform_radius
        else:
            a = self._seg_radius(geom)[:, None]
        seg_c = geom["seg_centers"] if obs_centers is None else obs_centers  # (M,3)
        seg_t = geom["seg_tangents"] if obs_tangents is None else obs_tangents  # (M,3)
        seg_h = geom["seg_h"]  # (N,) SOURCE full lengths
        h_n = 0.5 * seg_h  # (N,) source half-lengths

        # Sources default to the geometry's segments — NOT the observer set,
        # which may be quadrature points; image builds override src_* directly.
        src_c = src_centers if src_centers is not None else geom["seg_centers"]
        src_t = src_tangents if src_tangents is not None else geom["seg_tangents"]

        # Extended thin-wire kernel (#233): the SOURCE segment's radius and
        # the per-end gating codes, both indexed by source segment. Image
        # builds mirror the source geometry without reordering it, so the same
        # (N,) tables apply there — which is also what NEC does, EFLD passing
        # one IND1/IND2 pair through both passes of its KSYMP image loop
        # (nec2-1.2.1.2.f:2914-2971). (N,) broadcasts against (M, N).
        ek = None
        if self.extended_kernel:
            ind1, ind2 = self._ek_gating(geom)
            src_a = (
                self._uniform_radius
                if self._uniform_radius is not None
                else self._seg_radius(geom)
            )
            ek = (src_a, ind1, ind2)

        # Every-observer × every-source: insert the singleton axes that make
        # the shared core broadcast to the (M, N) outer product.
        return self._field_components_bcast(
            k,
            obs_c=seg_c[:, None, :],  # (M, 1, 3)
            obs_t=seg_t[:, None, :],  # (M, 1, 3)
            a=a,  # scalar or (M, 1)
            src_c=src_c[None, :, :],  # (1, N, 3)
            src_t=src_t[None, :, :],  # (1, N, 3)
            src_hh=h_n[None, :],  # (1, N)
            cos_shape=cos_shape,
            ek=ek,
            eta=eta,
        )

    @staticmethod
    def _pair_geometry(obs_c, obs_t, a, src_c, src_t):
        """The (observer, source) frame every Eqs 76-79 evaluation starts from:
        `(z_eval, rho_eval, rho_vec, td, rho_proj_factor)`, each broadcast to
        whatever shape the position/tangent arguments broadcast to.

        Lifted verbatim out of `_field_components_bcast` (its only caller until
        momwire#299) so that the Galerkin fill's post-fill end-bracket
        correction — which has to evaluate a piece of the SAME kernel at the
        SAME pairs, and whose whole job is to cancel a term the fill already
        added — reads the frame off one spelling instead of a transcription of
        it. Nothing here depends on the source shape or on the kernel choice.
        """
        # Pairwise separation obs - src; shape is whatever the two broadcast to.
        rvec = obs_c - src_c
        t_src = src_t
        t_obs = obs_t

        z_eval = np.einsum("...d,...d->...", rvec, t_src)
        # Perpendicular component:
        rho_vec = rvec - z_eval[..., None] * t_src  # (M, N, 3)
        rho_axis = norm3(rho_vec)  # (M, N)
        rho_eval = np.sqrt(rho_axis * rho_axis + a * a)  # (M, N), >= a

        # Tangent dot products; t_obs is shape (M, 1, 3), broadcasting
        # handles the singletons.
        td = (t_obs * t_src).sum(axis=-1)  # (M, N)
        # rho_vec · t_obs at the observer (rho_vec is the perpendicular
        # vector from source axis to obs-axis center)
        rho_dot_tobs = (rho_vec * t_obs).sum(axis=-1)  # (M, N)
        # NEC's prescription: tangential E_ρ component is (ρ·ŝ)/ρ' · E_ρ.
        rho_proj_factor = rho_dot_tobs / rho_eval  # (M, N)
        return z_eval, rho_eval, rho_vec, td, rho_proj_factor

    def _field_components_bcast(
        self,
        k,
        obs_c,
        obs_t,
        a,
        src_c,
        src_t,
        src_hh,
        cos_shape="cos",
        ek=None,
        eta=None,
    ):
        """Shape-agnostic core of `_field_components` (Eqs 76-79).

        Every argument is broadcast against the others, so the caller — not
        this method — decides the pairing. `_field_components` passes
        (M,1,·) observers against (1,N,·) sources for the full outer product;
        `SinusoidalGalerkinSolver`'s near-singular correction passes (P,G,·)
        quadrature points against (P,1,·) sources to get just the P near
        pairs evaluated, without ever forming the N² table those pairs live
        in. Returns the same dict of field tables, each of the common
        broadcast shape S (`rho_vec` is S + (3,)).

        `obs_c`/`obs_t`/`src_c`/`src_t` are position/tangent arrays whose last
        axis is the 3 spatial components; `src_hh` is the source segment's
        HALF length; `a` is the observer-side thin-wire radius.

        `cos_shape` selects which third SOURCE shape the `*_cos` tables carry
        (momwire#205):

        `"cos"`
            I = cos kξ, the literal NEC shape, and the default. NOT "the
            point-matched contract" any more (momwire#606): the point-matched
            fill takes it above `_WELL_SCALED_KD` and the folded shape below,
            so `cos_shape` is now a per-FILL decision on both families rather
            than a per-family one.
        `"cos-1"`
            I = cos kξ − 1, the shape a coefficient product actually pairs
            with σC once #203's fold is applied. Its field is O((kΔ)²) of the
            const shape's, so taking the difference of the two closed forms in
            float64 leaves ε·‖T_const‖ in it — which is the reciprocity floor
            #205 exists to remove. The branch below gets the same quantity out
            of a spelling in which no term is larger than the answer.

            Both families ask for it, for the same reason at different sizes:
            Galerkin always (its coefficient product is written that way),
            point-matched below the threshold where the literal spelling stops
            having digits (#606).

        `ek` turns on NEC's EXTENDED thin-wire kernel, and its TYPE says which
        of the two kernels' extended paths is meant (momwire#246 §4). The two
        combinations that exist are:

        `(src_a, ind1, ind2)` + `cos_shape="cos"`
            the point-matched contract: NEC's EKSCX closed forms with per-end
            IND gating, served by `_extended_kernel_fields`.
        `_EKPairs(src_a, eligible)` + `cos_shape="cos-1"`
            the Galerkin contract: the #205 folded REDUCED fields, untouched,
            plus `_folded_ek_delta_fields`' quadrature of the smooth delta on
            the pairs `eligible` selects.

        The other two raise. That is the point of dispatching on the payload
        rather than on `ek is not None`: before momwire#246 this method took
        the EKSCX early return whatever `cos_shape` said, so a caller asking
        for the folded shape with `ek=` set was silently handed literal-cos
        EK tables — a wrong answer with no symptom.
        """
        if cos_shape not in ("cos", "cos-1"):
            raise ValueError(f"cos_shape must be 'cos' or 'cos-1', got {cos_shape!r}")
        z_eval, rho_eval, rho_vec, td, rho_proj_factor = self._pair_geometry(
            obs_c, obs_t, a, src_c, src_t
        )

        # Source half-length, materialized at the full broadcast shape so the
        # `H[..., None]` source-quadrature axis below has somewhere to land.
        # Under the outer product that shape is (M, N), M being the observer
        # count: N segment centres (collocation) or N·n_qp Gauss points
        # (Galerkin test integration).
        H = np.broadcast_to(src_hh, z_eval.shape)

        # Extended thin-wire kernel (#233). The geometry above is shared —
        # rho_eval, td and rho_proj_factor are EFLD's, computed before it
        # chooses between EKSC and EKSCX (nec2-1.2.1.2.f:2919-2962), and the
        # ρ̂ projection uses the UNSWAPPED radial distance either way. From
        # here down the two kernels part company, so the extended branch is a
        # clean early return: with `ek=None` (the default, and everything
        # `extended_kernel=False` can reach) not one floating-point operation
        # below changes, which is what makes the option a true no-op when off.
        #
        # The Galerkin payload (momwire#246) does NOT early-return: its EK
        # field is the reduced field below plus a quadrature correction, so it
        # falls through and the delta is added at the return statement. Every
        # reduced closed form it rides on is the one #205 shipped, unchanged
        # and unrounded — the correction is a separate sum at its own size.
        ek_pairs = None
        if ek is not None:
            if isinstance(ek, _EKPairs):
                if cos_shape != "cos-1":
                    raise NotImplementedError(
                        "the pair-rule extended kernel serves the folded "
                        "cos_shape='cos-1' shape only; cos_shape="
                        f"{cos_shape!r} with an _EKPairs payload is not "
                        "wired (momwire#246)"
                    )
                ek_pairs = ek
            else:
                # Both shapes since momwire#614: EKSCX's folded tables are the
                # same G-quantities rearranged, so the per-end IND contract
                # serves `cos-1` without the pair-rule payload. (Before #614
                # this raised — right at the time, since the only folded route
                # then known went through `_EKPairs`.)
                src_a, ind1, ind2 = ek
                tables = self._extended_kernel_fields(
                    k,
                    H,
                    z_eval,
                    rho_eval,
                    src_a,
                    ind1,
                    ind2,
                    cos_shape=cos_shape,
                    eta=eta,
                )
                tables["td"] = td
                tables["rho_proj_factor"] = rho_proj_factor
                tables["rho_vec"] = rho_vec
                tables["rho_eval"] = rho_eval
                return tables

        # z values at source ends: z' = +H (z2) and z' = -H (z1).
        # Δz = z_eval - z' at the two endpoints.
        dz2 = z_eval - H  # at z' = +H
        dz1 = z_eval + H  # at z' = -H
        r0_2 = np.sqrt(rho_eval * rho_eval + dz2 * dz2)
        r0_1 = np.sqrt(rho_eval * rho_eval + dz1 * dz1)
        G0_2 = np.exp(-1j * k * r0_2) / r0_2
        G0_1 = np.exp(-1j * k * r0_1) / r0_1

        # Evaluation-order discipline for every complex product below
        # (momwire#392). numpy ELIDES a temporary that is the RIGHT operand of
        # an array product into an in-place multiply once it passes 256 KB
        # (`NPY_MIN_ELIDE_BYTES`), and for complex128 the in-place loop is not
        # the one that runs out of place — the two round differently in the
        # last bit. Measured: `named * (temp)` moves at 625 KB and does not at
        # 16 KB, while `(temp) * named` and a complex-by-real divide move at
        # neither. `G0_e * (bracket)` and `pref_rho * (difference)` are exactly
        # the shape that moves, so each such right-hand operand is BOUND TO A
        # NAME first — a named array carries a second reference and cannot be
        # elided. Nothing is reassociated: same expression, same order, and
        # the value is the one every batch shape UNDER the boundary already
        # produced. Without it these tables are a function of the caller's
        # block size (`_near_block`, `_fill_block`), which is a scheduling
        # decision and not arithmetic. `_folded_cos_fields` and
        # `_folded_ek_delta_fields` name their steps for the same reason.
        #
        # `pref_z` and `pref_rho_const` are python scalars, not arrays, so
        # `pref_z * (…)` is a scalar-array product and takes the same loop
        # either way — measured not to move at any shape, which is why those
        # brackets are left as one expression. `pref_rho` IS an array (it
        # carries 1/ρ_eval), and it is the one prefactor that had to be split.

        # Common scalar prefactors. λ = 2π/k → k²λ = 2πk → jη/(2k²λ) = jη/(4πk).
        # Eqs 76-79 carry a "-I_0/λ · jη/(2k²ρ)" (E_ρ) or "I_0/λ · jη/(2k²)"
        # (E_z) prefactor. For unit I_0 = 1, factor pulled out:
        #   E_ρ prefactor = -jη/(4πk·ρ_eval)
        #   E_z prefactor = +jη/(4πk)
        eta = self._fill_eta(k, eta)
        pref_rho = -1j * eta / (4.0 * np.pi * k * rho_eval)
        pref_z = 1j * eta / (4.0 * np.pi * k)

        # ---- Constant source (I = 1): Eqs 78, 79 ----
        # E_ρ^f = -I/λ · jη/(2k²) · [(1+jkr_0) ρ G_0 / r_0²]_{z1}^{z2}
        #       = pref_rho · ρ_eval · [(1+jkr_0) ρ_eval G_0 / r_0²]_{z1}^{z2}
        #         (pref_rho already has 1/ρ_eval; multiply back by ρ_eval to
        #          recover the form -jη·ρ_eval/(4πk·ρ_eval)= -jη/(4πk))
        # Reorganize for clarity:
        pref_rho_const = -1j * eta / (4.0 * np.pi * k)
        Erho_const = pref_rho_const * (
            (1.0 + 1j * k * r0_2) * rho_eval * G0_2 / (r0_2 * r0_2)
            - (1.0 + 1j * k * r0_1) * rho_eval * G0_1 / (r0_1 * r0_1)
        )
        # E_z^f = -I/λ · jη/(2k²) · { [(1+jkr_0)(z-z') G_0 / r_0²]_{z1}^{z2}
        #                              + k² ∫_{z1}^{z2} G_0 dz' }
        # Note sign: -I/λ · jη/(2k²) = -jη/(4πk) for our prefactor convention.
        # We have pref_z = +jη/(4πk); so we use -pref_z.
        # ∫G_0 dz' via singularity extraction. The plain integrand has a
        # 1/r_0 spike at z' = z_eval when ρ_eval is small (self / near-self
        # pairs in thin wires), and Gauss-Legendre with a small node count
        # under-resolves it. Split into closed-form singular + smooth regular:
        #   ∫G_0 dz' = ∫ 1/r_0 dz'              (closed form, arcsinh)
        #            + ∫ (G_0 - 1/r_0) dz'      (regular: tends to -jk as r_0→0)
        # 1/r_0 closed form: ∫_{-H}^{+H} 1/√(ρ²+(z-z')²) dz' = arcsinh((H-z)/ρ) - arcsinh((-H-z)/ρ).
        # Through `asinh_diff` (momwire#799): on a collinear deck ρ is the wire
        # radius and every non-neighbour pair has (H-z) and (-H-z) of the same
        # sign and agreeing to 2H/z, so the literal difference of two O(log)
        # asinh values costs ε·|asinh|·z/(2H) — 1.8e-13 at the far end of a
        # 201-segment dipole, 8.4e-13 at 801. Same object, same helper, as
        # razor's `_static_axis_moments` m0.
        int_inv_r0 = asinh_diff(-dz1, -dz2, rho_eval * rho_eval, r0_1, r0_2)
        gx, gw = self._leggauss_cached(self.n_qp_const)
        z_qp = H[..., None] * gx  # S + (n_qp,)
        dz_qp = z_eval[..., None] - z_qp
        r0_qp = np.sqrt(rho_eval[..., None] ** 2 + dz_qp**2)
        # (e^{-jkr} - 1)/r, NOT G0 - 1/r: the literal difference of two
        # 1/r-sized terms returns its real part to an absolute ε, which is
        # 1.1e-12 relative at kr = 8e-3 and grows as 1/(kr)² (momwire#799).
        # Through the HALF phase, which is the form the C++ twin's phase table
        # already holds — same spelling in both lanes, not merely the same
        # value.
        reg_qp = _expm1_neg_j_from_half(-0.5 * k * r0_qp) / r0_qp
        int_reg = np.einsum("...q,q->...", reg_qp, gw) * H
        int_G0 = int_inv_r0 + int_reg  # (M, N)
        Ez_const_boundary = (1.0 + 1j * k * r0_2) * dz2 * G0_2 / (r0_2 * r0_2) - (
            1.0 + 1j * k * r0_1
        ) * dz1 * G0_1 / (r0_1 * r0_1)
        Ez_const = -pref_z * (Ez_const_boundary + k * k * int_G0)

        # ---- Sine source (I = sin(k·z'_local)): Eq 76, Eq 77 ----
        # Eq 71 (sinusoidal general) factored: E_ρ^f = pref_rho · G_0 ·
        # {k(z-z') cos(kz') + [1 - (z-z')²(1+jkr_0)/r_0²] sin(kz')} |_{z1}^{z2}
        # — note G_0 is an overall factor on the WHOLE bracket, evaluated
        # at each endpoint with its own r_0.
        sin2 = np.sin(k * H)  # sin(k · z'_2) where z'_2 = +H, so sin(kH)
        cos2 = np.cos(k * H)
        sin1 = np.sin(-k * H)  # at z'_1 = -H
        cos1 = np.cos(-k * H)
        b_sin_2 = (
            k * dz2 * cos2
            + (1.0 - dz2 * dz2 * (1.0 + 1j * k * r0_2) / (r0_2 * r0_2)) * sin2
        )
        bracket_sin_2 = G0_2 * b_sin_2
        b_sin_1 = (
            k * dz1 * cos1
            + (1.0 - dz1 * dz1 * (1.0 + 1j * k * r0_1) / (r0_1 * r0_1)) * sin1
        )
        bracket_sin_1 = G0_1 * b_sin_1
        d_sin = bracket_sin_2 - bracket_sin_1
        Erho_sin = pref_rho * d_sin
        # E_z^f = pref_z · G_0 · {k cos(kz') - (1+jkr_0)(z-z')/r_0² sin(kz')}_{z1}^{z2}
        b_sin_z_2 = k * cos2 - (1.0 + 1j * k * r0_2) * dz2 / (r0_2 * r0_2) * sin2
        bracket_sin_z_2 = G0_2 * b_sin_z_2
        b_sin_z_1 = k * cos1 - (1.0 + 1j * k * r0_1) * dz1 / (r0_1 * r0_1) * sin1
        bracket_sin_z_1 = G0_1 * b_sin_z_1
        Ez_sin = pref_z * (bracket_sin_z_2 - bracket_sin_z_1)

        if cos_shape == "cos":
            # ---- Cosine source (I = cos(k·z'_local)): same as Eqs 76, 77 with
            #      the "(cos kz'/-sin kz')" toggle picking the lower row, i.e.
            #      swap sin↔cos and negate the (sin-row → -sin) term.
            b_cos_2 = (
                -k * dz2 * sin2
                + (1.0 - dz2 * dz2 * (1.0 + 1j * k * r0_2) / (r0_2 * r0_2)) * cos2
            )
            bracket_cos_2 = G0_2 * b_cos_2
            b_cos_1 = (
                -k * dz1 * sin1
                + (1.0 - dz1 * dz1 * (1.0 + 1j * k * r0_1) / (r0_1 * r0_1)) * cos1
            )
            bracket_cos_1 = G0_1 * b_cos_1
            d_cos = bracket_cos_2 - bracket_cos_1
            Erho_cos = pref_rho * d_cos
            b_cos_z_2 = -k * sin2 - (1.0 + 1j * k * r0_2) * dz2 / (r0_2 * r0_2) * cos2
            bracket_cos_z_2 = G0_2 * b_cos_z_2
            b_cos_z_1 = -k * sin1 - (1.0 + 1j * k * r0_1) * dz1 / (r0_1 * r0_1) * cos1
            bracket_cos_z_1 = G0_1 * b_cos_z_1
            Ez_cos = pref_z * (bracket_cos_z_2 - bracket_cos_z_1)
        else:
            Erho_cos, Ez_cos = self._folded_cos_fields(
                k,
                H,
                z_eval,
                rho_eval,
                dz1,
                dz2,
                r0_1,
                r0_2,
                G0_1,
                G0_2,
                sin2,
                dz_qp,
                r0_qp,
                gx,
                gw,
                pref_z,
                pref_rho,
            )

        tables = {
            "Erho_const": Erho_const,
            "Ez_const": Ez_const,
            "Erho_sin": Erho_sin,
            "Ez_sin": Ez_sin,
            "Erho_cos": Erho_cos,
            "Ez_cos": Ez_cos,
        }
        if ek_pairs is not None:
            # Extended kernel, Galerkin path (momwire#246): reduced + delta.
            # The delta is computed for the whole block and selected off the
            # eligible set rather than gathered — the block is already
            # materialized, and a mask keeps the arithmetic on the pairs that
            # DO get it identical however the caller slices them.
            delta = self._folded_ek_delta_fields(
                k,
                H,
                z_eval,
                rho_eval,
                ek_pairs.src_a,
                cos_shape="cos-1",
                n_panels=ek_pairs.n_panels,
                eta=eta,
            )
            for key, base in tables.items():
                summed = base + delta[key]
                if ek_pairs.eligible is not None:
                    # Selecting the SUM rather than zeroing the delta: adding
                    # a zero is not the identity on a signed zero, and this
                    # branch has to give the reduced table back to the bit.
                    summed = np.where(ek_pairs.eligible, summed, base)
                tables[key] = summed
        tables["td"] = td
        tables["rho_proj_factor"] = rho_proj_factor
        tables["rho_vec"] = rho_vec
        tables["rho_eval"] = rho_eval
        return tables

    @staticmethod
    def _folded_cos_fields(
        k,
        H,
        z,
        rho,
        dz1,
        dz2,
        r1,
        r2,
        G1,
        G2,
        sH,
        dz_qp,
        r_qp,
        gx,
        gw,
        pref_z,
        pref_rho,
    ):
        """(E_ρ, E_z) of the source shape I = cos kξ − 1 (momwire#205).

        Same quantity as `Ez_cos − Ez_const` on the same source quadrature —
        exactly, not approximately: nothing here changes the rule, only which
        differences are taken before which sums. What changes is the error.
        The literal subtraction leaves ε·|const-shape field| in an answer that
        is O((kH)²) of it, so it is ε·6/(kH)² relative and it lands on G undiluted
        — 3.9e-12 of the const scale at N=2401 on the half-wave dipole, which
        is exactly the reciprocity floor #203 measured and could not reach.

        Taking the two closed forms apart term by term (the endpoint pairs
        cancel against each other, and the const shape's ∫G₀ against the cos
        shape's endpoint terms) leaves three quantities, each ALREADY the size
        of the answer:

            E_z:  pref_z·[ k²·(∫G₀ − (sin kH/k)(G₁+G₂)) − (cos kH − 1)(F₂−F₁) ]
            E_ρ:  pref_ρ·[ −k·W + ρ²(cos kH − 1)(T₂−T₁) ]

        with F_e = Δz_e·T_e, T_e = (1+jkr_e)G_e/r_e², and W the closed form of
        kρ²∫sin(kξ)T(ξ)dξ. The three cancellations that spelling still hides
        are removed one at a time:

        * **∫G₀ against its endpoint pair.** Split at the singularity
          extraction the const shape already does. The 1/r half is the exact
          trapezoid remainder ∫(1/r) − H(1/r₁+1/r₂), which rationalizes to
          `asinh(X) − X` plus a manifestly positive term (`X` is the argument
          of the arcsinh difference, itself rationalized so its numerator does
          not cancel). The regular half is a quadrature sum whose nodes are
          taken relative to the NEAREST endpoint, through r-differences that
          are exact by construction (Δz_q − Δz_e = ±H(1 ∓ t_q): the observer
          drops out) and an `expm1` of the resulting phase.
        * **H − sin(kH)/k**, from `_sin_minus_arg`.
        * **W**, whose two endpoint groups cancel to O((kH)³). Referring both
          endpoints to the pair's MEAN radius turns them into one even and one
          odd combination, and the even one telescopes to
          A·(sin B − B) − B·(sin A − A) with A, B = kH ± k(r₁−r₂)/2 — two more
          `_sin_minus_arg`s — plus a term in H(c₁+c₂) − (r₁−r₂), which has its
          own cancellation-free closed form (`d_lin` below).

        What is left is the regular quadrature sum, where the node terms are
        O(kH) and their sum is O((kH)²): one power of kH, not two, so the
        residual is ε·(kH)·|const| rather than ε·|const| — measured 1.6e-15 of
        the const scale at N=2401 against a 50-digit reference, a factor 2400.
        Removing the last power needs the SECOND difference of the regular
        integrand (node pair against endpoint pair) in closed form; at the
        meshes this solver runs, that residual is already below the fill's
        structural asymmetry, so it is left to #205's follow-up.
        """
        kH = k * H
        cm1 = -2.0 * np.sin(0.5 * kH) ** 2  # cos kH − 1, without the subtraction
        T2 = (1.0 + 1j * k * r2) * G2 / (r2 * r2)
        T1 = (1.0 + 1j * k * r1) * G1 / (r1 * r1)

        # X = sinh of the arcsinh difference ∫(1/r) dξ, i.e. asinh(X) = that
        # integral. Its numerator Δz₁r₂ − Δz₂r₁ cancels when the observer is
        # off the segment's span and Δz₁r₂ + Δz₂r₁ cancels when it is inside,
        # so each branch takes the sum that does not: rationalizing
        # (Δz₁r₂)² − (Δz₂r₁)² = ρ²(Δz₁² − Δz₂²) swaps one for the other.
        outside = dz1 * dz2 >= 0.0
        s_den = np.where(outside, dz1 * r2 + dz2 * r1, 1.0)
        X = np.where(
            outside,
            2.0 * H * (dz1 + dz2) / s_den,
            (dz1 * r2 - dz2 * r1) / (rho * rho),
        )
        # ∫(1/r)dξ − H(1/r₁ + 1/r₂). The rationalized second term is
        # X − H(r₁+r₂)/(r₁r₂) = Hρ²X²/((r₁+r₂)r₁r₂) — all positive, no
        # cancellation — leaving asinh(X) − X for `_asinh_minus_arg`. Above
        # |X| = 1 the pair no longer cancels at all (this is the self and
        # near-neighbour band, where the answer IS the arcsinh), and the two
        # rationalized terms would instead cancel against each other, so the
        # literal difference is the accurate spelling there.
        t_sing = np.where(
            np.abs(X) < 1.0,
            _asinh_minus_arg(X) + H * rho * rho * X * X / ((r1 + r2) * r1 * r2),
            np.arcsinh(X) - H * (1.0 / r1 + 1.0 / r2),
        )

        # Σ_q gw_q·g(ξ_q) − (g₁ + g₂) for the regular part g = G₀ − 1/r, with
        # every node referred to the endpoint on its own side of the segment.
        g1 = _expm1_neg_j(k * r1) / r1
        g2 = _expm1_neg_j(k * r2) / r2
        near2 = gx >= 0.0
        r_ref = np.where(near2, r2[..., None], r1[..., None])
        dz_ref = np.where(near2, dz2[..., None], dz1[..., None])
        g_ref = np.where(near2, g2[..., None], g1[..., None])
        # e^{-jkr} at the reference endpoint, from the Green's value already in
        # hand rather than from a second exp.
        e_ref = np.where(near2, (G2 * r2)[..., None], (G1 * r1)[..., None])
        # Δz_q − Δz_ref is ±H(1 ∓ t_q) exactly: z_eval cancels, so the node
        # radius difference below is exact however far away the observer is.
        d_step = np.where(near2, H[..., None] * (1.0 - gx), -H[..., None] * (1.0 + gx))
        delta = d_step * (dz_qp + dz_ref) / (r_qp + r_ref)
        # g(r_ref + δ) − g(r_ref), rearranged so both terms are O(kδ). Spelled
        # in named steps, not as one expression: above numpy's 256 KB temporary
        # threshold a complex product with a dead operand is evaluated in place
        # by a different loop, which would make this (…, n_qp)-sized array's
        # rounding depend on the fill's BLOCK size — the one thing
        # `test_far_fill_blocking_is_ulp_exact` bounds (a few ULPs, #236;
        # the named-steps discipline is what keeps it that tight).
        dg_phase = _expm1_neg_j(k * delta)
        dg_a = e_ref * dg_phase
        dg_b = g_ref * delta
        dg_num = dg_a - dg_b
        dg = dg_num / r_qp
        # The rule's weights sum to 2 and its two halves to 1 each only to
        # within ε, and those ε's are part of the value the const shape
        # already carries, so they are kept rather than idealized away.
        m_reg = (
            np.einsum("...q,q->...", dg, gw)
            + (gw[near2].sum() - 1.0) * g2
            + (gw[~near2].sum() - 1.0) * g1
        )

        d_int = t_sing + H * m_reg - (_sin_minus_arg(kH) / k) * (G1 + G2)
        Ez = pref_z * (k * k * d_int - cm1 * (dz2 * T2 - dz1 * T1))

        # E_ρ: W = kρ²∫sin(kξ)·(1+jkr)G₀/r² dξ in closed form, with both
        # endpoint terms referred to the pair's mean radius (r₁+r₂)/2 — which
        # costs no new exponential, since e^{-jk(r₁+r₂)/2} = e^{-jkr₂}·e^{-jkφ}
        # and φ = k(r₁−r₂)/2 is needed anyway.
        dr = 4.0 * H * z / (r1 + r2)  # r₁ − r₂, exactly
        phi = 0.5 * k * dr
        A = kH + phi
        B = kH - phi
        # H(c₁+c₂) − (r₁−r₂), with c_e = Δz_e/r_e: the same rationalization
        # twice over, ending on
        # ρ² + Δz₁Δz₂ − r₁r₂ = −4ρ²H²/(ρ² + Δz₁Δz₂ + r₁r₂).
        d_lin = (
            -8.0
            * H**3
            * z
            * rho
            * rho
            / ((rho * rho + dz1 * dz2 + r1 * r2) * (r1 + r2) * r1 * r2)
        )
        cph = np.cos(phi)
        sph = np.sin(phi)
        w_even = (A * _sin_minus_arg(B) - B * _sin_minus_arg(A)) / kH + (
            d_lin / H
        ) * sH * cph
        # c₂ − c₁ = −ρ²X/(r₁r₂), from the same rationalized numerator as X.
        w_odd = 1j * sH * (-(rho * rho * X) / (r1 * r2)) * sph
        W = (G2 * r2) * (cph - 1j * sph) * (w_even + w_odd)
        # `pref_rho` is an ARRAY (it carries 1/ρ), so the bracket is named
        # before the product rather than left as a dead temporary on the
        # right of it — the one place in this routine that had been left as
        # one expression, and the shape `_field_components_bcast` fixed in
        # momwire#392. Inert on every table measured there; named so it
        # cannot become the exception the rule is written against.
        e_rho_brk = -k * W + rho * rho * cm1 * (T2 - T1)
        Erho = pref_rho * e_rho_brk
        return Erho, Ez

    def _ek_delta_rule(self, n_gl, n_panels):
        """Composite Gauss-Legendre rule on [−1, 1]: `n_panels` equal panels of
        `n_gl` nodes each, Σw = 2. Cached on the solver's own node cache.

        The delta quadrature runs in the sinh-mapped variable, where the
        integrand is analytic with its nearest pole a fixed distance π/2 off
        the real axis. Convergence is therefore set by the mapped interval's
        half width per panel, not by ρ/H — so one rule serves every wire
        thickness, and refining means adding panels rather than nodes.
        """
        gx, gw = self._leggauss_cached(n_gl)
        if n_panels == 1:
            return gx, gw
        edges = np.linspace(-1.0, 1.0, n_panels + 1)
        mid = 0.5 * (edges[:-1] + edges[1:])
        half = 0.5 * (edges[1:] - edges[:-1])
        return (
            (mid[:, None] + half[:, None] * gx[None, :]).ravel(),
            (half[:, None] * gw[None, :]).ravel(),
        )

    def _folded_ek_delta_fields(
        self, k, H, z, rho, src_a, cos_shape="cos-1", n_gl=None, n_panels=1, eta=None
    ):
        """The EK-minus-reduced field correction, by direct quadrature
        (momwire#246).

        Returns the same six per-shape tables `_field_components_bcast`
        returns — `Erho_const`, `Ez_const`, `Erho_sin`, `Ez_sin`,
        `Erho_cos`, `Ez_cos` — but holding only the DIFFERENCE between the
        extended and reduced kernels' fields, so the caller adds them to the
        reduced tables it already has. Every argument broadcasts: `H` (source
        HALF length), `z` (observer's axial coordinate in the source frame),
        `rho` (the a-regularized radial distance `rho_eval`) and `src_a` (the
        source segments' radius) share the field tables' shape S, and every
        returned table has shape S.

        The delta kernel
        ----------------
        Write the reduced kernel as a function of u = R² = ρ² + ζ²,

            g(u) = e^{−jkR}/R,   g⁽ⁿ⁾(u) = (−½)ⁿ·e^{−jkR}·Aₙ(jkR)/R^{2n+1}

        with Aₙ the reverse Bessel polynomials (A₁ = 1+x, A₂ = 3+3x+x²,
        A₃ = 15+15x+6x²+x³, A₄ = 105+105x+45x²+10x³+x⁴). The extended kernel
        is the source tube's circumferential average, R(φ)² = u + a² −
        2aρ·cos φ; averaging the Taylor expansion in (R² − u) — ⟨R²−u⟩ = a²,
        ⟨(R²−u)²⟩ = a⁴ + 2a²ρ² — gives the delta kernel this integrates:

            W(ρ, ζ) = a²·g′(u) + a²ρ²·g″(u)                              (*)

        At ρ = a — which is what eligibility MEANS, coaxial and equal radius,
        so the observer sits on its own wire's surface on the source axis —
        (*) is NEC Eq 89's factor minus one times the reduced kernel, term for
        term: a²g′ = −(a²/2R²)·C1·G and a⁴g″ = (a⁴/4R⁴)·C2·G, i.e. exactly
        `_bspline_kernels._ek_factor`'s `(fac − 1)·G_red` (momwire#249 §1.2).
        Keeping the ρ² of (*) rather than substituting a² for it changes
        NOTHING on the pairs this serves — but it is the difference between a
        right and a wrong E_ρ, because E_ρ differentiates the kernel in ρ and
        Eq 89's factor form, being a function of R and a alone, has no honest
        ρ-derivative to give. (Measured: substituting a² first lands E_ρ at
        HALF the value of the exact circumferential average and of NEC's own
        EKSCX; (*) reproduces both. E_z is untouched by the choice, since
        ∂/∂z reaches u only through ζ.)

        Why a quadrature and not a closed form
        --------------------------------------
        `W` is bounded — no singularity survives at ζ = 0, where it tends to a
        finite multiple of G_red(a) — and analytic along the whole source
        segment, its nearest pole (the reduced kernel's own ζ = ±jρ) a full
        wire radius off the real axis. That is what Gauss-Legendre is for. And
        — the point — the folded source shape can be evaluated POINTWISE as
        −2·sin²(kξ/2). There is no folded-versus-literal spelling question to
        answer, because there is no subtraction: the cancellation discipline
        `_folded_cos_fields` exists to enforce never arises here. Differencing
        the EKSCX closed forms instead would inherit their internal
        ~1e-13·‖T_const‖ noise, the very floor #205 removed.

        The variable, and why it is not ξ
        ---------------------------------
        "A pole a wire radius off the axis" is a statement about convergence
        only once the path is measured in radii. Integrated in ξ, the delta's
        feature is a spike of width ρ inside a segment of half-length H, so a
        fixed rule's accuracy is governed by ρ/H — fine for a fat wire, and
        useless exactly where a fill spends its most important pairs: the self
        pair and its neighbours, where the observer sits ON the source segment
        (|z| ≤ H) and ρ/H is the reciprocal of Δ/a. Measured, a plain 16-node
        ξ rule at the self pair is wrong by 5× the answer at Δ/a = 6 and by
        1e6× at Δ/a = 122.

        So the integration variable is the sinh-mapped one:

            ζ = ρ·sinh t,  R = ρ·cosh t,  dζ = ρ·cosh t dt,
            t ∈ [asinh((z−H)/ρ), asinh((z+H)/ρ)]

        — the classical near-singular substitution, and here an unusually
        clean one because R comes out in closed form rather than as a square
        root. In t the spike is O(1) wide however thin the wire is, the
        kernel's poles sit at t = ±jπ/2 independent of ρ, and the interval's
        half width grows only like ln(2H/ρ). `n_panels` splits that interval
        into equal panels, which is what makes one rule serve every thickness.

        There IS a floor underneath all of this, and it is not the rule's: the
        delta's whole-line integral very nearly vanishes (extended and reduced
        kernels agree away from the wire), so the sum carries ~(H/ρ)² of
        cancellation and float64 leaves ~ε·(H/ρ)² of the delta's own peak in
        it. In the units that reach G that is ~ε·const, because the delta is
        itself O((ρ/H)²) of the field — measured ≤2e-10 of the reduced const
        field out to Δ/a = 500 on the near tier, and falling to 1e-13 for fat
        wire. It does bound how thin a wire this decomposition can resolve an
        EK correction for, which is a property of reduced-plus-delta and not
        of the quadrature.

        The field operators are the reduced path's own, re-read off its closed
        forms and proved against them in `scripts/derive_galerkin_ek_delta.py`
        §1:

            E_z[s] = −pref_z·∫ s(ξ)·(k² + ∂²/∂z²) W dξ
            E_ρ[s] = −pref_z·∫ s(ξ)·(∂²/∂ρ∂z)   W dξ,  pref_z = jη/(4πk)

        (`pref_rho = −pref_z/ρ` is a factoring of the reduced brackets, not a
        second normalization.) Applied to (*) with ∂u/∂z = 2ζ, ∂u/∂ρ = 2ρ they
        collapse onto the four derivatives above — §2 of the same script:

            (k² + ∂²_z)W = a²·[ k²(g′ + ρ²g″) + 2(g″ + ρ²g‴)
                                + 4ζ²(g‴ + ρ²g⁗) ]
            ∂²_{ρz} W    = a²·ρζ·[ 8g‴ + 4ρ²g⁗ ]

        Eligibility is NOT decided here — this computes the delta for whatever
        pairs it is handed, and `_field_components_bcast` (with
        `_EKPairs.eligible`) or a caller that pre-selects a sub-block decides
        which pairs get it.

        `cos_shape` picks the third source shape exactly as
        `_field_components_bcast` does: `"cos-1"` (the default here) is the
        Galerkin fill's folded shape −2·sin²(kξ/2); `"cos"` is the literal NEC
        shape, which exists so the delta can be measured against the
        point-matched `_extended_kernel_fields` on the same three shapes.
        """
        if cos_shape not in ("cos", "cos-1"):
            raise ValueError(f"cos_shape must be 'cos' or 'cos-1', got {cos_shape!r}")
        gx, gw = self._ek_delta_rule(_N_QP_EK_DELTA if n_gl is None else n_gl, n_panels)

        # Source quadrature over ξ ∈ [−H, H], reparametrized by ζ = z − ξ =
        # ρ·sinh t. `rho` is the shared regularized distance the reduced path
        # is already using at this pair — taking it from there rather than
        # rebuilding it from `src_a` is what makes reduced + delta the extended
        # kernel's field and not something near it. On an eligible pair the two
        # agree anyway (ρ IS the radius).
        hh = np.asarray(H)[..., None]
        zz = np.asarray(z)[..., None]
        rr = np.asarray(rho)[..., None]
        t_lo = np.arcsinh((zz - hh) / rr)
        t_hi = np.arcsinh((zz + hh) / rr)
        t_mid = 0.5 * (t_hi + t_lo)
        t_half = 0.5 * (t_hi - t_lo)
        t = t_mid + t_half * gx
        cosh_t = np.cosh(t)
        # R = ρ·cosh t exactly, so the near-singular denominator never goes
        # through a difference of squares. ξ = z − ζ recovers the source arc
        # the shape functions are evaluated on.
        R = rr * cosh_t
        zeta = rr * np.sinh(t)
        xi = zz - zeta
        w = (t_half * gw) * (rr * cosh_t)  # dζ = ρ·cosh t dt
        r2 = R * R

        # g′ … g⁗ of the reduced kernel with respect to u = R², through the
        # reverse Bessel polynomials. Named steps throughout, per the rule at
        # `_folded_cos_fields`: above numpy's 256 KB temporary threshold a
        # one-expression complex product with a dead operand is evaluated by a
        # different loop, which would make these (…, n_gl)-sized arrays'
        # rounding depend on the fill's BLOCK size.
        x = 1j * (k * R)
        x2 = x * x
        x3 = x2 * x
        x4 = x2 * x2
        a1 = 1.0 + x
        a2 = 3.0 + 3.0 * x + x2
        a3 = 15.0 + 15.0 * x + 6.0 * x2 + x3
        a4 = 105.0 + 105.0 * x + 45.0 * x2 + 10.0 * x3 + x4
        inv2 = 1.0 / r2
        phase = np.exp(-1j * (k * R))
        base = phase / R
        g1 = base * a1
        g1 = g1 * inv2
        g1 = -0.5 * g1
        g2 = base * a2
        g2 = g2 * (inv2 * inv2)
        g2 = 0.25 * g2
        g3 = base * a3
        g3 = g3 * (inv2 * inv2 * inv2)
        g3 = -0.125 * g3
        g4 = base * a4
        g4 = g4 * (inv2 * inv2 * inv2 * inv2)
        g4 = 0.0625 * g4

        # The two operators of (*), with the a² held back to the end.
        rho2 = rr * rr
        t_k = (k * k) * (g1 + rho2 * g2)
        t_c = 2.0 * (g2 + rho2 * g3)
        t_z = (4.0 * zeta * zeta) * (g3 + rho2 * g4)
        l_z = t_k + t_c
        l_z = l_z + t_z
        l_r = 8.0 * g3 + 4.0 * rho2 * g4
        l_r = l_r * rr
        l_r = l_r * zeta

        # −pref_z, times the a² that makes the whole correction exactly 0.0 at
        # a = 0 in IEEE and not merely in the limit: (*) is linear in a², so
        # one multiplication at the end carries the collapse. `src_a` is the
        # SOURCE segment's radius, the `a` of NEC Eq 89 (and of
        # `_extended_kernel_fields`' BX).
        pref = -1j * self._fill_eta(k, eta) / (4.0 * np.pi * k)
        gain = pref * (src_a * src_a)

        kxi = k * xi
        if cos_shape == "cos":
            s_cos = np.cos(kxi)
        else:
            # The folded shape POINTWISE — never cos − 1 by subtraction.
            s_cos = -2.0 * np.sin(0.5 * kxi) ** 2
        shapes = {"const": None, "sin": np.sin(kxi), "cos": s_cos}
        out = {}
        for name, s in shapes.items():
            sw = w if s is None else s * w
            out[f"Ez_{name}"] = gain * np.einsum("...q,...q->...", sw, l_z)
            out[f"Erho_{name}"] = gain * np.einsum("...q,...q->...", sw, l_r)
        return out

    def _ek_end_bracket_fields(
        self, k, H, z, rho, src_a, sign, cos_shape="cos-1", eta=None
    ):
        """One END BRACKET of `_folded_ek_delta_fields`' operator, in closed
        form — the boundary term of its integration by parts in ξ
        (momwire#299).

        Same six per-shape tables, same broadcasting contract and same
        arguments as `_folded_ek_delta_fields`, except for `sign`: +1 selects
        the source segment's ξ = +H end, −1 its ξ = −H end, and the returned
        tables carry that end's share of the bracket ALONE (no quadrature, no
        smooth remainder). Adding both ends' tables to the smooth integrals
        below reproduces the full delta to 3e-13 relative on every table.

        The decomposition
        -----------------
        ζ = z − ξ, so ∂/∂ξ = −∂/∂ζ = −∂/∂z on W, and integrating the delta's
        two field operators by parts once in ξ gives

            E_z[s] = −pref_z ( [ s·∂_ξW − s′·W ]_{−H}^{+H}
                               + ∫ (k²s + s″) W dξ )
            E_ρ[s] = −pref_z ( −[ s·∂_ρW ]_{−H}^{+H} + ∫ s′·∂_ρW dξ )

        with W = a²(g′ + ρ²g″) the delta kernel (*) of
        `_folded_ek_delta_fields` and

            ∂_ξW = −2ζ·a²(g″ + ρ²g‴),    ∂_ρW = 2ρ·a²(2g″ + ρ²g‴).

        Why the bracket is worth naming
        -------------------------------
        It is the whole divergence. At the observer radii a matrix fill uses
        (ρ = a on an eligible pair) the s·∂_ξW cap integrates over an adjacent
        test segment to a_src²/ρ³ = **O(1/a)**, while W itself integrates to
        O(1) — measured 1.19e4 against 23.9 at a = 0.002, and 99.8 % of the
        cap comes from within 10 a of the segment end. Two such caps meeting
        at an interior node cancel identically (the source current and its
        derivative are continuous there and the two ends carry opposite
        `sign`), which is why a fill that extends BOTH sides of every node is
        healthy and one that extends only one side is not — momwire#299's
        defect, and `SinusoidalGalerkinSolver._ek_bracket_correction`'s reason
        for calling this.

        `cos_shape` picks the third source shape exactly as
        `_folded_ek_delta_fields` does; the shape values are evaluated AT the
        end, with the folded one spelled pointwise as −2·sin²(kξ/2).
        """
        if cos_shape not in ("cos", "cos-1"):
            raise ValueError(f"cos_shape must be 'cos' or 'cos-1', got {cos_shape!r}")
        xi_end = sign * np.asarray(H, dtype=float)
        zeta = np.asarray(z) - xi_end
        rr = np.asarray(rho)
        R = np.sqrt(rr * rr + zeta * zeta)

        # g′ … g‴ of the reduced kernel in u = R², named step by step exactly
        # as in `_folded_ek_delta_fields` (same reverse Bessel polynomials,
        # same association) so the two spellings of the same kernel cannot
        # drift apart.
        x = 1j * (k * R)
        x2 = x * x
        x3 = x2 * x
        a1 = 1.0 + x
        a2 = 3.0 + 3.0 * x + x2
        a3 = 15.0 + 15.0 * x + 6.0 * x2 + x3
        inv2 = 1.0 / (R * R)
        base = np.exp(-1j * (k * R)) / R
        g1 = -0.5 * (base * a1) * inv2
        g2 = 0.25 * (base * a2) * (inv2 * inv2)
        g3 = -0.125 * (base * a3) * (inv2 * inv2 * inv2)

        rho2 = rr * rr
        w_val = g1 + rho2 * g2  # W / a²
        dw_dxi = (-2.0 * zeta) * (g2 + rho2 * g3)  # ∂_ξW / a²
        dw_drho = (2.0 * rr) * (2.0 * g2 + rho2 * g3)  # ∂_ρW / a²

        # −pref_z·a², the same one multiplication that carries
        # `_folded_ek_delta_fields`' exact collapse at a = 0.
        pref = -1j * self._fill_eta(k, eta) / (4.0 * np.pi * k)
        gain = pref * (src_a * src_a) * sign

        kxi = k * xi_end
        s_sin = np.sin(kxi)
        c_cos = np.cos(kxi)
        if cos_shape == "cos":
            s_cos, sp_cos = c_cos, -k * s_sin
        else:
            # The folded shape POINTWISE — never cos − 1 by subtraction.
            s_cos, sp_cos = -2.0 * np.sin(0.5 * kxi) ** 2, -k * s_sin
        shapes = {
            "const": (np.ones_like(kxi), None),
            "sin": (s_sin, k * c_cos),
            "cos": (s_cos, sp_cos),
        }
        out = {}
        for name, (s, sp) in shapes.items():
            ez = s * dw_dxi if sp is None else s * dw_dxi - sp * w_val
            out[f"Ez_{name}"] = gain * ez
            out[f"Erho_{name}"] = -gain * (s * dw_drho)
        return out

    # ------------------------------------------------------------------
    # Matrix assembly and solve
    # ------------------------------------------------------------------

    def _image_source_centers_tangents(self, geom):
        """Mirror source segments across z = ground_z and flip their tangent
        z-components, mirroring the convention the Galerkin solvers use for the
        PEC image build. Same shape ((N, 3), (N, 3)) as the originals.
        """
        seg_c = geom["seg_centers"]
        seg_t = geom["seg_tangents"]
        src_c_img = _ground_mirror.mirror_positions(seg_c, self.ground_z)
        src_t_img = _ground_mirror.mirror_tangents(seg_t)
        return src_c_img, src_t_img

    def _field_tensor_image(self, geom, k, obs_rows=None, cos_shape="cos", eta=None):
        """Field tensor for image sources at PEC ground. The image keeps the
        same per-segment half-length and basis shape; only the source center
        is mirrored and the source tangent z-component is flipped.

        `obs_rows` forwards `_field_tensor`'s observer band: the mirror is a
        SOURCE-side transform, so the band means the same rows here.
        `cos_shape` likewise forwards unchanged — the mirror does not touch
        the source SHAPE, so the image block must be built in whichever shape
        set the direct block used or the two cannot be added (#606).
        """
        src_c_img, src_t_img = self._image_source_centers_tangents(geom)
        return self._field_tensor(
            geom,
            k,
            src_centers=src_c_img,
            src_tangents=src_t_img,
            obs_rows=obs_rows,
            cos_shape=cos_shape,
            eta=eta,
        )

    def _image_refl_prep(self, geom):
        """The whole-geometry `_field_ground.PairTables` for the `ground_eps`
        weighted image, cached per geometry object (identity check, same
        pattern as `_cached_basis`) so swept callers pay the O(N²) build
        once, not per frequency; ρ_v/ρ_h depend on ε̃(ω) and are NOT cached
        — they come from `PairTables.weights` per ω.

        Delegates: the tables themselves are built by
        `_field_ground.specular_pair_prep`, which is the ONE spelling of
        this geometry in the field trunk since momwire#397 unit 1. What
        this method still owns is the SCHEDULE — the per-geometry cache.

        Point-matched does not call this — `_field_tensor_image_refl` takes
        `_image_refl_band`'s per-band tables instead (#332 unit B). What
        remains here is `SinusoidalGalerkinSolver._refl_projection`, which
        fancy-indexes the whole table with per-quadrature-point (test
        segment, source segment) pairs rather than a contiguous observer
        slice, so it is not a band consumer the same way; its own residency
        is issue #332's separate Galerkin section.
        """
        cached = self._cached_image_refl_prep
        if cached is not None and cached[0] is geom:
            return cached[1]
        # Square case: sources = observers. The specular geometry is taken
        # from the REAL (unmirrored) source centers — `specular_pair_prep`
        # mirrors internally (dz = z_m + z_n − 2·ground_z).
        prep = _field_ground.specular_pair_prep(
            geom["seg_centers"], geom["seg_tangents"], self.ground_z
        )
        self._cached_image_refl_prep = (geom, prep)
        return prep

    def _image_refl_band(self, geom, obs_rows=None):
        """Per-BAND `_field_ground.PairTables` for the `ground_eps` weighted
        image: the same cos θ / p̂ / tangent-projection quintet
        `_image_refl_prep` builds, but shaped (band, N_src) for one observer
        band rather than (N_obs, N_src) for the whole geometry, and never
        cached — the point-matched fill's #332 unit B transplant of #323's
        window-producer trade (bspline's `_image_weight_window_fn` retired
        the same tables the same way).

        Delegates to `_field_ground.specular_pair_prep`, the shared builder
        (momwire#397 unit 1); the band-vs-whole choice this method makes IS
        the schedule, and is all that distinguishes it from
        `_image_refl_prep`.

        The quintet is k-INDEPENDENT, so a sweep rebuilds the same numbers
        at every frequency: the residency #332 retired was, seen from the
        k loop, a cache. It is not coming back and it cannot be replayed
        either — replay would need the k loop innermost, which means every
        k's Z live at once (20 x 16N² = 115 MB at the N = 600, 20-point
        sweep momwire#357 measures) against the 5 x 8N² = 14.4 MB the cache
        cost. So #357 item 2 bought the recompute down instead of buying it
        back: `specular_ray_tables` now tiles its own elementwise build so
        it runs out of cache, and the two tangent projections hold one
        scratch buffer between them rather than four temporaries. Same
        floats, ~0.6x the per-band cost, no residency at all.

        `obs_rows = (i0, i1)` restricts the OBSERVER axis, same contract as
        `_field_tensor`'s; `None` means the whole geometry (one band).
        Sources stay the full, REAL (unmirrored) centers/tangents.
        """
        return _field_ground.specular_pair_prep(
            geom["seg_centers"], geom["seg_tangents"], self.ground_z, obs_rows
        )

    def _field_tensor_image_refl(
        self, geom, k, obs_rows=None, ground=None, cos_shape="cos", eta=None
    ):
        """Fresnel-weighted image field tensor for the `ground_eps` finite
        ground (NEC IPERF=0 reflection-coefficient approximation).

        Applies NEC's field dyad D = ρ_v·(I − p̂p̂) − ρ_h·p̂p̂ to the IMAGE
        source's field vector at each observer before the tangential
        projection, with p̂ the horizontal unit normal to the plane of
        incidence of the specular ray (image midpoint → observer midpoint)
        and ρ_v/ρ_h the Fresnel coefficients at that ray's incidence angle
        — per-pair constants, NEC's approximation. The algebra is
        `_field_ground.PairWeights.project`'s, which is where it lives for
        the whole field trunk since momwire#397 unit 1; what this method
        owns is the SCHEDULE — the observer band, the mixed-radius runs,
        and the choice of backend.

        PEC limit ε̃ → ∞: ρ_v → +1, ρ_h → −1, so the p̂ correction vanishes
        and this reduces exactly to `_field_tensor_image` — the ε̃=1e16
        collapse test rides on that. The returned tensors are SUBTRACTED
        in `_assemble_Z` with the same single global minus sign as the PEC
        image. Hot path is the fused C++ `sinusoidal_field_tensor_refl`
        kernel (Eqs 76-79 + the dyad projection in one pass; ρ_v/ρ_h
        computed in-kernel per pair), or `sinusoidal_field_tensor_ek_refl`
        — the same dyad tail over EKSCX's tables — when
        `extended_kernel` is set (momwire#259). The numpy formulation
        below is the bit-close reference / fallback for both.

        `obs_rows = (i0, i1)` restricts the observer axis, exactly as in
        `_field_tensor`. `_image_refl_band` builds the specular tables
        directly at (band, N_src) for that SAME band — never the whole
        (N_obs, N_src) table `_image_refl_prep` cached before #332's unit
        B — so the geometry slice and the specular tables share one index
        space (0 .. band size) by construction rather than by both taking
        the same absolute row slice; a stale pairing between them is no
        longer reachable here. `i0` below re-expresses the mixed-radius
        runs (absolute geometry indices) in that same band-relative space.

        `ground` is the `_field_ground.FieldGround` this band belongs to —
        the fill passes its own, so the mirror map, the per-pair weights
        and ε̃ all come from the one object (momwire#397 unit 2). Called
        without one (the direct-evaluator tests, and any caller outside a
        fill) it builds the solver's own, which is the same ground by
        construction. What the object decides here is the BACKEND: the
        fused C++ kernels compute ρ_v/ρ_h in-kernel, so they serve
        `standard_fresnel` grounds only, and a coefficient-modified ground
        (the radial-wire screen) falls to the numpy `project` path below
        without this method being edited for it.
        """
        eta = self._fill_eta(k, eta)
        if ground is None:
            ground = _field_ground.field_ground_for(self, geom, k, self.omega, eta=eta)
        src_c_img, src_t_img = ground.image_sources()
        seg_c = geom["seg_centers"]
        seg_t = geom["seg_tangents"]
        win = slice(None) if obs_rows is None else slice(*obs_rows)
        obs_c = seg_c[win]
        obs_t = seg_t[win]
        tabs = ground.pair_weights(obs_rows)
        # The five tables the fused kernels take positionally, unpacked so
        # their call sites read as they did before the shared builder.
        cos_th, px, py = tabs.cos_th, tabs.px, tabs.py
        tm_p, tn_p = tabs.tm_p, tabs.tn_p
        i0 = 0 if obs_rows is None else obs_rows[0]
        # ε̃(ω) — per-frequency (the swept loops update self.omega
        # alongside k before assembling), hoisted onto the ground object
        # so a banded fill pays it once rather than once per band.
        eps_t = ground.eps_tilde

        # The opt-in `nec2_far_approx`, before any shipped branch: the
        # reduced kernel's lumped twin, or the shipped tensors overlaid.
        if self._nec2_far_approx and not self._far_suspended:
            if not ground.standard_fresnel:
                raise ValueError(_nec2_far_approx.NONSTANDARD_GROUND_REFUSAL)
            far_r = self._far_range_m(k)
            refl_tabs = (cos_th, px, py, tm_p, tn_p)
            if (
                _HAVE_FIELD_TENSOR_FAR
                and not self.extended_kernel
                and cos_shape == "cos"
            ):
                seg_h = geom["seg_h"]
                gx, gw = self._leggauss_cached(self.n_qp_const)

                def _call_far(rel_rows, a):
                    return _acc.sinusoidal_field_tensor_refl_far(
                        np.ascontiguousarray(obs_c[rel_rows], dtype=np.float64),
                        np.ascontiguousarray(obs_t[rel_rows], dtype=np.float64),
                        np.ascontiguousarray(src_c_img, dtype=np.float64),
                        np.ascontiguousarray(src_t_img, dtype=np.float64),
                        np.ascontiguousarray(seg_h, dtype=np.float64),
                        float(a),
                        float(k),
                        float(eta),
                        np.ascontiguousarray(gx, dtype=np.float64),
                        np.ascontiguousarray(gw, dtype=np.float64),
                        *(
                            np.ascontiguousarray(x[rel_rows], dtype=np.float64)
                            for x in refl_tabs
                        ),
                        complex(eps_t),
                        far_r,
                        self._cancel_flag,
                    )

                if self._uniform_radius is not None:
                    return _call_far(slice(None), self._uniform_radius)
                parts = [
                    _call_far(slice(s - i0, e - i0), a)
                    for s, e, a in self._radius_runs(geom, obs_rows)
                ]
                return tuple(
                    np.concatenate([p[i] for p in parts], axis=0) for i in range(3)
                )
            base = self._shipped_tensor(
                self._field_tensor_image_refl,
                geom,
                k,
                obs_rows=obs_rows,
                ground=ground,
                cos_shape=cos_shape,
                eta=eta,
            )
            return self._far_overlay(
                base,
                geom,
                k,
                eta,
                src_c_img,
                src_t_img,
                obs_rows,
                cos_shape,
                far_r,
                refl=(refl_tabs, eps_t),
            )

        # `extended_kernel=True` has its own fused Fresnel kernel since
        # momwire#259 — EKSCX's E_z/E_ρ tables under the SAME dyad tail, which
        # is all the extended variant ever was: the Fresnel weighting rides on
        # top of the unprojected components and does not know which kernel
        # produced them. It is dispatched first, and separately, so the EK-OFF
        # marshalling below is untouched by it (the #233 off-path armor), and
        # it closes the last numpy-speed EK path on this family — PEC and
        # Sommerfeld image blocks already ride #245's kernel through
        # `_field_tensor_image` (Sommerfeld's is that PEC tensor times the
        # scalar C₂; see `_assemble_Z`).
        # The fused kernels transcribe the literal-cos closed forms, so a
        # `cos-1` request takes the numpy reference below (#606) — same rule,
        # and same reason, as `_field_tensor`'s `literal_cos` gate.
        literal_cos = cos_shape == "cos"
        if (
            _HAVE_FIELD_TENSOR_EK_REFL
            and not _complex_k(k)
            and self.extended_kernel
            and ground.standard_fresnel
            and literal_cos
        ):
            seg_h = geom["seg_h"]
            gx, gw = self._leggauss_cached(self.n_qp_const)
            # Source-indexed EK tables, exactly as `_field_tensor` passes
            # them: the mirror reorders nothing, so one IND1/IND2 pair serves
            # both KSYMP passes (nec2-1.2.1.2.f:2914-2971). EKSCX's IRA is not
            # among them: since momwire#258 it is resolved per PAIR inside the
            # kernel, off the MIRRORED sources' own rho_eval, so this build
            # reaches its own answer pair by pair without being told — and the
            # image build's answer can differ from free space's, pair for pair.
            ind1, ind2 = self._ek_gating(geom)
            src_a = np.ascontiguousarray(self._seg_radius(geom), dtype=np.float64)

            def _call_ek_refl(rel_rows, a, **a_rows):
                # `rel_rows` indexes the shared band-relative space (0 ..
                # band size) that `obs_c`/`obs_t` and the `_image_refl_band`
                # tables above are already built in — one slice serves both.
                return _acc.sinusoidal_field_tensor_ek_refl(
                    np.ascontiguousarray(obs_c[rel_rows], dtype=np.float64),
                    np.ascontiguousarray(obs_t[rel_rows], dtype=np.float64),
                    np.ascontiguousarray(src_c_img, dtype=np.float64),
                    np.ascontiguousarray(src_t_img, dtype=np.float64),
                    np.ascontiguousarray(seg_h, dtype=np.float64),
                    float(a),
                    float(k),
                    float(eta),
                    np.ascontiguousarray(gx, dtype=np.float64),
                    np.ascontiguousarray(gw, dtype=np.float64),
                    src_a,
                    np.ascontiguousarray(ind1, dtype=np.int8),
                    np.ascontiguousarray(ind2, dtype=np.int8),
                    np.ascontiguousarray(cos_th[rel_rows], dtype=np.float64),
                    np.ascontiguousarray(px[rel_rows], dtype=np.float64),
                    np.ascontiguousarray(py[rel_rows], dtype=np.float64),
                    np.ascontiguousarray(tm_p[rel_rows], dtype=np.float64),
                    np.ascontiguousarray(tn_p[rel_rows], dtype=np.float64),
                    complex(eps_t),
                    self._cancel_flag,
                    **a_rows,
                )

            # The observer radius as `_field_tensor` passes it: a scalar, per
            # row (`a_rows`), or per constant-radius run from an older build.
            if self._uniform_radius is not None:
                return _call_ek_refl(slice(None), self._uniform_radius)
            if _HAVE_A_ROWS:
                return _call_ek_refl(slice(None), 0.0, **self._a_rows_kw(geom, win))
            parts = [
                _call_ek_refl(slice(s - i0, e - i0), a)
                for s, e, a in self._radius_runs(geom, obs_rows)
            ]
            return tuple(
                np.concatenate([p[i] for p in parts], axis=0) for i in range(3)
            )

        # The reduced-kernel fused Fresnel kernel transcribes EKSC only, so an
        # EK-ON solve reaches this branch only when that accelerator is
        # unavailable — in which case it takes the numpy reference below, same
        # as an EK-OFF solve would.
        if (
            _HAVE_FIELD_TENSOR_REFL
            and not _complex_k(k)
            and not self.extended_kernel
            and ground.standard_fresnel
            and literal_cos
        ):
            # Fused C++ path: Eqs 76-79 field components + the Fresnel
            # dyad projection in one pass, with rho_v/rho_h computed
            # in-kernel per pair from eps_t and cos_th (same principal-
            # branch sqrt as _ground_refl.fresnel_rho). The numpy path
            # below is the bit-close reference / fallback.
            seg_h = geom["seg_h"]
            gx, gw = self._leggauss_cached(self.n_qp_const)

            def _call(rel_rows, a, **a_rows):
                # `rel_rows` indexes the shared band-relative space (0 ..
                # band size) that `obs_c`/`obs_t` and the `_image_refl_band`
                # tables above are already built in — one slice serves both.
                return _acc.sinusoidal_field_tensor_refl(
                    np.ascontiguousarray(obs_c[rel_rows], dtype=np.float64),
                    np.ascontiguousarray(obs_t[rel_rows], dtype=np.float64),
                    np.ascontiguousarray(src_c_img, dtype=np.float64),
                    np.ascontiguousarray(src_t_img, dtype=np.float64),
                    np.ascontiguousarray(seg_h, dtype=np.float64),
                    float(a),
                    float(k),
                    float(eta),
                    np.ascontiguousarray(gx, dtype=np.float64),
                    np.ascontiguousarray(gw, dtype=np.float64),
                    np.ascontiguousarray(cos_th[rel_rows], dtype=np.float64),
                    np.ascontiguousarray(px[rel_rows], dtype=np.float64),
                    np.ascontiguousarray(py[rel_rows], dtype=np.float64),
                    np.ascontiguousarray(tm_p[rel_rows], dtype=np.float64),
                    np.ascontiguousarray(tn_p[rel_rows], dtype=np.float64),
                    complex(eps_t),
                    self._cancel_flag,
                    **a_rows,
                )

            if self._uniform_radius is not None:
                return _call(slice(None), self._uniform_radius)
            # Mixed per-wire radii: row m at its own radius (`a_rows`), or
            # from an older build one call per constant-radius run of
            # observer rows (see `_field_tensor` / `_radius_runs`).
            if _HAVE_A_ROWS:
                return _call(slice(None), 0.0, **self._a_rows_kw(geom, win))
            parts = [
                _call(slice(s - i0, e - i0), a)
                for s, e, a in self._radius_runs(geom, obs_rows)
            ]
            return tuple(
                np.concatenate([p[i] for p in parts], axis=0) for i in range(3)
            )

        cm = self._field_components(
            geom,
            k,
            src_centers=src_c_img,
            src_tangents=src_t_img,
            cos_shape=cos_shape,
            eta=eta,
            **self._obs_window_kwargs(geom, obs_rows),
        )
        # `_image_refl_band` already built the specular tables at this
        # band's size — no row-slice, and no index arrays, because the
        # weights are ALREADY at the pairing `cm` is in (contrast the pre-
        # #332 unit B build, which sliced them out of a whole-geometry
        # cache, and the Galerkin consumer, which names its pairing).
        return tabs.weights(eps_t).project(cm)

    def _field_tensor_sommerfeld_remainder(
        self,
        geom,
        k,
        eps_t,
        obs_centers=None,
        obs_tangents=None,
        cos_shape="cos",
        consume=None,
        row_group=1,
        r1_max=None,
    ):
        """Smooth Sommerfeld-remainder tensor S[3, M, N]: the tangential
        remainder field of segment n's three source shapes (`cos_shape`) at the
        center of segment m, from the interpolated SommerfeldGrid F dyad
        (theory manual eqs 143-147 azimuth combination — the same algebra
        as `BSplineSolver._Z_sommerfeld_remainder`, minus the observer
        quadrature: this solver point-matches at segment centers, so only
        the SOURCE side integrates, GL with `n_qp_sommerfeld` nodes).

        Observers default to the geometry's segment centres/tangents
        (collocation). `SinusoidalGalerkinSolver` overrides them with the
        Gauss points along each test segment — the same reuse-the-evaluator
        pattern as `_field_components`'s `obs_*` overrides — so M is then
        the number of quadrature points rather than the number of segments.
        The grid extent below is derived from segment ENDPOINTS, which
        bounds any interior quadrature point, so it serves both callers.

        The grid's surfaces are the E-field of a unit current MOMENT
        (Il = 1, eq 123 normalization), so integrating shape(z')·F dz'
        along the segment gives the remainder field of the full source
        distribution — endpoint-charge contributions are inherent in the
        element superposition, matching the field-form Eqs 76-79 blocks.
        ADDED in `_assemble_Z` (`Phi_free - C2·Phi_img + S`): the sign is
        pinned by the cross-solver test against bspline-sommerfeld on a
        0.05-wl dipole (where the remainder is ~20 ohm, so a sign error
        is a ~2x miss), not derived here — same discipline as the
        ground-plan's PEC-limit sign pinning.

        `consume` is the streaming outlet (momwire#332 unit D). The evaluator
        has always walked its observers in chunks, sized so the grid
        interpolation's own (rows, N·q) block stays bounded; with a consumer
        given, each chunk's `(3, rows, N)` piece is handed straight to
        `consume(i0, i1, block)` and NOTHING is returned, so the full S never
        exists. That is the whole of unit D on the tested side: the Galerkin
        caller's observers are the test quadrature points, M = N·n_qp_test,
        and its S is `n_qp_test` times the matrix — several times the
        (nnz, N) triple it reduces to. The point-matched callers pass no
        consumer and get the tensor back exactly as before, chunk boundaries
        included.

        `row_group` is the consumer's alignment: chunks are rounded DOWN to a
        multiple of it (never below one group), so a caller whose reduction
        groups observers — the Galerkin one's `n_qp_test` nodes per test
        segment — sees every group whole inside one chunk and can reduce it
        without carrying a partial sum across the boundary. The default 1
        leaves the chunk arithmetic untouched.

        `r1_max` is the grid-sizing radius (`max_image_distance` over the
        geometry's endpoints, momwire#367): band- and k-invariant, so a
        caller invoking this evaluator once per observer band — the
        point-matched `_assemble_Z` fill — hoists the scan and passes it,
        the same once-per-fill discipline as its eps_t/C2 hoist. Left at
        None (the Galerkin caller, which calls once per solve), it is
        computed here exactly as before.

        A thin composition of `_sommerfeld_remainder_prepare` and
        `_replay_sommerfeld_remainder` (momwire#357 item 1) — the one-shot
        spelling, for callers that evaluate one observer set per k. The
        banded fill calls the two halves itself so the source-side working
        set is built once per fill instead of once per band.
        """
        prepared = self._sommerfeld_remainder_prepare(
            geom, k, eps_t, cos_shape=cos_shape, r1_max=r1_max
        )
        return self._replay_sommerfeld_remainder(
            prepared,
            obs_centers=obs_centers,
            obs_tangents=obs_tangents,
            consume=consume,
            row_group=row_group,
        )

    def _sommerfeld_remainder_prepare(
        self, geom, k, eps_t, cos_shape="cos", r1_max=None
    ):
        """Observer-INDEPENDENT half of the remainder evaluator (#357 item 1).

        Everything `_replay_sommerfeld_remainder` needs that does not depend
        on which observer rows it is asked for: the source-side quadrature
        nodes and tangents, the k-weighted source shapes, the interpolation
        grid, and the submerged-geometry refusal. A caller that walks the
        observer axis in bands — the point-matched `_assemble_Z` fill —
        calls this ONCE per fill and replays it per band, instead of
        rebuilding it per band the way a plain loop over one-shot calls
        does. Same shape as `RazorSolver._assemble_Z_prepare`: a plain
        dict, held by the caller for exactly as long as the loop it feeds,
        with no instance cache and so nothing to invalidate.

        Residency is O(N), never O(N²): the three tables are (N·q, 3),
        (N·q, 3) and (3, N, q) float64 — 0.09 MB each at N = 1200, q = 3.
        The grid is the module-level cached object, borrowed not copied.

        The state is keyed by its arguments alone (geometry, k, ε̃,
        `cos_shape`), so replaying it against a k the caller has since
        stepped away from is the one misuse available; `_assemble_Z` builds
        it inside the same scope that fixes k, and the Galerkin caller
        composes the two in one expression.
        """
        gz = self.ground_z
        seg_c = geom["seg_centers"]
        seg_t = geom["seg_tangents"]
        seg_l = geom["seg_l"]
        seg_r = geom["seg_r"]
        h_half = 0.5 * geom["seg_h"]  # (N,)
        N = geom["n_segs"]
        zmin = min(seg_l[:, 2].min(), seg_r[:, 2].min()) - gz
        # Touching (zmin == 0) is allowed since #151: the ground-junction
        # basis handles contact, and the remainder quadrature samples
        # Gauss nodes strictly interior to segments, so z+z' > 0 holds
        # even for a wire ending in the plane. Only genuinely submerged
        # geometry is rejected (already caught at geometry build too).
        if zmin < -1e-12:
            raise ValueError(
                "ground_model='sommerfeld' requires every wire at or "
                f"above ground_z (min height above plane: {zmin:.3g})"
            )

        q = self.n_qp_sommerfeld
        gx, gw = self._leggauss_cached(q)
        zloc = h_half[:, None] * gx[None, :]  # (N, q) local arc offsets
        src = seg_c[:, None, :] + zloc[..., None] * seg_t[:, None, :]
        w_node = h_half[:, None] * gw[None, :]  # (N, q) dz' weights
        # Source shapes at the nodes, NATURAL-arc convention like the
        # free-space tensor (sigma accounting stays the caller's job). The
        # third shape follows the free-space tensor's `cos_shape` contract
        # (momwire#205) — this block is SUBTRACTED from one built there, so
        # both have to be on the same shape set. Here the fold is only a
        # better-scaled weight inside a quadrature (no cancelling closed
        # forms), and −2sin²(kξ/2) keeps it accurate at its own size.
        shp_cos = (
            np.cos(k * zloc)
            if cos_shape == "cos"
            else -2.0 * np.sin(0.5 * k * zloc) ** 2
        )
        shp = np.stack([np.ones_like(zloc), np.sin(k * zloc), shp_cos])  # (3, N, q)

        # Grid extent: obs-to-image-point distance is convex in the two
        # segment parameters, so its max is attained at endpoint pairs.
        if r1_max is None:
            r1_max = _sommerfeld.max_image_distance(seg_l, seg_r, gz)
        grid = _sommerfeld.get_grid(
            eps_t,
            k,
            r1_max,
            omega=self.omega,
            mu=self.mu,
            cancel_flag=self._cancel_flag,
        )

        n_src = N * q
        return {
            "k": k,
            "gz": gz,
            "N": N,
            "q": q,
            "n_src": n_src,
            "grid": grid,
            "srcf": src.reshape(n_src, 3),
            "t_src": np.repeat(seg_t, q, axis=0),
            # `shp * w_node[None]`, the one k-dependent table, folded here
            # rather than in the replay so the per-band pass owns nothing
            # that outlives its own chunk.
            "shp_w": shp * w_node[None],
            "seg_c": seg_c,
            "seg_t": seg_t,
        }

    def _replay_sommerfeld_remainder(
        self,
        prepared,
        obs_centers=None,
        obs_tangents=None,
        consume=None,
        row_group=1,
    ):
        """Observer-DEPENDENT half: evaluate `prepared` at one observer set.

        Chunking, streaming (`consume`), and `row_group` alignment are
        exactly as `_field_tensor_sommerfeld_remainder` documents them —
        this IS that loop, with the source-side build lifted out. Every
        expression the block is built from is untouched, and the chunk
        boundaries are still derived from `_REMAINDER_CHUNK_ELEMS // n_src`,
        so the floats are the one-shot spelling's floats bit for bit.
        """
        gz = prepared["gz"]
        k = prepared["k"]
        grid = prepared["grid"]
        srcf = prepared["srcf"]
        t_src = prepared["t_src"]

        def proj(obs_c, obs_t):
            return _sommerfeld.remainder_field_proj(
                obs_c, obs_t, srcf, t_src, gz, k, grid
            )

        return self._replay_remainder(
            prepared, proj, obs_centers, obs_tangents, consume, row_group
        )

    def _replay_remainder(
        self, prepared, proj, obs_centers, obs_tangents, consume, row_group
    ):
        """The observer loop BOTH remainder families replay through
        (momwire#1221): the above one (`_replay_sommerfeld_remainder`) and
        the below one (`_replay_somm_remainder_below`) differ only in the
        projected-table call, `proj(obs_c, obs_t)`, which each hands in over
        its own prepared state. Everything else — the observer defaults, the
        chunk derived from `_REMAINDER_CHUNK_ELEMS // n_src`, the `row_group`
        alignment, the streaming `consume` outlet and the source reduction —
        is one body, so the two cannot drift apart.
        """
        N = prepared["N"]
        q = prepared["q"]
        shp_w = prepared["shp_w"]

        obs_c = (
            prepared["seg_c"]
            if obs_centers is None
            else np.asarray(obs_centers, dtype=float)
        )
        obs_t = (
            prepared["seg_t"]
            if obs_tangents is None
            else np.asarray(obs_tangents, dtype=float)
        )
        M = obs_c.shape[0]

        S = None if consume is not None else np.empty((3, M, N), dtype=np.complex128)
        chunk = _schedule.elem_rows(_REMAINDER_CHUNK_ELEMS, prepared["n_src"])
        if row_group > 1:
            if M % row_group:
                # The last chunk would be a partial group, which is the one
                # thing the alignment exists to prevent. Raise rather than
                # hand a consumer a group it cannot reduce whole.
                raise ValueError(
                    f"observer count {M} is not a multiple of row_group {row_group}"
                )
            chunk = max(row_group, (chunk // row_group) * row_group)
        # One checkpoint per observer chunk of the eval block, called by the
        # walk at the top of each chunk (momwire#1337 phase 2).
        for i0, i1 in _schedule.chunks([(0, M)], chunk, self._checkpoint):
            table = proj(obs_c[i0:i1], obs_t[i0:i1])
            # Per output element this is a sum over the q source nodes and
            # nothing else, so it does not see the chunk it is in: the block
            # a consumer gets is bit-identical to the same rows of the whole
            # S, at any chunk size. True of both spellings below.
            if _REPLAY_REDUCE_ACCEL:
                block = _acc.remainder_shape_reduce(shp_w, table)
            else:
                block = np.einsum("snq,mnq->smn", shp_w, table.reshape(i1 - i0, N, q))
            del table
            if consume is None:
                S[:, i0:i1, :] = block
            else:
                consume(i0, i1, block)
            del block
        return S

    # ------------------------------------------------------------------
    # The BELOW-interface Sommerfeld remainder (momwire#980 D1), beside its
    # above twin since momwire#1221. Same prepare/replay pair, term for term;
    # only the grid/proj pair and the wavenumbers differ, and the replay is
    # the shared `_replay_remainder` loop. `SinusoidalGalerkinSolver` was its
    # only consumer while this family had no buried serve; the point-matched
    # lane is the second (#1220).
    # ------------------------------------------------------------------

    def _somm_remainder_below_prepare(self, geom, medium, r1_below, cos_shape="cos-1"):
        """Observer-INDEPENDENT half of the BELOW remainder (momwire#980
        D1; beside its above twin since momwire#1221).

        Differences from the above twin, and only these:

        * the grid is `get_grid_below(eps_t, k_p, ...)` — sized on the
          FREE-SPACE k, which is what that family keys on, while the field
          is evaluated at both;
        * the projector is `remainder_field_proj_below(..., k_p, k_m, grid)`,
          which takes the pair;
        * the source shapes are built at **k_m**, because they weight a
          current living in the lower medium, and they are subtracted from a
          triple the fill built at k_m too.

        `r1_below` comes from `_below_interface.serve_plan`, so the cap and
        grazing refusals are raised there — before an 80-second grid fill —
        with the deck's own numbers.

        No submerged-geometry check here: this evaluator's scope is the
        mirror image of the above one's, and `remainder_field_proj_below`
        raises on a point ABOVE the plane itself. Re-deriving that guard
        would be a second scope rule to keep in step with the first.
        """
        gz = self.ground_z
        seg_c = geom["seg_centers"]
        seg_t = geom["seg_tangents"]
        h_half = 0.5 * geom["seg_h"]
        N = geom["n_segs"]
        k_m = medium.k_m

        q = self.n_qp_sommerfeld
        gx, gw = self._leggauss_cached(q)
        zloc = h_half[:, None] * gx[None, :]
        src = seg_c[:, None, :] + zloc[..., None] * seg_t[:, None, :]
        w_node = h_half[:, None] * gw[None, :]
        shp_cos = (
            np.cos(k_m * zloc)
            if cos_shape == "cos"
            else -2.0 * np.sin(0.5 * k_m * zloc) ** 2
        )
        shp = np.stack(
            [np.ones_like(zloc, dtype=np.complex128), np.sin(k_m * zloc), shp_cos]
        )

        grid = _sommerfeld_below.get_grid_below(
            medium.eps_t,
            medium.k_p,
            r1_below,
            self.omega,
            mu=self.mu,
            cancel_flag=self._cancel_flag,
            # A fill integrates the table: the fill spacing.
            spacing=_sommerfeld_below._SOMM_BELOW_SPACING_FILL,
        )
        n_src = N * q
        return {
            "k_p": medium.k_p,
            "k_m": k_m,
            "gz": gz,
            "N": N,
            "q": q,
            "n_src": n_src,
            "grid": grid,
            "srcf": src.reshape(n_src, 3),
            "t_src": np.repeat(seg_t, q, axis=0),
            "shp_w": shp * w_node[None],
            "seg_c": seg_c,
            "seg_t": seg_t,
        }

    def _replay_somm_remainder_below(
        self, prepared, obs_centers=None, obs_tangents=None, consume=None, row_group=1
    ):
        """Observer-DEPENDENT half — the above twin's loop, one call swapped.

        Chunking, streaming and `row_group` alignment are that method's
        contract verbatim — since momwire#1221 they are literally the same
        loop (`_replay_remainder`), so a consumer written against one works
        against the other by construction.
        """
        srcf, t_src = prepared["srcf"], prepared["t_src"]
        gz, k_p, k_m, grid = (
            prepared["gz"],
            prepared["k_p"],
            prepared["k_m"],
            prepared["grid"],
        )

        clamp = bool(getattr(self, "_grazing_clamped", False))

        def proj(obs_c, obs_t):
            return _sommerfeld_below.remainder_field_proj_below(
                obs_c,
                obs_t,
                srcf,
                t_src,
                gz,
                k_p,
                k_m,
                grid,
                self._cancel_flag,
                clamp_grazing=clamp,
            )

        return self._replay_remainder(
            prepared, proj, obs_centers, obs_tangents, consume, row_group
        )

    # ------------------------------------------------------------------
    # Buried plumbing shared by the whole family (momwire#1221).
    #
    # Hoisted from `SinusoidalGalerkinSolver`, where #980 built it, because
    # none of it depends on the TESTING: the medium labels and the operating
    # medium, the class split of a mixed deck, the per-segment basis stitch,
    # the serve plan and the transmitted field tensor are statements about
    # the basis, the geometry and the ground. The point-matched lane reaches
    # them for #1220; this base still refuses every buried deck at
    # `_build_geometry` (`_serves_buried` is False here), so until that lane
    # lands they are reachable only through the Galerkin subclass.
    # ------------------------------------------------------------------

    def _lower_medium(self):
        """Whether this solve's ground has a HALF-SPACE below the interface."""
        return _below_interface.lower_medium(self.ground_eps, self.ground_model)

    def _grounded_junction_ends(self):
        """The crossing-junction exemption `_medium_spec.wire_media` keys on.

        D1 has no crossing deck, but `wire_media` still needs the exemption
        SET to answer at all — an empty one is the honest input here, not a
        skipped argument.
        """
        if self.ground_z is None or not self.junctions:
            return frozenset()
        return _below_interface.grounded_junction_ends(
            self.wires_polylines, self.ground_z, self.junctions
        )

    def _wire_media(self):
        """One `_medium_spec` label per wire, cached per instance.

        Raises the crossing / no-lower-medium refusals by name, which is how
        this trunk answers a buried deck it cannot serve identically to
        bspline's rather than with a shape of its own.
        """
        cached = self._cached_wire_media
        if cached is None:
            crossing_ends = self._grounded_junction_ends()
            cached = _medium_spec.wire_media(
                self.wires_polylines,
                self.ground_z,
                lower_medium=self._lower_medium(),
                pec=self.ground_eps is None,
                crossing_ends=crossing_ends,
            )
            if not self._serves_crossing():
                # `wire_media` labels a crossing junction's buried member
                # BELOW (the exemption is what serves it on SG and bspline);
                # this lane has no crossing fill yet (#1220 stage 2), so the
                # deck is refused BY NAME here rather than filled as if the
                # node were two free ends — a plausible wrong number.
                hit = sorted(
                    w for w, _end in crossing_ends if cached[w] == _medium_spec.BELOW
                )
                if hit:
                    raise NotImplementedError(
                        f"wire {hit[0]} meets the ground interface at a crossing "
                        f"junction: {_CROSSING_JUNCTION_REFUSAL}"
                    )
            self._cached_wire_media = cached
            # momwire#1946: advisory only, read once per solver from the labels.
            _near_surface.warn_for_solver(self, cached)
        return cached

    def _below_segments(self, geom):
        """`(n_segs,)` bool: this segment is in the lower medium.

        This trunk's geometry carries `wire_first`/`wire_last` rather than
        bspline's `seg_offsets`, so the offsets are DERIVED here from the
        per-wire spans and asserted contiguous — rather than a second
        segment-labelling rule, which is what `_medium_spec`'s module
        docstring says there must not be.
        """
        first = np.asarray(geom["wire_first"], dtype=np.int64)
        last = np.asarray(geom["wire_last"], dtype=np.int64)
        offsets = np.append(first, int(geom["n_segs"]))
        if not np.array_equal(last + 1, offsets[1:]):
            raise AssertionError(
                "wire segment spans are not contiguous; `segment_media` "
                "broadcasts over offsets and would mislabel"
            )
        return _medium_spec.segment_media(self._wire_media(), offsets)

    def _medium_eta(self, medium):
        """The wave impedance of the medium a fill runs in: eta_m for a
        `Medium`, the solver's own (air's) for `None`.

        One spelling, because it is half of an operating point (momwire#995):
        every fill takes `(k, eta)` as arguments, and a caller filling a
        buried block reaches its eta here rather than by mutating the
        solver's. Filling at k_m with AIR's eta is wrong by |eta_0/eta_m|,
        measured 4.27x at soil A / 7 MHz — the below quadrant of a mixed deck
        came out 3.4x wrong that way (#980 D2) — and the fill now refuses a
        complex k with no eta rather than defaulting it (`_fill_eta`).
        """
        return self.eta if medium is None else np.sqrt(self.mu / medium.eps_m)

    def _fill_medium(self, geom):
        """The medium this deck's fill runs in, or `None` for free space/air.

        D1's scope decision, and the reason it is ONE object rather than a
        per-pair dispatch: a deck every segment of which is below the
        interface has exactly one pair class, so the medium is a property of
        the SOLVE. A mixed deck has three, and that is D2's dispatch — which
        is why this returns `None` there rather than guessing, leaving the
        existing (above-only) path exactly as it was.

        Returns `_crossing_fill.buried_medium`'s `Medium` record
        `(eps_t, eps_m, k_p, k_m, c2, a_m)`.
        """
        if self.ground_z is None:
            return None
        # Asked FIRST, and unconditionally: `_below_segments` reaches
        # `_medium_spec.wire_media`, which is where a buried deck over a
        # ground with no lower medium (PEC, reflection-coefficient) and a
        # crossing junction are refused BY NAME. Returning `None` early on
        # `not self._lower_medium()` would skip those and let a buried deck
        # be filled as though it were in air — a wrong number, not a refusal.
        below = self._below_segments(geom)
        if not below.any():
            return None
        if not self._lower_medium():  # pragma: no cover - wire_media raised
            raise AssertionError("buried deck without a lower medium")
        # A MIXED deck is served since D2. `_operating_medium` declines it
        # (two k are live, so there is no one operating point) and
        # `_assemble_Z` takes the three-class route instead.
        return _crossing_fill.buried_medium(
            self.ground_eps, self.omega, self.eps, self.k
        )

    @contextlib.contextmanager
    def _operating_medium(self, geom):
        """Run a solve in the LOWER MEDIUM, then restore.

        Yields the `Medium` (or `None` for a deck that is not fully buried,
        in which case nothing is touched and the shipped path is entered
        unchanged). The caller takes the fill's eta from it
        (`_medium_eta`) and passes it as an argument (momwire#995).

        What is still scoped here is `self.k` — the READOUT's wavenumber:
        the drive columns and the gap-current readout write the basis shapes
        at `self.k`, and a wholly-buried view carries no per-entry k, so the
        solve's k has to be k_m on both sides of the matrix. `self.eta` is
        NOT touched any more: every fill reads eta as an argument, and a fill
        at a complex k with no eta is refused (`_fill_eta`), so the stale
        pairing "k_m with air's eta" is an exception rather than a number.

        This is the momwire#980 step-A test seam (`s.k = k_m; s.eta = ...`)
        made a real route, resolved from the deck's own medium labels and
        guaranteed to be restored.
        """
        # A mixed deck has TWO live k, so there is no solver-level operating
        # point: each block is filled at its own k as an argument and the
        # drive is built per class. Entering here would put one medium's k on
        # the whole solve — D1's drive-column finding, one level up.
        if self._is_mixed(geom):
            yield None
            return
        medium = self._fill_medium(geom)
        if medium is None:
            yield None
            return
        # A family that serves the extended kernel in part on a buried deck
        # (SinusoidalGalerkinSolver since momwire#1626) fills a wholly buried
        # one reduced -- every pair is two buried segments -- and says so
        # once; this point-matched lane still refuses it (momwire#1636).
        partial = "buried+extended_kernel" in type(self).capabilities.partials
        if partial:
            self._advise_ek_above()
        _below_interface.refuse_out_of_scope(
            use_singular_enrichment=getattr(self, "use_singular_enrichment", False),
            extended_kernel=self.extended_kernel and not partial,
            n=int(geom["seg_l"].shape[0]),
            degree=1,
            dense_fits=True,
            chunked_serves=True,
            swept_mem_mb=getattr(self, "swept_mem_mb", None),
        )
        # k and eta ONLY. `self.eps` is deliberately not touched: it is the
        # FREE-SPACE permittivity that `_ground_refl.eps_tilde` folds the
        # soil against, so moving it would corrupt eps_tilde itself. The
        # medium reaches the fill entirely through these two — the closed
        # forms' prefactor is eta/(4*pi*k), and eta_m/k_m = 1/(omega*eps_m)
        # with eta_m*k_m = omega*mu, which is exactly the mixed potential's
        # 1/(j*omega*eps_m) on Phi and j*omega*mu on A. Same pair the step-A
        # seam set, for the same reason.
        # The below family's grid extent, and the cap / grazing refusals
        # that go with it — raised HERE, before an 80-second grid fill, with
        # the deck's own numbers, which is `serve_plan`'s whole contract.
        # Measured on the quadrature NODES the fill will query, not on
        # segment endpoints: the nodes are strictly interior, which is both
        # the honest domain and a smaller one.
        obs_b, _t_b, _u, _w = _below_interface.field_nodes(
            geom["seg_l"],
            geom["seg_r"],
            geom["seg_tangents"],
            geom["seg_h"],
            _below_interface.n_qp_buried_field(self.n_qp_sommerfeld),
        )
        plan = _below_interface.serve_plan(
            self.ground_z,
            geom["seg_l"],
            geom["seg_r"],
            np.empty(0, dtype=np.int64),  # fully buried: no above segments
            np.empty((0, 3)),
            obs_b,
            medium.k_p,
            medium.k_m,
            crossing=False,
            pair_extents=_bspline._pair_extents_below,
        )
        saved = (
            self.k,
            self._active_medium,
            self._active_r1_below,
            self.extended_kernel,
        )
        try:
            self.k = medium.k_m
            self._active_medium = medium
            self._active_r1_below = plan["r1_below"]
            if partial:
                self.extended_kernel = False
            yield medium
        finally:
            (
                self.k,
                self._active_medium,
                self._active_r1_below,
                self.extended_kernel,
            ) = saved

    def _is_mixed(self, geom):
        """Both media present — the D2 route rather than D1's."""
        if self.ground_z is None or not self._lower_medium():
            return False
        below = self._below_segments(geom)
        return bool(below.any() and not below.all())

    def _class_geom(self, geom, keep):
        """A segment-level view of `geom` restricted to one medium.

        Only the REMAINDER needs this: it models one medium and refuses the
        other's geometry outright. The image map keeps the whole deck, whose
        out-of-class columns the caller's quadrant mask discards.
        """
        idx = np.nonzero(keep)[0]
        out = dict(geom)
        for key in ("seg_l", "seg_r", "seg_centers", "seg_tangents", "seg_h"):
            out[key] = np.asarray(geom[key])[idx]
        out["n_segs"] = int(idx.size)
        return out

    def _stitch_basis_coefs(self, geom, below, k_p, k_m):
        """One `seg_view` whose coefficients follow each segment's medium.

        The CSR *topology* is geometry, not k — measured, and asserted here:
        `starts`, `jbasis` and `sigma` are identical between two views built
        at different k, and only `A`/`B`/`C`/`AC` move. So this is not a
        merge of two structures; it is ONE structure with per-segment
        coefficient selection.

        Licensed only by D2's scope: no basis's support spans both classes,
        so every entry for a segment comes from bases in that segment's own
        medium. A cross-class basis would make this WRONG rather than
        approximate — D3 must replace it, not extend it.
        """
        view_p = self._basis_coefs(geom, k_p)
        view_m = self._basis_coefs(geom, k_m)
        for key in ("starts", "jbasis", "sigma"):
            if not np.array_equal(view_p[key], view_m[key]):
                raise AssertionError(
                    f"seg_view['{key}'] depends on k; the D2 basis stitch "
                    "assumes the CSR topology is geometry alone"
                )
        starts = np.asarray(view_p["starts"], dtype=np.int64)
        nnz = np.asarray(view_p["A"]).shape[0]
        starts_pad = np.concatenate((starts, [nnz]))
        entry_below = np.zeros(nnz, dtype=bool)
        for seg in np.nonzero(below)[0]:
            entry_below[starts_pad[seg] : starts_pad[seg + 1]] = True
        out = dict(view_p)
        for key in ("A", "B", "C", "AC"):
            a = np.array(view_p[key], copy=True)
            a[entry_below] = np.asarray(view_m[key])[entry_below]
            out[key] = a
        # The k each entry was built at, carried alongside the coefficients so
        # that anything sampling this view (`SinusoidalBasisSampler`, and so
        # the whole crossing fill) writes the entry's shape in its own
        # medium's sin/cos rather than the above medium's.
        out["k_entry"] = np.where(entry_below, k_m, k_p)
        return out

    def _mixed_serve_plan(
        self, geom, below, medium, crossing=False, *, test_obs=None, row_group=1
    ):
        """`serve_plan` with a non-empty `a_idx` — every extent and every
        refusal for the three classes, raised before any grid is filled, on
        the quadrature NODES the fill will query.

        `test_obs` are the fill's OBSERVERS, `row_group` of them per segment in
        segment order: the Galerkin test quadrature (`ctx["obs_c"]`, `nq`), or
        the collocation points. `None` is the segment centres, one each. They
        join the extents because a transmitted grid is queried at them, not
        only at the field nodes (below)."""
        if not isinstance(crossing, (bool, np.bool_)):
            # The pre-#1221 signature took the Galerkin test context here; a
            # stale positional call would read that dict as a truthy flag.
            raise TypeError(f"crossing must be a bool, got {type(crossing).__name__}")
        seg_l = np.asarray(geom["seg_l"])
        seg_r = np.asarray(geom["seg_r"])
        tang = np.asarray(geom["seg_tangents"])
        h = np.asarray(geom["seg_h"])
        a_idx = np.nonzero(~below)[0]
        b_idx = np.nonzero(below)[0]
        # The order is decided HERE and carried on the plan (momwire#1004), not
        # recomputed in the fill: the plan sizes every grid extent on the
        # quadrature nodes the fill will query, so the two reading different
        # orders is how a fill comes to query outside the ladder it asked for.
        #
        # Only where a transmitted grid is actually built. A crossing deck's
        # cross pair is `_crossing_fill`'s designed direct evaluation, and
        # `_assemble_mixed_contribs` returns before it ever reads this order —
        # so on those decks the raised order buys nothing and pays for it by
        # widening the below/below extent the plan sizes on these same nodes.
        # D3's crossing fan sits at h/separation = 1.62 and DID move, which is
        # how the guard was found; `compute_Z_operator_buried` skips the rule
        # on the same condition, so the two trunks scope it alike.
        _sep = _h_max = None
        if not crossing:
            _sep, _h_max = _below_interface.cross_pair_separation(
                seg_l, seg_r, a_idx, b_idx
            )
        q = _below_interface.n_qp_buried_field(
            self.n_qp_sommerfeld, separation=_sep, seg_h=_h_max
        )
        obs_a = _below_interface.field_nodes(
            seg_l[a_idx], seg_r[a_idx], tang[a_idx], h[a_idx], q
        )[0]
        obs_b = _below_interface.field_nodes(
            seg_l[b_idx], seg_r[b_idx], tang[b_idx], h[b_idx], q
        )[0]
        # THE TEST OBSERVERS COUNT TOO, and this is where SG differs from
        # bspline: there both axes of a transmitted pair use the same buried
        # field rule, so the plan's extents and the fill's queries are the
        # same points. Here the test side is the GALERKIN quadrature at
        # `n_qp_test` (8), whose outermost node sits closer to a segment end
        # than the field rule's (6) — measured 0.150945 m against 0.151608 m
        # on a 21-segment radial, so a plan sized on the field nodes alone
        # builds a z' ladder the fill then queries outside of. The extents
        # are therefore the UNION of both rules' points on this class.
        nq = int(row_group)
        obs_c_all = np.asarray(
            geom["seg_centers"] if test_obs is None else test_obs, dtype=float
        )
        test_rows = (b_idx[:, None] * nq + np.arange(nq)[None, :]).ravel()
        obs_b = np.concatenate([obs_b, obs_c_all[test_rows]])
        obs_a = np.concatenate(
            [
                obs_a,
                obs_c_all[(a_idx[:, None] * nq + np.arange(nq)[None, :]).ravel()],
            ]
        )
        plan = _below_interface.serve_plan(
            self.ground_z,
            seg_l,
            seg_r,
            a_idx,
            obs_a,
            obs_b,
            medium.k_p,
            medium.k_m,
            crossing=crossing,
            pair_extents=_bspline._pair_extents_below,
            # momwire#2209 G1: a crossing deck's sub-floor below/below pairs
            # at the floor (`_below_interface.grazing_clamp_rule`); sg has no
            # raised orders to halve first. The fill's projections read it.
            clamp_grazing=bool(crossing) and _below_interface.GRAZING_CLAMP,
        )
        plan["q_buried_field"] = q
        self._grazing_clamped = bool(plan.get("grazing_clamped", False))
        return plan

    def _transmitted_tensor(
        self,
        geom,
        medium,
        plan,
        src_keep,
        obs_keep,
        obs_below,
        obs_c_all,
        obs_t_all,
        row_group=1,
        *,
        cos_shape,
    ):
        """The above x below pair class as a (3, M, N) field tensor.

        A field-form sandwich — the test side is the CALLER's (the Galerkin
        reduction applies `w_entry`; collocation reads the midpoint rows as
        they are), `shp_w` on the source side, the transmitted projected table
        between them — at `n_qp_buried_field`, which is at least 6 and NOT
        this solver's default 3.

        Testing-agnostic since momwire#1221: the observers are arguments
        (`obs_c_all` / `obs_t_all`, `row_group` per segment in segment order,
        M = N·row_group) rather than a Galerkin test context, and `cos_shape`
        names the third SOURCE shape, which has no default because it must be
        the one every other block of the same fill is written in — mixing
        spellings is a different operator, not a rounding (#606).

        **No near correction, deliberately.** That device replaces the far
        kernel's cheap quadrature on close pairs of the SAME closed form; the
        transmitted kernel is a grid interpolation with no closed form to
        correct against, and bspline's transmitted blocks take none either.
        What bounds a close cross pair is this order plus `serve_plan`'s
        theta-floor refusal, which is a cost law rather than a tolerance —
        and `test_close_cross_pairs_collapse` is the measurement that keeps
        that honest.

        Full-width in the source axis: out-of-class sources are ZERO, which
        is the pair mask. `_transmitted_block` is the same floats before the
        scatter, for a caller that places them itself.
        """
        small, obs_rows, idx = self._transmitted_block(
            geom,
            medium,
            plan,
            src_keep,
            obs_keep,
            obs_below,
            obs_c_all,
            obs_t_all,
            row_group,
            cos_shape=cos_shape,
        )
        # Full width in BOTH axes; every untouched entry stays zero, which is
        # the pair mask.
        n_segs = int(geom["n_segs"])
        out = np.zeros((3, np.asarray(obs_c_all).shape[0], n_segs), dtype=np.complex128)
        out[np.ix_(np.arange(3), obs_rows, idx)] = small
        return out

    def _transmitted_block(
        self,
        geom,
        medium,
        plan,
        src_keep,
        obs_keep,
        obs_below,
        obs_c_all,
        obs_t_all,
        row_group=1,
        *,
        cos_shape,
    ):
        """`_transmitted_tensor`'s pair class COMPACT: `(block, obs_rows,
        idx)`, `block` of shape (3, len(obs_rows), len(idx)) — observer rows
        `obs_rows` (in order) by in-class sources `idx` (in order), the
        entries the full-width tensor scatters and nothing else.

        The point-matched mixed fill (momwire#1224) reads it this way: it
        never holds an (N, N) of the class's zeros beside Z, only these
        n_obs × n_src entries, and places each observer band's rows itself.
        """
        if cos_shape not in ("cos", "cos-1"):
            raise ValueError(f"cos_shape must be 'cos' or 'cos-1', got {cos_shape!r}")
        # Read off the plan, never recomputed — see `_mixed_serve_plan`.
        q = plan["q_buried_field"]
        idx = np.nonzero(src_keep)[0]
        seg_l = np.asarray(geom["seg_l"])[idx]
        seg_r = np.asarray(geom["seg_r"])[idx]
        tang = np.asarray(geom["seg_tangents"])[idx]
        h = np.asarray(geom["seg_h"])[idx]
        nodes, t_src, u_phys, w_node = _below_interface.field_nodes(
            seg_l, seg_r, tang, h, q
        )
        k_src = medium.k_p if obs_below else medium.k_m
        zloc = u_phys - 0.5 * h[:, None]
        shp = np.stack(
            [
                np.ones_like(zloc, dtype=np.complex128),
                np.sin(k_src * zloc),
                (
                    np.cos(k_src * zloc)
                    if cos_shape == "cos"
                    else -2.0 * np.sin(0.5 * k_src * zloc) ** 2
                ),
            ]
        )
        shp_w = shp * w_node[None]
        grid = _sommerfeld_transmitted.get_grid_below_above(
            medium.eps_t,
            medium.k_p,
            plan["r_cross_max"],
            plan["zp_min"],
            plan["zp_max"],
            self.omega,
            mu=self.mu,
            r_min=plan["r_cross_min"],
            cancel_flag=self._cancel_flag,
            anchors=self._transmitted_anchors,
        )
        proj_fn = (
            _sommerfeld_transmitted.transmitted_field_proj_above_to_below
            if obs_below
            else _sommerfeld_transmitted.transmitted_field_proj_below_to_above
        )
        # OBSERVERS are restricted too: each direction's evaluator requires
        # its observers on one side of the plane and refuses the other by
        # name. Whole test segments, so the caller's `row_group = nq`
        # reduction still meets complete groups.
        nq = int(row_group)
        obs_c_all = np.asarray(obs_c_all)
        obs_t_all = np.asarray(obs_t_all)
        seg_keep = np.nonzero(obs_keep)[0]
        obs_rows = (seg_keep[:, None] * nq + np.arange(nq)[None, :]).ravel()
        obs_c = obs_c_all[obs_rows]
        obs_t = obs_t_all[obs_rows]
        proj = proj_fn(
            obs_c, obs_t, nodes, t_src, self.ground_z, medium.k_p, medium.k_m, grid
        )
        fq = proj.reshape(obs_c.shape[0], idx.size, q)
        small = np.einsum("snq,mnq->smn", shp_w, fq)
        return small, obs_rows, idx

    # ------------------------------------------------------------------
    # The ground-contact node charge over a FINITE ground (#282)
    # ------------------------------------------------------------------

    def _contact_nodes(self, geom):
        """Every wire end that LIES IN the ground plane, as
        `(segment, sign, node_point)` — sign = −1 when the plane is at the
        segment's end-1 (N⁻ side) and +1 at its end-2, so the node sits at
        local arc `sign·h/2`. Empty unless there is a ground.
        """
        if self.ground_z is None:
            return []
        gm, gp = geom["ground_minus"], geom["ground_plus"]
        seg_c, seg_t, seg_h = (
            geom["seg_centers"],
            geom["seg_tangents"],
            geom["seg_h"],
        )
        out = []
        for mask, sgn in ((gm, -1.0), (gp, +1.0)):
            for i in np.flatnonzero(mask):
                out.append((int(i), sgn, seg_c[i] + sgn * 0.5 * seg_h[i] * seg_t[i]))
        return out

    def _contact_node_values(self, geom, k, seg_view, i, sgn):
        """`(bases, values)`: what every basis with support on segment `i`
        is worth AT the contact node — the current each one delivers into
        the plane, and so the charge each one would leave there.

        Away from a junction only the segment's own basis is nonzero here
        (a neighbour's extension vanishes at the node it does not touch),
        but the whole CSR block is evaluated so a multi-wire junction
        standing on the plane is covered without a special case.
        """
        blk = slice(seg_view["starts"][i], seg_view["starts"][i + 1])
        sig = seg_view["sigma"][blk]
        s = sgn * 0.5 * geom["seg_h"][i]
        # Well-scaled spelling (#606): σA + B·sin kξ + σC·cos kξ rewritten as
        # σ·AC + B·sin kξ + σC·(cos kξ − 1), with cos kξ − 1 = −2sin²(kξ/2) so
        # neither the coefficient sum nor the trig term is a subtraction of
        # two quantities about to agree.
        half = np.sin(0.5 * k * s)
        val = (
            sig * seg_view["AC"][blk]
            + seg_view["B"][blk] * np.sin(k * s)
            - sig * seg_view["C"][blk] * 2.0 * half * half
        )
        return seg_view["jbasis"][blk], val

    def _contact_charge_fresnel(self, d, r2, obs_c, obs_t, eps_t):
        """The reflection-coefficient ground's specular geometry at a contact
        node, shared by the reduced and extended charge kernels.

        The node IS its own mirror image, so the specular ray is simply
        (node → observer): cos θ is the observer's height over the plane
        divided by that distance, and p̂ — the horizontal unit vector the
        Fresnel dyad resolves the horizontal polarization on — is
        perpendicular to the ray's horizontal projection. Returns
        `(ρ_v, ρ_h, t·p̂, p̂_x, p̂_y, p̂·d)`; the last is the reduced kernel's
        own E·p̂ up to its prefactor (its E is parallel to `d`), while the
        extended kernel resolves E·p̂ from p̂_x/p̂_y itself because its E is
        not.
        """
        dz = obs_c[..., 2] - self.ground_z
        rmag = np.sqrt(np.maximum(r2, _CONTACT_TINY))
        rho_v, rho_h = _ground_refl.fresnel_rho(eps_t, dz / rmag)
        hyp = np.hypot(d[..., 0], d[..., 1])
        safe = hyp > _CONTACT_TINY
        inv_hyp = np.where(safe, 1.0 / np.where(safe, hyp, 1.0), 1.0)
        px = np.where(safe, -d[..., 1] * inv_hyp, 1.0)
        py = np.where(safe, d[..., 0] * inv_hyp, 0.0)
        t_p = obs_t[..., 0] * px + obs_t[..., 1] * py
        p_d = px * d[..., 0] + py * d[..., 1]
        return rho_v, rho_h, t_p, px, py, p_d

    def _contact_charge_kernel(self, geom, k, node, obs_c, obs_t, a_obs, eta=None):
        """Per-observer field of the SPURIOUS charge a unit contact current
        leaves at `node`, tangentially projected — the #282 correction's
        whole content, on the REDUCED kernel's end-charge bracket. When the
        fill extended that end, `_contact_charge_ek_delta` (#292) adds the
        difference to EKSCX's bracket on top of what this returns.

        Over a PEC plane a wire end in the plane is charge-free: the end
        charge the wire's own field carries (+I/jω, the boundary term every
        one of Eqs 76-79 puts at a segment end) is cancelled exactly by the
        image's end charge at the SAME point, because the image current
        equals the wire current there. Over a finite ground the image is
        scaled by ρ, so the cancellation leaves (1−ρ)·I/jω sitting ON the
        plane — a point charge whose potential at the nearest collocation
        point grows like 1/Δ. That is #282: |Z| walks away under mesh
        refinement instead of settling, in proportion to |1−ρ|, on both
        sinusoidal solvers and in nec2c itself.

        The charge is not physics; it is double-counting. ρ < 1 is already
        the model's statement that the earth takes the current the plane
        does not reflect — piling that same current up as a point charge on
        the wire end charges the earth twice. The mixed-potential solvers
        never had it: `BSplineSolver` builds its charge term from the basis
        DERIVATIVE over the support, so a ground-contact basis simply has
        no end charge, which is why it converges here and is the reference
        this correction restores agreement with.

        So subtract the residual charge's field. For a unit terminating
        current the deposited charge is I/(jω), and with the kernel's own
        thin-wire regularization r₀ = √(|d|² + a²) its field is

            E = −jη/(4πk) · (1 + jkr₀)·e^{−jkr₀}/r₀³ · d,   d = r_obs − node

        which is exactly the (1+jkr₀)(z−z')G₀/r₀² boundary term the closed
        forms carry, in the same normalization — the cancellation is
        algebraic, not a fit. The image's copy of it sits at the SAME point
        (the node is its own mirror image) and is weighted by the ground:
        the scalar C₂ under Sommerfeld, the Fresnel dyad under the
        reflection-coefficient ground. What is returned is the residual,
        real minus image-weighted, which is identically zero in the PEC
        limit (ρ_v → 1, ρ_v + ρ_h → 0) and so leaves elevated and PEC
        geometries untouched.
        """
        d = obs_c - node
        r2 = np.einsum("...d,...d->...", d, d)
        a2 = np.asarray(a_obs, dtype=float)
        a2 = a2.reshape(a2.shape[:1]) if a2.ndim == 2 else a2
        r0 = np.sqrt(r2 + a2 * a2)
        # The bracket is NAMED before the product (momwire#1718 S7): `scalar *
        # <fresh temporary>` is computed in place in the temporary, as
        # `temporary * scalar`, where numpy elides temporaries (256 KiB and
        # up) and as written where it cannot (CI's interpreter), and the
        # complex product is not symmetric in its operands. The Galerkin
        # caller's observers (N times the graded rule's nodes) reach that
        # size on ordinary decks.
        c1 = 1.0 + 1j * k * r0
        pref = (
            -1j
            * self._fill_eta(k, eta)
            / (4.0 * np.pi * k)
            * c1
            * np.exp(-1j * k * r0)
            / (r0 * r0 * r0)
        )
        t_d = np.einsum("...d,...d->...", obs_t, d)
        eps_t = _ground_refl.eps_tilde(self.ground_eps, self.omega, self.eps)
        if self.ground_model == "sommerfeld":
            # The image term the C₂ scalar multiplies is the whole of the
            # Sommerfeld model's point-charge behaviour at the contact; the
            # interpolated remainder is a smooth correction on the REAL
            # source's ground response, with no 1/R there and so no share
            # of the charge being cancelled.
            return pref * (1.0 - (eps_t - 1.0) / (eps_t + 1.0)) * t_d
        # Reflection-coefficient ground: the same dyad the image tensor
        # applies, evaluated on the specular ray from the node — which IS
        # its own image, so the ray is (node → observer) and cos θ = the
        # observer's height over the plane divided by that distance.
        # t·D·E = ρ_v(t·E) − (ρ_v + ρ_h)(t·p̂)(E·p̂) with E ∝ d.
        rho_v, rho_h, t_p, _px, _py, p_d = self._contact_charge_fresnel(
            d, r2, obs_c, obs_t, eps_t
        )
        return pref * ((1.0 - rho_v) * t_d + (rho_v + rho_h) * t_p * p_d)

    def _contact_charge_end_gradient(
        self, geom, k, i, sgn, obs_c, obs_t, a_obs, eta=None
    ):
        """∇G_ext at the contact end of segment `i`, in the two components
        the fill resolves fields on: `(E_z, E_ρ/ρ_eval, t_src, rho_vec)`.

        This is the extended kernel's answer to the same question
        `_contact_charge_kernel`'s prefactor answers for the reduced one —
        what field does the charge sitting at this end produce, per unit
        terminating current — and it is read straight off `_ek_end_gxx`
        rather than re-derived, because the point of #292 is that the
        subtraction must be the SAME bracket the fill carries.

        NEC's GXX returns exactly the gradient of Eq 89's circumferentially
        averaged kernel: `G1P = ∂G_ext/∂z` and `G3 = ∂G_ext/∂ρ` — the
        ρ-derivative needing both the explicit ρ² inside T1 and the chain
        rule through R, which is precisely why GXX's IRA == 0 arm carries
        `(G3 + GZP_T)·RH` and not `G3·RH`, and the identity being gated by
        `test_292_gxx_returns_the_gradient_of_the_extended_kernel`. EKSCX spends
        them exactly there: an end's share of `Ez_const` is −CON·G1P and of
        `Erho_const` is +CON·G3, per unit current terminating at that end,
        with the sin and cos shapes carrying the same pair scaled by their
        own end value. So

            E_end = CON·∇G_ext = −CON·G1P·t̂_src + CON·G3·ρ̂

        with ρ̂ = rho_vec/ρ_eval — NEC's regularized ρ̂, the same one
        `_field_components_bcast`'s `rho_proj_factor` divides by, so the
        projection matches the fill's term for term. In the a → 0 limit
        G1P → G1P_red and G3 → G3_red·ρ and the pair collapses onto
        `_contact_charge_kernel`'s isotropic (1+jkr₀)e^{−jkr₀}d/r₀³.

        The O(a²/R²) difference between the two is ~10 % of the charge at
        the meshes #292 measured, and — being a difference of the SUBTRACTED
        term rather than of the fill — it does not shrink under refinement:
        it is the whole of the EK-on residue #282 left behind. On the G16c
        deck the EK-on ladder ran spread 1.56 over NS = 11 → 41 against
        EK-off's 0.13, and lands at 0.127 with this bracket in.

        NOT gated here: the caller has already established that this end is
        EK-eligible. `(rh, b)` ordering and the IRA arm are per pair exactly
        as in `_extended_kernel_fields` (#258) — the observation point can
        sit inside the source conductor here as anywhere else.
        """
        src_c = geom["seg_centers"][i]
        src_t = geom["seg_tangents"][i]
        src_hh = 0.5 * float(geom["seg_h"][i])
        src_a = (
            self._uniform_radius
            if self._uniform_radius is not None
            else float(self._seg_radius(geom)[i])
        )
        rvec = obs_c - src_c
        z_eval = rvec @ src_t
        rho_vec = rvec - z_eval[..., None] * src_t
        rho_axis = norm3(rho_vec)
        a = np.asarray(a_obs, dtype=float)
        a = a.reshape(a.shape[:1]) if a.ndim == 2 else a
        rho_eval = np.sqrt(rho_axis * rho_axis + a * a)
        # NEC's Z2 = SH − Z at end 2, Z1 = −(SH + Z) at end 1; `sgn` is +1
        # for a `ground_plus` contact (end 2) and −1 for `ground_minus`.
        zz = (src_hh - z_eval) if sgn > 0 else -(src_hh + z_eval)
        swap = rho_eval < src_a
        any_swap = bool(np.any(swap))
        rh = np.where(swap, src_a, rho_eval) if any_swap else rho_eval
        b = (
            np.where(swap, rho_eval, src_a)
            if any_swap
            else np.full_like(rho_eval, src_a)
        )
        _g1, g1p, _g2, _g2p, g3, _gzp = self._ek_end_gxx(
            k, zz, rh, b, swap if any_swap else False
        )
        con = 1j * self._fill_eta(k, eta) / (4.0 * np.pi * k)
        return -con * g1p, con * g3 / rho_eval, src_t, rho_vec

    def _contact_charge_ek_delta(
        self, geom, k, i, sgn, node, obs_c, obs_t, a_obs, use_real, use_image, eta=None
    ):
        """How much `_contact_charge_kernel`'s residual changes when the
        fill's end-charge bracket is EKSCX's rather than the reduced
        kernel's — the whole of momwire#292, added on top of #282 rather
        than replacing it so that an EK-off fill runs not one extra
        floating-point operation.

        Where the reduced kernel's terminating charge is a POINT on the
        axis, radiating isotropically so that `t·E ∝ t·d` and `p̂·E ∝ p̂·d`,
        the extended kernel's is the same charge smeared over the source
        tube's circumference. Its field is anisotropic — axial and radial
        parts carrying different O(a²) corrections
        (`_contact_charge_end_gradient`) — so both projections have to be
        resolved from the decomposition instead of from `d`:

            t·E = E_z·(t_obs·t̂_src) + (E_ρ/ρ_eval)·(rho_vec·t_obs)
            p̂·E = E_z·(p̂·t̂_src)    + (E_ρ/ρ_eval)·(rho_vec·p̂)

        The residual #282 subtracts is `E_real − W[E_image]` with W the
        ground's weighting (the scalar C₂ under Sommerfeld, the Fresnel
        dyad under the reflection-coefficient ground), and both sides of it
        are linear in the bracket. So the amendment is

            Δ = use_real·(t·δE) − use_image·W[δE],   δE = E_ext − E_red

        with `use_real` / `use_image` the per-observer masks saying where
        the fill actually carried the extended bracket on that side. They
        are separate because they CAN differ: `SinusoidalGalerkinSolver`
        scores eligibility per pair against the mirrored sources
        (`_ek_axis_labels(mirror=True)`), so a slanted wire standing on the
        plane is coaxial with itself but not with its image. On the
        point-matched solver they never differ — NEC threads one IND1/IND2
        pair through both passes of its KSYMP image loop, and a contact is
        EK-gated at all only when the segment is PERPENDICULAR to the
        plane, whose mirror is its own axis with t̂ → −t̂; that flips the
        sign of both `zz` and `t̂_src` and so leaves the end-charge VECTOR,
        rho_vec included, exactly equal to the real one.

        Identically zero in the PEC limit, like the term it amends: both
        `use_*` branches then carry the same δE and W is the identity.
        """
        ez, erho_hat, src_t, rho_vec = self._contact_charge_end_gradient(
            geom, k, i, sgn, obs_c, obs_t, a_obs, eta=eta
        )
        d = obs_c - node
        r2 = np.einsum("...d,...d->...", d, d)
        a2 = np.asarray(a_obs, dtype=float)
        a2 = a2.reshape(a2.shape[:1]) if a2.ndim == 2 else a2
        r0 = np.sqrt(r2 + a2 * a2)
        # The bracket is NAMED before the product (momwire#1718 S7): `scalar *
        # <fresh temporary>` is computed in place in the temporary, as
        # `temporary * scalar`, where numpy elides temporaries (256 KiB and
        # up) and as written where it cannot (CI's interpreter), and the
        # complex product is not symmetric in its operands. The Galerkin
        # caller's observers (N times the graded rule's nodes) reach that
        # size on ordinary decks.
        c1 = 1.0 + 1j * k * r0
        pref = (
            -1j
            * self._fill_eta(k, eta)
            / (4.0 * np.pi * k)
            * c1
            * np.exp(-1j * k * r0)
            / (r0 * r0 * r0)
        )
        rho_t = np.einsum("...d,...d->...", rho_vec, obs_t)
        t_d = np.einsum("...d,...d->...", obs_t, d)
        dt = ez * (obs_t @ src_t) + erho_hat * rho_t - pref * t_d
        zero = np.zeros((), dtype=np.complex128)
        eps_t = _ground_refl.eps_tilde(self.ground_eps, self.omega, self.eps)
        if self.ground_model == "sommerfeld":
            # As in the reduced kernel: C₂ carries the whole of the
            # Sommerfeld image's point-charge behaviour at the contact and
            # the interpolated remainder takes no share of it.
            c2 = (eps_t - 1.0) / (eps_t + 1.0)
            # Named for the same reason as `pref` above (momwire#1718 S7).
            img = np.where(use_image, dt, zero)
            return np.where(use_real, dt, zero) - c2 * img
        rho_v, rho_h, t_p, px, py, p_d = self._contact_charge_fresnel(
            d, r2, obs_c, obs_t, eps_t
        )
        dp = (
            ez * (src_t[0] * px + src_t[1] * py)
            + erho_hat * (rho_vec[..., 0] * px + rho_vec[..., 1] * py)
            - pref * p_d
        )
        img = rho_v * dt - (rho_v + rho_h) * t_p * dp
        return np.where(use_real, dt, zero) - np.where(use_image, img, zero)

    def _contact_ek_masks(self, geom, i, sgn, obs_seg):
        """`(use_real, use_image)` for `_contact_charge_ek_delta` at the
        contact end `(i, sgn)`, or None when this end kept the REDUCED
        bracket and #282's correction already matches the fill.

        The point-matched fill decides per source-segment END, with NEC's
        IND codes (`_ek_gating`): code 2 routes the end to the reduced GX,
        codes 0 and 1 to GXX. A ground contact earns code 0 only when the
        segment is perpendicular to the plane, so a SLANTED contact keeps
        the reduced bracket even with EK on. The decision does not depend
        on the observer, and it is the same on the image pass, hence the
        two scalar `True`s. `SinusoidalGalerkinSolver` overrides this: its
        extended kernel is #246's per-PAIR rule, not NEC's per-end one, so
        its masks are per observer and its two sides can disagree.
        """
        if not self.extended_kernel:
            return None
        ind1, ind2 = self._ek_gating(geom)
        if int((ind2 if sgn > 0 else ind1)[i]) == 2:
            return None
        return True, True

    def _contact_charge_correction(self, G, geom, k, seg_view, eta=None, obs_rows=None):
        """Subtract the #282 residual contact charge from a collocated fill,
        in place. No-op without a finite ground or without a contact, so
        PEC and elevated geometries keep their base arithmetic exactly.

        Each contact end takes the bracket its own fill carried: the
        reduced kernel's always, plus #292's `_contact_charge_ek_delta`
        wherever the extended kernel reached that end. With EK off the
        second term is never built and not one floating-point operation
        here changes.
        """
        if self.ground_eps is None:
            return G
        if self._nec4_live(geom):
            # momwire#1644: the NEC-4 kernel carries no segment-end charge,
            # so there is no residual contact charge to take out.
            return G
        nodes = self._contact_nodes(geom)
        if not nodes:
            return G
        obs_c, obs_t = geom["seg_centers"], geom["seg_tangents"]
        a_obs = self._seg_radius(geom)
        obs_seg = np.arange(geom["n_segs"], dtype=np.int64)
        if obs_rows is not None:
            # The row-compact fill (momwire#1912): its rows' observers only.
            # Each row's correction is its own observer's, so this is the
            # dense correction's arithmetic on those rows.
            obs_seg = np.asarray(obs_rows, dtype=np.int64)
            obs_c = np.asarray(obs_c)[obs_seg]
            obs_t = np.asarray(obs_t)[obs_seg]
            a_obs = np.asarray(a_obs)[obs_seg]
        for i, sgn, node in nodes:
            R = self._contact_charge_kernel(geom, k, node, obs_c, obs_t, a_obs, eta=eta)
            masks = self._contact_ek_masks(geom, i, sgn, obs_seg)
            if masks is not None:
                R = R + self._contact_charge_ek_delta(
                    geom, k, i, sgn, node, obs_c, obs_t, a_obs, *masks, eta=eta
                )
            jb, val = self._contact_node_values(geom, k, seg_view, i, sgn)
            G[:, jb] -= sgn * R[:, None] * val[None, :]
        return G

    def _sommerfeld_ground(self):
        """True when the fill carries NEC's exact-image + interpolated
        remainder decomposition rather than a PEC or Fresnel image.

        Since momwire#429 unit 2 this predicate has exactly ONE reader:
        `_fill_row_bytes`, which is residency arithmetic rather than
        physics and counts blocks with it. The factory that used to be the
        other reader now asks `_ground_spec.ground_config`, whose
        `ground_model == "sommerfeld"` is this test with the two leading
        conjuncts already established by the branches above it — the same
        answer, spelled once for both trunks. The fill itself branches on
        the ground object and reads no strings.
        """
        return (
            self.ground_z is not None
            and self.ground_eps is not None
            and self.ground_model == "sommerfeld"
        )

    def _fill_row_bytes(self, N):
        """Bytes one observer row of `_assemble_Z`'s band costs, in
        complex128 rows of N sources.

        The band's high-water is whichever of its two phases is taller:

          * the FILL — one row per shape of every block the ground model
            switches on: free space always (3), the image under any ground
            (3 more), the Sommerfeld remainder on top of that (3 more).
            They coexist because the image is folded into the free-space
            band and the remainder into the image band, so 3·blocks;
          * the REDUCTION — the surviving free-space band (3) plus TWO.
            Until momwire#1290 those two were a Φ-sized product and scipy's
            Φ-sized transposed copy of its dense operand (measured at
            N = 1200, single band: 6x Z peak free space, Z + 3 + 2
            exactly). `_reduce_phi_band` now reduces by observer tiles,
            whose buffers are O(N · `_REDUCE_TILE`), not rows, so the two
            are slack. They are kept so the band heights — and with them
            every measured memory envelope — stay what they were.

        Nothing else in the loop exceeds O(N), so dividing `swept_mem_mb`
        by this bounds the whole fill transient. It is a bound on the
        BANDS, not a guarantee about the fill: marshalling overhead runs
        it ~1.7x over at small band heights, the same overshoot #338
        tracks on the bspline side."""
        blocks = 1 + (self.ground_z is not None) + self._sommerfeld_ground()
        return max(3 * blocks, 3 + 2) * N * 16

    # The near-interface levers (momwire#1980): every one explicitly off
    # here, since this family honours none (`_features.Feature.solvers`).
    @_near_interface.under_levers
    def _assemble_Z(self, geom, k, eta=None, obs_rows=None):
        """`_assemble_Z_filled` on the fill report's clock (momwire#2016)."""
        with _fill_report.fill_clock(self):
            if obs_rows is None:
                return self._assemble_Z_filled(geom, k, eta)
            return self._assemble_Z_filled(geom, k, eta, obs_rows=obs_rows)

    def _assemble_Z_filled(self, geom, k, eta=None, obs_rows=None):
        """Point-matched Z, filled in observer-row chunks (momwire#332).

        `obs_rows` (momwire#1912, the sector route): a sorted index array of
        observer segments. The fill is then ROW-COMPACT — `(len(obs_rows),
        N)`, row r holding observer `obs_rows[r]` against every source — and
        walks only those rows' runs, cut by the same budget. Each output row
        depends on its own observer row of Φ only (below), so a compact row
        is the dense row's arithmetic. None is the square fill, unchanged.

        The row band is the natural chunk: every Φ block below is
        rectangular in the observer count already (the mixed-radius
        dispatch has cut the kernels on that axis since #147), and the
        reduction into Z is a matmul on the SOURCE axis, so one output row
        of Z depends on exactly one input row of Φ. Row banding therefore
        leaves each output element's reduction order untouched — this is a
        residency change, not a reassociation, and the answer is bit-equal
        to the whole-tensor build (`test_sinusoidal_banded_assembly_is_
        bit_equal`).

        What that retires, measured at N = 1200 above Z: 110 MB free space
        (the Φ triple plus the matmul temporaries), 176 MB under a ground
        (the image triple on top of that), 242 MB under sommerfeld (the
        remainder triple and the C2-scaled differences on top of THAT) —
        5x, 8x and 11x Z. Peak is now Z plus one band, bounded by
        `swept_mem_mb`.
        """
        import scipy.sparse

        # The operating point is (k, eta), both arguments (momwire#995).
        eta = self._fill_eta(k, eta)
        if self._nec2_far_approx and (
            self._is_mixed(geom) or self._active_medium is not None
        ):
            raise ValueError(_nec2_far_approx.BELOW_INTERFACE_REFUSAL)
        if self._is_mixed(geom):
            # Two media, three pair classes (momwire#1222) — the SG D2 shape
            # at one observer per segment.
            return self._assemble_Z_mixed(geom, eta, obs_rows=obs_rows)
        seg_view = self._basis_coefs(geom, k)
        N = geom["n_segs"]
        # Build (N, N) coefficient matrices M_{A,B,C}[n, j] = effective
        # coefficient that basis j contributes at source segment n. With
        #   A_eff = σ * A, B_eff = B, C_eff = σ * C
        # (see docs/sinusoidal_basis_design.md), the per-basis loop reduces
        # to three N×N matmuls G = Phi_c @ M_A + Phi_s @ M_B + Phi_co @ M_C.
        #
        # seg_view is already CSR-by-segment, so the row coordinate n_idx
        # is just np.repeat(arange(N), counts) and σA / σC are element-wise
        # numpy products. No Python scatter loop here — the per-basis fill
        # already happened directly into seg_view inside _basis_coefs.
        #
        # Each basis has only ~3 entries (self + N⁻ + N⁺ neighbour), so M
        # is very sparse (~3N nonzeros). Two regimes:
        #   N < _DENSE_ASSEMBLY_THRESHOLD: dense matmul wins because the
        #     scipy.sparse constructor overhead dominates the BLAS call.
        #   N ≥ threshold: sparse matmul wins because BLAS zgemm pays the
        #     full O(N³) cost on a mostly-zero matrix, while CSC matmul
        #     pays O(N · 3N) = O(N²).
        # Crossover measured ≈ N=60 on Kaby Lake R / OpenBLAS-pthreads.
        starts = seg_view["starts"]
        n_idx_arr = np.repeat(np.arange(N, dtype=np.int64), starts[1:] - starts[:-1])
        j_idx_arr = seg_view["jbasis"]
        sigma_arr = seg_view["sigma"]
        # Which shape set this fill is written in (#606). The switch is one
        # decision made here and carried to every block — direct, image and
        # remainder — because the image tensor is SUBTRACTED from the direct
        # one and the remainder is added to it: mixing spellings between them
        # would not be a loss of accuracy but a different operator.
        #
        #   literal :  Φ_c @ σA  + Φ_s @ B + Φ_co @ σC
        #   scaled  :  Φ_c @ σAC + Φ_s @ B + Φ_d  @ σC ,  Φ_d = Φ(cos kξ − 1)
        #
        # identical in exact arithmetic (AC = A + C, Φ_d = Φ_co − Φ_c), and
        # the second is the one whose terms are not larger than its answer.
        # `Φ_d` has to come from its own closed form, not from the difference
        # of two computed tensors — that subtraction reintroduces the same
        # ε·‖Φ_c‖ the reformulation exists to remove, and `Φ_d @ σC` is 84 %
        # of the fill at kΔ = 2.1e-4, not a correction term.
        #
        # The EXTENDED kernel is included since momwire#614: EKSCX's folded
        # tables are the same G-quantities rearranged, so the per-end IND
        # contract serves `cos-1` too and the switch is purely about kΔ.
        # (#606 shipped with an EK carve-out and a warning; both went away
        # with the limit they described.)
        #
        # |k|Δ, not k·Δ (momwire#1222): a wholly-buried fill runs at the
        # complex k_m, where `float(k·Δ)` discards Im or raises. At a real,
        # positive k the two are the same floats.
        kd_min = float(np.min(np.abs(k) * np.asarray(geom["seg_h"], dtype=np.float64)))
        cos_shape = "cos-1" if kd_min < _WELL_SCALED_KD else "cos"
        if self._nec4_live(geom):
            # momwire#1644: the NEC-4 kernel's forms have no folded spelling
            # here; the literal shapes cost ~eps*8/(k Delta)^2 relative below
            # the threshold (6e-10 at it), and are what it serves.
            cos_shape = "cos"
        A_eff = sigma_arr * (seg_view["A"] if cos_shape == "cos" else seg_view["AC"])
        B_eff = seg_view["B"]
        C_eff = sigma_arr * seg_view["C"]
        if N < _DENSE_ASSEMBLY_THRESHOLD:
            M_A = np.zeros((N, N), dtype=np.complex128)
            M_B = np.zeros((N, N), dtype=np.complex128)
            M_C = np.zeros((N, N), dtype=np.complex128)
            M_A[n_idx_arr, j_idx_arr] = A_eff
            M_B[n_idx_arr, j_idx_arr] = B_eff
            M_C[n_idx_arr, j_idx_arr] = C_eff
        else:
            M_A = scipy.sparse.csc_matrix((A_eff, (n_idx_arr, j_idx_arr)), shape=(N, N))
            M_B = scipy.sparse.csc_matrix((B_eff, (n_idx_arr, j_idx_arr)), shape=(N, N))
            M_C = scipy.sparse.csc_matrix((C_eff, (n_idx_arr, j_idx_arr)), shape=(N, N))

        # The ground, as ONE object (momwire#397 unit 2): which per-pair
        # weight, which image coefficient, which composition. `None` is
        # free space, and the band branch below is then structurally
        # absent rather than skipped. Nothing here reads `ground_z`,
        # `ground_eps` or `ground_model` anymore — the strings are the
        # factory's, and what this fill branches on is `mode`.
        #
        # Everything per-fill and observer-independent is paid at
        # construction or on the `remainder()` call: ε̃ and C2 (per
        # frequency, not per chunk — swept loops update self.omega
        # alongside k), the grid-sizing endpoint scan (band-invariant, and
        # at ~46 bands x O(N^2) the dominant cost of the banded fill before
        # momwire#367), and the remainder's whole SOURCE side — quadrature
        # nodes, their tangents, the k-weighted shapes, the grid handle —
        # which the bands replay instead of rebuilding (momwire#357 item
        # 1). O(N), and it dies with `fg` at the end of this fill.
        #
        # A wholly-buried solve (momwire#1222) hands in k_m / eta_m and the
        # medium `_operating_medium` resolved: the ground is then the buried
        # row — image at k_m weighted A_m, the below-family remainder — and
        # the band loop below composes it exactly as it composes Sommerfeld's.
        fg = _field_ground.field_ground_for(
            self,
            geom,
            k,
            self.omega,
            medium=self._active_medium,
            r1_below=self._active_r1_below,
            eta=eta,
        )
        somm_rem = None if fg is None else fg.remainder(cos_shape=cos_shape)

        # Below the dense-M threshold the whole fill is one chunk, budget or
        # no budget. Two reasons, and the first alone would settle it:
        #   * there is nothing to save — at N < 60 the entire whole-tensor
        #     residency is under 700 KB, so no reachable `swept_mem_mb` is
        #     violated by taking it in one bite;
        #   * the reduction there is a DENSE zgemm, and BLAS picks its
        #     k-blocking off the operand shape, so the same row's dot
        #     product reassociates when the row count changes. Measured on
        #     OpenBLAS at N=25: chunked-vs-whole deltas of 8.6e-15 relative
        #     at chunk=1 and 1.7e-17 at chunk=24, i.e. real reassociation,
        #     not a slicing bug. The sparse-M regime has no such freedom —
        #     each output element sums that column's ~3 nonzeros in CSC
        #     order — and is bit-equal at every chunk size.
        chunk = (
            N
            if N < _DENSE_ASSEMBLY_THRESHOLD
            else _schedule.mb_rows(self.swept_mem_mb, self._fill_row_bytes(N))
        )

        if obs_rows is not None:
            obs_rows = np.asarray(obs_rows, dtype=np.int64)
        # momwire#1911: `pair_reuse`, or None for the fill below as it was.
        # Its plans cover the rows this fill fills and no others (the sector
        # route's are a 1/N subset), numbered as the row-compact G is.
        reuse = self._sin_pair_reuse_route(geom, k, cos_shape, fg, eta, obs_rows)
        # momwire#2069: the band's kernel and reduction in one pass, or None.
        fused = (
            None
            if reuse is not None
            else self._fused_fill_rows(geom, k, eta, cos_shape, fg, (M_A, M_B, M_C))
        )

        if obs_rows is None:
            spans = [(0, N)]
            G = np.zeros((N, N), dtype=np.complex128)
        else:
            spans = _schedule.runs(obs_rows)
            G = np.zeros((obs_rows.size, N), dtype=np.complex128)
        at = 0  # where the next chunk's rows land in a row-compact G
        seg_c = geom["seg_centers"]
        seg_t = geom["seg_tangents"]
        # One checkpoint per observer chunk of the fill, called by the walk
        # at the top of each chunk (momwire#1337 phase 2).
        for i0, i1 in _schedule.chunks(spans, chunk, self._checkpoint):
            rows = (i0, i1)
            # The band in the reuse plans' (and a row-compact G's) numbering.
            local = rows if obs_rows is None else (at, at + (i1 - i0))
            if reuse is not None and reuse.reduce_into(
                local,
                (M_A, M_B, M_C),
                G[local[0] : local[1]],
                fg is not None,
            ):
                # momwire#1916: the classes gathered inside the reduction,
                # the bits of the band below, no per-pair Φ materialised.
                if obs_rows is not None:
                    at += i1 - i0
                continue
            if fused is not None:
                # The band below, fused: no Φ band (momwire#2069).
                fused(i0, i1, G[local[0] : local[1]])
                if obs_rows is not None:
                    at += i1 - i0
                continue
            if reuse is None:
                Phi_c, Phi_s, Phi_co = self._field_tensor(
                    geom, k, obs_rows=rows, cos_shape=cos_shape, eta=eta
                )
            else:
                Phi_c, Phi_s, Phi_co = reuse("direct", local)
            if fg is not None:
                # Image ground: subtract the sub-assembly built from the
                # image field tensor. The image source's mirrored geometry +
                # flipped z-tangent already encode both the anti-parallel
                # horizontal image current and the parallel vertical image
                # current; the combined image-current + image-charge sign
                # flip reduces to a single minus sign on the image-Z block
                # (same as BSpline). Which per-pair weight rides on that
                # image — none for PEC, the Fresnel dyad under `ground_eps`
                # (NEC IPERF=0) — is `fg.image_field`'s decision, not this
                # loop's; the subtraction sign is unchanged either way
                # because the weighted tensor reduces to the PEC one in the
                # ε̃ → ∞ limit.
                if reuse is not None:
                    # The PEC image, or a finite ground's whole reflected
                    # term, composed per class as below (momwire#1970).
                    Phi_i = reuse(reuse.ground_block, local)
                elif fg.mode == "compose":
                    # `coef·img − remainder` has to be associated BEFORE the
                    # single minus below, because `free − (c2·img − S)` is
                    # not `(free − c2·img) + S` in float64. That is the
                    # whole of what "compose" declares, and it is the ONE
                    # ground fact this schedule needs (sommerfeld today).
                    #
                    # NEC's decomposition (theory manual eqs 136-147):
                    # exact image scaled by the constant C2, which absorbs
                    # all the singular behavior — a plain scalar on the
                    # projected PEC-image tensor, so the C++ kernel keeps
                    # serving it — plus the smooth interpolated remainder,
                    # which ADDS (see the remainder method's docstring for
                    # the sign pinning). eps->inf: C2 -> 1, S -> 0, PEC
                    # image exactly; eps -> 1: both vanish, free space.
                    #
                    # The remainder's replay half already takes observer
                    # centres/tangents, so the band is a plain argument
                    # there; it is the only block that has to be told which
                    # rows it is on rather than shown them. Its
                    # observer-independent half was prepared once above
                    # (#357 item 1).
                    Phi_i = list(fg.image_field(obs_rows=rows, cos_shape=cos_shape))
                    S = somm_rem.replay(
                        obs_centers=seg_c[i0:i1],
                        obs_tangents=seg_t[i0:i1],
                    )
                    # `c2 * Φ_img − S` in place, and with C2 on the LEFT.
                    # Not cosmetic: complex128 multiply evaluates the
                    # imaginary part as x.re*y.im + x.im*y.re, so swapping
                    # the operands reorders that sum and moves the last bit
                    # (measured: 1e-17 relative on the assembled Z, i.e. one
                    # ULP, on every Sommerfeld config). `Pi *= c2` is the
                    # swapped order; `np.multiply(c2, Pi, out=Pi)` is the
                    # whole-matrix build's order, in place — and it is the
                    # coefficient's own interface contract, which is why the
                    # left operand is read off the object here.
                    c2 = fg.image_coefficient
                    for Pi, Si in zip(Phi_i, S):
                        np.multiply(c2, Pi, out=Pi)
                        Pi -= Si
                    del S
                else:
                    Phi_i = fg.image_field(obs_rows=rows, cos_shape=cos_shape)
                Phi_c -= Phi_i[0]
                Phi_s -= Phi_i[1]
                Phi_co -= Phi_i[2]
                del Phi_i
            # `(A + B) + C` into the band's rows of Z, by observer tiles
            # beside the three Φ (`_reduce_phi_band`, momwire#1290).
            if obs_rows is None:
                dst = G[i0:i1]
            else:
                dst = G[at : at + (i1 - i0)]
                at += i1 - i0
            _reduce_phi_band((Phi_c, Phi_s, Phi_co), (M_A, M_B, M_C), dst)
            del Phi_c, Phi_s, Phi_co, dst
        if self._nec4_live(geom):
            if obs_rows is not None:  # pragma: no cover - refused at construction
                raise AssertionError("the sector route has no NEC-4 cap columns")
            self._nec4_cap_columns(G, geom, k, seg_view, fg, eta)
        self._contact_charge_correction(
            G, geom, k, seg_view, eta=eta, obs_rows=obs_rows
        )
        self._apply_loading(G, geom, seg_view, k, obs_rows=obs_rows)
        return G, seg_view

    def _fused_fill_rows(self, geom, k, eta, cos_shape, fg, Ms):
        """The band of `_assemble_Z_filled` with the reduction fused into the
        kernel (momwire#2069): a callable `(i0, i1, out)` writing observer
        rows `i0:i1` of Z into `out`, or None, the two-pass band.

        Served exactly where the band would run the real-k C++ kernel at the
        literal shapes (`_field_tensor`'s first two branches, either kernel,
        or with `nec2_far_approx` on its reduced-kernel twin,
        `_far_field_tensor`'s `sinusoidal_field_tensor_far`) and reduce
        through `_acc.reduce_phi_band` (sparse CSC `Ms`), in free space or
        over a PEC image. A finite ground keeps the two-pass band:
        its image term comes from the Fresnel tables or the Sommerfeld
        remainder, built per band in numpy.

        The bits are the band's. Its Φ entries are those kernels' own tile
        functions at the observer's radius (the scalar `_field_tensor`
        passes per radius run, here per row), the image is subtracted as
        `Phi_c -= Phi_i[0]` subtracts it, and each Z element is then
        `reduce_phi_band`'s chain over its column's stored entries. Since an
        output element reads only its own observer row of Φ, holding one
        row per thread is all the fusion changes: where Φ lives, not the
        order anything is summed in.
        """
        import scipy.sparse

        if not (
            _FILL_ROWS_ACCEL
            and _HAVE_FILL_ROWS
            and _PHI_REDUCE_ACCEL
            and _HAVE_PHI_REDUCE_ACCEL
        ):
            return None
        if self._nec4_live(geom) or cos_shape != "cos" or _complex_k(k):
            return None
        ek = bool(self.extended_kernel)
        # `nec2_far_approx` (momwire#2082 step 1): the kernel lumps the far
        # pairs itself, as `_far_field_tensor`'s reduced-kernel twin does, to
        # the bit. The extended kernel has no lumped twin (its far pairs are
        # overlaid on the shipped tensors), so it keeps the two-pass band.
        far_r = None
        if self._nec2_far_approx and not self._far_suspended:
            if ek or not _HAVE_FILL_ROWS_FAR:
                return None
            far_r = self._far_range_m(k)
        if not (_HAVE_FIELD_TENSOR_EK if ek else _HAVE_FIELD_TENSOR):
            return None
        for M in Ms:
            if not isinstance(M, scipy.sparse.csc_matrix) or M.dtype != np.complex128:
                return None
        # Free space, or the plain mirrored image (PEC): `fg.image_field`'s
        # unweighted arm, which `fold` alone does not tell from refl-coef.
        if fg is not None and not (fg.mode == "fold" and not fg._weighted):
            return None
        N = geom["n_segs"]
        if any(M.shape != (N, N) for M in Ms):
            return None
        eta = float(self._fill_eta(k, eta))
        seg_c = np.ascontiguousarray(geom["seg_centers"], dtype=np.float64)
        seg_t = np.ascontiguousarray(geom["seg_tangents"], dtype=np.float64)
        seg_h = np.ascontiguousarray(geom["seg_h"], dtype=np.float64)
        gx, gw = self._leggauss_cached(self.n_qp_const)
        gx = np.ascontiguousarray(gx, dtype=np.float64)
        gw = np.ascontiguousarray(gw, dtype=np.float64)
        # The observer radius per row: the scalar `_field_tensor` hands each
        # call, the uniform one or its constant-radius run's.
        if self._uniform_radius is not None:
            a_rows = np.full(N, float(self._uniform_radius))
        else:
            a_rows = np.empty(N, dtype=np.float64)
            for s, e, a in self._radius_runs(geom):
                a_rows[s:e] = a
        if ek:
            ind1, ind2 = self._ek_gating(geom)
            src_a = np.ascontiguousarray(self._seg_radius(geom), dtype=np.float64)
            ind1 = np.ascontiguousarray(ind1, dtype=np.int8)
            ind2 = np.ascontiguousarray(ind2, dtype=np.int8)
        else:
            src_a = ind1 = ind2 = None
        if fg is None:
            img_c = img_t = None
        else:
            img_c, img_t = (
                np.ascontiguousarray(x, dtype=np.float64)
                for x in self._image_source_centers_tangents(geom)
            )
        csc = []
        for M in Ms:
            csc += [M.indptr, M.indices, M.data]
        k = float(k)
        far_kw = {} if far_r is None else {"far_r": far_r}

        def fill(i0, i1, out):
            _acc.sinusoidal_fill_rows(
                out,
                seg_c[i0:i1],
                seg_t[i0:i1],
                a_rows[i0:i1],
                seg_c,
                seg_t,
                img_c,
                img_t,
                seg_h,
                k,
                eta,
                gx,
                gw,
                src_a,
                ind1,
                ind2,
                *csc,
                0,
                self._cancel_flag,
                **far_kw,
            )

        return fill

    def _sin_pair_reuse_route(self, geom, k, cos_shape, fg, eta, obs_rows=None):
        """`pair_reuse` for one `_assemble_Z` fill (momwire#1911): a callable
        `(block, rows) -> (Φ_c, Φ_s, Φ_co)` serving the band from each
        congruent pair's one evaluation (`_sin_pair_reuse`), `block` being
        "direct", "image" (PEC) or "reflected" (a finite ground); or None,
        the shipped fill.

        Served where the fill would take the real-k C++ kernel at the literal
        shapes: free space, the PEC image, and a finite ground above the
        interface, Sommerfeld or reflection coefficient (momwire#1970), thin
        wire or extended kernel. A finite ground's block is "reflected", the
        image term as the band composes it (`C2 Φ_img - S`, or the
        Fresnel-weighted Φ_img), on the ground classes
        (`_sin_pair_reuse.build_ground_plan`). Anything else declines with
        its reason in `pair_reuse_declined` and fills as before: the NEC-4
        junction kernel, the folded `cos-1` shapes (kΔ below
        `_WELL_SCALED_KD`, which take numpy), a complex k (buried), a
        reflection coefficient other than Fresnel's or without its fused
        kernel, and no accelerator.

        `obs_rows` (sorted observer segments, the sector route's) restricts
        every block's plan to those rows, and `rows` then counts within
        them: the census, the classes and the near pairs are the filled
        rows' only (momwire#1969, its first finding). None plans every row,
        as before. The sector route declines unless
        `_sin_pair_reuse.SECTOR_ROUTE` is set: its rotation has already
        taken most of the reuse, and the census costs about what the rest
        saves (the constant has the measurement). Last, a deck below
        `_sin_pair_reuse.SMALL_DECK_SEGS_FREE` segments (free space, PEC) or
        `SMALL_DECK_SEGS_GROUND` (a finite ground) declines, the census
        costing more than its fill saves; `pair_reuse="verify"` ignores it.
        Those two are checked after the rest, so a deck the reuse could not
        serve anyway says why. A deck whose census passes the class cap (4/3x
        compression) or whose plan passes its allowance declines too
        (`_sin_pair_reuse.plan_allowance`, momwire#2123), under "verify" as
        well: that bound is the process's memory, not a saving. In free
        space, last, THE COST RULE (`_sin_pair_reuse_core.h`, momwire#2047,
        #2061) declines a plan that would cost the fill more than it saves:
        from its sample before the census, or from the census's counts;
        "verify" is never declined by cost.
        """
        if not self._pair_reuse_on:
            return None
        from . import _sin_pair_reuse as _pr

        ek = self.extended_kernel
        finite = fg is not None and (fg.mode != "fold" or self.ground_eps is not None)
        if self._nec4_live(geom):
            reason = "the NEC-4 junction kernel"
        elif cos_shape != "cos":
            reason = "the folded cos-1 shapes (k*delta below the well-scaled bound)"
        elif _complex_k(k) or self._active_medium is not None:
            reason = "a fill inside a ground medium"
        elif (
            not (_HAVE_FIELD_TENSOR_EK if ek else _HAVE_FIELD_TENSOR)
            or not _pr.HAVE_PLAN
        ):
            reason = "no C++ field-tensor kernel"
        elif finite and fg.mode == "fold" and not fg.standard_fresnel:
            reason = "a reflection coefficient other than Fresnel's"
        elif (
            finite
            and fg.mode == "fold"
            and not (_HAVE_FIELD_TENSOR_EK_REFL if ek else _HAVE_FIELD_TENSOR_REFL)
        ):
            reason = "no C++ Fresnel field-tensor kernel"
        elif finite and fg.mode != "fold" and fg.remainder(cos_shape) is None:
            reason = "a ground with no remainder"
        elif obs_rows is not None and not _pr.SECTOR_ROUTE:
            reason = "the sector route (its rotation already takes the reuse)"
        elif not self._pair_reuse_verify and geom["n_segs"] < (
            small := (
                _pr.SMALL_DECK_SEGS_GROUND if finite else _pr.SMALL_DECK_SEGS_FREE
            )
        ):
            reason = f"too few segments to repay the plan (N < {small})"
        elif self._nec2_far_approx and self._far_range_ties(geom, k, fg):
            reason = _nec2_far_approx.TIES_DECLINE
        else:
            reason = None
        self.pair_reuse_declined = reason
        if reason is not None:
            return None

        eta = self._fill_eta(k, eta)
        N = geom["n_segs"]
        seg_c = np.ascontiguousarray(geom["seg_centers"], dtype=np.float64)
        seg_t = np.ascontiguousarray(geom["seg_tangents"], dtype=np.float64)
        seg_h = np.ascontiguousarray(geom["seg_h"], dtype=np.float64)
        # The source radius (EK's per-source table) and the observer radius
        # (each kernel call's scalar), as `_field_tensor` passes them.
        src_a = np.ascontiguousarray(self._seg_radius(geom), dtype=np.float64)
        a_seg = (
            np.full(N, float(self._uniform_radius))
            if self._uniform_radius is not None
            else src_a
        )
        gx, gw = self._leggauss_cached(self.n_qp_const)
        if ek:
            ind1, ind2 = self._ek_gating(geom)
            ind1 = np.ascontiguousarray(ind1, dtype=np.int8)
            ind2 = np.ascontiguousarray(ind2, dtype=np.int8)
            src_type, obs_type, src_rev = _pr.reversible_segment_types(
                seg_h, a_seg, src_a, ind1, ind2
            )
        else:
            ind1 = ind2 = None
            src_type, obs_type, src_rev = _pr.reversible_segment_types(seg_h, a_seg)
        # The observer side of every block: every segment, or the rows this
        # fill fills, in the plans' own (row-compact) numbering. `glob(m)` is
        # a plan row's segment, for what reads the band path by its rows.
        if obs_rows is None:
            ob_c, ob_t, ob_a, ob_type = seg_c, seg_t, a_seg, obs_type

            def glob(m):
                return int(m)

        else:
            ob_c = np.ascontiguousarray(seg_c[obs_rows])
            ob_t = np.ascontiguousarray(seg_t[obs_rows])
            ob_a = np.ascontiguousarray(a_seg[obs_rows])
            ob_type = obs_type[obs_rows]

            def glob(m):
                return int(obs_rows[m])

        # `nec2_far_approx`: the kernels below take its far pairs as the band
        # path does (`_far_field_tensor`), decided on the pair the kernel is
        # shown, so a class takes its representative's side of the range;
        # `_far_range_ties` declined a deck where a member could differ.
        far_r = self._far_range_m(k) if self._nec2_far_approx else None
        no_tabs = (np.zeros((0, 0)),) * 5

        def kernel(obs_c, obs_t, src_c, src_t, h, a, ns=None):
            """The shipped kernel this fill would call, on given arrays;
            `ns` the source segments they stand for (EK's per-source
            tables)."""
            ns = slice(None) if ns is None else ns
            args = (
                np.ascontiguousarray(obs_c, dtype=np.float64),
                np.ascontiguousarray(obs_t, dtype=np.float64),
                np.ascontiguousarray(src_c, dtype=np.float64),
                np.ascontiguousarray(src_t, dtype=np.float64),
                np.ascontiguousarray(h, dtype=np.float64),
                float(a),
                float(k),
                float(eta),
                gx,
                gw,
            )
            if ek:
                phis = _acc.sinusoidal_field_tensor_ek(
                    *args,
                    np.ascontiguousarray(src_a[ns]),
                    np.ascontiguousarray(ind1[ns]),
                    np.ascontiguousarray(ind2[ns]),
                    self._cancel_flag,
                )
                if far_r is None:
                    return phis
                return _acc.sinusoidal_far_overlay(
                    *phis,
                    *args[:8],
                    False,
                    False,
                    *no_tabs,
                    0j,
                    far_r,
                    self._cancel_flag,
                )
            if far_r is not None:
                return _acc.sinusoidal_field_tensor_far(*args, far_r, self._cancel_flag)
            return _acc.sinusoidal_field_tensor(*args, self._cancel_flag)

        origin = np.zeros((1, 3))
        axis = np.array([[0.0, 0.0, 1.0]])

        def canonical(src_c, src_t, ns, g_obs):
            # One observer row at the origin along +z (the plan's canonical
            # sources, `_sin_pair_reuse_core.cpp`), each source its class
            # representative's.
            return kernel(origin, axis, src_c, src_t, seg_h[ns], ob_a[g_obs], ns)

        # THE COST RULE (momwire#2047, `_sin_pair_reuse_core.h`) judges a
        # free-space plan; over a ground the plan serves terms it does not
        # count, and `verify` is asked for its plan whatever it costs.
        judged = fg is None and not self._pair_reuse_verify
        # The census transient: ~20 float64/int64 per pair in a band.
        census_rows = _schedule.mb_rows(self.swept_mem_mb, 20 * 8 * N)
        blocks = {}
        rep_cache = {}
        self.pair_reuse_census = {}
        ground_block = None if fg is None else ("reflected" if finite else "image")
        gz = None if fg is None else float(self.ground_z)
        if finite:
            img_c, img_t = (
                np.ascontiguousarray(x, dtype=np.float64)
                for x in self._image_source_centers_tangents(geom)
            )
            # Both orientations' types (momwire#1969), one id space.
            g_src_type, g_obs_type, g_src_rev, g_obs_rev = _pr.reversible_ground_types(
                src_type, obs_type, src_rev, seg_t
            )
            if obs_rows is not None:
                g_obs_type = g_obs_type[obs_rows]
                g_obs_rev = g_obs_rev[obs_rows]

        def sources(block):
            if block in ("direct", "reflected"):
                return seg_c, seg_t
            c, t = self._image_source_centers_tangents(geom)
            return (
                np.ascontiguousarray(c, dtype=np.float64),
                np.ascontiguousarray(t, dtype=np.float64),
            )

        def plan_for(block, keep=1):
            if block in blocks:
                return blocks[block]
            src_c, src_t = sources(block)
            # Keyed on content, not identity: a solve rebuilds `geom` per
            # call, and the classes hold no k, so a sweep pays the census once.
            key = (
                block,
                ek,
                seg_c.tobytes(),
                seg_t.tobytes(),
                src_c.tobytes(),
                src_t.tobytes(),
                seg_h.tobytes(),
                a_seg.tobytes(),
                src_a.tobytes(),
                None if ind1 is None else (ind1.tobytes(), ind2.tobytes()),
                gz if block == "reflected" else None,
                None if obs_rows is None else obs_rows.tobytes(),
                _pr.CANONICAL,
                _pr.ALLOWANCE_BYTES,
                judged,
            )
            held = self._sin_reuse_plans.get(block)
            if held is not None and held[0] == key:
                plan = held[1]
            else:
                # The process's cache, not only this solver's: a solver per
                # frequency (the portal) finds the first one's classes. Its
                # key is every array the census reads, the band height
                # included, because the class numbering follows the bands
                # and a renumbered plan can move Z an ulp.
                if block == "reflected":
                    args = (
                        ob_c,
                        ob_t,
                        src_c,
                        src_t,
                        seg_h,
                        ob_a,
                        g_src_type,
                        g_obs_type,
                    )
                    revs = dict(src_rev=g_src_rev, obs_rev=g_obs_rev, ground_z=gz)
                else:
                    args = (ob_c, ob_t, src_c, src_t, seg_h, ob_a, src_type, ob_type)
                    revs = dict(src_rev=src_rev)
                t0 = time.perf_counter()
                plan, built = _pr.shared(
                    block, *args, census_rows, keep=keep, cost_rule=judged, **revs
                )
                if built:
                    _fill_report.ledger_of(self).census_s += time.perf_counter() - t0
                self._sin_reuse_plans[block] = (key, plan)
            if isinstance(plan, _pr.Declined):
                return plan, src_c, src_t
            self.pair_reuse_census[block] = (plan.n_pairs, plan.n_classes, plan.n_near)
            blocks[block] = (plan, src_c, src_t)
            return blocks[block]

        # momwire#2019, #2123: every block's plan before the fill (and before
        # its Z is allocated, so the census's transient is gone by then), each
        # held to its own allowance, so that a deck either block declines
        # fills as with reuse off from the first band.
        for i, block in enumerate(("direct", ground_block)):
            if block is None:
                continue
            plan = plan_for(block, keep=i + 1)[0]
            if isinstance(plan, _pr.Declined):
                self.pair_reuse_declined = plan.reason
                self.pair_reuse_census = {}
                return None

        def free_rows(block):
            """The shipped kernel on observer rows m0:m1 against source
            segments ns of `block`'s sources, in the original frame."""
            src_c, src_t = blocks[block][1:]

            def rows_fn(m0, m1, ns):
                return kernel(
                    ob_c[m0:m1],
                    ob_t[m0:m1],
                    src_c[ns],
                    src_t[ns],
                    seg_h[ns],
                    ob_a[m0],
                    ns,
                )

            return rows_fn

        def reflected_rows(m0, m1, ns):
            """A finite ground's image term on observer rows m0:m1 against
            source segments ns, every value the band's own: the same
            evaluators on the same pair, each output element seeing no other
            (the kernels and the remainder walk pairs independently)."""
            obs_c, obs_t = ob_c[m0:m1], ob_t[m0:m1]
            if fg.mode == "fold":
                cos_th, px, py = _ground_refl.specular_ray_tables(
                    obs_c, gz, src_centers=seg_c[ns]
                )
                # `specular_pair_prep`'s spelling of the two projections.
                tm_p = obs_t[:, 0][:, None] * px
                scratch = obs_t[:, 1][:, None] * py
                tm_p += scratch
                tn_p = seg_t[ns, 0][None, :] * px
                np.multiply(seg_t[ns, 1][None, :], py, out=scratch)
                tn_p += scratch
                args = (
                    obs_c,
                    obs_t,
                    img_c[ns],
                    img_t[ns],
                    seg_h[ns],
                    float(ob_a[m0]),
                    float(k),
                    float(eta),
                    gx,
                    gw,
                )
                tabs = (cos_th, px, py, tm_p, tn_p)
                if ek:
                    phis = _acc.sinusoidal_field_tensor_ek_refl(
                        *args,
                        src_a[ns],
                        ind1[ns],
                        ind2[ns],
                        *tabs,
                        complex(fg.eps_tilde),
                        self._cancel_flag,
                    )
                    if far_r is None:
                        return phis
                    return _acc.sinusoidal_far_overlay(
                        *phis,
                        *(np.ascontiguousarray(x) for x in args[:5]),
                        *args[5:8],
                        True,
                        False,
                        *(np.ascontiguousarray(x) for x in tabs),
                        complex(fg.eps_tilde),
                        far_r,
                        self._cancel_flag,
                    )
                if far_r is not None:
                    return _acc.sinusoidal_field_tensor_refl_far(
                        *args, *tabs, complex(fg.eps_tilde), far_r, self._cancel_flag
                    )
                return _acc.sinusoidal_field_tensor_refl(
                    *args, *tabs, complex(fg.eps_tilde), self._cancel_flag
                )
            # Sommerfeld: `c2 Φ_img - S`, in the band's order of operations.
            phis = list(
                kernel(obs_c, obs_t, img_c[ns], img_t[ns], seg_h[ns], ob_a[m0], ns)
            )
            prepared = fg.remainder(cos_shape)._prepared
            q = prepared["q"]
            sub = dict(
                prepared,
                N=len(ns),
                n_src=len(ns) * q,
                srcf=prepared["srcf"].reshape(N, q, 3)[ns].reshape(-1, 3),
                t_src=prepared["t_src"].reshape(N, q, 3)[ns].reshape(-1, 3),
                shp_w=np.ascontiguousarray(prepared["shp_w"][:, ns, :]),
            )
            S = self._replay_sommerfeld_remainder(
                sub, obs_centers=obs_c, obs_tangents=obs_t
            )
            c2 = fg.image_coefficient
            for Pi, Si in zip(phis, S):
                np.multiply(c2, Pi, out=Pi)
                Pi -= Si
            return phis

        def direct_for(block):
            return reflected_rows if block == "reflected" else free_rows(block)

        def values(block):
            plan, _, _ = plan_for(block)
            rep = rep_cache.get(block)
            if rep is None:
                direct_rows = direct_for(block)
                if block == "reflected":
                    classes = _pr.evaluate_classes(plan, direct_rows)
                else:
                    classes = _pr.evaluate(plan, canonical)
                rep = rep_cache[block] = (
                    classes,
                    _pr.evaluate_near(plan, direct_rows),
                )
            return plan, rep

        def reduce_into(rows, Ms, dst, image):
            # The fused gather + reduction where it applies; verify checks
            # materialised Φ, so it takes the band path below.
            if self._pair_reuse_verify:
                return False
            parts = [values("direct")] + ([values(ground_block)] if image else [])
            coded = any(p.code_bits for p, _ in parts)
            if not _pr.reduce_takes(Ms, dst, coded):
                return False
            _pr.reduce_band([(p, r[0], r[1]) for p, r in parts], rows, Ms, dst)
            return True

        def serve(block, rows):
            plan, rep = values(block)
            phis = _pr.scatter(rep[0], plan, rows, rep[1])
            if self._pair_reuse_verify and block == "reflected":
                # Checked against the band path's own spelling, not against
                # `reflected_rows`: the sample then also catches a divergence
                # between the two evaluators (one whole row per sampled row).
                def direct(m, ns):
                    g = glob(m)  # the band path reads segment rows
                    rows_m = (g, g + 1)
                    if fg.mode == "compose":
                        phis = list(
                            fg.image_field(obs_rows=rows_m, cos_shape=cos_shape)
                        )
                        S = fg.remainder(cos_shape).replay(
                            obs_centers=seg_c[g : g + 1], obs_tangents=seg_t[g : g + 1]
                        )
                        c2 = fg.image_coefficient
                        for Pi, Si in zip(phis, S):
                            np.multiply(c2, Pi, out=Pi)
                            Pi -= Si
                    else:
                        phis = fg.image_field(obs_rows=rows_m, cos_shape=cos_shape)
                    return tuple(np.asarray(p)[:, ns] for p in phis)

            elif self._pair_reuse_verify:
                direct_rows = direct_for(block)

                def direct(m, ns):
                    return direct_rows(m, m + 1, ns)

            if self._pair_reuse_verify:
                worst = _pr.verify_band(phis, rows, N, direct)
                self.pair_reuse_verify_max = max(self.pair_reuse_verify_max, worst)
            return phis

        serve.reduce_into = reduce_into
        serve.ground_block = ground_block
        _fill_report.ledger_of(self).pending = (
            {block: entry[0] for block, entry in blocks.items()},
            obs_rows,
        )
        return serve

    def _far_range_ties(self, geom, k, fg):
        """Whether any pair this fill's reuse would class has a centre
        distance equal to `nec2_far_approx`'s range to rounding
        (`_nec2_far_approx.TIE_REL`), direct or, over a ground, image: the
        pairs whose side of the range a class representative could decide
        for a member that the band path decides the other way."""
        far_r = self._far_range_m(k)
        seg_c = geom["seg_centers"]
        if _nec2_far_approx.ties(_acc, seg_c, seg_c, far_r):
            return True
        if fg is None:
            return False
        img_c, _ = self._image_source_centers_tangents(geom)
        return bool(_nec2_far_approx.ties(_acc, seg_c, img_c, far_r))

    def _fill_report_end(self, ledger):
        """What the fill that just ended served of `pair_reuse`
        (momwire#2016): the plans `_sin_pair_reuse_route` handed it, or the
        reason it declined."""
        ledger.route = "sector" if self._rotational_map is not None else "dense"
        if not self._pair_reuse_on:
            ledger.reuse = None
            return
        if ledger.pending is None or self.pair_reuse_declined is not None:
            ledger.reuse = _fill_report.declined_entry(self.pair_reuse_declined)
            ledger.last = None
            return
        from . import _sin_pair_reuse as _pr

        plans, obs_rows = ledger.pending
        families = {}
        for block, plan in plans.items():
            # Every near pair shares one sentinel class, which holds no value.
            far = plan.n_classes - (1 if plan.n_near else 0)
            families[block] = _fill_report.family(
                plan.n_pairs, far, plan.n_near, _pr.kernel_evals(plan)
            )
        ledger.reuse = _fill_report.reuse_entry(
            "served",
            families=families,
            plan_bytes=sum(_pr.fill_nbytes(p) for p in plans.values()),
            census_peak_bytes=max((p.census_peak_bytes or 0) for p in plans.values()),
        )
        ledger.last = (
            {block: p.handle.ref() for block, p in plans.items()},
            obs_rows,
        )

    def _fill_report_wires(self, ledger):
        """The last fill's plans, per wire pair, in one C++ pass each and only
        when read (momwire#2016)."""
        if ledger.last is None or _acc is None:
            return {"unavailable": _fill_report.PLAN_GONE}
        refs, obs_rows = ledger.last
        if not all(ref.alive for ref in refs.values()):
            return {"unavailable": _fill_report.PLAN_GONE}
        sizes = np.diff(self._seg_offsets(self._build_geometry()))
        n_wires = int(sizes.size)
        wire_of = np.repeat(np.arange(n_wires, dtype=np.int32), sizes)
        wire_of_row = wire_of if obs_rows is None else wire_of[obs_rows]
        counts = np.zeros((n_wires, n_wires, 3), dtype=np.int64)
        for ref in refs.values():
            got = ref.wire_map(wire_of_row, wire_of, n_wires)
            if got is None:
                return {"unavailable": _fill_report.PLAN_GONE}
            counts += got
        dedup = getattr(self, "_wire_dedup", None)
        labels = _fill_report.wire_labels(
            n_wires, None if dedup is None else dedup.kept
        )
        return _fill_report.wire_block(labels, counts)

    def _nec4_cap_columns(self, G, geom, k, seg_view, fg, eta):
        """Add each free end's cap-charge field to its basis column, in
        place (momwire#1644, `_sinusoidal_nec4.end_caps`): the direct cap,
        less its image under a ground, weighted exactly as the image blocks
        of the fill are (`fg.image_coefficient` when the ground composes)."""
        seg_c = geom["seg_centers"]
        seg_t = geom["seg_tangents"]
        caps = _sinusoidal_nec4.end_caps(geom, k, seg_view, self._seg_radius(geom))
        for i, pos, normal, a, c0 in caps:
            col = _sinusoidal_nec4.cap_field(k, eta, seg_c, seg_t, pos, normal, a, c0)
            if fg is not None:
                ipos = _ground_mirror.mirror_positions(pos[None, :], self.ground_z)[0]
                inrm = _ground_mirror.mirror_tangents(normal[None, :])[0]
                img = _sinusoidal_nec4.cap_field(
                    k, eta, seg_c, seg_t, ipos, inrm, a, c0
                )
                if fg.mode == "compose":
                    img = fg.image_coefficient * img
                col = col - img
            G[:, i] += col

    def _assemble_Z_mixed(self, geom, eta, obs_rows=None):
        """Point-matched Z of a MIXED deck (momwire#1222): wires wholly above
        and wholly below the interface, none crossing it.

        SG's D2 route at one observer per segment, the midpoint, weight 1:

              rows / cols     above sources        below sources
              above obs       free+ground @ k_p    transmitted (a<-b)
              below obs       transmitted (b<-a)   free+ground @ k_m

        Each class's block is filled at its OWN (k, eta) — arguments, never
        solver state (#995) — over that class's sources and observed at that
        class's midpoints, and composed `Φ − (coef·Φ_img − S)` exactly as the
        single-medium band loop composes it (coef C₂ above, A_m below). The
        two transmitted directions are the hoisted `_transmitted_tensor` at
        the midpoints, `row_group = 1`, ADDED (momwire#1159: the projected
        tables are one family with one sign, and on this trunk the remainder
        enters with a plus too). One shape set for the whole fill — the |k|Δ
        switch over every segment at its own k — because mixing spellings
        between blocks is a different operator, not a rounding (#606).

        FUSED by observer rows (momwire#1224): each band of Z's rows gets its
        three Φ rows from both classes' contributions in a band-sized buffer
        and is reduced into Z at once, so Z is the fill's only (N, N) array
        — as in `_assemble_Z` and razor's buried fill. The three whole Φ
        tables this replaces were 3 Z resident beside it (1.65 GB at invl
        x32). Why it is the same bits is argued at the band loop below.

        `obs_rows` (momwire#1912, the sector route): the ROW-COMPACT fill of
        those observer segments against every source, as `_assemble_Z`'s.
        Each class walks only its observers among them, the transmitted
        blocks are built for them only, and the crossing rows are added for
        them only — every element still has its one writer, so a compact row
        is the square fill's row. None is the square fill, unchanged.
        """
        import scipy.sparse

        below = self._below_segments(geom)
        medium = self._fill_medium(geom)
        _below_interface.refuse_out_of_scope(
            use_singular_enrichment=False,
            extended_kernel=self.extended_kernel,
            n=int(geom["n_segs"]),
            degree=1,
            dense_fits=True,
            chunked_serves=True,
            swept_mem_mb=self.swept_mem_mb,
        )
        N = int(geom["n_segs"])
        # A crossing deck (momwire#1223) takes the two-k view, whose node bases
        # span the interface, and no transmitted grid: its cross rows are the
        # point-observer blocks below, not a grid-read tensor.
        crossing = self._is_crossing(geom)
        seg_view = self._mixed_view(geom, below, medium)
        plan = self._mixed_serve_plan(geom, below, medium, crossing)
        h = np.asarray(geom["seg_h"], dtype=np.float64)
        k_abs = np.where(below, abs(medium.k_m), medium.k_p)
        cos_shape = "cos-1" if float(np.min(k_abs * h)) < _WELL_SCALED_KD else "cos"

        starts = seg_view["starts"]
        n_idx = np.repeat(np.arange(N, dtype=np.int64), starts[1:] - starts[:-1])
        j_idx = seg_view["jbasis"]
        sigma = seg_view["sigma"]
        A_eff = sigma * (seg_view["A"] if cos_shape == "cos" else seg_view["AC"])
        coefs = (A_eff, seg_view["B"], sigma * seg_view["C"])
        if N < _DENSE_ASSEMBLY_THRESHOLD:
            Ms = []
            for c in coefs:
                M = np.zeros((N, N), dtype=np.complex128)
                M[n_idx, j_idx] = c
                Ms.append(M)
        else:
            Ms = [
                scipy.sparse.csc_matrix((c, (n_idx, j_idx)), shape=(N, N))
                for c in coefs
            ]

        eta_p = self._fill_eta(medium.k_p, eta)
        seg_c = geom["seg_centers"]
        seg_t = geom["seg_tangents"]
        # A non-crossing deck's two transmitted pair classes, COMPACT
        # (`_transmitted_block`): per observer class, its (3, n_obs, n_src)
        # entries and the source columns they land in — never the (3, N, N)
        # full-width tensor of the class's zeros. They are computed before the
        # class bands rather than after the class blocks, as they used to be;
        # nothing either one reads is state the other writes (the transmitted
        # grid and the class remainders sit in caches keyed exactly, so a hit
        # and a miss are the same floats), and the gates below measure it.
        if obs_rows is None:
            on_row = None
        else:
            obs_rows = np.asarray(obs_rows, dtype=np.int64)
            on_row = np.zeros(N, dtype=bool)
            on_row[obs_rows] = True
            row_of = np.full(N, -1, dtype=np.int64)
            row_of[obs_rows] = np.arange(obs_rows.size, dtype=np.int64)
        cross = {}
        for src_keep, obs_below in () if crossing else ((below, False), (~below, True)):
            obs_keep = below if obs_below else ~below
            if on_row is not None:
                obs_keep = obs_keep & on_row
            block, _rows, cols = self._transmitted_block(
                geom,
                medium,
                plan,
                src_keep,
                obs_keep,
                obs_below,
                seg_c,
                seg_t,
                row_group=1,
                cos_shape=cos_shape,
            )
            cross[bool(obs_below)] = (cols, block)
        block = None

        # THE BAND LOOP (momwire#1224). Why a fused band is the same bits as
        # the whole-Φ fill it replaces, element by element:
        #
        #   * Every Φ element had exactly ONE writer. The class blocks write
        #     rows × columns of their own class (above/above, below/below),
        #     and a non-crossing deck's transmitted directions ADD into
        #     above-rows × below-columns and below-rows × above-columns, onto
        #     the table's zeros. Those four quadrants partition the matrix, so
        #     no element saw both classes, nor a class value and a transmitted
        #     one; each is either the class block's `P − Pi`, or `0 + t`, or
        #     (a crossing deck's cross quadrants) a bare 0. The band buffer
        #     starts at zeros and performs that same one operation per
        #     element — a copy, or a `+=` onto a zero (`0 + (−0.0)` is +0.0
        #     either way, so even the sign of a zero agrees).
        #   * The class values are the class's OWN band plan, untouched: the
        #     Z bands are sub-bands OF each class band (`_class_bands` yields
        #     a band; its rows are cut into Z bands only after its values
        #     exist), so no class value is ever computed over a different set
        #     of observer rows than before. Nothing here relies on the field
        #     tensors being row-independent.
        #   * The reduction of a band is `_reduce_phi_band`, whose sparse-M
        #     bits are independent of the band's row count
        #     (`_reduce_phi_rows_in_place`'s argument). Below the dense
        #     threshold the reduction is a zgemm whose blocking follows the
        #     row count, so there the buffer is the whole table (tiny: N < 60)
        #     and is reduced once, which is the old fill verbatim.
        #
        # A Z band is budgeted like the old reduction's band plus the three Φ
        # rows it now owns: 3 buffer rows + the product's copy and result
        # (`_fill_row_bytes`' reduction phase, slack since the tiled
        # reduction of momwire#1290), N sources each. Beside it sits one
        # class band's `P − Pi` (budgeted by that class's own sizing).
        # A compact fill always reduces band by band: the whole-table form
        # is the square one's (and below the dense threshold either is tiny).
        whole = N < _DENSE_ASSEMBLY_THRESHOLD and obs_rows is None
        zband = self._mixed_band_rows(N)
        if whole:
            Phi = [np.zeros((N, N), dtype=np.complex128) for _ in range(3)]
        elif obs_rows is None:
            G = np.zeros((N, N), dtype=np.complex128)
        else:
            G = np.zeros((obs_rows.size, N), dtype=np.complex128)
        for (keep, k_cls, med, eta_cls), obs_below in (
            ((~below, medium.k_p, None, eta_p), False),
            ((below, medium.k_m, medium, self._medium_eta(medium)), True),
        ):
            idx = np.nonzero(keep)[0]
            obs_idx = None if on_row is None else idx[on_row[idx]]
            tx = cross.get(obs_below)
            for s, e, row, D in self._class_bands(
                geom, keep, idx, k_cls, med, eta_cls, cos_shape, plan, obs_idx=obs_idx
            ):
                # No checkpoint per Z band: the class band above took one.
                for z0, z1 in _schedule.chunks([(s, e)], zband):
                    if whole:
                        dst = [P[z0:z1] for P in Phi]
                    else:
                        dst = [
                            np.zeros((z1 - z0, N), dtype=np.complex128)
                            for _ in range(3)
                        ]
                    for P, d in zip(dst, D):
                        P[:, idx] = d[z0 - s : z1 - s]
                    if tx is not None:
                        # The class's observer rows are `idx` in order and a
                        # band is a run of them starting at class row `row`,
                        # which is also the compact block's row order.
                        cols, t_block = tx
                        a = row + z0 - s
                        for P, t in zip(dst, t_block):
                            P[:, cols] += t[a : a + z1 - z0]
                    if on_row is not None:
                        # a run of observer rows is a run of compact rows
                        r0 = int(row_of[z0])
                        _reduce_phi_band(dst, Ms, G[r0 : r0 + (z1 - z0)])
                    elif not whole:
                        _reduce_phi_band(dst, Ms, G[z0:z1])
                    # Every name on a buffer row or a D array is dropped, the
                    # loop variables included, before the generator computes
                    # its next band — else two bands coexist.
                    dst = P = d = t = None
                D = None
        cross = tx = t_block = None
        if whole:
            G = _reduce_phi_rows_in_place(Phi, Ms, N)
            del Phi
        if crossing:
            self._crossing_point_rows(
                geom, seg_view, medium, below, into=G, obs_rows=obs_rows
            )
        self._apply_loading(G, geom, seg_view, None, medium=medium, obs_rows=obs_rows)
        return G, seg_view

    def _mixed_band_rows(self, N):
        """Observer rows per Z band of the fused mixed fill (momwire#1224):
        its three Φ buffer rows plus the reduction's product copy and result
        (`_fill_row_bytes`' reduction phase, slack since momwire#1290 and
        kept for the same reason), N sources each, out of
        `swept_mem_mb`. Below the dense threshold the band is the whole
        matrix — the zgemm reduction's bits follow its row count. One method
        so a test can force bands that cut a class band finely."""
        if N < _DENSE_ASSEMBLY_THRESHOLD:
            return N
        return max(1, int(self.swept_mem_mb * 1024 * 1024 // ((3 + 2) * 16 * N)))

    def _crossing_point_rows(
        self, geom, seg_view, medium, below, into=None, obs_rows=None
    ):
        """The crossing deck's cross rows (momwire#1223): each medium's
        midpoints observing the other medium's part of every basis, through
        `_crossing_fill.point_observer_block`. Returned as a full (N, N) to
        ADD to the class fill, in its convention (measured: ratio 1 to the
        free-space field tensor at eps~ = 1).

        `into` (the (N, N) class fill): each direction's rows are added to
        it in place and `into` is returned. The two directions' rows
        partition the matrix's (`below` and its complement), so this is the
        same one addition per element as `into += rows`, without the (N, N)
        `rows` beside it (momwire#1267), and since momwire#1224 perf item 5
        without even a direction's (n_obs, N) rows: each observer chunk is
        added as `point_observer_block` finishes it (`into_rows`)."""
        ctx = self._crossing_context(geom, seg_view, medium)
        a_idx = np.nonzero(~below)[0]
        b_idx = np.nonzero(below)[0]
        ax_a = _crossing_fill.axis_data(ctx, a_idx)
        ax_b = _crossing_fill.axis_data(ctx, b_idx)
        centres = np.asarray(geom["seg_centers"])
        tangents = np.asarray(geom["seg_tangents"])
        n = int(geom["n_segs"])
        if into is None:
            out = np.zeros((n, n), dtype=np.complex128)
        if obs_rows is not None:
            # A row-compact `into` (momwire#1912): only its observers, each
            # added at its compact row. The sources stay every segment.
            obs_rows = np.asarray(obs_rows, dtype=np.int64)
            row_of = np.full(n, -1, dtype=np.int64)
            row_of[obs_rows] = np.arange(obs_rows.size, dtype=np.int64)
        for obs, src, above in ((a_idx, ax_b, True), (b_idx, ax_a, False)):
            dst_rows = obs
            if obs_rows is not None:
                obs = obs[row_of[obs] >= 0]
                dst_rows = row_of[obs]
                if obs.size == 0:
                    continue
            if into is None:
                out[obs] = _crossing_fill.point_observer_block(
                    ctx, centres[obs], tangents[obs], src, observers_above=above
                )
            else:
                # Straight into `into`'s rows, chunk by observer chunk, with
                # no (n_obs, N) block beside it (momwire#1224 perf item 5).
                _crossing_fill.point_observer_block(
                    ctx,
                    centres[obs],
                    tangents[obs],
                    src,
                    observers_above=above,
                    into=into,
                    into_rows=dst_rows,
                )
        return out if into is None else into

    def _class_block(self, geom, keep, idx, k, medium, eta, cos_shape, plan):
        """One medium's (3, n, n) block of a mixed deck, whole: its
        `_class_bands` stacked. The fill no longer holds this (momwire#1224
        fuses the bands straight into Z's rows); it is the reference those
        bands are gated against."""
        n = idx.size
        out = [np.empty((n, n), dtype=np.complex128) for _ in range(3)]
        for _s, _e, row, D in self._class_bands(
            geom, keep, idx, k, medium, eta, cos_shape, plan
        ):
            for dst, d in zip(out, D):
                dst[row : row + d.shape[0]] = d
        return out

    def _class_bands(
        self, geom, keep, idx, k, medium, eta, cos_shape, plan, obs_idx=None
    ):
        """One medium's block of a mixed deck, band by observer band: its own
        sources seen at its own midpoints, at its own (k, eta), with its own
        ground — `Φ − (coef·Φ_img − S)`, the single-medium band loop's
        composition.

        Yields `(s, e, row, D)`: global observer rows s..e−1, which are class
        rows row..row+e−s−1 (a band never leaves a contiguous run of the
        class), and `D`, three (e − s, n) arrays over the class's n sources
        in `idx` order. The consumer places them (`_assemble_Z_mixed`) and
        must drop `D` before asking for the next band, or two bands coexist.

        The sources are restricted by handing `_field_tensor` a geometry whose
        `seg_h` is the class's (it is read for sources only) and the class's
        centres/tangents; the observers stay the whole geometry's rows, walked
        in the class's contiguous runs, so the radius and every observer-side
        table is the one the whole-deck fill would use.

        `obs_idx` (momwire#1912): walk only these of the class's observers
        (sorted, a subset of `idx`); `row` then counts along them. The
        sources are the class's whole `idx` either way.
        """
        gz = self.ground_z
        seg_c = geom["seg_centers"]
        seg_t = geom["seg_tangents"]
        geom_src = dict(geom)
        geom_src["seg_h"] = np.asarray(geom["seg_h"])[idx]
        src_c = np.asarray(seg_c)[idx]
        src_t = np.asarray(seg_t)[idx]
        img_c = _ground_mirror.mirror_positions(src_c, gz)
        img_t = _ground_mirror.mirror_tangents(src_t)
        cls_geom = self._class_geom(geom, keep)
        fg = _field_ground.field_ground_for(
            self,
            cls_geom,
            k,
            self.omega,
            medium=medium,
            r1_below=plan.get("r1_below") if medium is not None else None,
            eta=eta,
        )
        if fg is None or fg.mode != "compose":  # pragma: no cover - lower medium
            raise AssertionError("a mixed deck's ground is Sommerfeld's")
        rem = fg.remainder(cos_shape=cos_shape)
        coef = fg.image_coefficient
        n = idx.size
        # Bands of at most `chunk` observer rows, budgeted like the
        # single-medium fill's (`_fill_row_bytes`, over the class's n
        # sources). A class's runs are whole wires, so on a buried radial
        # field one run is nearly the whole class, and walking runs whole
        # held Φ, the image and the remainder as full (3, n, n) blocks at
        # once beside `out`: the point-matched BRV's peak (#1224, 1.8 GB
        # traced at n ≈ 2800 against B-spline's 0.9 GB). Every output
        # element is its own observer's, so the block is the same at any
        # band height; small classes keep one band, as the fill does.
        chunk = (
            n
            if n < _DENSE_ASSEMBLY_THRESHOLD
            else _schedule.mb_rows(self.swept_mem_mb, self._fill_row_bytes(n))
        )
        row = 0
        # The class's contiguous runs cut into `chunk`-row bands, one
        # checkpoint per band, called by the walk at the top of each band
        # (momwire#1337 phase 2). The walk is lazy, so that checkpoint fires
        # after the consumer has dropped the previous band, as before.
        walk = idx if obs_idx is None else obs_idx
        for s, e in _schedule.chunks(_schedule.runs(walk), chunk, self._checkpoint):
            band = (s, e)
            Phi = self._field_tensor(
                geom_src,
                k,
                src_centers=src_c,
                src_tangents=src_t,
                obs_rows=band,
                cos_shape=cos_shape,
                eta=eta,
            )
            img = self._field_tensor(
                geom_src,
                k,
                src_centers=img_c,
                src_tangents=img_t,
                obs_rows=band,
                cos_shape=cos_shape,
                eta=eta,
            )
            S = rem.replay(obs_centers=seg_c[s:e], obs_tangents=seg_t[s:e])
            D = []
            for P, Pi, Si in zip(Phi, img, S):
                Pi = np.array(Pi, dtype=np.complex128)
                np.multiply(coef, Pi, out=Pi)
                Pi -= Si
                # `P − Pi` into Pi's own (fresh) storage: the same ufunc on
                # the same operands as the `P - Pi` this block always wrote.
                np.subtract(P, Pi, out=Pi)
                D.append(Pi)
            Phi = img = S = P = Pi = Si = None
            yield s, e, row, D
            D = None
            row += e - s

    @staticmethod
    def _wire_of_seg(geom):
        """(n_segs,) int array mapping segment index → wire index."""
        firsts = np.asarray(geom["wire_first"], dtype=np.int64)
        lasts = np.asarray(geom["wire_last"], dtype=np.int64)
        return np.repeat(np.arange(firsts.shape[0]), lasts - firsts + 1)

    def _seg_radius(self, geom):
        """(n_segs,) per-segment radius (`_wire_spec.seg_radius`), off this
        geometry's `wire_first` / `wire_last` (it carries no `seg_offsets`)."""
        firsts = np.asarray(geom["wire_first"], dtype=np.int64)
        lasts = np.asarray(geom["wire_last"], dtype=np.int64)
        return _wire_spec.seg_radius(self._radius_per_wire, lasts - firsts + 1)

    def _obs_window_kwargs(self, geom, obs_rows):
        """`obs_*` overrides that restrict `_field_components` to observer
        rows `obs_rows = (i0, i1)`; `{}` when unwindowed, so the numpy
        reference path's unchunked call keeps its exact pre-#332 argument
        list. `obs_radius` has to travel with the centres: it defaults to
        the FULL (N, 1) per-observer column, which would broadcast against
        a windowed observer axis as a shape error (or, at N == chunk,
        silently against the wrong rows)."""
        if obs_rows is None:
            return {}
        win = slice(*obs_rows)
        return {
            "obs_centers": geom["seg_centers"][win],
            "obs_tangents": geom["seg_tangents"][win],
            "obs_radius": (
                None
                if self._uniform_radius is not None
                else self._seg_radius(geom)[win][:, None]
            ),
        }

    def _a_rows_kw(self, geom, win):
        """`{"a_rows": ...}`, the observer radius of each row in `win` for the
        tensors' per-row radius (momwire#1905 item 2): the values
        `_radius_runs` hands out one run at a time, so a row's radius is the
        same double either way. The scalar `a` beside it is then unread."""
        return {
            "a_rows": np.ascontiguousarray(
                self._seg_radius(geom)[win], dtype=np.float64
            )
        }

    def _radius_runs(self, geom, obs_rows=None):
        """Contiguous constant-radius observer-row runs, as (start, stop,
        radius) triples — the per-run dispatch unit that serves mixed
        per-wire radii through the scalar-radius C++ field kernels
        (stevenmburns/momwire#147). Segments are wire-contiguous, so the
        number of runs is at most the number of wires.

        `obs_rows = (i0, i1)` clips the runs to one observer-row chunk of
        the #332 fill. Runs and chunks are both contiguous, so the
        intersection is again a set of runs; the kernel still sees every
        (row, source) pair exactly once, under the same scalar radius,
        so splitting a run across chunk boundaries changes no arithmetic."""
        a_seg = self._seg_radius(geom)
        bounds = np.flatnonzero(np.diff(a_seg)) + 1
        starts = np.concatenate(([0], bounds))
        stops = np.concatenate((bounds, [a_seg.shape[0]]))
        runs = [(int(s), int(e), float(a_seg[s])) for s, e in zip(starts, stops)]
        if obs_rows is None:
            return runs
        i0, i1 = obs_rows
        return [(max(s, i0), min(e, i1), a) for s, e, a in runs if s < i1 and e > i0]

    def _apply_loading(self, G, geom, seg_view, k, medium=None, obs_rows=None):
        """NEC's impedance boundary condition, in place; no-op when loading
        is off. The system point-matches E_scat(n) = −E_app(n) at segment
        centres; a distributed series impedance changes the wire surface
        condition to E_scat(n) − Z'_w(n)·I(n) = −E_app(n), so subtract
        Z'·(current of basis j at segment n's centre) = Z'·σ(A+C) from
        G[n, j] over the basis-support entries. (Contrast the Galerkin
        overlap loading in `BSplineSolver._apply_loading` — same physics,
        each entering through its own testing scheme.)

        Below the interface (momwire#1222) two things change, both SG's
        (#1156) in this testing's form:

        * the loading is read at the solve's REAL ω — `medium.k_p·c` — never
          at k_m·c, which is not a frequency; the centre current σ·AC is the
          view's own, so a stitched view's buried entries are already at k_m;
        * a JACKETED buried wire adds #1154's charge-side term (and a lossy
          jacket adds #765's through the same `zq`, in either medium). Its local
          potential dS'·q, q = −(1/jω)·dI/dl, is the field zq·I″ with
          zq = dS'/(jω); SG tests it by parts as zq·∫f_i′f_j′, whose pointwise
          form is −zq·f_j″. On the three-term shape f″(0) = −k²·σC, so
          G[n, j] −= zq·k²·σC at each entry's own k.
        """
        if not self._loading_active:
            return G
        if medium is None:
            medium = self._active_medium
        omega = (k if medium is None else medium.k_p) * self.c
        # (n_segs,) Z_s(ω), zeros where switched off — the shared spec layer
        # (momwire#428); this method's share is the boundary condition below.
        spec = _wire_loading.loading_for(self, omega, geom)
        z_seg = spec.z_seg
        starts = seg_view["starts"]
        n_segs = geom["n_segs"]
        rows = np.repeat(np.arange(n_segs, dtype=np.int64), starts[1:] - starts[:-1])
        cols = seg_view["jbasis"]
        i_center = seg_view["sigma"] * seg_view["AC"]  # not A + C (#606)
        if obs_rows is not None:
            # The row-compact fill (momwire#1912): the entries on its rows,
            # written where each row lives. The same products, so the same
            # numbers the dense fill subtracts there.
            return self._apply_loading_compact(
                G, seg_view, k, spec, rows, cols, i_center, obs_rows, n_segs
            )
        # Each (seg, basis) pair is unique in seg_view (see _basis_coefs),
        # so plain fancy-index subtraction is exact.
        G[rows, cols] -= z_seg[rows] * i_center
        if spec.zq_seg is not None:
            k_e = np.asarray(seg_view["k_entry"]) if "k_entry" in seg_view else k
            G[rows, cols] -= (
                spec.zq_seg[rows] * (k_e * k_e) * seg_view["sigma"] * seg_view["C"]
            )
        return G

    @staticmethod
    def _apply_loading_compact(
        G, seg_view, k, spec, rows, cols, i_center, obs_rows, n_segs
    ):
        """`_apply_loading` on a row-compact G (momwire#1912)."""
        row_of = np.full(int(n_segs), -1, dtype=np.int64)
        row_of[np.asarray(obs_rows, dtype=np.int64)] = np.arange(
            len(obs_rows), dtype=np.int64
        )
        keep = row_of[rows] >= 0
        r, c = rows[keep], cols[keep]
        G[row_of[r], c] -= spec.z_seg[r] * i_center[keep]
        if spec.zq_seg is not None:
            k_e = np.asarray(seg_view["k_entry"]) if "k_entry" in seg_view else k
            if np.ndim(k_e):
                k_e = k_e[keep]
            G[row_of[r], c] -= (
                spec.zq_seg[r]
                * (k_e * k_e)
                * seg_view["sigma"][keep]
                * seg_view["C"][keep]
            )
        return G

    @_wire_spec.reads_input_wires("loss")
    def wire_loss_power(self, coeffs, omega=None):
        """Power dissipated in the wire — its metal and its jacket — from a
        solve's coeffs.

        P_wire = ½ Σ_w Re[Z'_w(ω)] · Σ_{s∈w} ∫|I_s(ξ)|² dξ — the physical
        ∫R'(l)·|I(l)|² dl readout, same contract as the BSpline family's.
        On each segment the current is the single aggregated three-term
        shape I_s(ξ) = P + Q·sin(kξ) + R·cos(kξ) (α-weighted sums of the
        per-basis σA/B/σC entries), so the integral over ξ ∈ [−h/2, h/2]
        is closed-form:

            ∫|I|² = |P|²h + 2Re(P·R̄)·(2/k)sin(kh/2)
                    + |Q|²(h/2 − sin(kh)/2k) + |R|²(h/2 + sin(kh)/2k)

        (P–Q and Q–R cross terms vanish by parity). EVALUATED in the
        cancellation-free spelling of that same integral (momwire#1323, the
        readout's share of #1283): on a short segment P and R grow like
        1/(kh)² with opposite signs while P + R stays O(1), so the literal
        sum adds terms of size (1/kh)⁴·h to return one of size h, and on a
        crossing node's sliver wing the loss power was rounding. With
        U = P + R taken from the closed-form `AC` (never σA + σC) the shape
        is U + Q·sin kξ + R·(cos kξ − 1) and

            ∫|I|² = |U|²h + 2Re(U·R̄)·∫(cos kξ − 1)
                    + |Q|²·∫sin² kξ + |R|²·∫(cos kξ − 1)²,

        each integral itself spelled without subtraction
        (`_abs_shape_integrals`).

        A lossless jacket contributes nothing; one with tan δ > 0
        (momwire#765) adds its dielectric loss
        ½·Re(zq_loss,w)·Σ_{s∈w} ∫|I_s′(ξ)|² dξ, with
        I′ = k·(Q·cos kξ − R·sin kξ) and so, by the same parity,

            ∫|I′|² = k²·[|Q|²·∫cos² kξ + |R|²·∫sin² kξ].

        Returns (total_watts, per_wire_watts ndarray (n_wires,)).
        """
        n_w = len(self.wires_polylines)
        per_wire = np.zeros(n_w, dtype=np.float64)
        if not self._loading_active:
            return 0.0, per_wire
        if omega is None:
            omega = self.omega
        geom = self._build_geometry()
        if self.ground_z is not None:
            below = self._below_segments(geom)
            if below.any():
                return self._buried_wire_loss_power(coeffs, float(omega), geom, below)
        k = omega / self.c
        seg_view = self._basis_coefs(geom, k)
        n_segs = geom["n_segs"]
        h = np.asarray(geom["seg_h"], dtype=np.float64)

        starts = seg_view["starts"]
        rows = np.repeat(np.arange(n_segs, dtype=np.int64), starts[1:] - starts[:-1])
        alpha_e = np.asarray(coeffs)[seg_view["jbasis"]]
        U = np.zeros(n_segs, dtype=np.complex128)
        Q = np.zeros(n_segs, dtype=np.complex128)
        R = np.zeros(n_segs, dtype=np.complex128)
        np.add.at(U, rows, alpha_e * seg_view["sigma"] * seg_view["AC"])
        np.add.at(Q, rows, alpha_e * seg_view["B"])
        np.add.at(R, rows, alpha_e * seg_view["sigma"] * seg_view["C"])

        i_g, i_ss, i_gg, i_cc = _abs_shape_integrals(k, h)
        int_abs_i2 = (
            np.abs(U) ** 2 * h
            + 2.0 * np.real(U * np.conj(R) * np.conj(i_g))
            + np.abs(Q) ** 2 * i_ss
            + np.abs(R) ** 2 * i_gg
        )
        # zeros where switched off
        r_w = np.real(_wire_loading.loading_for(self, omega).z_wire)
        wire_of = self._wire_of_seg(geom)
        np.add.at(per_wire, wire_of, 0.5 * r_w[wire_of] * int_abs_i2)
        zq_loss = _wire_loading.jacket_loss_charge(self, omega)
        if zq_loss is not None:
            int_abs_di2 = (k * k) * (np.abs(Q) ** 2 * i_cc + np.abs(R) ** 2 * i_ss)
            np.add.at(per_wire, wire_of, 0.5 * np.real(zq_loss)[wire_of] * int_abs_di2)
        return float(per_wire.sum()), per_wire

    def _buried_wire_loss_power(self, coeffs, omega, geom, below):
        """`wire_loss_power` on a deck with a buried segment, read in the
        basis the solve actually used (momwire#1156; on the base since
        momwire#1222).

        The air readout rebuilds the shapes at k = ω/c and integrates |I|²
        with the real-k closed form. Neither holds below the interface: the
        solve's shapes there are written at the complex k_m (the whole deck
        inside `_operating_medium`, or per entry on a mixed deck's stitched
        view). So this rebuilds the SAME view the fill built and integrates

            ∫|P + Q·sin kξ + R·cos kξ|² dξ   over ξ ∈ [−h/2, h/2]

        for complex k with conj(f) = P̄ + Q̄·sin k̄ξ + R̄·cos k̄ξ. The odd
        products vanish by parity; with I(c) = ∫cos cξ dξ = h·sinc(ch/2π),

            = |P|²h + 2·Re[P·R̄·I(k̄)]
              + ½|Q|²·[I(k − k̄) − I(k + k̄)] + ½|R|²·[I(k − k̄) + I(k + k̄)],

        which is the air closed form term for term at real k
        (I(0) = h, I(2k) = sin(kh)/k). Evaluated, like the air readout, as
        the shape U + Q·sin kξ + R·(cos kξ − 1) with U from the closed-form
        `AC` and `_abs_shape_integrals`' cancellation-free integrals
        (momwire#1323): the buried side is where a crossing node's sliver
        wing lives. A lossy jacket's term (momwire#765) integrates |I′|²,
        I′ = k·(Q·cos kξ − R·sin kξ), the same way:

            = |k|²·{ |Q|²·∫|cos kξ|² + |R|²·∫|sin kξ|² }.
        """
        medium = _crossing_fill.buried_medium(
            self.ground_eps, omega, self.eps, omega / self.c
        )
        if self._is_mixed(geom):
            seg_view = self._mixed_view(geom, below, medium)
            k_seg = np.where(below, medium.k_m, medium.k_p).astype(np.complex128)
        else:
            seg_view = self._basis_coefs(geom, medium.k_m)
            k_seg = np.full(int(geom["n_segs"]), medium.k_m, dtype=np.complex128)
        n_segs = int(geom["n_segs"])
        h = np.asarray(geom["seg_h"], dtype=np.float64)
        starts = seg_view["starts"]
        rows = np.repeat(np.arange(n_segs, dtype=np.int64), np.diff(starts))
        alpha_e = np.asarray(coeffs)[seg_view["jbasis"]]
        U = np.zeros(n_segs, dtype=np.complex128)
        Q = np.zeros(n_segs, dtype=np.complex128)
        R = np.zeros(n_segs, dtype=np.complex128)
        np.add.at(U, rows, alpha_e * seg_view["sigma"] * seg_view["AC"])
        np.add.at(Q, rows, alpha_e * seg_view["B"])
        np.add.at(R, rows, alpha_e * seg_view["sigma"] * seg_view["C"])

        i_g, i_ss, i_gg, i_cc = _abs_shape_integrals(k_seg, h)
        int_abs_i2 = (
            np.abs(U) ** 2 * h
            + 2.0 * np.real(U * np.conj(R) * np.conj(i_g))
            + np.abs(Q) ** 2 * i_ss
            + np.abs(R) ** 2 * i_gg
        )
        per_wire = np.zeros(len(self.wires_polylines), dtype=np.float64)
        r_w = np.real(_wire_loading.loading_for(self, omega).z_wire)
        wire_of = self._wire_of_seg(geom)
        np.add.at(per_wire, wire_of, 0.5 * r_w[wire_of] * int_abs_i2)
        zq_loss = _wire_loading.jacket_loss_charge(self, omega)
        if zq_loss is not None:
            int_abs_di2 = np.abs(k_seg) ** 2 * (
                np.abs(Q) ** 2 * i_cc + np.abs(R) ** 2 * i_ss
            )
            np.add.at(per_wire, wire_of, 0.5 * np.real(zq_loss)[wire_of] * int_abs_di2)
        return float(per_wire.sum()), per_wire

    def _feed_segment_current(self, alpha, seg_view, feed_seg, xi=0.0):
        """Current at a point on a feed segment, `xi` metres from its centre.

        At the centre (``xi = 0``, every caller before momwire#648) this is
        I(s_local=0) = Σ_j α_j · σ_j · (A_jn + C_jn) over bases j whose
        support includes `feed_seg` — sin(k·0) = 0 drops B and cos(k·0) − 1
        drops the third shape, leaving the one coefficient. Off the centre the
        other two shapes come back and the full three-term value is evaluated.

        `xi` exists so the readout can follow a point gap that does not sit at
        a segment centre: under ``feed_model="point"`` the drive column IS this
        functional, and Y is symmetric only while the two stay the same point.
        """
        s = seg_view["starts"][feed_seg]
        e = seg_view["starts"][feed_seg + 1]
        # `AC`, not `A + C`: the sum of the two rounded coefficients has no
        # correct digits below kΔ ≈ 1e-4 (#606), and this current IS the
        # admittance the port algebra reads — the fill being well-scaled buys
        # nothing if the readout throws the digits away again.
        sig = seg_view["sigma"][s:e]
        amp = alpha[seg_view["jbasis"][s:e]]
        if xi == 0.0:
            return complex((amp * sig * seg_view["AC"][s:e]).sum())
        if "k_entry" in seg_view:
            # A buried or mixed deck's view (`_readout_view`): the shapes at
            # each entry's own k (see `_entry_k`). At a segment centre no
            # k-dependent shape survives, which is why only this branch asks.
            f = _basis_value(
                sig * seg_view["AC"][s:e],
                seg_view["B"][s:e],
                sig * seg_view["C"][s:e],
                _entry_k(seg_view, s, e, self.k),
                xi,
            )
            return complex((amp * f).sum())
        # cos(kξ) − 1 spelled as −2sin²(kξ/2), the same well-scaled shape set
        # the fill and `_basis_value` use (#203/#606).
        _sin = cmath.sin if _complex_k(self.k) else math.sin  # #980
        half = _sin(0.5 * self.k * xi)
        return complex(
            (
                amp
                * (
                    sig * seg_view["AC"][s:e]
                    + seg_view["B"][s:e] * _sin(self.k * xi)
                    - 2.0 * sig * seg_view["C"][s:e] * half * half
                )
            ).sum()
        )

    def _port_count(self):
        """Ports `compute_port_solution` returns — the configured gap feeds
        and nothing else (this family refuses `junction_ports`, #177)."""
        return len(self.feeds)

    def _feed_drive_vector(self, geom):
        """`(v, voltages)`: the RHS for the configured feed voltages, Eq 187's
        Σ_i V_i · (-1/h_i) · e_{feed_i}, and the voltages themselves.

        k-independent — it only needs segment lengths — which is why the
        sweeps hoist it out of their loops. Shared by `compute_impedance` and
        `compute_impedance_swept` so the drive convention has one home (#252).
        """
        voltages = np.array([v for _, _, v in self.feeds], dtype=np.complex128)
        v = np.zeros(geom["n_segs"], dtype=np.complex128)
        for fi, V_i in zip(geom["feed_segs"], voltages):
            v[fi] += -V_i / geom["seg_h"][fi]
        return v, voltages

    def _feed_impedances(self, alpha, geom, seg_view, voltages):
        """Per-feed driving-point impedance V_i / I_i off a solved `alpha`,
        scalar at a single feed (back-compat). The readout half of the port
        algebra `compute_impedance` and its sweep share (#252)."""
        feed_currents = np.array(
            [
                self._feed_segment_current(alpha, seg_view, fi)
                for fi in geom["feed_segs"]
            ],
            dtype=np.complex128,
        )
        z_per_feed = port_impedances(voltages, feed_currents)
        return z_per_feed[0] if len(self.feeds) == 1 else z_per_feed

    def compute_impedance(self):
        """Return (Z_drive, alpha). With a single feed, Z_drive is a scalar
        V/I (back-compat). With N feeds, Z_drive is a length-N complex
        array of per-feed driving-point impedances V_i / I_i — the RHS is
        built as Σ_i V_i · (-1/h_i) · e_{feed_i} (linear superposition of
        Eq 187 delta-gap sources).
        """
        refuse_undriven([v for _, _, v in self.feeds])  # momwire#1164
        if self._rotational_map is not None:
            return self._compute_impedance_rotational()
        geom = self._build_geometry()
        self._checkpoint()  # after geometry, before the field-tensor fill
        # The whole solve inside the medium (momwire#1222): a wholly-buried
        # deck fills at k_m / eta_m. Air, and a mixed deck (two k live),
        # enter unchanged.
        with self._operating_medium(geom) as medium:
            G, seg_view = self._assemble_Z(geom, self.k, self._medium_eta(medium))
        v, voltages = self._feed_drive_vector(geom)
        self._checkpoint()  # after assembly, before the dense LU solve
        # Factor Gᵀ in place: G.T is an F-ordered view of the C-ordered G,
        # so LAPACK's getrf overwrites it with zero copies (factoring G
        # directly would silently F-copy the whole matrix). trans=1 on the
        # factors then solves G·α = v. The factors — not the raw matrix —
        # are what gets stashed: the collocation G is not symmetric, so the
        # wire-loading adjoint oracle needs Gᵀw = r, which is the same
        # factorization at trans=0. One getrf serves both. An exactly
        # singular G raises, as every dense route does (momwire#1981).
        lu_piv = _lapack.lu_factor_strict(G.T, overwrite_a=True)
        alpha = _lapack.lu_solve(lu_piv, v, trans=1)

        Z_drive = self._feed_impedances(alpha, geom, seg_view, voltages)
        self.Z_factors = lu_piv  # LU of Gᵀ; adjoint solve = lu_solve(·, trans=0)
        return Z_drive, alpha

    def compute_y_matrix(self) -> np.ndarray:
        """Short-circuit admittance matrix [Y_sc] at the configured feeds.

        Y_sc[i, j] is the current flowing out of port i when port j is
        driven with V_j = 1 and every other port held at V_k = 0; invert
        to recover the open-circuit Z matrix for network analysis.
        Implementation mirrors `compute_impedance`: build G once, but
        solve with an N-column RHS where column j has unit excitation
        at port j's feed segment and zeros elsewhere. SinusoidalSolver
        uses Eq 187's delta-gap source which scales by `-1/h_i`; the
        Y matrix readout via `_feed_segment_current` already accounts
        for the basis arithmetic.

        This is the `y` field of `compute_port_solution()` and nothing
        else — see there for the per-port solution columns this throws
        away (#232).
        """
        return self.compute_port_solution().y

    def compute_port_solution(self) -> PortSolution:
        """Solve every port from ONE fill and ONE factorisation.

        Returns a `PortSolution` carrying `y` (identical to
        `compute_y_matrix()`), `coeffs` — column j is the segment-amplitude
        solution for a 1 V drive at port j with the others shorted — the
        per-port current readout `port_currents`, and the opaque `basis`
        handle. Ports are the configured gap feeds, in order; this solver
        rejects `junction_ports` at construction (#177: its basis enforces
        KCL identically, so a node-current port is outside its span), so
        there is nothing after the feeds.

        Drive convention is Eq 187's delta gap, which is why column j's
        right-hand side is `-1/h_j` at port j's feed segment rather than a
        bare 1: that scaling is INSIDE here, and a caller who wants the
        coefficients for an arbitrary excitation just forms `coeffs @ V`
        with V in volts. Ground models, wire loading and the extended
        thin-wire kernel all ride exactly as they do for
        `compute_y_matrix`; there are no extra preconditions.

        `basis` is stable across the ports of this one solution and NOT
        across solves — re-solve and the previous handle is stale.

        Under `rotational_symmetry=True` (momwire#1912) every port is solved
        from one row-compact sector fill instead, through each harmonic its
        columns excite; the returned object is the same shape and contract.
        """
        if self._rotational_map is not None:
            return self._compute_port_solution_rotational()
        geom = self._build_geometry()
        with self._operating_medium(geom) as medium:
            G, seg_view = self._assemble_Z(geom, self.k, self._medium_eta(medium))
            k_solve = self.k
        feed_segs = geom["feed_segs"]
        n_ports = len(feed_segs)
        n_segs = geom["n_segs"]

        # Column j: drive port j with V = 1 (RHS = -1/h_j at port j's
        # segment, 0 elsewhere). Stack all N columns and let LAPACK
        # do one LU + N back-subs.
        B = np.zeros((n_segs, n_ports), dtype=np.complex128)
        for j, fi in enumerate(feed_segs):
            B[fi, j] = -1.0 / geom["seg_h"][fi]
        # Gᵀ factored in G's own storage, solved with trans='T' (momwire#2071):
        # every fill writes G row-major, which LAPACK reads as Gᵀ, so one
        # dense matrix lives through the factor where `_lapack.solve`'s
        # Fortran copy made two (867 MB against the 806 MB bound of one Z +
        # 512 MB on the W8IO whip, N = 4392). Pivoting on Gᵀ moved the last
        # digits once against the copy's; the NEC-2 and NEC-4.2 sinusoidal
        # executables factor the same way (`port_solution`), so they stay
        # this route's bytes. G holds the factors afterwards.
        # Under `mixed_lu` (momwire#2125) the complex64 route may answer and
        # leave G intact; it is dropped here either way.
        with _lapack.mixed_lu_scope(self._mixed_lu):
            alphas = _lapack.solve_transposed(G, B)  # (n_segs, n_ports)
        del G

        Y = np.zeros((n_ports, n_ports), dtype=np.complex128)
        for j in range(n_ports):
            for i, fi in enumerate(feed_segs):
                Y[i, j] = self._feed_segment_current(alphas[:, j], seg_view, fi)
        return PortSolution(
            y=Y,
            coeffs=alphas,
            port_currents=Y,  # the same object: the readout IS the Y matrix
            basis=_SegmentBasis(geom=geom, seg_view=seg_view, k=k_solve),
        )

    def _port_solutions_swept(self, k_array):
        """Per-k `PortSolution` generator behind `compute_y_matrix_swept` and
        `compute_port_solution_swept` (#252).

        A plain loop over `compute_port_solution` — there is no batched
        assembly on this family, so the per-k core IS the single-k entry
        point and the swept Y cannot drift from the stacked single-k Y by so
        much as an ulp. The only work worth hoisting (the geometry build) is
        already cached on the instance.
        """
        with self._k_restored():
            for kk in np.asarray(k_array, dtype=float):
                self._checkpoint()  # top of each frequency iteration
                self._set_k(kk)
                yield self.compute_port_solution()

    def compute_impedance_swept(self, k_array):
        """Loop over wavenumbers. Per-call work that doesn't depend on k
        (geometry build, source-vector index, the set of bases that touch
        the feed segment) is lifted out of the loop so the per-k cost
        reduces to field-tensor + basis-coefs + assembly + solve. Together
        with the assemble_Z vectorization and the C++ field-tensor
        accelerator, this brings the n=21 sweep from ~70 ms to ~30 ms.

        Drive and readout come from `compute_impedance`'s own
        `_feed_drive_vector` / `_feed_impedances`, so the sweep carries no
        second copy of the port algebra (#252). What it does NOT do is call
        `compute_impedance` per k: that entry point factors Gᵀ in place and
        stashes the factors for the wire-loading adjoint oracle, and a sweep
        must not leave `Z_factors` pointing at a frequency the solver has
        already stepped away from.
        """
        # Up front, so an undriven deck refuses even at an empty sweep.
        refuse_undriven([v for _, _, v in self.feeds])  # momwire#1164
        k_array = np.asarray(k_array, dtype=float)
        n_feeds = len(self.feeds)
        if n_feeds == 1:
            z_out = np.zeros(k_array.shape[0], dtype=np.complex128)
        else:
            z_out = np.zeros((k_array.shape[0], n_feeds), dtype=np.complex128)
        if self._rotational_map is not None:
            # The sector route (momwire#1912) loops its own per-k entry, as
            # bspline's does: there is no k axis on its row-compact fill.
            with self._k_restored():
                for i, kk in enumerate(k_array):
                    self._checkpoint()  # top of each frequency iteration
                    self._set_k(kk)
                    z_out[i], _alpha = self._compute_impedance_rotational()
            return z_out
        geom = self._build_geometry()
        v, voltages = self._feed_drive_vector(geom)
        with self._k_restored():
            for i, kk in enumerate(k_array):
                self._checkpoint()  # top of each frequency iteration
                self._set_k(kk)
                with self._operating_medium(geom) as medium:
                    G, seg_view = self._assemble_Z(
                        geom, self.k, self._medium_eta(medium)
                    )
                # Gᵀ in G's storage, as `compute_port_solution` (momwire#2071).
                with _lapack.mixed_lu_scope(self._mixed_lu):
                    alpha = _lapack.solve_transposed(G, v)
                del G
                z_out[i] = self._feed_impedances(alpha, geom, seg_view, voltages)
        return z_out

    def _readout_view(self, geom):
        """The view a solution is READ through, built the way the solve built
        it (momwire#1159; on the base since momwire#1222, where the
        point-matched buried serve reads through it too).

        On a deck in air it is `_basis_coefs(geom, self.k)`. Off that deck the
        solve's basis is not air's, and reading its coefficients through air's
        view is a different basis — a wrong current with no failure:

        * wholly buried — the solve runs at k_m inside `_operating_medium`,
          while `self.k` outside it is air's;
        * mixed — the solve's view is `_stitch_basis_coefs`, each entry at
          its own medium's k (plus the node wings on a crossing deck, which
          `_with_crossing_wings` adds on the family that serves one).

        Measured on SG's mixed deck in soil A with both ports driven, before
        #1159: the buried wire's knot currents came out 96 % away from
        bspline's and did not move under refinement. Every view returned off
        the air path carries `k_entry`, which `_evaluate_basis_at_points`
        honours.
        """
        if self._is_mixed(geom):
            below = self._below_segments(geom)
            medium = self._fill_medium(geom)
            return self._mixed_view(geom, below, medium)
        medium = self._fill_medium(geom)
        if medium is None:
            return self._basis_coefs(geom, self.k)
        view = dict(self._basis_coefs(geom, medium.k_m))
        view["k_entry"] = np.full(np.asarray(view["A"]).shape[0], medium.k_m)
        return view

    def _mixed_view(self, geom, below, medium):
        """The basis view of a mixed deck, per medium: D2's stitch on a
        detached deck (no basis spans the interface), and on a crossing deck
        the two-k view (momwire#1223), whose node bases DO span it and carry
        the node condition. On the SG family the crossing view is the stitch
        plus the wings, since its node is C0 (`_crossing_node_in_basis`)."""
        if self._is_crossing(geom) and self._crossing_node_in_basis():
            return self._basis_coefs(geom, np.where(below, medium.k_m, medium.k_p))
        view = self._stitch_basis_coefs(geom, below, medium.k_p, medium.k_m)
        return self._with_crossing_wings(geom, view, below, medium)

    def _with_crossing_wings(self, geom, view, below, medium):
        """Hook: the crossing node's extra columns on a family whose node is
        C0 with wings (SG). Identity here: the point-matched node carries its
        condition in the basis and has no extra columns (momwire#1223)."""
        return view

    def _serves_crossing(self):
        """Whether this family fills a CROSSING junction (a buried wire
        joined to an above one in the plane). The point-matched lane does
        since momwire#1223 (#1220 stage 2): the node condition in the basis
        (the two-k recipe) and the cross rows at point observers
        (`_crossing_fill.point_observer_block`), within `_refuse_crossing_scope`."""
        return True

    @_wire_spec.reads_input_wires("per_wire")
    def currents_at_knots(self, alpha, s_array=None):
        """Per-wire complex current sampled at every mesh knot.

        Each basis j contributes (A_jn + B_jn sin(k·s_local) +
        C_jn cos(k·s_local))·σ_jn on every segment n in its support, with
        s_local measured from segment n's centre. The current at a knot
        between adjacent segments is the average of the right-edge value
        of the segment to its left and the left-edge value of the segment
        to its right (continuity makes them equal up to round-off; the
        average is the symmetric pick). Wire-endpoint knots use only the
        adjacent segment.

        When `s_array` is provided as a list of 1D arc-length arrays (one per
        wire), evaluates the basis sum at those arc positions instead of the
        mesh knots. Arc is measured from the wire's start (s=0) to its end
        (s=Σ h_seg). Samples that fall exactly on an interior knot return the
        symmetric average of the two adjacent segments (same as the default
        knot path); samples in the interior of a segment evaluate the basis
        directly on that segment.
        """
        alpha = np.asarray(alpha)
        geom = self._build_geometry()
        seg_view = self._readout_view(geom)
        seg_h = geom["seg_h"]
        n_wires = len(self.wires_polylines)

        # Pattern shared between both paths: each evaluation produces a
        # (segment, s_local) pair, a destination index in the flat output,
        # and a weight (1.0 for endpoints / interior samples, 0.5 each side
        # for interior-knot symmetric-average pairs). We batch them all up,
        # call `_evaluate_basis_at_points` once, then scatter-add into the
        # output. In the natural-tangent frame I = σA + B·sin(ks) + σC·cos(ks);
        # this lives inside `_evaluate_basis_at_points`. The earlier `σ` bug
        # (fixed 2026-06: multiplying the whole bracket by σ added a spurious
        # 2·B·sin(ks) at σ=−1 junction neighbours) is gone by construction.

        if s_array is None:
            # Per wire of M segs: M+1 knots. Each segment contributes two
            # edge evaluations — its left edge to the adjacent left knot,
            # its right edge to the adjacent right knot. The first seg's
            # left-edge and the last seg's right-edge hit wire endpoints
            # (weight 1.0); every other edge hits an interior knot shared
            # with another segment's edge, so each contributes weight 0.5.
            # Every wire's block at once (momwire#1916 part D), in the
            # per-wire order: its M left edges, then its M right edges.
            first = np.asarray(geom["wire_first"], dtype=np.int64)
            m_w = np.asarray(geom["wire_last"], dtype=np.int64) - first + 1
            knot_base = np.zeros(n_wires, dtype=np.int64)
            np.cumsum(m_w[:-1] + 1, out=knot_base[1:])
            wire_knot_offsets = [0, *np.cumsum(m_w + 1).tolist()]
            blk = np.zeros(n_wires + 1, dtype=np.int64)
            np.cumsum(2 * m_w, out=blk[1:])
            w_of = np.repeat(np.arange(n_wires, dtype=np.int64), 2 * m_w)
            p = np.arange(int(blk[-1]), dtype=np.int64) - blk[:-1][w_of]
            m_of = m_w[w_of]
            right = p >= m_of
            j = np.where(right, p - m_of, p)  # segment within the wire
            eval_seg = first[w_of] + j
            h_e = seg_h[eval_seg]
            eval_s = np.where(right, +0.5 * h_e, -0.5 * h_e)
            eval_target = knot_base[w_of] + j + right
            # 1.0 at a wire's two end knots, 0.5 at every shared one.
            ends = np.where(right, j == m_of - 1, j == 0)
            eval_weight = np.where(ends, 1.0, 0.5)

            I_evals = self._evaluate_basis_at_points(seg_view, eval_seg, eval_s, alpha)
            I_flat = np.zeros(wire_knot_offsets[-1], dtype=np.complex128)
            np.add.at(I_flat, eval_target, eval_weight * I_evals)
            return [
                I_flat[wire_knot_offsets[i] : wire_knot_offsets[i + 1]]
                for i in range(n_wires)
            ]

        # s_array path: per-wire, vectorized over the sample positions.
        # Each sample is either right on an interior knot (→ two evals,
        # weight 0.5 each, for the continuity-average) or interior to a
        # segment (→ one eval, weight 1.0).
        sampled = []
        for w_idx, sv in enumerate(s_array):
            sv = np.asarray(sv, dtype=np.float64)
            first = geom["wire_first"][w_idx]
            last = geom["wire_last"][w_idx]
            n_w_segs = last - first + 1
            wire_h = seg_h[first : last + 1]
            arc_at_knot = np.concatenate([[0.0], np.cumsum(wire_h)])
            wire_arc = float(arc_at_knot[-1])
            n_s = sv.shape[0]
            if n_s == 0:
                sampled.append(np.zeros(0, dtype=np.complex128))
                continue
            s_clip = np.clip(sv, 0.0, wire_arc)
            eps = 1e-12 * max(wire_arc, 1.0)
            knot_hit = np.searchsorted(arc_at_knot, s_clip)
            on_interior_knot = (
                (knot_hit > 0)
                & (knot_hit < n_w_segs)
                & (np.abs(s_clip - arc_at_knot[np.clip(knot_hit, 0, n_w_segs)]) <= eps)
            )
            non_knot_mask = ~on_interior_knot

            # Containing-segment evaluation for non-knot samples.
            seg_in_wire = np.searchsorted(arc_at_knot, s_clip, side="right") - 1
            seg_in_wire = np.clip(seg_in_wire, 0, n_w_segs - 1)
            nk_target = np.nonzero(non_knot_mask)[0]
            nk_seg_in_wire = seg_in_wire[non_knot_mask]
            nk_seg = first + nk_seg_in_wire
            nk_s = (s_clip[non_knot_mask] - arc_at_knot[nk_seg_in_wire]) - 0.5 * wire_h[
                nk_seg_in_wire
            ]
            nk_weight = np.ones(nk_seg.shape[0])

            # Two-sided evaluation for samples on an interior knot.
            k_target = np.nonzero(on_interior_knot)[0]
            k_idx = knot_hit[on_interior_knot]
            k_left_seg = first + k_idx - 1
            k_right_seg = first + k_idx
            k_left_s = +0.5 * seg_h[k_left_seg]
            k_right_s = -0.5 * seg_h[k_right_seg]
            k_weight = np.full(2 * k_target.shape[0], 0.5)

            all_seg = np.concatenate([nk_seg, k_left_seg, k_right_seg])
            all_s = np.concatenate([nk_s, k_left_s, k_right_s])
            all_target = np.concatenate([nk_target, k_target, k_target])
            all_weight = np.concatenate([nk_weight, k_weight])

            I_evals = self._evaluate_basis_at_points(seg_view, all_seg, all_s, alpha)
            I_out = np.zeros(n_s, dtype=np.complex128)
            np.add.at(I_out, all_target, all_weight * I_evals)
            sampled.append(I_out)
        return sampled

    def _slope_eval_points(self, geom, w_idx, sv):
        """``(segment, ξ)`` per sample on wire `w_idx`, with the knot
        tie-break :meth:`current_slopes` documents.

        Arc is clipped into the wire's own range and the containing span is
        `searchsorted(..., side="right") - 1`, so a sample sitting exactly on
        an interior knot takes the span to its RIGHT and the final knot falls
        back to the span on its left. `RazorSolver.current_slopes` picks the
        same two, and at ``degree == 1`` so does scipy's `BSpline` derivative
        — which is what lets the three families' readouts be compared without
        first asking which side each one chose.
        """
        seg_h = geom["seg_h"]
        first = geom["wire_first"][w_idx]
        last = geom["wire_last"][w_idx]
        n_w_segs = last - first + 1
        wire_h = seg_h[first : last + 1]
        arc_at_knot = np.concatenate([[0.0], np.cumsum(wire_h)])
        sv = np.clip(np.asarray(sv, dtype=np.float64), 0.0, float(arc_at_knot[-1]))
        seg_in_wire = np.clip(
            np.searchsorted(arc_at_knot, sv, side="right") - 1, 0, n_w_segs - 1
        )
        xi = (sv - arc_at_knot[seg_in_wire]) - 0.5 * wire_h[seg_in_wire]
        return first + seg_in_wire, xi

    def _slope_eval_points_all(self, geom, s_array, arc_at_knot, knot_off, m_w):
        """`_slope_eval_points` for every wire at once: `(segment, ξ,
        offsets)`, wire w's samples at ``offsets[w]:offsets[w+1]``.

        Each wire's `searchsorted` is one search over every wire's knots,
        keyed ``w + 1j·arc``: numpy orders complex values by real part, then
        imaginary, so a sample's rank among them is exactly its rank in its
        own wire's knots plus the knots of the wires before it. The clip, the
        span and ξ are then `_slope_eval_points`' expressions, element for
        element."""
        n_wires = len(s_array)
        sv = [np.asarray(v, dtype=np.float64).reshape(-1) for v in s_array]
        counts = np.fromiter((v.size for v in sv), dtype=np.int64, count=n_wires)
        offsets = [0, *np.cumsum(counts).tolist()]
        if offsets[-1] == 0:
            return np.zeros(0, dtype=np.int64), np.zeros(0), offsets
        flat = np.concatenate(sv)
        w_of = np.repeat(np.arange(n_wires, dtype=np.int64), counts)
        wire_end = arc_at_knot[knot_off[1:] - 1]
        flat = np.clip(flat, 0.0, wire_end[w_of])
        knot_w = np.repeat(np.arange(n_wires, dtype=np.float64), m_w + 1)
        keys = np.empty(arc_at_knot.size, dtype=np.complex128)
        keys.real[:] = knot_w
        keys.imag[:] = arc_at_knot
        query = np.empty(flat.size, dtype=np.complex128)
        query.real[:] = w_of
        query.imag[:] = flat
        rank = np.searchsorted(keys, query, side="right") - knot_off[:-1][w_of]
        seg_in_wire = np.clip(rank - 1, 0, m_w[w_of] - 1)
        knot = knot_off[:-1][w_of] + seg_in_wire
        first = np.asarray(geom["wire_first"], dtype=np.int64)
        seg = first[w_of] + seg_in_wire
        xi = (flat - arc_at_knot[knot]) - 0.5 * geom["seg_h"][seg]
        return seg, xi, offsets

    @_wire_spec.reads_input_wires("per_wire")
    def current_slopes(self, coeffs, s_array=None):
        """Per-wire ``dI/ds`` — the solved current's arc-length derivative.

        The twin of :meth:`currents_at_knots`, with the same signature and
        the same two calling conventions as
        :meth:`~momwire.bspline.BSplineSolver.current_slopes` and
        :meth:`~momwire.razor.RazorSolver.current_slopes`: a list of 1-D
        complex arrays, one per wire in ``wires_polylines`` order, at the mesh
        knots (``s_array=None``) or at the per-wire arc positions given,
        clipped into the wire's own arc range.

        **Why it exists** (momwire#497, and momwire#611 for this family): the
        linear charge density a NEC printout reports is ``q = -(1/jω)·dI/ds``
        at each element's centre, and the EZNEC seam reads it through this
        method rather than differencing two current samples.  Until it existed
        here, every family in this branch of the roster refused that dialect
        on a missing attribute.

        Here the derivative is CLOSED FORM and exact: the basis is
        ``{1, sin kξ, cos kξ}`` per segment, so ``dI/ds`` is another
        combination of the same three coefficients rather than anything
        differenced — see :meth:`_evaluate_basis_slope_at_points` for the
        expression and for why it is better conditioned at small k·Δ than the
        value it differentiates.

        ``ξ`` is measured from a segment's centre and increases with the
        wire's own arc, so ``dI/dξ`` IS ``dI/ds`` — no chain rule and no
        re-signing.  A junction neighbour's σ = −1 is a coefficient sign
        inside the shape, not a reversal of the coordinate, and it is carried
        by the same term that carries it in the value (momwire#203).

        A sample taken exactly on a knot has to pick a side, and this picks
        the span to the RIGHT — the left span at the final knot — which is
        `RazorSolver.current_slopes`' tie-break and scipy's at ``degree ==
        1``, so a caller cannot tell the three implementations apart by their
        choice.  On THIS family the choice is unobservable anyway, and that
        is worth saying because it is not true of either twin: NEC-2's basis
        matches the current AND its derivative at every segment junction
        (Eqs 43-64), so ``dI/ds`` is CONTINUOUS across an interior knot here
        — measured at 5e-10 of the peak slope, on meshes from N = 11 to 161
        and across a two-wire junction whose segment lengths differ 3:7.  A
        razor tent expansion jumps 27-53 % at the same knots, because
        piecewise-linear current has piecewise-constant slope.  Same readout,
        same contract, genuinely different smoothness: the charge density
        this family reports is continuous where razor's is a staircase, and
        a consumer comparing two printouts is comparing that too.

        The seam asks for element CENTRES regardless, which is the honest
        thing to ask for on any of the three.
        """
        alpha = np.asarray(coeffs)
        geom = self._build_geometry()
        seg_view = self._readout_view(geom)
        seg_h = geom["seg_h"]
        n_wires = len(self.wires_polylines)

        first = np.asarray(geom["wire_first"], dtype=np.int64)
        m_w = np.asarray(geom["wire_last"], dtype=np.int64) - first + 1
        # Each wire's `arc_at_knot`, concatenate([[0.0], cumsum(wire_h)]),
        # for every wire at once (`_mesh_walk.segmented_cumsum` is each
        # slice's cumsum, bit for bit).
        knot_off = np.zeros(n_wires + 1, dtype=np.int64)
        np.cumsum(m_w + 1, out=knot_off[1:])
        seg_off = np.zeros(n_wires + 1, dtype=np.int64)
        np.cumsum(m_w, out=seg_off[1:])
        w_of_seg = np.repeat(np.arange(n_wires, dtype=np.int64), m_w)
        wire_segs = first[w_of_seg] + (
            np.arange(int(seg_off[-1]), dtype=np.int64) - seg_off[:-1][w_of_seg]
        )
        arc_at_knot = np.zeros(int(knot_off[-1]), dtype=np.float64)
        not_head = np.ones(arc_at_knot.size, dtype=bool)
        not_head[knot_off[:-1]] = False
        arc_at_knot[not_head] = _mesh_walk.segmented_cumsum(seg_h[wire_segs], seg_off)

        if s_array is None:
            # Every knot of every wire, in the same per-wire layout
            # `currents_at_knots` returns.
            s_array = [arc_at_knot[a:b] for a, b in zip(knot_off[:-1], knot_off[1:])]

        # One batched evaluation for the whole structure: the per-wire walk
        # only decides WHERE, which keeps the trig and the scatter-add single
        # calls however many wires there are.
        segs, xis, offsets = self._slope_eval_points_all(
            geom, s_array, arc_at_knot, knot_off, m_w
        )
        if offsets[-1] == 0:
            return [np.zeros(0, dtype=np.complex128) for _ in range(n_wires)]
        flat = self._evaluate_basis_slope_at_points(seg_view, segs, xis, alpha)
        return [
            np.asarray(flat[offsets[i] : offsets[i + 1]], dtype=np.complex128)
            for i in range(n_wires)
        ]
