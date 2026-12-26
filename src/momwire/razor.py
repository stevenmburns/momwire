"""Tent basis with razor-blade testing — the NEC-5 formulation twin.

NEC-5's Users Manual (§1) states its formulation: a linear (triangular)
current expansion tested by the mixed-potential method of Rao, Wilton and
Glisson — the E-field boundary condition enforced on *path integrals*
between the centroids of connected elements ("razor-blade" testing), NOT
the point matching of NEC-2/4 and NOT the Galerkin testing of momwire's
:class:`~momwire.bspline.BSplineSolver` at ``degree=1``. That single
difference in the testing rule is what produces NEC-5's slow O(1/N)
impedance walk (the momwire#890 / antennaknobs#896 finding); the manual
itself predicts slower convergence than a sinusoidal expansion.

This module is that formulation, written as a momwire solver so the walk is
reproducible without the NEC-5 binary. It is deliberately a *twin*, not an
improvement: the quadratures are converged, but the scheme's discretization
error is NEC-5's, so a fine mesh here walks the same way NEC-5's does.

Formulation
-----------
Unknowns are the interior knots of each wire — one unit tent Λ_n per
interior knot, rising linearly in arc length over the segment before the
knot and falling over the segment after, so the current vanishes at every
free wire endpoint — plus one junction tent per independent through-path
where wire ends meet (see "Junctions" below). Row m tests along the path
P_m that runs from the centroid of the segment before knot m, through the
knot, to the centroid of the segment after (two straight half-segments,
bent at the knot on a kinked wire):

    Z[m,n] = jωμ₀ · T1[m,n] − T2[m,n] / (jωε₀)

    T1[m,n] = ∫_{P_m} t̂(r) · A_n(r) dl        (A_n carries no μ₀)
    A_n(r)  = ∫ Λ_n(l') g(r,r') t̂(r') dl'
    T2[m,n] = ∫ Λ_n'(l') [ g(c_after, r') − g(c_before, r') ] dl'

with the thin-wire kernel g = exp(−jkR)/(4πR), R = sqrt(|r−r'|² + a²), the
source running along the segment *axis*, and Λ_n' the tent's ±1/h charge
doublet. T1 carries the tangent dot product (both tangents turn at a bend);
T2 does not. `g` is the REDUCED kernel by default and the EXTENDED one under
`extended_kernel=True` — see "The extended kernel" below, and note that the
kernel is an axis of its own: it does not change a single line of the
formulation above.

Excitation is NEC-5's EX-at-a-knot: the delta-gap voltage sits inside
exactly one testing path, so it lands entirely in that knot's row and the
solved tent coefficient at the feed knot *is* the drive-point current.

Junctions (momwire#309, unit 2)
-------------------------------
A junction is a point where wire ENDS coincide (within `_JUNCTION_TOL`),
including the single wire whose start and end coincide — a closed loop.
They are detected from the geometry; there is no junction spec to write.

K coincident ends carry K−1 independent through-currents, so a junction
gets K−1 extra bases. The first-listed end at the point is the reference
side A; every other end B_i gets one junction tent spanning A's terminal
segment and B_i's, rising linearly to 1 at the junction on both sides.
Its coefficient is the current flowing THROUGH the junction from A into
B_i, in amperes, and its row is the razor path centroid(A) → junction →
centroid(B_i) traversed in the direction of that flow. Because a wire may
join by either of its ends, each half carries a sign relative to the
wire's own arc direction; the charge doublet is then +1/h_A on A's
terminal segment and −1/h_B on B_i's, which is Kirchhoff's law written
into the basis rather than enforced by a constraint row. An interior-knot
tent is the K=2 junction tent of a wire split at that knot, exactly — the
split identities in `tests/test_razor_junctions.py` pin that.

Field readout and sweeps (momwire#309, unit 3)
------------------------------------------------
`currents_at_knots` reads the solved coefficients back as one current per
mesh knot per wire — see its docstring for how a junctioned end's current
is rebuilt from its tents' wing signs, since this formulation's junction
basis is not a per-wire end basis the way the retired triangular-family
solver's was. `element_currents` (the `_ElementCurrents` mixin) rides on
top of it. `compute_impedance_swept` / `compute_y_matrix_swept` solve a
batch of wavenumbers, sharing the wing/path stencils and the closed-form
static segment moments across the sweep (`_assemble_Z_prepare`) so only
the smooth kernel remainder and the ω-dependent prefactors are redone per
k; every solved point is still its own dense LU.

Ground (momwire#398 unit 2)
--------------------------
`ground_z` puts a perfectly conducting plane under the model. The fill
becomes `Z = Z_free − Z_image`: the same rows, the same testing paths and
the same tent basis, evaluated a second time against sources reflected
through the plane, subtracted once. The mirror itself comes from
`_potential_ground.PotentialGround` — this module writes no reflection of
its own, which is the point of the pilot `docs/design/solver-architecture.md`
§6 proposes: a ground method landing on a solver that never implemented
one. `_assemble_Z_from_prepared` carries the sign argument.

Finite ground (momwire#398 unit 4)
---------------------------------
`ground_eps` puts a reflection-coefficient (NEC `GN 0` style) ground under
the model instead, for wires standing CLEAR of the plane. It changes the
image block and nothing else: where the PEC fold contracts the mirrored
tangent table, the weighted one contracts a per-pair Fresnel weight w_A
that already carries that tangent dot inside it, and where the PEC fold
leaves the charge term unweighted, the weighted one scales the image
kernel at each testing-path endpoint by w_Φ. Both weights come from
`PotentialGround.weight_windows` — this module still writes no reflection
of its own — and the seams' single `Z = Z_free − Z_image` is untouched.

The weights are ω-dependent, which is the one schedule consequence: they
are built per solved wavenumber in `_assemble_Z_from_prepared`, while the
mirrored geometry and its static moments stay in the k-independent
`_assemble_Z_prepare` where unit 2 put them.

NEC-5 is not the oracle for this ground — its finite ground is Michalski
and carries a limit offset of its own — so the bar is cross-formulation
agreement with momwire's B-spline and sinusoidal solvers, in the shape
this formulation can honestly claim: the ground must not widen the
razor-vs-Galerkin gap that its own O(1/N) walk already opens in free
space. `tests/test_razor_refl_coef_ground.py` measures it.

Sommerfeld ground (momwire#398 unit 5)
--------------------------------------
`ground_model="sommerfeld"` puts the exact (NEC `GN 2` style) finite
ground under the model, again for wires standing CLEAR of the plane. It
is this solver's first COMPOSING ground — `PotentialGround.mode ==
"compose"` — and composing is the whole of what is new:

    Z = Z_free − (C₂·image + Q)

The first term needs no new code at all. C₂ = (ε̃−1)/(ε̃+1) arrives as
`weight_windows`' constant `(w_A, w_Φ)` pair, so unit 4's weighted fill
assembles the scaled exact image with the same two lines it uses for the
Fresnel one — the coefficient enters THROUGH the windows and is never
applied to a block. The second is the smooth remainder field Q, and it is
where the composing ground differs from the folding ones twice over:

* it is a FIELD, not a potential pair, so it takes no jωμ / 1/jωε
  prefactor and is summed into the image block AFTER those — inside
  `_assemble_Z_source_block`, before the seam's single minus, because
  `free − (C₂·img + Q) ≠ (free − C₂·img) − Q` in float64;
* its interpolation grid is measured in WAVELENGTHS, so unlike unit 4's
  weights (ω-dependent) it is k-dependent, and it may not cross the
  prepare/replay boundary in any form. Grid and source nodes are built per
  solved wavenumber, inside the producer `Remainder.field_windows` returns.

Razor's rows are path integrals, not Galerkin projections, so it cannot
consume `Remainder.evaluate`'s finished block; unit 5's shared-layer edit
is the operation underneath it, which hands back the remainder field of
each source segment's tent moments at an arbitrary observer set. The
`PulseSolver` probe (momwire#416) had independently asked for the same
thing. `tests/test_razor_sommerfeld_ground.py` carries the physics, and
the bar is again cross-formulation rather than NEC-5.

Ground CONTACT over a finite ground stays refused, over BOTH of them, and
momwire#282 is the reason: the fold hard-codes image coefficient 1, so the
grounded-end tent's lower wing — which IS that image — would take spurious
contact charge.

Ground contact (momwire#398 unit 3)
-----------------------------------
A wire END may lie IN the plane. Such an end keeps a degree of freedom
instead of being zeroed the way the tent basis zeroes a free end: its basis
is the junction tent between the wire and its own image — a monopole plus
its image IS a dipole — whose upper wing is the real contact segment and
whose lower wing is that segment mirrored. Only the upper wing is spelled
in the basis tables, because the fold already evaluates every basis against
the mirrored sources: the image wing arrives with the right shape, the
right direction (−M·t̂, parallel to the real current for a vertical
contact) and the opposite charge, so no net charge sits at the contact
point.

The grounded tent's testing path is the REAL half only, from the contact
point to the centroid of the contact segment, in the direction the current
leaves the plane. The image half of that path contributes the identical
number (the total field of a system that is its own image obeys
E(M·r) = −M·E(r), which is exactly the invariance the razor path integral
contracts), so taking the real half alone halves the row — and halving the
row is what makes the feed voltage the voltage of the base GAP rather than
of the equivalent dipole's whole gap. On that spelling a base-fed monopole
returns Z_dipole/2 to LU roundoff, which is the first gate in
`tests/test_razor_ground_contact.py`. The row's other endpoint is the
plane, where the folded scalar potential is identically zero, so the T2
term keeps only the segment-centroid end.

Wire loading (momwire#427)
--------------------------
A loaded wire's surface condition is E_tan = Z_s(l)·I(l) rather than
E_tan = 0, and razor tests the condition on a path, so the loading term is
the testing-path integral of Z_s against each tent:

    L[m, n] = ∫_{P_m} Z_s(l) Λ_n(l) dl,        Z = Z_free + L

In the wing idiom that is two numbers per shared segment — 3h/8 when the
path half and the tent ramp rise at the same end of the segment, h/8 when
they rise at opposite ends — times the σ·σ that dots the path's direction
with the current's. razor2p (`nec5_quadrature`) weights the same pairs by
the tents' Galerkin overlap instead, h/3 and h/6, because that is the
weighting licensed NEC-5 answers with at every mesh (momwire#2416, Steve
2026-12-18), and over the PEC plane its grounded tent's row takes half its
load, licensed NEC-5's answer there and not image theory's (momwire#2440).
`_loading_stencil` carries the full derivation, the sign's
oracle, the junction and grounded-end readings, the lane split's evidence,
and why the resulting L is symmetric while the field matrix is not.

DISTRIBUTED loading (`wire_conductivity`, `insulation_radius`,
`insulation_eps_r`, `insulation_loss_tangent`, `distributed_rlc`) is the
siblings' API verbatim, over
the same `_wire_loading` physics. LUMPED loads (`lumped_loads`, a sequence of
``(wire_index, arclength, impedance)``) are razor's own kwarg: the other
rows serve a lumped load as port algebra over a zero-volt gap a consumer
stamps afterwards, which this formulation does not take, but a delta in
Z_s at a knot collapses the integral above to a single diagonal entry — so
`Z_driven = Z_unloaded + Z_L` at the fed knot is exact here rather than
arranged. `wire_loss_power`
reads back the DISTRIBUTED dissipated watts (like the siblings');
`lumped_load_power` (momwire#433) reads back each load's own share.

The stencil is pure geometry and rides `_assemble_Z_prepare`; Z_s(ω) is
not (skin effect and insulation reactance both move with ω) and is built
per solved wavenumber beside the reflection-coefficient weights.

A jacket on a BURIED wire adds one more term, on the charge side rather
than the series side (momwire#1154): `_charge_stencil`, scaled per solved ω
by the shared `LoadingSpec.zq_seg` = ΔS′/(jω). A jacket with a loss
tangent (`insulation_loss_tangent`, momwire#765) adds its dielectric loss
through the same term, in either medium. It is absent on every deck
without a jacketed wire in the lower medium or a lossy jacket.

Per-wire radius (momwire#147)
-----------------------------
`wire_radius` takes a scalar or one radius per wire, the siblings' spelling.
The reduced kernel's a² is regularised with the SOURCE segment's radius, so
a fat/thin junction's tent takes each wing's own segment's radius and no
special case is written for it: the tent is two wings on two segments, and
each wing's moments were already computed against its own source column.
A uniform model keeps the scalar path and is bit-identical to it.

The convention is a choice, not an oracle finding — which is itself the
finding. On the only geometry where the two candidates diverge (a collinear
fat/thin STEP, where the perpendicular distance vanishes and a² is all
there is), source and observer conventions differ by ~1e-5 Ω at a 10:1
radius step against a 0.20 Ω twin-lane bar, so the licensed binary cannot
separate them. `_seg_moments_prepare` records the numbers and the reason
the source reading is taken.

The extended kernel (momwire#398 D1)
--------------------------------
`extended_kernel=True` swaps the reduced kernel for NEC's EXTENDED (tubular)
one on the pairs that are eligible for it. The default is False and the
reduced kernel, and an EK-off solve is bit-for-bit the answer this class
gave before the kernel existed, on every lane.

**Why the twin needs it.** The taper study of 2026-08-18 identified the
NEC-5 binary as extended-kernel EVERYWHERE — it has no `EK` card because its
formulation does not offer the choice — by driving Δ/a from 10 down through
0.5 along two independent paths and watching which side of the kernel gap
the binary's printed impedance sits on (α → 1.09 / 1.02, the binary within
4–9 % of the EK row across a 43–113 Ω gap). The control that removes
quadrature as the explanation is this class: `nec5_quadrature` running the
REDUCED kernel — NEC-5's own testing, basis and quadrature idiom — sits
32.3 Ω from the binary at Δ/a = 0.5 where the EK row sits 4.3 Ω away. So the
older refusal here ("NEC-5's formulation is the comparison target, and its
expansion is tested on the wire axis") had the basis, the testing and the
quadrature right and the KERNEL wrong: the expansion is indeed tested on the
axis, but the source it is tested against is a tube. The measurement
overturned the premise and the refusal fell with it.

**What it buys, measured** (the study's `fat` control — a uniform 25 mm
dipole at 14.2 MHz, the fattest section of Ward Harriman's 20:1 taper, fed
at NEC-5's own knot; the ladder gated to Δ/a ≥ 2 per momwire#248):

    row                    offset from NEC-5, N = 20 … 200      limit gap
    razor (reduced, n5q)   +0.02+0.06j … +0.58+0.54j Ω          1.400 Ω
    razor (EK, n5q)        +0.005+0.022j … +0.005+0.011j Ω      0.047 Ω

(the limit gap Richardson on the two finest gated rungs; extrapolated from
the study's N = 280/400 instead, outside the valid Δ/a domain, the two read
4.863 and 0.666 Ω — see `docs/design/solver-architecture.md` §6.13)

i.e. the EK row is a CONSTANT offset at the sharp `nec5_quadrature` bar
(dR spread 0.012 Ω, dX 0.021 Ω against 0.05 Ω) on the very deck where the
reduced row misses that bar — by 11× on these same gated rungs, and by 43×
on the study's full ladder to N = 400. **This is the twin claim, restored
on fat wire.** On THIN wire the two kernels agree and the reduced row remains
the twin it always was; the two statements do not compete, they partition
the domain by a/λ.

**The eligibility rule is the shared one and is not re-derived here.**
`_bspline_kernels._ek_axis_groups` labels every segment alike since
momwire#1368, so EVERY pair is extended, and a PAIR is extended iff its two
labels match. Unequal radii take NEC Eq 89's two-radius factor in its
transposed spelling — razor's R is regularised by the SOURCE's radius, so
the tube b is the OBSERVER's (`_EK.b_i`) — which tracks NEC-5's radius-step
response to its print resolution (#1368; before it the rule extended only
coaxial equal-radius pairs and Z jumped at the first bend angle and radius
ratio). That is the B-spline trunk's rule rather than
`SinusoidalSolver`'s per-END IND1/IND2 gating, and the reason is that this
formulation is mixed-potential: its rows are path integrals over arbitrary
(observer point, source segment) pairs, not per-end brackets, so the pair
rule is the precedent that fits. An observation point's label is the label
of the segment it LIES ON — the testing path's two halves run along the two
wing segments, so each half's quadrature points inherit that wing's label.

**Five things it composes with, and how:**

* **the two quadrature lanes.** The quadrature rule and the kernel are
  ORTHOGONAL axes and both lanes serve the kernel. `nec5_quadrature` decides
  where the testing path is sampled; `extended_kernel` decides what kernel is
  sampled there. Neither reads the other: the lane only changes how many
  observation points a path has (2 versus 2·`n_qp_path`), and the EK labels
  are attached per point either way. The four combinations are all live, and
  the one that is the FAT-WIRE TWIN is `extended_kernel=True,
  nec5_quadrature=True` — both of NEC-5's identifications at once.
* **the PEC and finite grounds.** The ground supplies mirrored GEOMETRY and
  never the kernel's opinion. Eligibility over a ground is one scan of the
  shared rule over the real segments STACKED ON the mirrored ones, so a
  vertical wire — whose image is coaxial with it and of equal radius — is one
  group and extends, which is NEC's own IND = 0 perpendicular-ground branch,
  while a horizontal wire and its image are merely parallel and do not.
  Scanning the two sets separately would declare every real/image pair
  coaxial and is the trap `BSplineSolver._ek_axis_labels` records.
* **ground CONTACT.** Nothing is written for it. The grounded tent's lower
  wing IS its own image, so it is extended exactly when the joint scan says
  the mirrored source is coaxial with the observer — which for the vertical
  contact that motivates the basis it is. The contact case needed no branch
  because the mirror policy already covers it.
* **per-wire radii.** Since momwire#1368 every pair extends across a radius
  step too, with the two-radius factor. (Before it, the rule refused to
  extend ACROSS a step — strictly more conservative than NEC, which still
  extends some cross-arm pairs at an `IND = 2` step — and that was visible
  as the one
  place the fat-wire constancy is not quite as sharp: on Ward's 10-step
  taper the same EK twin lane holds the 0.05 Ω bar to Δ/a ≳ 3 and runs
  1.6× over it (dX) at Δ/a = 2.1, against the uniform `fat` control's 0.021.
  The pair's radius IS the kernel call's own `a`, because eligibility
  requires the two to be equal.
* **loading.** Orthogonal, with no interaction at all: `L` is the testing-
  path integral of the conductor's surface impedance and lives outside the
  fold, so it neither sees the kernel nor is seen by it.

Scope
-----
Free space and all three grounds — PEC, reflection-coefficient and
Sommerfeld — either kernel, one polyline per wire. Ground contact is served
over PEC and over the SOMMERFELD ground (momwire#624); what stays refused
inside that column is contact under `refl-coef`, which is the whole tree's
refusal rather than this family's (momwire#282 stage 1, `_ground_spec`).
Refused too, with a message rather than silently
mismodelled, are the contacts that are not a wire end in the plane (an
interior anchor touching down, an edge lying in the plane, a wire dipping
below it). Only wire ENDS junction: a wire end touching another wire's
interior is not a contact here. A wire with a single segment is served
wherever either of its ends meets something — another wire, or the ground
plane — because such an end carries a tent, and two of them sharing one
segment are the two Lagrange bases an interior segment already carries.
Splitting a wire so that a one-segment piece falls out therefore reproduces
the unsplit wire exactly (momwire#608). One whose ends meet NOTHING is
refused: it carries no basis at all and would scatter nothing. The extended
kernel adds no combination hole of its own:
every capability this class serves — all three grounds, contact, junctions,
loading, mixed radii, both quadrature lanes, swept solves — is served with
it on, and each is gated with it on.
"""

from dataclasses import dataclass
import functools
import os
import threading
import warnings

import math

import numpy as np

from ._far_readout import _libm
from . import _point_gap
from . import (
    _below_geometry,
    _below_interface,
    _bend_exact_kernel,
    _feed_snap,
    _fill_report,
    _ground_refl,
    _ground_spec,
    _lapack,
    _load_power,
    _medium_spec,
    _crossing_fill,
    _exact_kernel,
    _exact_kernel_seam,
    _exact_kernel_series,
    _features,
    _near_interface,
    _near_surface,
    _potential_ground,
    _razor_class,
    _razor_sector,
    _rotational_symmetry,
    _razor_exact_plan,
    _schedule,
    _sommerfeld,
    _sommerfeld_below,
    _thread_policy,
    _wire_loading,
    _wire_spec,
)
from . import bspline as _bspline
from .bspline import SINGULAR_ENRICHMENT_NEVER
from ._bspline_kernels import (
    _EK,
    _complex_k,
    _ek_axis_groups,
    _ek_factor,
    _ek_pair_mask,
    _ek_radius,
    _ek_reg_extra,
)
from ._accel import acc as _acc
from ._cancel import _Cancelable
from ._capabilities import Capabilities
from ._element_currents import _ElementCurrents

# Re-exported under their own names, deliberately: `pulse.py` imports them
# FROM this module (momwire#419, where the coupling was left visible on
# purpose), and momwire#425 moved the bodies to `_kernel_moments` without
# moving that import. Migrating pulse's import line is a one-liner, on
# pulse's own branch.
from ._kernel_moments import (
    _axis_frame,
    _static_axis_moments,
    _static_axis_moments_ek,
)
from ._stable import expm1_neg_jkR as _expm1_neg_jkR
from ._junction_rule import JUNCTION_TOL, canonical_groups, grouped
from ._port_solution import (
    PortSolution,
    _SweptPortSolutions,
    port_impedances,
    refuse_undriven,
)
from . import _quadrature
from ._quadrature import leggauss
from ._vec3 import norm3

# Two wire endpoints this close are a junction, not a coincidence. The rule
# and the value both live in `_junction_rule` now (momwire#590 step 1); this
# name is kept because it is what the docstrings in this module cite.
#
# The comment that used to sit here claimed this was "the same tolerance the
# caller-facing geometry helpers use for 'same point'". It is not — momwire#429
# correction 2 caught that, and `_junction_rule`'s docstring says what is true.
_JUNCTION_TOL = JUNCTION_TOL

# Working-array budget for the chunked fills, in complex128 elements
# (~32 MB per temporary). The fill's inner tensor is
# (observation points) × (segments) × (source quadrature points), which for
# a 200-segment two-element model at the default orders would otherwise be
# a few hundred MB in one allocation.
_CHUNK_ELEMS = 2_000_000

# The same budget for a fill whose image block is WEIGHTED (momwire#398
# unit 4). A reflection-coefficient window costs far more per (observer,
# source segment) pair than the one complex moment the unweighted fill
# holds there: `BSplineSolver._image_weight_row_bytes` prices the same
# closure at 14 float64 + 1 bool + 5 complex128 per pair — 193 B, i.e. ~12
# complex128 — because CPython keeps every local of `specular_ray_tables`
# / `specular_pair_tables` / `fresnel_rho` alive for those functions' whole
# bodies. Dividing the element budget by that factor keeps a weighted
# chunk's transient in the same ~32 MB class as an unweighted one's, at the
# cost of more (smaller) chunks. Purely a schedule number: the weighted
# fill is elementwise on the observer axis, so the answer does not depend
# on it, which `tests/test_razor_refl_coef_ground.py` pins directly.
_WEIGHTED_CHUNK_ELEMS = _CHUNK_ELEMS // 12

# The C++ segment-moment fill (momwire#742), and the two ways to turn it off.
# The capability flag is the kernel's OWN symbol, never a shared one: a .so
# built before this arc exports every other section's entries and not this,
# and a shared flag would claim a contract it cannot serve.
_HAVE_RAZOR_FILL_ACCEL = _acc is not None and bool(
    getattr(_acc, "razor_fill_742", False)
)

# The tests' handle on the dispatch — the agreement gates drive BOTH machines
# inside one process. `MOMWIRE_RAZOR_FORCE_NUMPY` is the whole-run switch (a
# timing comparison, a bisect); `monkeypatch.setattr(razor, "_FORCE_NUMPY",
# True)` is the per-test one. `_use_razor_fill_accel` reads both at CALL time,
# so a fixture that flips either mid-solve is honoured by the next chunk.
_FORCE_NUMPY = bool(os.environ.get("MOMWIRE_RAZOR_FORCE_NUMPY"))


# The fused T1 assembly (momwire#780), flagged on its OWN symbol for the same
# reason `razor_fill_742` is: a .so built before this arc exports the moments
# kernel and not this one.
_HAVE_RAZOR_ASSEMBLE_ACCEL = _acc is not None and bool(
    getattr(_acc, "razor_assemble_780", False)
)


# The fused T2 rows and final combination (momwire#1290), on its OWN symbol:
# a .so built before it exports every kernel above and not this one.
_HAVE_RAZOR_T2_ACCEL = _acc is not None and bool(getattr(_acc, "razor_t2_1290", False))
# The T1 assemblers' `obs_row` (momwire#1290): a window's repeated observers
# read one moment row each.
_HAVE_RAZOR_T1_ROWS_ACCEL = _acc is not None and bool(
    getattr(_acc, "razor_t1_rows_1290", False)
)
_HAVE_RAZOR_Q_ACCEL = _acc is not None and bool(
    getattr(_acc, "razor_q_rows_1290", False)
)


# The in-medium (complex k) twin of the moment fill (momwire#796), on its OWN
# symbol for the same reason the other two are: a .so built before #796 landed
# exports `razor_seg_moments` and not `razor_seg_moments_cplx`, and the gate
# below has to be able to tell rather than assume one implies the other.
_HAVE_RAZOR_CPLX_ACCEL = _acc is not None and bool(
    getattr(_acc, "razor_cplx_796", False)
)


# The fused WEIGHTED T1 assembly (momwire#744), on its OWN symbol for the same
# reason: a .so built before #744 landed exports `razor_assemble_t1` and not
# its weighted twin, and one symbol must never be read as vouching for the
# other.

# The razor buried serve, STAGED (momwire#1149; decision 2026-09-22).
#
# Two constants, because the two halves of razor's buried fill are not in the
# same state. The shelving of 2026-09-03 (momwire#813/#814) moved them with
# one name, `_SERVE_BURIED`, so the flip could not land half-done. The
# 2026-09-22 re-measurement split the verdict. At equal mesh, against the
# licensed reference, the wholly-below fill (momwire#812) is 0.006-0.035 ohm
# and the detached deck's cross blocks are 0.003-0.06 ohm, and both have
# 2-port non-reciprocity that DECAYS under refinement. The crossing node
# alone converges to a non-reciprocal limit (flat at 3.2e-2) carrying a
# spurious node resistance (+9.85 ohm against bspline on crossing_deck). So
# the serve is staged as SinusoidalGalerkinSolver's was (momwire#980 D1/D2
# before D3): the buried cell is served now, and the crossing class keeps its
# own declared sentence until momwire#1149 U2 derives the node.
#
# The half-done state the single name used to prevent is still prevented,
# one level down. Each constant owns exactly one declared cell, and
# `tests/test_814_prep.py` holds each pair together: `_SERVE_BELOW_PLANE` <->
# `buried`, `_SERVE_CROSSING` <-> `buried+crossing_junction`. A deck served
# by the fill while the row still declares a refusal, or the reverse, fails
# there.
#
# U2 (2026-09-22) found the node. A crossing tent is filled as two half
# tents, and the families' Sommerfeld remainders carried the point charge a
# half tent implies at the node while every other term dropped it
# (`RazorSolver._crossing_node_charges`). With that charge taken back out the
# 2-port non-reciprocity decays ~4x per doubling in every medium measured,
# razor converges onto bspline on crossing_deck, hub_deck and the catalog
# screen, and antennaknobs' power balance holds to 0.4 %
# (`tests/test_razor_crossing_node_1149.py`, `scratch/razor-buried-u2/`). So
# the crossing cell is served too. Bare-metal loading on it is served since
# U3, and a jacket on its buried wires since momwire#1154 (the charge-side
# term `_charge_stencil`, which retired U3's crossing_junction+insulation cell).

# Every buried deck with NO crossing junction: a WHOLLY-below deck
# (momwire#812, the lower-medium family) and a DETACHED one, where above and
# buried wires share the deck but no junction sits in the plane (momwire#1149
# U1: `_assemble_Z_crossing` with zero crossing tents, i.e. the two same-
# medium fills plus the trunk's two cross blocks). Gates monkeypatch it by
# name and it is read at call time.
_SERVE_BELOW_PLANE = True

# A deck whose wires span the interface through a crossing junction
# (momwire#813). ON since momwire#1149 U2: see above.
_SERVE_CROSSING = True

# The sentence a crossing deck gets while `_SERVE_CROSSING` is off -- which
# since U2 only a monkeypatch reaches. It is then ALSO the refusal razor's
# capability row declares for the `buried+crossing_junction` cell below, and
# it must stay one object: the row promises the sentence a
# refusal ends with, and antennaknobs' catalog gate
# (`test_razor_2p_on_the_buried_decks_follows_its_capability_cell`) holds
# razor to that promise on the bonded screen. Before antennaknobs#1109 the
# catalog's node was never a declared junction, so razor refused at the
# `buried` cell first and the declared crossing sentence (bspline's) was
# never emitted; with the node declared, this is the sentence that fires.
# momwire#846: N geometrically COINCIDENT segments give the tent basis N
# identical columns, so the matrix is singular and the solve dies in LAPACK
# with no idea what the deck was. Declared here and raised from the solve
# entry points, not from the constructor: the FILL on such a deck is well
# defined and momwire#813's collapse gates measure it (they compare matrices
# and never solve, which is exactly why the singularity was invisible to them
# until step 4 ran one). It is the SOLVE that has no answer.
_BUNDLE_REFUSAL = (
    "this deck spells a conductor as N geometrically COINCIDENT segments (a "
    "bundle). Razor's tent basis puts one column per segment, so N coincident "
    "segments are N identical columns and the matrix is singular by "
    "construction -- at any mesh, in free space and in soil alike, and "
    "whatever the quadrature. Razor has no bundle rule; BSplineSolver does "
    "(momwire#524 phase 2's fan widening). Respell the bundle as ONE "
    "conductor: a screen whose N radials meet at a buried HUB and rise to the "
    "node on a single rise is the same antenna without the coincidence "
    "(antennaknobs' `buried_radial_vertical` is spelled that way since "
    "antennaknobs#1108; its `bundle` variant is this deck), which "
    "BSplineSolver serves. Or "
    "solve the bundle with BSplineSolver, remembering that a bundle of N "
    "coincident thin wires and one wire of the same radius are two "
    "structures, never two meshes of one"
)

_CROSSING_NOT_SERVED_REFUSAL = (
    "this deck's wires cross the interface at a junction, and razor's "
    "crossing serve (momwire#1149 U2, `_SERVE_CROSSING`) is switched off. "
    "Razor then serves a wholly-buried deck and a DETACHED one (buried wires "
    "with no junction in the plane). Solve this deck with BSplineSolver or "
    "SinusoidalGalerkinSolver"
)

# momwire#1149 U3 refused a JACKETED buried wire on a crossing deck by name
# (the crossing_junction+insulation cell), because the jacket pair was
# written against a free-space exterior. momwire#1154 retired it: the pair's
# series half is exact in any exterior and the missing piece is a local
# elastance on the buried segments (`_wire_loading.jacket_elastance`),
# served by `_charge_stencil` on every buried route, the crossing one
# included — the term is per segment and no segment straddles the plane.
# Gated reference-free against the in-medium pair on crossing_deck and
# hub_deck (tests/test_jacket_in_soil_1154.py).

# The crossing blocks' axis density (momwire#813). Razor's cross rows are
# PATH-tested and one of them ends AT the node, on the below wire's last
# segment, whose by-parts integrand ~ 1/sqrt(a^2 + s^2) from s = 0 is carried
# by `_crossing_fill._graded_u`'s a-scale panels. The trunk's shipped
# defaults (growth 4.0, Gauss-4 per panel, `_NEAR_Q` = 4) are a GALERKIN
# axis's setting and leave that row at 5.3e-5.
#
# The two error plateaus are separate, which is what makes this easy to
# mis-measure: sweeping `q` alone leaves 5.3e-5 untouched at any order to 32,
# and sweeping `panel_order` alone stops at 2.2e-6 at any growth (momwire#836
# records both, one test each). Measured on the whole-matrix eps~ = 1
# collapse, both quadrature lanes identical:
#
#   growth  panel   q  | crossing_deck(1)  fan_rise_deck()  (axis nodes)
#      4.0      4   4  |      2.643e-05        2.649e-05     144 /  320
#      2.0      8   8  |      1.909e-11        3.202e-09     320 /  768
#      2.0      8  12  |      6.829e-13        7.254e-11     432 / 1000
#      2.0     16  12  |      8.532e-13        7.171e-11     528 / 1304
#
# So (2.0, 8, 12) is the floor for both decks at 3x the shipped node count,
# and 16-per-panel buys nothing over 8. The cost is the crossing blocks'
# only, and only on a deck that HAS them: a crossing junction, or a detached
# deck's two cross blocks (momwire#1149 U1).
_CROSSING_GROWTH = 2.0
_CROSSING_PANEL_ORDER = 8
_CROSSING_Q = 12

# The coarse-node advisory's two FILL sentences on razor (momwire#1149 U2b;
# `_crossing_fill.warn_coarse_node` carries bspline's by default). The
# geometry half of the advisory (the 25 mm bar within 150 mm of the node) is
# shared, but what an unresolved node costs is not: bspline's ~4.5 ohm is a
# quadrature constant of its Galerkin corner, and razor has no corner and no
# n_qp_pair. Measured on razor, far mesh refined with the node edges held
# coarse against refined with them (`scratch/razor-buried-u2b/`, probe 3a):
# crossing_deck's 50 mm node is worth 0.045 / 0.069 / 0.082 ohm at x2/x4/x8,
# hub_deck(4)'s 75 mm node 0.14 / 0.22 / 0.26 ohm, against a razor-bspline
# gap of 1.0 ohm still falling at x8 (#845's first-order far mesh).
_RAZOR_NODE_WORTH = (
    "On razor's path-tested fill an unresolved node is worth a fraction of an "
    "ohm (0.08 ohm on a 50 mm node, 0.26 ohm on a 75 mm hub rise, measured "
    "with the far mesh refined 8x around it), smaller than razor's own "
    "first-order far-mesh error, which a density sweep does see (momwire#845) "
    "and which keeps moving after the node is graded"
)
_RAZOR_NODE_LEVERS = (
    "Razor has no quadrature knob for the node (its crossing axes are fixed "
    "at the path-tested floor, `_CROSSING_*`); for a converged answer use "
    "BSplineSolver with the node graded"
)

# The below remainder's grazing check by a bound first (momwire#1173 design
# B, `RazorSolver._below_remainder_clear_of_floor`): K support directions and
# the margin the proven angle must clear the floor by. `_GRAZING_BOUND` False
# is TEST-ONLY — every deck takes the exact all-pairs walk, the in-process
# reference — and `_GRAZING_ROUTES` counts which answered.
_GRAZING_BOUND = True
_GRAZING_DIRECTIONS = 64
_GRAZING_BOUND_MARGIN = 1e-9
_GRAZING_ROUTES = {"bound": 0, "exact": 0}

_HAVE_RAZOR_WEIGHTED_ACCEL = _acc is not None and bool(
    getattr(_acc, "razor_weighted_744", False)
)


# ---------------------------------------------------------------------------
# The outer testing-path order, derived from the mesh (momwire#800)
# ---------------------------------------------------------------------------
# What #754 measured (PR #795) is that 32 is the COARSE-mesh answer: on the
# binding deck -- a 90 degree corner -- the order the outer integral needs
# falls as the mesh refines, and every rung #754's own timing table quotes
# sits where half of it would do.
#
#   bent   N=30   N=60   N=120  |  N=240  N=400
#   need    32     32     32    |   16     16
#   k*h    .102   .051   .0254  |  .0127  .0076
#
# WHAT THE SCALAR HAS TO BE, AND WHY IT IS NOT A DISTANCE RATIO
# -------------------------------------------------------------
# #800 proposed `h_max / d_min`, the longest half-segment over the shortest
# inter-arm distance. That cannot work, and the reason is structural rather
# than a matter of calibration: these decks refine SELF-SIMILARLY, so every
# inter-segment distance scales with h and any ratio of two mesh-set lengths
# is mesh-INVARIANT. Measured on `bent`, h_max/d_min is 0.6325 at N=30 and
# 0.6325 at N=400, to four figures, for every neighbour exclusion tried.
#
# The two lengths a mesh does not set are the wavelength and the wire
# radius, so the only candidates are `k*h_max` and `h_max/a`. That maps onto
# the physics as two separate terms, which #800 conflated into one:
#
#   * the DECK's floor -- how fast a neighbouring conductor's kernel varies
#     across a testing path -- is the h/d_min term, and it is exactly the
#     part that does NOT move with the mesh. It is why `bent` (0.63) needs
#     more than `straight` (0.50) at every mesh, and it is why a blind
#     default has to serve the corner.
#   * the MESH's saving is the phase variation across the path, k*h/2, which
#     is what falls under refinement and what this rule reads.
#
# `k*h_max` over `h_max/a`, on the evidence of the `ek` deck: its radius
# scales with the mesh (a = L/N/4), so h/a is pinned at 4.0 at every N and a
# rule keyed on it could never grant that deck a fine-mesh saving, while
# k*h_max falls 0.102 -> 0.0076 across the same ladder.
#
# WHERE THE SWITCH SITS
# ---------------------
# Between the corner's last coarse row (N=120, k*h = 0.0254, needs 32) and
# its first fine one (N=240, k*h = 0.0127, needs 16). Those are a factor of
# two apart, and the switch is their GEOMETRIC mean -- so the margin is
# sqrt(2) on each side rather than tight against either. In segments per
# wavelength that is about 350: coarser than that takes 32, finer takes 16.
#
# 32 remains the documented ceiling of what this returns, 16 the floor: no
# deck in the bank is converged at q=8 on the corner at ANY mesh measured
# (1.1e-6 relative at N=400, still over #754's 1e-6 bar), so there is no
# evidence for a third rung and the rule does not invent one.
PATH_ORDER_COARSE = 32
PATH_ORDER_FINE = 16
PATH_ORDER_KH_SWITCH = 0.018  # sqrt(0.0254 * 0.0127), the corner's own gap


# The column width of `_ix_accumulate`'s slabs, in bytes of the Z[ix] copy.
_IX_SLAB_BYTES = 8 * 2**20
# Row windows the crossing assembly's below block folded into Z one at a time
# (`_assemble_Z_below_plane(into=)`, momwire#1173 design C phase 2): the
# counter the tests read to know the windowed fold ran. `_BELOW_FOLD_INTO`
# False is the in-process reference (the whole below block, then one fold);
# `_BELOW_FOLD_CONTROL = "shift"` is TEST-ONLY and subtracts each window's
# image rows one row out of step — the lockstep pairing gone wrong.
_BELOW_FOLD_ROUTES = {"windows": 0, "fused": 0}
_BELOW_FOLD_INTO = True
_BELOW_FOLD_CONTROL = None
# momwire#2345: each window's `D − I` and its fold into Z in one threaded
# pass (`razor_fold_rows_diff`); False is the numpy pair it replaced, the
# in-process reference. "fused" counts the windows that took the kernel.
_HAVE_RAZOR_FOLD_ACCEL = _acc is not None and hasattr(_acc, "razor_fold_rows_diff")
_BELOW_FOLD_FUSED = True


# Hand the heap's free pages back to the OS after each crossing block
# (momwire#1335). A block frees a few hundred MB of plan and tile arrays, and
# glibc keeps the pages of the ones it served from its heap, so the next
# block's peak started from a level that varied run to run with the
# allocator's luck (the reversed block entering at 1.34-1.38 GB at invl x32
# on Haswell). Trimmed, it enters at ~0.66 GB and the fill's peak was
# 1955 / 1968 / 1955 MB against 2040 / 2003 / 2011. No value is touched:
# only free pages go. glibc only; a no-op elsewhere. False skips it.
_TRIM_BETWEEN_BLOCKS = True
_LIBC_TRIM = None


def _trim_heap():
    global _LIBC_TRIM
    if not _TRIM_BETWEEN_BLOCKS:
        return
    if _LIBC_TRIM is None:
        _LIBC_TRIM = False
        try:
            import ctypes
            import sys

            if sys.platform.startswith("linux"):
                fn = ctypes.CDLL("libc.so.6").malloc_trim
                fn.argtypes = [ctypes.c_size_t]
                fn.restype = ctypes.c_int
                _LIBC_TRIM = fn
        except (OSError, AttributeError):
            _LIBC_TRIM = False
    if _LIBC_TRIM:
        _LIBC_TRIM(0)


def _ix_accumulate(Z, rows, cols, block, *, sign=1):
    """`Z[np.ix_(rows, cols)] += block` (or `-=`), a slab of columns at a
    time (momwire#1173 design C).

    A fancy-index `+=` gathers ALL of `Z[ix]` into a temporary, adds, and
    scatters it back: at razor hub_deck(16) x16 the below block's was 105 MB
    beside Z and the block itself, and it set the fill's process peak. Per
    slab the temporary is at most `_IX_SLAB_BYTES`.

    BIT-IDENTICAL: each entry still becomes `Z[i, j] + block[r, c]` (or
    `−`), one IEEE operation on the same two operands; `rows` and `cols` are
    index sets without repeats (a repeated index would make the whole-block
    form's result depend on write order, and it has none here), so cutting
    the columns into slabs changes which temporary holds an entry, never
    its value."""
    rows = np.asarray(rows)
    cols = np.asarray(cols)
    if np.unique(rows).size != rows.size or np.unique(cols).size != cols.size:
        raise ValueError("_ix_accumulate takes index sets without repeats")
    w = max(1, _IX_SLAB_BYTES // (16 * max(1, rows.size)))
    for c0, c1 in _schedule.chunks([(0, cols.size)], w):
        ix = np.ix_(rows, cols[c0:c1])
        if sign > 0:
            Z[ix] += block[:, c0:c1]
        else:
            Z[ix] -= block[:, c0:c1]


def derive_n_qp_path(k, wires_polylines, n_per_edge_per_wire):
    """The outer testing-path order for this mesh — momwire#800.

    A pure function of the geometry and the wavenumber, not of the segment
    COUNT: two decks with the same electrical segment length get the same
    order whatever their N, which is what lets `contact_pec` at N=240 (a
    half-length arm, so k*h = 0.0063) sort with the fine meshes rather than
    with its own segment count.

    Returns `PATH_ORDER_FINE` or `PATH_ORDER_COARSE`; see the block comment
    above for the calibration and for why the scalar is `k*h_max`.
    """
    h_max = 0.0
    for pl, npe in zip(wires_polylines, n_per_edge_per_wire):
        for e_idx in range(pl.shape[0] - 1):
            edge_len = float(norm3(pl[e_idx + 1] - pl[e_idx]))
            h_max = max(h_max, edge_len / npe[e_idx])
    if k * h_max <= PATH_ORDER_KH_SWITCH:
        return PATH_ORDER_FINE
    return PATH_ORDER_COARSE


# momwire#1433: the exact-kernel correction's assembly in C++.
_HAVE_EXACT_POINT_ASSEMBLE_ACCEL = _acc is not None and hasattr(
    _acc, "exact_kernel_point_assemble"
)


def _window_rows(rows):
    """A one-radius point-moment source's ``rows(x)`` in the correction
    loop's ``(x, o0, o1)`` form, which a cross job also reads its observers'
    radii and labels by (momwire#1438)."""

    def call(x, _o0, _o1):
        return rows(x)

    return call


def _point_assemble_numpy(
    dM0,
    dM1,
    row_m,
    row_o,
    row_cA,
    row_cP,
    col_ptr,
    col_n,
    ent_j,
    ent_t,
    ent_rise,
    ent_q,
    h,
    Z,
):
    """The numpy twin of `exact_kernel_point_assemble` (the reference it is
    gated against, and the route without the accelerator):

        Z[m, n] += cA Σ_e t_e Δmom_e(o) - cP Σ_e q_e ΔM0(o, j_e)

    over row entries (m, o, cA, cP) and each column n's wing entries e."""
    nb = col_n.size
    ncount = np.diff(col_ptr)
    ecol = np.repeat(np.arange(nb), ncount)
    d1 = dM1[:, ent_j] / h[ent_j]
    mom = np.where(ent_rise.astype(bool), d1, dM0[:, ent_j] - d1)
    P1 = np.zeros((dM0.shape[0], nb), dtype=np.complex128)
    P0 = np.zeros((dM0.shape[0], nb), dtype=np.complex128)
    np.add.at(P1.T, ecol, (mom * ent_t).T)
    np.add.at(P0.T, ecol, (dM0[:, ent_j] * ent_q).T)
    contrib = row_cA[:, None] * P1[row_o] - row_cP[:, None] * P0[row_o]
    um, inv = np.unique(row_m, return_inverse=True)
    acc = np.zeros((um.size, nb), dtype=np.complex128)
    np.add.at(acc, inv, contrib)
    Z[np.ix_(um, col_n)] += acc


def _use_razor_fill_accel():
    """The fused C++ moment fill serves when built and not forced off."""
    return _HAVE_RAZOR_FILL_ACCEL and not _FORCE_NUMPY


def _use_razor_cplx_accel():
    """The complex-k kernel serves when built and not forced off.

    Read separately from `_use_razor_fill_accel`: a build can have the real-k
    fill without this one, and that combination must take the numpy lane on a
    complex k rather than the fused lane (momwire#796).
    """
    return _HAVE_RAZOR_CPLX_ACCEL and not _FORCE_NUMPY


def _use_razor_assemble_accel():
    """The fused C++ T1 assembly, under the same two off-switches.

    Both quadrature lanes go through it: `n_path` is the only thing that
    differs between them (2 under `nec5_quadrature`, 2*`n_qp_path` under
    Gauss-Legendre) and it is a loop bound inside the kernel, not a branch.
    """
    return _HAVE_RAZOR_ASSEMBLE_ACCEL and not _FORCE_NUMPY


def _q_rows_numpy(f_mom, s_a, s_b, h_a, h_b, fall_a, fall_b, sig_a, sig_b, w, n_path):
    """The composing ground's remainder rows of one window, numpy's spelling
    (the reference `razor_q_rows` is gated against): the moment axis of the
    projected field `f_mom` (∫Λ, ∫τΛ) takes the wing algebra T1's M0 / M1
    take, signed by each wing's σ, weighted by the path weights `w` and
    summed over the path."""
    n_basis = s_a.size
    rem_a = f_mom[:, s_a, 1] / h_a[None, :]
    rem_b = f_mom[:, s_b, 1] / h_b[None, :]
    if fall_a.size:
        rem_a[:, fall_a] = f_mom[:, s_a[fall_a], 0] - rem_a[:, fall_a]
    if fall_b.size:
        rem_b[:, fall_b] = f_mom[:, s_b[fall_b], 0] - rem_b[:, fall_b]
    rem_int = rem_a * sig_a[None, :] + rem_b * sig_b[None, :]
    rem_int *= w[:, None]
    return rem_int.reshape(-1, n_path, n_basis).sum(axis=1)


def _use_razor_q_accel():
    """The C++ remainder rows (momwire#1290 `razor_q_rows`), under the same
    two off-switches as the T2 rows."""
    return _HAVE_RAZOR_Q_ACCEL and not _FORCE_NUMPY


def _use_razor_t2_accel():
    """The fused C++ T2 rows (momwire#1290), under the same two off-switches.

    Off, `_source_block_rows` takes its numpy spelling, which is the
    reference the kernel's derivation is checked against.
    """
    return _HAVE_RAZOR_T2_ACCEL and not _FORCE_NUMPY


def _use_razor_weighted_accel():
    """The fused C++ WEIGHTED T1 assembly (momwire#744), same two off-switches.

    Separate from `_use_razor_assemble_accel` because the two kernels are
    separate symbols: a .so carrying the unweighted assembler need not carry
    this one, and the weighted branch must fall back on its own evidence.
    """
    return _HAVE_RAZOR_WEIGHTED_ACCEL and not _FORCE_NUMPY


def _weighted_window_rule(ground):
    """The fused weighted assembler's window, or None to keep numpy.

    A question the GROUND answers about itself (momwire#806). The fill used to
    decide this by reading `ground.mode`, `ground.eps_tilde`,
    `ground.standard_fresnel` and -- in #804's dropped draft --
    `ground.image_coefficient`, which is exactly the reading that doubled the
    exact-image half and that
    `test_the_consumer_never_applies_the_image_coefficient_itself` exists to
    catch. `PotentialGround.fused_window_rule` now hands over the window as a
    rule, coefficient included, from the same `self` its closure reads; this
    fill forwards it opaquely and names none of those attributes.

    `None` covers free space (no ground object at all), PEC (no weighted
    branch to fuse), and any ground that declines to be a rule -- today the
    radial screen's `standard_fresnel = False` row, whose screen-modified
    rho_v / rho_h the stock chain would silently get wrong.
    """
    if ground is None:
        return None
    return ground.fused_window_rule()


# momwire#510: the ceiling the grazing-height keying below may raise the
# Sommerfeld remainder's source order to, and the constant in the rule.
# Since momwire#2298 they key the BELOW remainder only (per source,
# momwire#1688); above the plane the order is per pair, on the rule bs2
# lists its Galerkin pairs by (`_remainder_graded.point_pairs`), because one
# order keyed at c = 1 to the worst pair was ~3x short for the near-singular
# pairs (R1 ~ 2h) and charged its order to every pair of the fill.
#
# The rule is one Gauss point per closest-approach distance along the source
# segment — `n_qp ≈ len / R_min`, with `R_min` the nearest an observer comes
# to that segment's MIRROR. Measured against the licensed binary on capture
# 0033 (a 39.624 m radial 1.778 cm over average soil, so len/R_min ≈ 223):
# order 3 is 171.86 % out, 48 is 26.05 %, 96 is 9.87 % and 192 is 1.44 %.
# The two rungs either side agree on the constant — len/R_min = 48.4 needs
# ~48 and 121 needs ~96-192 — so C = 1.0 is what the measurement says and
# not a fitted number.
_REMAINDER_QP_C = 1.0
_REMAINDER_QP_CAP = 192

# Constructor kwargs the sibling solvers accept that this formulation
# deliberately does not, with the reason each is refused. Anything else
# unexpected is a caller typo and stays a TypeError.
_OUT_OF_SCOPE = {
    "degree": "RazorSolver has no degree: the razor-blade testing rule is "
    "defined against the tent (degree-1) expansion. Use "
    "BSplineSolver(degree=...) for higher-order bases with Galerkin testing",
    "junction_ports": "junction ports are not supported: a junction basis is "
    "already a through-current unknown, so a port that adds one would be a "
    "second unknown for one current",
}

# momwire#651's first half. Razor's buried refusal was raised inline in
# `_refuse_buried_geometry` and appeared nowhere in the declared row, so
# `capabilities.refusal("buried", "sommerfeld")` said None on the one deck
# class this solver is certain to raise on. Named here so the row and the
# raise are one sentence; the raised message is unchanged.
#
# This is the ONE buried reading that is razor's own. The other three — a
# wire crossing the interface mid-span, a wire below a ground with no lower
# medium, and contact plus buried — come out of `_medium_spec` with the same
# sentences `BSplineSolver` raises, which is the point of routing both trunks
# through it, so the row quotes those from there.
# momwire#813 unit 2: a CHOPPED testing row — one whose T2 takes the knot as
# an endpoint instead of a centroid — is the crossing arc's row. Its above
# half takes the extended kernel since momwire#1614 everywhere but at the knot
# itself, which stays reduced (`_assemble_Z_prepare`); its below half never
# takes it.
_BURIED_FILL_REFUSAL = (
    "RazorSolver's buried fill is switched OFF in this build "
    "(`razor._SERVE_BELOW_PLANE`): the lower-medium family (momwire#812) and "
    "the detached route (momwire#1149 U1) serve a buried deck with no "
    "junction in the plane only while it is on. A detached buried wire is a "
    "LEGAL deck - solve it with BSplineSolver, which serves buried ground "
    "since momwire#553, or raise the wire clear of the plane"
)


# momwire#624 removed `_CONTACT_OVER_FINITE_REFUSAL` from this module. A
# grounded end over the SOMMERFELD ground is served here now, and what is
# left refused is the row `_ground_spec` owns for every solver that has one:
# contact under `refl-coef`, withdrawn from the whole tree by momwire#282
# stage 1's D3 because the MODEL is wrong at zero clearance (stock nec2c
# prints 175 - 779j Ω on the same deck). Razor reaches that refusal through
# the same `_ground_spec.contact_ends` scan and the same prose as
# `BSplineSolver` and `SinusoidalSolver`, so there is one sentence for it in
# the tree rather than a fourth copy.
#
# What the old refusal claimed, and what measuring it found. Its text named
# a real asymmetry — over a finite ground the T2 drop discards
# (1 - w_Phi)*M0(plane) rather than zero (§4.3) — and offered restoring that
# term as the fix, explicitly as "a hypothesis, not a diagnosis". §5.5's
# experiment ran under momwire#624 and the hypothesis did not survive it:
# the term makes the binary comparison WORSE at full strength, and on the
# stubbed ladder — the instrument that needs no reference — coefficient 0 is
# flattest everywhere, so no scale for it is self-consistent. `_fill_T2`'s
# grounded branch carries the measurement.
#
# The refusal was therefore not protecting a defect the term would repair.
# What it was costing is five of the EZNEC captures — 0021, 0047, 0048, 0110
# and 0111, five of the 62 the corpus held then and five of 80 now — and the most common
# HF model there is, a base-fed vertical over real ground, on an engine a
# user points EZNEC at. Serving it puts razor on bspline's bar (D1): a
# residual that is BOUNDED and saturating rather than diverging, pinned by
# an envelope with the saturation checked. Measured at N = 61 against the
# binary's own printed shift, razor is 0.005 Ω on sea water where bspline is
# 0.201, and 3.384 Ω on poor soil where bspline is 3.309 — the same row,
# not a worse one.


def _remainder_qp(obs_pts, src_l, src_r, ground_z, base, cap=None):
    """The Sommerfeld remainder's source order, keyed to grazing height.

    momwire#510.  ``field_windows`` lays a single Gauss rule of one order over
    every source segment, and the constructor's default of 3 rests on the
    remainder field being "smooth on the scale of a segment" — true wherever
    this unit was gated (its hardest deck is a dipole 0.04 λ up) and false at
    grazing.  When an observer sits almost directly over a source segment's
    IMAGE, the projected remainder has a spike of width ~R_min in a segment of
    length ``len``, and three points cannot see a feature of relative width
    R_min/len.  On capture 0033 that ratio is 1/223 and the served impedance
    was 171.86 % from the binary; at order 192 it is 1.44 %.

    So the order is keyed to the geometry the same way momwire#443 keyed the
    interpolation grid to its boundary layer: ``ceil(C · len / R_min)``, with
    ``R_min`` the nearest any observer comes to the segment's mirror, clipped
    below by ``base`` and above by ``cap``.

    Two properties matter as much as the rule.

    **A deck with nothing grazing is bit-identical.**  Every ratio comes out
    below 1 and the clip returns ``base`` exactly, so the order is the number
    it always was and no shipped gate moves.  That is why the keying is a
    max-with-base rather than a replacement.

    **The cap is a real limit, not a formality.**  The order is one scalar for
    the whole fill, so a single grazing pair raises it for every source
    segment; the cap is what stops one wire in a large model multiplying the
    remainder's cost without bound.  A deck grazing enough to need more than
    ``cap`` is served MORE accurately than before but not to the binary — see
    ``docs/`` and the arc's record.  Per-segment orders would remove that
    coupling and are the follow-up, not this change.

    The rule itself is ``_quadrature.remainder_qp`` — a statement about
    GEOMETRY, not about razor's formulation, and momwire#631 found bspline
    needs the identical one.  This wrapper is what keeps razor's own cap and
    constant the things that decide razor's order.
    """
    # Read at CALL time, not bound as a default: a default argument captures
    # the module constant when this function is defined, which silently makes
    # the cap unpatchable — and the gate that pins the pre-#510 behaviour has
    # to be able to move it.
    cap = _REMAINDER_QP_CAP if cap is None else cap
    return _quadrature.remainder_qp(
        obs_pts, src_l, src_r, ground_z, base, cap, _REMAINDER_QP_C
    )


# `_remainder_qp_per_source`'s last answer and what it was asked: a fill asks
# it twice with the same arguments (`_below_remainder_pairs`, then the below
# remainder's windows), and on a 64-radial field one ask is ~45 ms.
_QP_PER_SOURCE_LAST = []
_QP_PER_SOURCE_LOCK = threading.Lock()


def _remainder_qp_per_source(obs_pts, src_l, src_r, ground_z, base, cap=None):
    """`_remainder_qp` per source segment (momwire#1688): one order each,
    whose maximum is `_remainder_qp`. The below remainder fills at these
    orders, so four hub segments of a shallow screen no longer set the order
    of the whole fill. Same cap and constant, read at call time.

    The answer is a function of the arguments alone, so a repeat of the last
    call (every array equal, element for element) is answered from it."""
    cap = _REMAINDER_QP_CAP if cap is None else cap
    arrays = tuple(np.array(a, dtype=float, copy=True) for a in (obs_pts, src_l, src_r))
    scalars = (float(ground_z), int(base), int(cap), float(_REMAINDER_QP_C))
    with _QP_PER_SOURCE_LOCK:
        last = _QP_PER_SOURCE_LAST[0] if _QP_PER_SOURCE_LAST else None
    if (
        last is not None
        and last[0] == scalars
        and all(
            a.shape == b.shape and np.array_equal(a, b)
            for a, b in zip(last[1], arrays, strict=True)
        )
    ):
        return last[2].copy()
    out = _quadrature.remainder_qp_per_source(*arrays, *scalars)
    with _QP_PER_SOURCE_LOCK:
        _QP_PER_SOURCE_LAST[:] = [(scalars, arrays, out.copy())]
    return out


def _path_segments(s_a, s_b, n_obs):
    """The segment each testing-path point lies on (momwire#2298), in the
    path table's row order: a basis's first half-path runs from wing A's
    centroid to the knot, on segment s_a, its second from the knot to wing
    B's centroid, on s_b (`_testing_paths`). None when the rows are not
    that table's (the rule then dilates no observer rows)."""
    n_basis = int(np.shape(s_a)[0])
    if n_basis == 0 or n_obs % (2 * n_basis):
        return None
    half = n_obs // (2 * n_basis)
    return np.concatenate(
        [np.repeat(s_a[:, None], half, axis=1), np.repeat(s_b[:, None], half, axis=1)],
        axis=1,
    ).ravel()


# One warning for both families (bs2's is momwire#2497), kept importable here.
BendExactKernelDeclined = _bend_exact_kernel.BendExactKernelDeclined


class _PreparedChunks(_schedule.Prepared):
    """The numpy fill's chunk list, BOUND to the source set it was built from.

    :class:`_FusedMoments` binds the geometry prepare was handed; this is the
    same property for the other lane, and it exists so the two lanes agree for
    a REASON rather than by luck (momwire#745). The numpy replay used to read
    `seg_h` back off a `geom` argument its callers passed as the REAL geometry
    even for the image block, whose chunks were prepared from the MIRRORED
    source set. That agreed only because `_image_sources` mirrors — and a
    mirror preserves segment lengths. Bind them here and the coincidence is
    not load-bearing any more.

    The window list is `_schedule.prepare`'s; the binding is the only thing
    added.
    """

    __slots__ = ("seg_h",)

    def __init__(self, chunks, seg_h):
        super().__init__(chunks)
        self.seg_h = seg_h


class _PreparedRows(_schedule.Prepared):
    """A source set's T1 basis-row windows, BOUND to the observer rows they
    were built for (momwire#1337 phase 2, the restriction twin of
    :class:`_PreparedChunks`' source binding, momwire#745).

    `key` is `_schedule.restriction_key` of the restriction `prepare` cut
    the windows by: None for the unrestricted fill. `_source_block_rows`
    compares it with the restriction it is asked to fill under and refuses
    a mismatch, so a prepared fill reused under another `rows=` raises
    instead of writing the rows it happens to hold into the rows the caller
    asked for.
    """

    __slots__ = ("key",)

    def __init__(self, windows, key):
        super().__init__(windows)
        self.key = key

    def __len__(self):
        return len(self.windows)


class _ObserverRows(_schedule.ObserverRows):
    """Razor's observer restriction (momwire#1337 phase 2): the tents whose
    rows a `rows=` fill writes.

    `seg_rows` is a sorted set of global segments made of WHOLE wires; a
    set that holds part of a wire is refused by name, as bspline's is
    (`_below_interface._crossing_basis_rows`). R is the tents whose two
    wings both lie inside it: every interior tent of a requested wire, and
    a junction tent exactly when both of its ends' wires are requested. A
    junction tent with one wing outside is NOT held -- its row is a
    through-current between a requested and an unrequested wire, and which
    of those rows a sector solve needs is the junction-spelling decision of
    momwire#1251, not this restriction's. A grounded tent's ghost wing names
    its real wing's segment, so it is held with its wire.
    """

    __slots__ = ()

    def __init__(self, seg_rows, geom, *, compact):
        wing_seg = geom["wing_seg"]
        n_segs = int(geom["n_segs_total"])
        seg_off = geom["seg_offsets"]

        def basis_rows_of(rows):
            inside = np.zeros(n_segs, dtype=bool)
            inside[rows] = True
            for w in range(len(seg_off) - 1):
                n_w = seg_off[w + 1] - seg_off[w]
                n_in = int(inside[seg_off[w] : seg_off[w + 1]].sum())
                if 0 < n_in < n_w:
                    raise ValueError(
                        f"rows= holds {n_in} of wire {w}'s {n_w} segments. "
                        f"Razor's rows= restricts by whole wires "
                        f"(momwire#1337): name every segment of a wire or none"
                    )
            return np.flatnonzero(inside[wing_seg].all(axis=1)).astype(np.int64)

        super().__init__(
            seg_rows, n_segs, wing_seg.shape[0], basis_rows_of, compact=compact
        )


def _refuse_other_restriction(bound, restrict):
    """Raise unless a prepared fill bound to `bound` (a
    `_schedule.restriction_key`) may be replayed under `restrict`
    (momwire#1337): the same R, or both unrestricted. The target (square or
    compact) is not part of the key, so the same R on the other target is
    served."""
    if bound == _schedule.restriction_key(restrict):
        return
    built = "every row" if bound is None else f"{len(bound[1]) // 8} rows of R"
    asked = (
        "no restriction"
        if restrict is None
        else f"another one ({restrict.basis_rows.size} rows)"
    )
    raise ValueError(
        f"this prepared razor fill was built for {built} and is "
        f"replayed under {asked}: a prepared fill binds the rows= it "
        f"was prepared for (momwire#1337). Prepare again under this rows="
    )


def _medium_restriction(z_of, rows_m):
    """One medium's share of a restricted crossing fill (momwire#1337 phase
    2): ``(sub, z_rows)``.

    `z_of` is the whole deck's target row of each full basis row (-1 where
    the row is not requested; the restriction's `loading_map`), and `rows_m`
    the medium's basis map (`_medium_geometry`: sub-row i is full row
    ``rows_m[i]``). `sub` restricts the medium's own fill to the sub-rows
    whose full row is requested, on a COMPACT target -- the sub-block is a
    transient that is folded into Z and dropped, so it is never wider than
    the requested rows -- and `z_rows[j]` is the Z row the sub-block's row j
    folds into. A crossing tent requested in Z is requested in BOTH media,
    because both half tents carry its full row number.

    The restriction is by basis row: the medium geometry has no wire table,
    so its segment axis is not part of it (empty, and never read by razor's
    writers, which ask `basis_windows` and `target` only)."""
    sub_rows = np.flatnonzero(z_of[rows_m] >= 0).astype(np.int64)
    sub = _schedule.ObserverRows(
        np.zeros(0, dtype=np.int64),
        0,
        rows_m.size,
        lambda _seg_rows: sub_rows,
        compact=True,
    )
    return sub, z_of[rows_m[sub_rows]]


# A window's T1 and T2 evaluate its wing centroids once between them when
# the path rule puts T1 there (`RazorSolver._assemble_Z_prepare`). False
# evaluates them per term, the in-process reference: the same moment rows.
_CENTROID_SHARE = True

# A lossy medium's T1/T2 combine is spelled as three ufuncs writing in place
# (momwire#1290). False is the expression it replaced, the in-process
# reference: the same three operations, so the same floats. TEST-ONLY.
_COMBINE_IN_PLACE = True
# Windows that took that combine, for the gate that it ran.
_COMBINE_COUNT = [0]

# The razor2p solve PROTOTYPE in C++ (`_razor_solve_core.cpp`): every fill
# window and the LU of `compute_port_solution` in one native call, for the
# decks it covers (`RazorSolver._cxx_route_refusal`); every other deck takes
# the Python route below it, which stays the reference. Opt-in while it is a
# prototype: `MOMWIRE_RAZOR_CXX=1`, read at call time, or `_RAZOR_CXX` set to
# True / False by a test (None defers to the environment).
_HAVE_RAZOR_SOLVE_CXX = _acc is not None and bool(
    getattr(_acc, "razor_solve_proto", False)
)
_RAZOR_CXX = None
# Which route each opted-in `compute_port_solution` took: "cxx", or
# "python:<reason>" naming the first thing the C++ route does not cover.
# Tests read it, so an agreement gate can prove the C++ branch RAN.
_CXX_ROUTE = {}
# One context (the C++ buffer pool) per thread, reused across solves; its
# buffers are released after a solve above this many basis functions, so a
# big Z (16 n^2 bytes) is not held between solves. The context itself, and
# its counters, live on.
_CXX_CONTEXTS = threading.local()
_CXX_POOL_MAX_BASIS = 1024
# TEST-ONLY: keep a copy of the filled Z (before the LU) as `solver._cxx_z`.
_CXX_WANT_Z = False

# The series-loading stencil's two weights per shared segment, (same end,
# opposite end) times h (`RazorSolver._loading_stencil`): the razor-path
# integral of the tent for plain razor, the tents' Galerkin overlap for
# razor2p (momwire#2416). `Front::loading_stencil` carries razor2p's in C++,
# spelled 1.0 / 3.0 and 1.0 / 6.0, the same doubles.
_LOAD_WEIGHTS_PATH = (0.375, 0.125)
_LOAD_WEIGHTS_GRAM = (1.0 / 3.0, 1.0 / 6.0)

# The razor2p FRONT half in C++ (`_razor_front_core.cpp`, unit 1 of the
# standalone executable): under the same opt-in, a `compute_port_solution`
# with nothing prepared hands the constructor's OWN arguments to C++, which
# validates and normalises them as `__init__` does, builds the geometry, the
# prepared tables and the port columns, and fills and factors -- no Python
# front half on the solve. A solve it does not cover (`_cxx_front_refusal`,
# or the core's own decline) falls through to the routes below, with the
# reason counted here; a solve it covers counts "cxx-front" in `_CXX_ROUTE`.
_HAVE_RAZOR_FRONT_CXX = _acc is not None and bool(
    getattr(_acc, "razor_front_proto", False)
)
_CXX_FRONT_ROUTE = {}
# The buried decks the front route served (momwire#2344), by the core's
# name for the deck: "crossing", "detached" or "below_plane". Each also
# counts "front" above; tests read both, so a gate can prove the buried
# branch ran and not the Python one.
_CXX_FRONT_BURIED = {}
# The near-interface levers razor's buried fill reads (`ni_eval::Features`),
# each as this solver resolved it: the front route's buried fill reads the
# process's REQUESTED set (`FeatureFill`) instead, so it takes a solve only
# where the two agree lever for lever (`_cxx_front_buried_refusal`).
_BURIED_FRONT_LEVERS = (
    ("factored_columns", "_factored_columns"),
    ("height_sheet_recal", "_height_sheet_recal"),
    ("crossing_sheet_retune", "_crossing_sheet_retune"),
    ("crossing_cheb", "_crossing_cheb"),
)
# crossing_cheb's fills, by what took their cross terms: "table" (the C++
# table route), else why it did not (`_crossing_cheb_terms`): "small" for one
# under the size scope (`ni_eval::crossing_cheb_in_scope`).
_CROSSING_CHEB_ROUTE = {}

# The sector routes' cost rule (`RazorSolver._sector_route_slower`,
# momwire#2323): under this many segments a deck whose crossing terms the
# table serves is filled faster whole than through one sector.
_SECTOR_MIN_TABLE_SEGMENTS = 160

# Fill-pair reuse (momwire#1971, `_razor_pair_reuse_core.h`): the binding of
# the C++ core the solve core runs too, and which fill each solve with
# `razor_pair_reuse` on took: "reuse", or the first thing it does not serve
# (the fill then runs as without it). Tests read it, so a gate can prove the
# reuse branch RAN.
_HAVE_PAIR_REUSE = _acc is not None and bool(
    getattr(_acc, "razor_pair_reuse_1971", False)
)
_PAIR_REUSE_ROUTE = {}
# momwire#2144: a reused window assembled from the class values in one pass
# (`reuse::assemble_rows`), without its moment planes.
_HAVE_REUSE_ROWS = _HAVE_PAIR_REUSE and bool(
    getattr(_acc, "razor_reuse_rows_2144", False)
)
# The windows it assembled, for tests: a gate on its answer first proves it ran.
_REUSE_ROWS_COUNT = [0]
# The last plan's census (`RazorReusePlan.stats()`): pairs, classes, the
# representatives' evaluations, the census's seconds. For tests and studies.
_PAIR_REUSE_STATS = [None]


class _ReuseNow:
    """One fill's reuse: the plan (shared by the process), this k's class
    values, the mode (1 on, 2 `verify`), and whether the composing ground's
    remainder is planned and evaluated."""

    __slots__ = ("plan", "values", "mode", "q", "q_ready", "cent", "seg_t", "seg_h")

    def __init__(self, plan, values, mode, q, cent, seg_t, seg_h):
        self.plan = plan
        self.values = values
        self.mode = mode
        self.q = q
        self.q_ready = False
        self.cent = cent
        self.seg_t = seg_t
        self.seg_h = seg_h


def _reuse_check(ref0, ref1, got0, got1, seg_h, what):
    """`verify`: every pair's reused values against the shipped ones, over
    the pair's largest of |M0|, |M1| / h (`_razor_pair_reuse_core.h`)."""
    scale = np.maximum(np.abs(ref0), np.abs(ref1) / seg_h)
    err = np.maximum(np.abs(got0 - ref0), np.abs(got1 - ref1) / seg_h)
    with np.errstate(divide="ignore", invalid="ignore"):
        rel = np.where(err == 0.0, 0.0, err / scale)
    worst = float(rel.max()) if rel.size else 0.0
    if not worst <= _acc.razor_reuse_verify_tol:
        raise RuntimeError(
            f"razor pair_reuse verify: a reused {what} is {worst:.3g} off the shipped fill"
        )
    return worst


# False keeps the opted-in solve on the fill-only route below (the
# prototype's own tests exercise that route this way).
_CXX_FRONT = True
# TEST-ONLY: keep the core's prepared tables and normalised arguments as
# `solver._cxx_front`, and its port columns as `solver._cxx_cols`.
_CXX_WANT_FRONT = False


def _geometry_key(geom):
    """A content hash of a geometry dict (every array's dtype, shape and
    bytes, every scalar's repr, in key order): the crossing anchors' cache
    key."""
    import hashlib

    h = hashlib.sha256()

    def walk(v):
        if isinstance(v, np.ndarray):
            h.update(f"a{v.dtype.str}{v.shape}".encode())
            h.update(np.ascontiguousarray(v).tobytes())
        elif isinstance(v, dict):
            h.update(b"{")
            for key in sorted(v, key=repr):
                h.update(repr(key).encode())
                walk(v[key])
            h.update(b"}")
        elif isinstance(v, (list, tuple)):
            h.update(b"[")
            for item in v:
                walk(item)
            h.update(b"]")
        else:
            h.update(repr(v).encode())

    walk(geom)
    return h.hexdigest()


def _crossing_anchor_trace(what, sweep):
    """MOMWIRE_CROSSING_ANCHOR_TRACE=1: the C++ fill's trace line for one
    fill the feature is on for (`_razor_crossing_core.cpp`'s `anchor_trace`),
    on the process's stderr."""
    if os.environ.get("MOMWIRE_CROSSING_ANCHOR_TRACE") != "1":
        return
    plan = (sweep or {}).get("plan") or {}
    why = plan.get("why") or "none"
    line = (
        f"crossing_anchors: {what} plan={why} n_a={plan.get('n_a', 0)} "
        f"built={(sweep or {}).get('built', 0)} "
        f"interpolated={(sweep or {}).get('interpolated', 0)} "
        f"copied={(sweep or {}).get('copied', 0)} "
        f"x={plan.get('x', 0.0):.6g} rho={plan.get('rho', 0.0):.6g} "
        f"est={plan.get('est', 0.0):.3g}\n"
    )
    # File descriptor 2 itself: the drop-in shell holds sys.stderr.
    os.write(2, line.encode())


def _razor_cxx_wanted():
    if _RAZOR_CXX is not None:
        return bool(_RAZOR_CXX)
    # `_features`' razor_cxx (native, reach 1); MOMWIRE_RAZOR_CXX is its
    # older name, kept as an alias.
    return _features.enabled("razor_cxx")


def _cxx_context():
    ctx = getattr(_CXX_CONTEXTS, "ctx", None)
    if ctx is None:
        ctx = _CXX_CONTEXTS.ctx = _acc.RazorSolveContext()
    return ctx


class _FusedMoments:
    """The C++ fill's stand-in for a prepared moment chunk list (momwire#742).

    `RazorSolver._seg_moments_prepare` returns one of these instead of the
    ``(lo, hi, R, m0s, m1s, ekc)`` list when the accelerator is built, and
    `_seg_moments_from_prepared` recognises it and calls the kernel. Every
    caller in between — the T2 centroid block, the T1 row chunks, both source
    sets, both quadrature lanes — only ever passes the token along, so this is
    the whole dispatch surface.

    What it holds is the ARGUMENTS of the fill, not its tables: the observers,
    this source set's segment origins/tangents/lengths, the regularising
    radius column, and the extended kernel's eligibility labels. All of that
    is O(n_obs + n_seg); the tables it replaces are O(n_obs · n_seg · n_qp).
    `a` is normalised to a ``(n_seg,)`` column here rather than in the kernel
    because that is where the scalar-or-column convention is already written
    down (`_seg_moments_prepare`'s docstring), and because a uniform column is
    bit-for-bit the scalar in `a * a` (momwire#425).

    The `geom` captured is the one PREPARE was handed, which over a ground is
    the MIRRORED source set. :class:`_PreparedChunks` binds the same thing for
    the numpy lane (momwire#745), so neither path can read segment lengths off
    a geometry that is not the source set it integrated — the agreement is a
    property of both spellings now, not of `_image_sources` happening to
    preserve lengths.
    """

    __slots__ = (
        "obs",
        "seg_p0",
        "seg_t",
        "seg_h",
        "a",
        "group_i",
        "group_j",
        "a_ek",
        # momwire#1368: Eq 89's source tube b per OBSERVER (razor's
        # transposed two-radius spelling), or empty for b = a_ek.
        "b_obs",
        "xg",
        "wg",
        # The complex-k fallback's memo (momwire#796). Deliberately the ONLY
        # thing added to the token: the numpy lane it may have to build needs
        # nothing this object is not already holding, so the fill's arguments
        # stay the whole of its state and the #742 residency gate keeps its
        # meaning. Empty unless a build without the complex kernel is asked
        # for a complex k.
        "_numpy",
    )

    _EMPTY_I64 = np.empty(0, dtype=np.int64)
    _EMPTY_F64 = np.empty(0, dtype=np.float64)

    def __init__(self, obs, geom, a, ek, n_qp_source):
        self.obs = obs
        self.seg_p0 = geom["seg_p0"]
        self.seg_t = geom["seg_t"]
        self.seg_h = geom["seg_h"]
        n_seg = self.seg_h.size
        self.a = np.broadcast_to(np.asarray(a, dtype=float), (n_seg,)).copy()
        if ek is None or ek.group_i is None or ek.group_j is None:
            # Two empty label arrays are how the kernel spells "reduced
            # kernel everywhere", which is `_ek_pair_mask`'s all-True case
            # read from the other side.
            self.group_i = self._EMPTY_I64
            self.group_j = self._EMPTY_I64
            self.a_ek = self._EMPTY_F64
            self.b_obs = self._EMPTY_F64
        else:
            self.group_i = np.ascontiguousarray(ek.group_i, dtype=np.int64)
            self.group_j = np.ascontiguousarray(ek.group_j, dtype=np.int64)
            self.a_ek = np.broadcast_to(
                np.asarray(_ek_radius(ek, self.a), dtype=float), (n_seg,)
            ).copy()
            self.b_obs = (
                self._EMPTY_F64
                if ek.b_i is None
                else np.broadcast_to(
                    np.asarray(ek.b_i, dtype=float), (obs.shape[0],)
                ).copy()
            )
        self.xg, self.wg = leggauss(n_qp_source)
        self._numpy = None

    def _numpy_lane(self, solver):
        """The numpy chunk list for this same source set, built once.

        REBUILT from this token's own arrays rather than from retained
        `geom`/`ek` references: everything the numpy prepare reads is already
        here — the three geometry columns it takes off `geom`, and the EK
        labels plus `a_ek`, which IS `_ek_radius(ek, a)` and so reconstructs
        the `_EK` faithfully. Keeping it that way is what lets the token stay
        the fill's arguments and nothing else (the #742 residency gate).

        Only a complex k on a build WITHOUT the `_cplx` kernel reaches here,
        so the O(n_obs·n_seg·n_qp) tables the fused lane exists to avoid are
        formed only when there is no fused lane to take.
        """
        if self._numpy is None:
            ek = None
            if self.group_i.size and self.group_j.size:
                ek = _EK(
                    a=self.a_ek,
                    group_i=self.group_i,
                    group_j=self.group_j,
                    b_i=self.b_obs if self.b_obs.size else None,
                )
            geom = {
                "seg_p0": self.seg_p0,
                "seg_t": self.seg_t,
                "seg_h": self.seg_h,
            }
            self._numpy = solver._seg_moments_prepare_numpy(
                self.obs, geom, self.a, ek=ek
            )
        return self._numpy

    def take(self, idx):
        """`rows` for an index array of observers: their rows of the full
        fill, bit for bit, by the same argument."""
        sub = object.__new__(_FusedMoments)
        for name in self.__slots__:
            setattr(sub, name, getattr(self, name))
        sub.obs = self.obs[idx]
        if self.group_i.size:
            sub.group_i = self.group_i[idx]
        if self.b_obs.size:
            sub.b_obs = self.b_obs[idx]
        sub._numpy = None
        return sub

    def rows(self, r0, r1):
        """The same fill restricted to observers ``[r0, r1)`` (momwire#1173).

        Every argument that is per OBSERVER is sliced — the points and, under
        the extended kernel, their eligibility labels — and every per-SOURCE
        argument is shared. The kernel fills each observer's row from that
        observer's own arguments and the shared source set, so the rows it
        returns are the corresponding rows of the full fill, bit for bit.
        """
        sub = object.__new__(_FusedMoments)
        for name in self.__slots__:
            setattr(sub, name, getattr(self, name))
        sub.obs = self.obs[r0:r1]
        if self.group_i.size:
            sub.group_i = self.group_i[r0:r1]
        if self.b_obs.size:
            sub.b_obs = self.b_obs[r0:r1]
        sub._numpy = None
        return sub

    def evaluate(self, solver, k, *, need_m1, n_obs):
        """Both halves of the split, at one wavenumber, in one kernel call.

        **The k-type gate (momwire#796).** A real k goes to the real-k kernel,
        as it always has. A complex (in-medium) k goes to `_cplx` when the
        build has it and to the numpy lane when it does not — never to
        `float(k)`, which is the TypeError #796 was filed for. `_complex_k`
        is the shared predicate and carries the Im k > 0 refusal, so the
        growing-exponential branch raises `ValueError` here as well as at the
        entry point.
        """
        if n_obs != self.obs.shape[0]:
            raise AssertionError(
                f"prepared for {self.obs.shape[0]} observers, replayed at {n_obs}"
            )
        if _complex_k(k):
            if not _use_razor_cplx_accel():
                return solver._seg_moments_from_prepared(
                    self._numpy_lane(solver), k, n_obs, need_m1=need_m1
                )
            kernel, kval = _acc.razor_seg_moments_cplx, complex(k)
        else:
            kernel, kval = _acc.razor_seg_moments, float(k)
        M0, M1 = kernel(
            self.obs,
            self.seg_p0,
            self.seg_t,
            self.seg_h,
            self.a,
            self.xg,
            self.wg,
            kval,
            bool(need_m1),
            self.group_i,
            self.group_j,
            self.a_ek,
            solver._cancel_flag,
            self.b_obs,
        )
        return M0, (M1 if need_m1 else None)


@dataclass(frozen=True)
class _RazorBasis:
    """Opaque `PortSolution.basis` payload for `RazorSolver` (#429 rank-9).

    The per-solve context: the geometry — wing/path stencils, knot layout,
    junction table — that a solved `coeffs` column is expressed against, and
    the wavenumber it was solved at. `currents_at_knots` does not actually
    read this handle: it rebuilds geometry off `self._build_geometry()`'s own
    cache, which is stable for the solver's whole lifetime (one `wires`
    config, one mesh), so nothing here is load-bearing for TODAY's readout.
    It exists so the `basis` field has a concrete, private-typed home rather
    than `None` or the bare geometry dict — #232's contract is an opaque
    handle a consumer never introspects, and a future readout that DOES need
    solve-scoped context (a batched accelerator, say) has somewhere to add
    it without changing the field's meaning. Private on purpose. Not stable
    across solves.
    """

    geom: dict
    k: float


# The `centre_feeds` refusal (momwire#673), one sentence so the raise in
# `momwire.deck.build_solver` and the matrix row are the same words --
# `tests/test_refusals_are_declared.py` checks exactly that.
_CENTRE_FEEDS_REFUSAL = (
    "RazorSolver places a gap at the nearest basis-carrying KNOT "
    "(`_snap_to_knot`), so a feed named as a segment CENTRE -- which is the "
    "grid the nec2 dialect addresses -- lands half a cell from where it was "
    "named; build the solver directly with a parity-correct mesh if that is "
    "what you want."
)


def _same_stamp(a, b) -> bool:
    """Whether two `_find_junctions` input stamps name the same inputs: the
    same polyline LIST object at the same length (identity, not equality —
    a rebuilt list is a new geometry as far as the kept answer knows), the
    same ``ground_z`` and the same declared-junctions object."""
    return a[0] is b[0] and a[1] == b[1] and a[2] == b[2] and a[3] is b[3]


class RazorSolver(
    _fill_report.FillReport,
    _exact_kernel_seam.ExactKernelOption,
    _ElementCurrents,
    _SweptPortSolutions,
    _Cancelable,
):
    """Tent-basis MoM with razor-blade (mixed-potential path) testing.

    The NEC-5 formulation twin — see the module docstring for the physics.
    Free space or any of the three grounds, either kernel, one tent per
    interior knot plus K−1 through-current tents wherever K wire ends meet.

    wires: list of (M_w, 3) polyline arrays, M_w >= 2 anchor points per wire.
        A straight dipole is a single two-anchor wire; an inverted-V is one
        three-anchor wire; a Yagi is several two-anchor wires.
    n_per_edge_per_wire: list of (int or sequence). Per-wire segment counts
        per polyline edge. None for a wire means use `nsegs` on each of its
        edges; an int means that count on each edge; a sequence gives a
        per-edge count. None for the whole argument means every wire uses
        `nsegs` on every edge.
    nsegs: default segment count when `n_per_edge_per_wire` doesn't specify.
    wire_radius: thin-wire radius, the a in the reduced kernel's
        R = sqrt(|r−r'|² + a²). A scalar applies to every wire; a
        length-n_wires sequence gives each wire (polyline) its own conductor
        radius (momwire#147), the same spelling `BSplineSolver` and
        `SinusoidalSolver` take. Every entry must be positive and finite.
        A uniform model — however it was spelled — keeps the scalar code
        path and is bit-identical to the scalar. **Mixed radii use the
        SOURCE segment's radius** in the a²-regularised kernel; the tents of
        a fat/thin JUNCTION therefore take each wing's own segment's radius,
        with no special case, which is the same statement. See
        `_seg_moments_prepare` for the convention's measurement against the
        binary (which cannot separate it from the observer convention the
        siblings use), and `tests/test_razor_mixed_radius.py` for the gates.
        Under `extended_kernel` the same number is also the EK radius, since
        eligibility requires the pair's two radii to be equal.
    extended_kernel: use NEC's EXTENDED (tubular) kernel on the eligible
        pairs instead of the reduced one (momwire#398 D1). False — the default —
        is the reduced kernel and is bit-for-bit what this class always
        computed. True is the row the taper study's kernel identification
        calls for on fat wire: the NEC-5 binary is extended-kernel
        everywhere, so `extended_kernel=True, nec5_quadrature=True` is the
        twin on fat and tapered sections (measured: a constant offset to
        0.012/0.021 Ω down the study's `fat` ladder against a 0.05 Ω bar,
        and a continuum limit 0.047 Ω from the binary's, where the reduced
        row sits 1.40 Ω away), while the reduced kernel stays the twin on
        thin wire, where the two kernels agree to 1e-4 Ω and the extra
        arithmetic buys nothing. Eligibility is the shared coaxial-and-
        equal-radius pair rule (`_bspline_kernels._ek_axis_groups`) — see the
        module docstring for how it composes with the grounds, ground
        contact, per-wire radii, loading and the two quadrature lanes, all of
        which are served with it on. The house kwarg name and semantics,
        identical to `BSplineSolver`'s and `SinusoidalSolver`'s, so a deck's
        `EK` card reaches this class through the same `build_solver` line
        that reaches them.
    exact_kernel_auto_skip: wire indices whose segments "auto" does not
        ask about (momwire#1649): the pieces a deck seam cut at z = 0, whose
        length is where the plane fell rather than the user's mesh. Default
        (): every wire is asked. An explicit `exact_kernel=True` still
        reaches every wire.
    exact_kernel: the exact ring kernel on coaxial pairs (momwire#1433),
        `BSplineSolver`'s option with its semantics, through the shared
        `_exact_kernel_seam`: False (the default) is structurally absent and
        bit-for-bit the fill without it; True replaces, after the free-space
        fill, the kernel of every pair of segments on ONE line at ONE radius
        by K(z) = (1/2π)∮e^{-jkR}/(4πR)dφ, R² = z² + 4a²sin²(φ/2), and of
        every pair on one line across a radius step by the two-radius
        kernel, observer ring on its own surface and source ring on its own,
        R² = z² + a_o² + a_s² - 2a_o a_s cos φ (momwire#1438); "auto"
        resolves at construction to True iff it is served and some segment
        is shorter than 3 radii. Razor's rows are path-tested, so the
        correction is the kernel layer's 1-D point moments ∫τ'^q K dτ' at the
        observer points the fill uses, assembled by the fill's own wing
        algebra (`_add_exact_kernel_correction`; derivation in
        scratch/1433/DERIVATION.md). Bends, offset wires, images and the
        Sommerfeld remainder keep `extended_kernel`'s kernel. On a deck with
        buried wires each medium's own fill takes it on its coaxial pairs
        (`_exact_kernel_seam.BURIED_BOTH_MEDIA`): the above medium's at its
        real k (momwire#1619 stage 1), the buried pairs at Re(k_m) under the
        lower medium's permittivity (momwire#2498,
        `_exact_kernel_seam.below_kernel_wavenumber`, which derives the
        error bound, O(Im(k_m)|k_m|a²) relative to the correction). A pair
        spanning the interface keeps the fill's kernel, and so does a
        chopped row's knot observer at a crossing node, as under the
        extended kernel (momwire#1614); `ExactKernelNotApplied` says so where
        such a pair is under two radii. "auto" asks every segment, and on a
        buried deck also engages on a buried port's knot gap
        (`_exact_kernel_gap_estimate`). A wholly buried deck is served.
        Refused by name (skipped under "auto", with `ExactKernelNotApplied`
        on a short mesh): a complex wavenumber, restricted-row fills. **Razor's feed is a knot gap of zero width**,
        and under the exact kernel such a gap has no limiting reactance:
        each halving of the segments at it adds about 4 ln2·ωε₀a of
        susceptance, so X keeps drifting logarithmically where the thin-wire
        kernels drift faster; conductance, currents away from the feed and
        far fields converge. A gap of fixed width is bspline's end-port feed.
    ground_z: height of the ground plane, or None for free space. With
        `ground_eps` unset the plane is a perfect conductor. Over PEC this
        solver is gated against the licensed NEC-5 binary's own `GN 1`
        printouts on four ladder geometries, at the sharp tolerance the
        formulation twin can actually hold (`tests/test_razor_pec_ground.py`)
        — the exact image is the same object in both codes, so there is
        nothing to disagree about but quadrature. A wire END may lie in the
        plane — ground CONTACT, the grounded-end tent whose lower wing is
        its own image (momwire#398 unit 3, and the module docstring for the
        physics) — which is what the vertical/monopole class needs. A wire
        with points below the plane is refused through the shared
        `_medium_spec` sentences (momwire#651) — crossing, no-lower-medium,
        contact+buried — or with razor's own buried-fill gap sentence; an
        edge lying in the plane or an interior-anchor touchdown is refused
        by name here.
    ground_eps: complex relative permittivity ε̃ (Im ≤ 0 for a passive
        ground in momwire's e^{+jωt} convention) or an `(eps_r, sigma)`
        tuple with sigma in S/m, for the NEC `GN 0` style
        reflection-coefficient ground (momwire#398 unit 4). None — the
        default — keeps the PEC image. Requires `ground_z`. The image block
        is weighted per (observer, source segment) pair by the Fresnel
        coefficients at that pair's specular angle: the A term takes the
        field dyad's w_A in place of the PEC mirror tangent dot, and the
        charge term takes w_Φ, which the PEC path leaves unweighted. Both
        weights come from `_potential_ground.PotentialGround.weight_windows`
        — this solver computes no reflection coefficient of its own.
        Validity window (momwire#151/#153): 0.1–0.5 λ above the plane, for
        `ground_model="refl-coef"`. Below that the Φ term's approximate
        weighting degrades — use `ground_model="sommerfeld"`, which is exact
        at every height. Ground CONTACT (a wire end in the plane) is served
        over the Sommerfeld ground (momwire#624) and refused under
        `ground_model="refl-coef"`, which is the whole tree's refusal
        (momwire#282 stage 1, `_ground_spec`). NEC-5 is NOT the oracle for
        either: its finite ground is Michalski, carrying a limit offset of
        its own, so both are gated by cross-formulation agreement against
        momwire's own B-spline and sinusoidal solvers instead
        (`tests/test_razor_refl_coef_ground.py`,
        `tests/test_razor_sommerfeld_ground.py`).
    ground_phi_mode: which image-charge (Φ-term) weighting the
        reflection-coefficient ground uses — one of
        `_ground_refl.PHI_MODES` ("rho_v", "image", "normal", "blend"),
        default "normal", exactly `BSplineSolver`'s set, semantics and
        default. It is the one knob the mixed-potential form has and the
        field form does not: NEC weights fields, and this trunk separates
        the charge term, so the image charge's weight is a modelling
        choice. Ignored without `ground_eps`.
    ground_model: "refl-coef" (the default, and what `ground_eps` selects)
        or "sommerfeld" — the exact NEC `GN 2` style ground (momwire#398
        unit 5), which requires `ground_eps` to be the permittivity of, and
        is served at ANY height rather than in a validity window. It is
        this solver's one COMPOSING ground: the image block is the exact
        image scaled by the constant C₂ = (ε̃−1)/(ε̃+1) (which arrives
        through the same weight windows the Fresnel ground uses) PLUS the
        smooth remainder field, summed before the fold's single minus. See
        the module docstring for what composing costs the schedule.
        `ground_phi_mode` is unread over it: the Sommerfeld image
        coefficient is exact and has no knob, exactly as in `BSplineSolver`.
    wavelength: measurement wavelength in metres; k = 2π / wavelength.
    halfdriver_factor: informational only when `wires` is given explicitly
        (the polylines fully determine the geometry); kept for signature
        parity with the sibling solvers.
    feed_wire_index: wire carrying the delta-gap source on the single-feed
        path (ignored when `feeds` is supplied).
    feed_arclength: arc length along the feed wire, from its first anchor,
        at which to place the source. None picks the wire's midpoint. The
        source always snaps to the NEAREST KNOT THAT CARRIES A BASIS on
        that wire — every interior knot, plus either end that meets other
        wire ends at a junction, plus either end that touches the ground
        plane: the razor testing paths are knot-centred, so a between-knots
        delta-gap has no row to land in. On an even segment count a
        midpoint feed is already the exact centre knot. A feed that snaps
        to a junction of K >= 3 ends is refused (which branch pair the
        source drives is ambiguous); K = 2 — the ordinary split-wire feed —
        drives that junction's through-current basis. A base-fed monopole
        is `feed_arclength=0.0` on a wire whose first anchor lies in the
        plane (or the wire's full arc length, if it is the last anchor that
        touches): the source is then the gap between the plane and that
        end, and V / I is the drive-point impedance measured there.
    feeds: optional list of (wire_index, arclength_or_None, voltage) tuples
        describing several delta-gap sources with prescribed complex
        voltages. `compute_impedance()` then returns the per-feed
        drive-point impedance vector V_i / I_i.
    n_qp_path: Gauss-Legendre order for the OUTER testing-path integral,
        per half-segment (T1 only; T2's path collapses to two endpoint
        evaluations). Ignored under `nec5_quadrature`.

        **`None` (the default) means DERIVE it from the mesh
        (momwire#800)**, the way `auto_mesh=None` derives a density; an
        explicit integer is taken verbatim and reproduces the pre-#800
        answer bit for bit. The derivation is `derive_n_qp_path`, whose
        block comment carries the calibration: 32 below about 350 segments
        per wavelength and 16 above it, because what #754 measured is that
        32 is the COARSE-mesh answer and every rung its own timing table
        quotes sits where 16 would do. Half the outer integral's cost on
        exactly the meshes where razor's fill is felt.

        The rest of this note is #754's derivation of the constant, which
        stands as the coarse-mesh half of the answer.

        **32 is derived, not a first cut (2026-09-02, momwire#754).**
        `scripts/probe_razor_path_754.py` swept twelve decks across the
        geometry classes that stress the outer integral hardest -- a 90
        degree corner, a junction with a radius step, close-spaced elements
        at both catalog scales, ground CONTACT over PEC and Sommerfeld, the
        extended kernel, graded and split meshes -- scored against a
        converged q=128 reference. #754 proposed 8, on the strength of three
        straight dipoles; straight dipoles are simply the easy class. The
        binding deck is the corner, which at N=60 is still 1.0e-4 relative
        at q=8 and 1.4e-6 at q=16, four orders of magnitude worse than a
        straight dipole at the same rung. Applying #754's own rule -- 2x
        margin over the last q moving by more than 1e-6 relative -- returns
        32, the value already here.

        The order needed FALLS as the mesh refines (q=32 at N<=120, q=16 at
        N>=240), so 32 is the coarse-mesh answer and a default is applied
        blindly. A mesh-aware order, not a smaller constant, is the shape of
        any real saving; the cost is linear in the order, so q=16 would
        halve the fill on meshes that can take it.
    nec5_quadrature: evaluate ∫A·dl by NEC-5's own rule — the two-point
        trapezoid at the path-end centroids (every potential at element
        centroids, the classic mixed-potential idiom), identified by the
        momwire#316 residue study: with it, the free-space ByDipole1
        ladder matches NEC-5's printouts to a CONSTANT −0.004−0.037j Ω at
        every rung, pair-walk signature identical to the third decimal.
        Default False keeps the converged Gauss-Legendre path integral, so
        the walk you see is the SCHEME's discretization error, cleanly.
        On non-uniform meshes each wing weighs its own half-path length
        (h_wing/2) at its centroid — the element-local reading, identical
        to the whole-path trapezoid on the uniform meshes the rule was
        identified on. Demonstration mode for the census rationale, not an
        NEC-5 substitute (the licensed binary stays the oracle).
        **Orthogonal to `extended_kernel`**: this chooses where the testing
        path is sampled, that chooses which kernel is sampled there, and
        neither reads the other. All four combinations are served; the
        fat-wire twin is both of them on at once, which is the two
        independent NEC-5 identifications (momwire#316's quadrature idiom and
        momwire#398 D1's kernel) applied together.
    n_qp_source: Gauss-Legendre order per source segment for the smooth
        remainder (exp(−jkR)−1)/(4πR); the static 1/(4πR) part is analytic.
    n_qp_sommerfeld: Gauss-Legendre order per source segment for the
        SOMMERFELD remainder field's tent moments, unread unless
        `ground_model="sommerfeld"`. Same name, same default and same
        meaning as `BSplineSolver`'s: that field is smooth on the scale of
        a segment (its singular C₂-image part has been removed by
        construction), so a low order converges — measured at 3.6e-6 Ω
        between orders 3 and 8 on the hardest deck this unit gates (a
        dipole 0.04 λ up, where the remainder is worth 22 Ω), in
        `tests/test_razor_sommerfeld_ground.py`.

        **Since momwire#510 this is a FLOOR, not the order.** The
        smoothness claim above holds down to about 1e-2 λ and fails below
        it: when an observer sits nearly over a source segment's image the
        remainder carries a spike of width ~R_min, and at capture 0033's
        1.09e-4 λ three points put the served impedance 171.86 % from the
        binary. Above the plane (momwire#2298) this kwarg is the BASE
        order of every pair, and the pairs the remainder's per-pair rule
        lists (`_remainder_graded.point_pairs`: ceil(4 len / R_min) above
        the base) take their own moments, graded panels for a narrow spike;
        below it, `_remainder_qp_per_source` keys each source's order to
        `len / R_min` with this kwarg the floor. A deck with nothing near
        the plane lists nothing and is bit-identical.
    cancel: optional :class:`~momwire._cancel.CancelToken`; polled at the
        phase boundaries (after geometry, between the fill chunks, before
        the dense solve).
    """

    eps = 8.8541878188e-12
    mu = 1.25663706127e-6

    # This family's name in the feature registry (`_features.SOLVERS`,
    # `Feature.solvers`): which features it honours (momwire#1980).
    FEATURE_SOLVER = "razor"

    # momwire#396: free space and all three grounds — the PEC image
    # (momwire#398 unit 2), the reflection-coefficient ground (unit 4) and
    # the Sommerfeld ground (unit 5) — for wires standing clear of the
    # plane, plus ground contact over PEC (unit 3), plus wire loading
    # (momwire#427 — distributed loss and insulation through the house
    # kwargs, and lumped loads at knots, which the siblings serve as
    # deck-level port algebra instead), plus PER-WIRE RADII (momwire#147,
    # gated against the binary's own mixed-radius `GW` decks), plus the
    # EXTENDED KERNEL (momwire#398 D1 — the taper study identified the
    # reference as extended-kernel everywhere, so the twin needs it on fat
    # wire; module docstring, "The extended kernel"), plus SERIES NODE GAPS
    # (momwire#603 U4 — the K−1 through-current tents were always built here,
    # only the port that drives one was missing), plus GROUND CONTACT over
    # the Sommerfeld ground (momwire#624 — §5.5's experiment measured the
    # residual bounded and on bspline's own bar, so the refusal that stood
    # here went). No junction_ports / enrichment: the rest of the row is
    # refused, reusing `_OUT_OF_SCOPE`'s prose (built at __init__ from
    # unsupported kwargs).
    #
    # `contact+finite_ground` and `contact+sommerfeld` are GONE from this
    # roster rather than answered None, which is the honest spelling: a key
    # that is absent says "not a refusal here", and a key mapping to prose
    # says "refused, and here is why". What remains is the one combination
    # the whole tree refuses, under the one spelling a caller holding a deck
    # actually has — it knows which ground it asked for, not the abstraction
    # "finite_ground".
    capabilities = Capabilities(
        # Compositional row (antennaknobs#1006): NEC-5's formulation twin —
        # a tent basis tested on PATH integrals between element centroids
        # ("razor-blade"), which is its own value on the testing axis rather
        # than a flavour of Galerkin. `nec5_quadrature=` is a kwarg, so both
        # quadratures are reachable from this one class.
        axes={
            "basis": ("tent",),
            "testing": ("path",),
            "charge_support": ("basis-implied",),
            "kernel": ("reduced", "extended"),
            "quadrature": ("converged", "nec5"),
            "solve_strategy": ("dense", "sector"),
            "feed_model": ("node-port",),
        },
        grounds=frozenset({"pec", "refl-coef", "sommerfeld"}),
        wire_loading=True,
        extended_kernel=True,
        junction_ports=False,
        node_gaps=True,
        knot_feeds=True,
        # The mirror, and the one False in the roster (momwire#673).
        # `_snap_to_knot` moves a gap to the nearest basis-carrying knot, so a
        # site named as a segment CENTRE -- which is what the `nec2` dialect
        # addresses -- lands half a cell from where it was named. That is not
        # a defect: it is this family answering the node question well, and
        # this cell is where it says it answers the centre question by moving
        # the port instead. `bs1` is a tent basis too and is True here,
        # because the axis is where the port ENDS UP, not the accuracy once
        # there.
        centre_feeds=False,
        per_wire_radius=True,
        singular_enrichment=False,
        # Contact at a wire END is served over PEC (unit 3) and over the
        # Sommerfeld ground (momwire#624); what is refused inside that column
        # is the refl-coef row below, which is a combination and not this
        # cell. BURIED is served since momwire#1149 U0/U1 for every deck with
        # no junction in the plane (wholly-below and detached), and the
        # crossing junction since U2. Each cell is owned by one constant
        # (`tests/test_814_prep.py`).
        buried=_SERVE_BELOW_PLANE,
        contact=True,
        refusals={
            "contact+refl-coef": _ground_spec.CONTACT_UNDER_REFL_COEF_REFUSAL,
            "centre_feeds": _CENTRE_FEEDS_REFUSAL,
            "junction_ports": _OUT_OF_SCOPE["junction_ports"],
            "singular_enrichment": SINGULAR_ENRICHMENT_NEVER.format(cls="RazorSolver"),
            # The two cells the staged flip retires, each owned by ONE
            # constant (momwire#1149): `buried` goes with
            # `_SERVE_BELOW_PLANE`, `buried+crossing_junction` with
            # `_SERVE_CROSSING`. Both say "not served YET"; the refusals
            # further down are real ones that outlive the arc — a PEC or
            # refl-coef ground has no lower medium whatever razor can fill,
            # a mid-span crossing is still momwire's guess where the model
            # must speak, and contact+buried is momwire#567's measured scope
            # decision for both trunks.
            **({} if _SERVE_BELOW_PLANE else {"buried": _BURIED_FILL_REFUSAL}),
            **(
                {}
                if _SERVE_CROSSING
                else {"buried+crossing_junction": _CROSSING_NOT_SERVED_REFUSAL}
            ),
            # Not reachable through `refusal()`'s cell algebra: a bare
            # condition token is SERVED unless it pairs into a combination
            # key, and "does this family have a bundle rule" is an axis
            # question rather than a combination (the promotion rule in
            # `_capabilities._served`). Promoting it means declaring the axis
            # on all eight rows against decks nobody has measured, which is
            # the omission that rule exists to prevent, so it is declared here
            # as prose and left as a question on momwire#846.
            "bundle": _BUNDLE_REFUSAL,
            "buried+pec": _medium_spec.BURIED_PEC_REFUSAL,
            "buried+refl-coef": _medium_spec.BURIED_REFL_REFUSAL,
            "buried+contact": _medium_spec.CONTACT_WITH_BURIED_REFUSAL,
            "buried+crossing": _medium_spec.CROSSING_REFUSAL,
            # `buried+crossing_junction` is declared ABOVE, with the other
            # cell the staged flip retires. It is its own cell (momwire#850) because
            # the mid-span probe and a DECLARED crossing junction are two
            # refusals under one geometry word, and a row declares one
            # sentence per cell; antennaknobs' catalog gate names this cell
            # for its bonded screen.
        },
        # momwire#1614: served in part, as on the B-spline family since
        # momwire#1170 stage 0 -- the extended kernel acts on the
        # above-ground medium's own fill (direct and image), and the below
        # medium's fill and both cross blocks keep the reduced kernel. It
        # was a refusal from momwire#1149 U0 until then; the sentence is the
        # tree-wide one bspline declares for the same cell.
        partials={
            "buried+extended_kernel": _below_interface.BURIED_EXTENDED_KERNEL_ABOVE_ONLY
        },
    )

    def __init__(
        self,
        *,
        wires,
        n_per_edge_per_wire=None,
        junctions=None,
        node_gaps=None,
        nsegs=101,
        wire_radius=0.0005,
        extended_kernel=False,
        exact_kernel=False,
        exact_kernel_auto_skip=(),
        wire_conductivity=None,
        insulation_radius=None,
        insulation_eps_r=None,
        insulation_loss_tangent=None,
        distributed_rlc=None,
        lumped_loads=None,
        ground_z=None,
        ground_eps=None,
        ground_phi_mode="normal",
        ground_model="refl-coef",
        wavelength=22,
        halfdriver_factor=0.962,
        feed_wire_index=0,
        feed_arclength=None,
        feeds=None,
        n_qp_path=None,
        n_qp_source=12,
        n_qp_sommerfeld=3,
        nec5_quadrature=False,
        factored_columns=None,
        height_sheet_recal=None,
        # Retired in 0.110.0 (momwire#1878): accepted and ignored, an
        # explicit True noted (`_features.RETIRED`, through `bind`).
        crossing_table=None,
        crossing_sheet_retune=None,
        exact_kernel_series=None,
        bend_exact_kernel=None,
        pair_reuse=None,
        crossing_anchors=None,
        crossing_cheb=None,
        mixed_lu=None,
        rotational_symmetry=None,
        partial_rotational_symmetry=None,
        cancel=None,
        wire_labels=None,
        **unsupported,
    ):
        wires = list(wires) if wires is not None else []
        # The constructor's own arguments, as given, for the C++ front half
        # (`_cxx_front_port_solution`), which reads them the way this method
        # does. References only; nothing is copied.
        self._cxx_kwargs = {
            "wires": wires,
            "n_per_edge_per_wire": n_per_edge_per_wire,
            "nsegs": nsegs,
            "wire_radius": wire_radius,
            "feeds": feeds,
            "feed_wire_index": feed_wire_index,
            "feed_arclength": feed_arclength,
            "node_gaps": node_gaps,
            "ground_z": ground_z,
            "ground_eps": ground_eps,
            "ground_model": ground_model,
            "wavelength": wavelength,
            "extended_kernel": extended_kernel,
            "exact_kernel": exact_kernel,
            # "auto"'s skipped wires (momwire#1649), which the core reads as
            # the constructor does; without them it engaged the exact kernel
            # on a deck whose only short segments were the skipped wires'.
            "exact_kernel_auto_skip": exact_kernel_auto_skip,
            "n_qp_path": n_qp_path,
            "n_qp_source": n_qp_source,
            "n_qp_sommerfeld": n_qp_sommerfeld,
        }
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
            wires,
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
                "lumped_loads": lumped_loads,
                "node_gaps": node_gaps,
            },
            junctions=junctions,
            junction_refs=(),
            wire_labels=wire_labels,
            tag_refusals=False,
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
        lumped_loads = _sites["lumped_loads"]
        node_gaps = _sites["node_gaps"]
        # momwire#2111: per SOLVED wire, the deck's own tags (`momwire.deck`
        # passes each wire's GW tags), which the advisories and the sector
        # route name; None through the Python API, which names indices.
        self._wire_labels = (
            None
            if wire_labels is None
            else self._wire_dedup.to_solved(wire_labels)
            if self._wire_dedup is not None
            else list(wire_labels)
        )
        for name in unsupported:
            if name in _OUT_OF_SCOPE:
                raise NotImplementedError(f"{name}: {_OUT_OF_SCOPE[name]}")
        if unsupported:
            bad = ", ".join(sorted(unsupported))
            raise TypeError(f"RazorSolver got unexpected keyword argument(s): {bad}")

        self._cancel = cancel
        # Every feature this family honours is resolved here, once
        # (`_features.bind`, momwire#1980), and read off `bound` below.
        # `pair_reuse` (momwire#1982, one switch since momwire#2063 step 4):
        # any truthy value is on. `exact_kernel_series` is
        # resolved where the correction runs (`_exact_kernel_series_on`), so a
        # solve the exact kernel never engages never refuses it.
        bound = _features.bind(
            self,
            self.FEATURE_SOLVER,
            deferred=("exact_kernel_series",),
            factored_columns=factored_columns,
            height_sheet_recal=height_sheet_recal,
            crossing_table=crossing_table,
            crossing_sheet_retune=crossing_sheet_retune,
            crossing_anchors=crossing_anchors,
            crossing_cheb=crossing_cheb,
            bend_exact_kernel=bend_exact_kernel,
            pair_reuse=None if pair_reuse is None else bool(pair_reuse),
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
        # momwire#1860 L1: the near-interface columns' factored route. None
        # defers to MOMWIRE_X_FACTORED_COLUMNS (`_features`, reach 1, native);
        # off is the member route, bit for bit.
        self._factored_columns = bound["factored_columns"]
        # momwire#1860 L2: the near-interface height census recalibrated.
        # None defers to MOMWIRE_X_HEIGHT_SHEET_RECAL (`_features`, reach 1,
        # python); off is the shipped census, bit for bit.
        self._height_sheet_recal = bound["height_sheet_recal"]
        # momwire#1956: the near-interface sheets' build weights retuned. None
        # defers to MOMWIRE_X_CROSSING_SHEET_RETUNE (`_features`, reach 1,
        # python); off is the shipped census, bit for bit.
        self._crossing_sheet_retune = bound["crossing_sheet_retune"]
        # The cross blocks across a sweep from anchors (`crossing_anchors`,
        # native). None defers to MOMWIRE_X_CROSSING_ANCHORS; off is the
        # exact cross terms, bit for bit. It acts only where the seam hands
        # the solver its sweep (`_crossing_anchor_plan`, the NEC-5 drop-in's
        # stepping FR); a lone solve has no sweep and fills exactly.
        self._crossing_anchors = bound["crossing_anchors"]
        self._crossing_anchor_plan = None
        # The cross blocks and node charges from one crossing table per fill
        # and a direct contraction (`crossing_cheb`, native), filled by the
        # C++ route (`_crossing_cheb_terms`). None defers to
        # MOMWIRE_X_CROSSING_CHEB; off is the shipped cross terms, bit for bit.
        self._crossing_cheb = bound["crossing_cheb"]
        # momwire#2125: the one-shot dense solve by complex64 LU and complex128
        # refinement, falling back to the ordinary in-place factor
        # (`_lapack.mixed_lu_scope`, opened around each `_lu_solve`). Off is
        # the flag-off solve, bit for bit.
        self._mixed_lu = bound["mixed_lu"]
        # momwire#1971: fill-pair reuse, the switch's razor2p row (native,
        # `_features`). "verify" also checks every window against the
        # shipped fill. Off (0) is the fill as it always was, bit for bit; 1
        # on, 2 verify. Any truthy `pair_reuse` is on, a front end's bspline
        # hint included, as on the sinusoidal solver. Outside the row's
        # reach it is off, and `pair_reuse_declined` says so.
        mode = pair_reuse
        verify = isinstance(mode, str) and mode == "verify"
        self._pair_reuse_from_registry = mode is None  # momwire#2186
        self._pair_reuse = 0 if not bound["pair_reuse"] else (2 if verify else 1)
        self._reuse_now = None
        # Why the last fill with reuse on did not take it (the Python route's
        # reason: `_pair_reuse_refusal`, or the plan's own `declined`), or
        # None when it did. The C++ routes keep theirs on the solve context
        # (`reuse_declined_reason`).
        self.pair_reuse_declined = (
            "not certified on this platform"
            if "pair_reuse" in self.features_withheld
            else None
        )
        # The C++ front route reads it with the constructor's own arguments.
        self._cxx_kwargs["pair_reuse"] = self._pair_reuse
        # momwire#1454: the exact kernel's point moments as a k-series
        # (`_features`' exact_kernel_series, native, reach 1). None defers to
        # `_exact_kernel_series.ENABLED` (MOMWIRE_X_EXACT_KERNEL_SERIES at
        # import, which a test may set); resolved where the correction runs
        # (`_exact_kernel_series_on`), so a solve the exact kernel never
        # engages never refuses it.
        if exact_kernel_series not in (None, False, True):
            raise ValueError(
                "exact_kernel_series must be None, False or True, got "
                f"{exact_kernel_series!r}"
            )
        self._exact_kernel_series_kw = exact_kernel_series
        # momwire#2494: the exact ring kernel on the near non-coaxial pairs
        # (`_bend_exact_kernel`, python; its reach is the registry entry's).
        # It acts on exactly the fills the coaxial correction acts on
        # (`_add_bend_exact_kernel`);
        # elsewhere it steps aside and `bend_exact_kernel_declined` says why.
        # Off is the fill as it always was, bit for bit.
        self._bend_exact_kernel = bound["bend_exact_kernel"]
        # Asked for (the keyword or the variable), not on by its default
        # (since 2026-12-27): only a request is warned about where it steps
        # aside, as a declined default-on feature is silent elsewhere.
        self._bend_asked = (
            _features.requested("bend_exact_kernel", bend_exact_kernel) is True
        )
        self._bend_warned = False
        self.bend_exact_kernel_declined = None
        self.bend_exact_kernel_pairs = 0
        self._bend_plan = None
        self._checkpoint()

        self.wavelength = float(wavelength)
        self.halfdriver_factor = float(halfdriver_factor)
        self.nsegs = int(nsegs)
        # The ground, in the four attributes `_potential_ground`'s factory
        # reads. All three of its rows are served now — the PEC plane (unit
        # 2), the reflection-coefficient ground (unit 4) and the Sommerfeld
        # one (unit 5) — so these four are the solver's own state, validated
        # here exactly as `BSplineSolver` validates them (same values, same
        # wording, same ValueErrors, including sommerfeld's requirement of a
        # ground_eps to be the permittivity OF), and the factory's branching
        # then lands where the caller asked.
        self.ground_z = _ground_spec.normalize_ground_kwargs(
            ground_z,
            ground_eps,
            ground_model,
            ground_phi_mode,
            checks=("finite_z", "model", "eps_needs_z", "phi_mode"),
        )
        self.ground_eps = ground_eps
        self.ground_model = ground_model
        self.ground_phi_mode = ground_phi_mode

        self.c = 1 / np.sqrt(self.eps * self.mu)
        self.freq = self.c / self.wavelength
        self.omega = 2 * np.pi * self.freq
        self.k = 2 * np.pi / self.wavelength
        self.halfdriver = self.halfdriver_factor * self.wavelength / 4

        # `None` means DERIVE, resolved below once the mesh is known
        # (momwire#800); an explicit integer is taken verbatim and reproduces
        # the pre-#800 answer bit for bit. `n_qp_path` itself is assigned
        # after the mesh resolution, not here.
        self._n_qp_path_arg = None if n_qp_path is None else int(n_qp_path)
        self.n_qp_source = int(n_qp_source)
        self.n_qp_sommerfeld = int(n_qp_sommerfeld)
        self.nec5_quadrature = bool(nec5_quadrature)
        if self._n_qp_path_arg is not None and self._n_qp_path_arg < 1:
            raise ValueError("n_qp_path, n_qp_source and n_qp_sommerfeld must be >= 1")
        if self.n_qp_source < 1 or self.n_qp_sommerfeld < 1:
            raise ValueError("n_qp_path, n_qp_source and n_qp_sommerfeld must be >= 1")
        # razor2p's far-mesh accuracy class, stated ONCE per construction
        # (momwire#845). Emitted after the argument validation above so a
        # deck that is going to be refused is refused rather than advised
        # about, and before any geometry work so the advisory never depends
        # on the mesh — it is unconditional by measurement, not by choice:
        # every solve-free predictor of the error was measured over the
        # antennaknobs catalog and none correlates with it (far segment
        # length, the obvious one, reads +0.021). See `_razor_class`.
        #
        # BOTH lanes, not just `nec5_quadrature`. The class belongs to the
        # path-TESTING rule, which the two razor lanes share: #845's probe 3
        # puts razor-GL within 2 ohm of razor2p at every mesh, so the
        # Gauss-Legendre lane is in the same first-order class and owes the
        # same statement. An earlier draft scoped this to the shipped roster
        # entry on the grounds that reaching GL means constructing
        # `RazorSolver` directly for convergence or certification work
        # (momwire#753 retired it from the roster) -- but that caller is
        # precisely the one who must be told, and a lane that warns about
        # nothing while sharing the defect is the shape of silence #852 and
        # #845 both turned up. So it is unconditional on the class, exactly as
        # it is unconditional on the mesh.
        _razor_class.warn_far_mesh_class()

        if not wires:
            raise ValueError("wires must be non-empty")
        # momwire#2222: a buried wire's free end in the plane ends in the soil
        # (`_medium_spec.soil_free_ends`), before anything reads the geometry.
        wires, self.soil_ends = _medium_spec.soil_free_ends(wires, self.ground_z)
        self.wires_polylines = [np.asarray(w, dtype=float) for w in wires]
        # None means infer from the geometry (momwire#590 step 3b). A list
        # overrides it -- most usefully by declaring FEWER junctions than
        # the geometry has, which is how a caller says two coincident ends
        # are deliberately apart. That case was previously inexpressible
        # here, and it is the whole reason the old refusal was wrong to
        # call a spec "either redundant or a disagreement with the mesh":
        # a deliberate disagreement is a legitimate model.
        self._declared_junctions = (
            None if junctions is None else [list(g) for g in junctions]
        )
        # `_wire_media`'s memo (momwire#813). Geometry and the three ground
        # kwargs are frozen after `__init__`, so the labels are computed once
        # — `BSplineSolver._cached_wire_media` is the same store under the
        # same rule.
        self._cached_wire_media = None
        _wire_spec.check_polylines(self.wires_polylines)
        # Validates the geometry against the plane (and is re-read at
        # basis-build time for the grounded ends themselves).
        self._ground_ends()
        # momwire#282 stage 1's D3, the row every solver with a refl-coef
        # ground refuses: contact under `refl-coef` is a MODEL failure at zero
        # clearance and not an implementation one, so it is refused here on
        # exactly the scan `BSplineSolver` and `SinusoidalSolver` use and with
        # exactly their sentence. momwire#624 lifted the SOMMERFELD half of
        # what this block used to refuse — see the module note above
        # `_remainder_qp` for what measuring §4.3's hypothesis found.
        if self.ground_eps is not None and self.ground_model == "refl-coef":
            touching = _ground_spec.contact_ends(self.wires_polylines, self.ground_z)
            if touching:
                where = ", ".join(
                    f"{_wire_spec.wire_name(self._wire_labels, w, bare=True)} {kind}"
                    for w, kind in touching
                )
                raise NotImplementedError(
                    f"{where} lies in the ground plane: "
                    f"{_ground_spec.CONTACT_UNDER_REFL_COEF_REFUSAL}"
                )

        n_w = len(self.wires_polylines)
        # Per-wire conductor radius (stevenmburns/momwire#147), spelled
        # exactly as the siblings spell it: `wire_radius` keeps the caller's
        # value, `_radius_per_wire` is the normalized (n_wires,) array and
        # `_uniform_radius` is the scalar fast path — the common radius when
        # every wire shares one (however it was spelled), else None. The
        # reduced kernel takes the SOURCE segment's radius; see
        # `_seg_moments_prepare` for the convention, and for what the NEC-5
        # lane can and cannot say about it.
        self.wire_radius = wire_radius
        self._radius_per_wire, self._uniform_radius = _wire_spec.normalize_wire_radius(
            wire_radius, n_w
        )

        # The buried readings, AFTER the radius normalisation: the crossing
        # arm's scope check (`_crossing_junctions`) reads `_radius_per_wire`,
        # because the radii are part of the crossing serve's validated scope
        # (one per side of the interface, and one node when there are two;
        # momwire#524 phase 2, antennaknobs plan U5, momwire#1149 U2b). They still need the
        # ground attributes set above, which bare `__new__` probes of the
        # scan itself never set.
        self._refuse_buried_geometry()
        # The extended kernel (momwire#398 D1). Off is the default and is
        # structurally absent, not skipped: `_ek_labels` is never called, no
        # EK spec is built, and `_seg_moments_prepare` takes `ek=None` — the
        # EK-off answer is bit-for-bit the answer this class gave before the
        # kernel existed, on every lane. The eligibility scan is O(N·G) and
        # is cached per geometry object and per mirror flag, exactly as
        # `BSplineSolver._ek_axis_labels` caches it.
        #
        # On a buried deck it is served IN PART (momwire#1614, bspline's rule
        # from momwire#1170 stage 0): NEC's O(a²) tube expansion was derived
        # in free space, not in a lossy medium (momwire#812), so only the
        # above-ground medium's own fill takes it -- every pair there is two
        # above-ground segments, direct or image -- and the below medium's
        # fill and the two cross blocks keep the reduced kernel
        # (`_assemble_Z_crossing`). A wholly buried deck therefore solves
        # reduced everywhere. The first buried fill says so once
        # (`_advise_ek_above`).
        self.extended_kernel = bool(extended_kernel)
        self._cached_ek_groups = None
        self._warned_ek_above = False
        # The exact ring kernel on coaxial pairs (momwire#1433), through the
        # shared option (`_exact_kernel_seam`): False -- the default -- is
        # structurally absent (no line of the correction runs), True is
        # refused by name on the routes it does not serve, and "auto" is
        # resolved at the end of __init__ once the mesh is final.
        self._exact_kernel_init(
            exact_kernel,
            auto_skip=_bspline._solved_wires(exact_kernel_auto_skip, self._wire_dedup),
        )

        self.n_per_edge_per_wire = _wire_spec.normalize_mesh(
            self.wires_polylines,
            n_per_edge_per_wire,
            self.nsegs,
            int_counts=True,
            every_edge=True,
            terse=False,
        )

        # ---- the outer path order (momwire#800) --------------------------
        # Resolved HERE rather than beside the other quadrature knobs,
        # because deriving it needs the mesh and the mesh is only settled on
        # the line above. An explicit integer never reaches the derivation.
        self.n_qp_path = (
            self._n_qp_path_arg
            if self._n_qp_path_arg is not None
            else derive_n_qp_path(
                self.k, self.wires_polylines, self.n_per_edge_per_wire
            )
        )

        if self._declared_junctions is not None:
            # momwire#522's guardrail, which BSplineSolver and SinusoidalSolver
            # have run since that issue. Razor and harrington only started
            # accepting a spec in momwire#590 step 3b, so they were the two
            # spellings it did not cover -- a wrong wire index welds ends that
            # sit nowhere near each other and produces a well-posed WRONG model
            # that converges cleanly, which is the #518 postmortem exactly.
            #
            # Calling the existing check rather than writing a second one: its
            # tolerance is scale-aware (1e-3 of the shortest terminal segment,
            # floored at 1e-5 m so the deck front's node grid can never fire
            # it), and a flat threshold picked here would be both a seventh
            # "same point" number and a worse-calibrated one.
            _wire_spec.check_junction_coincidence(
                self.wires_polylines,
                self.n_per_edge_per_wire,
                canonical_groups(self._declared_junctions),
            )

        # ---- series node gaps (momwire#603 U4) ---------------------------
        # The SPEC is `_wire_spec.normalize_node_gaps`, shared with the
        # B-spline row: every rule in it is about the spec and the topology,
        # not about a basis.  Validated here rather than at first solve so a
        # malformed gap is a constructor error like every sibling's.
        groups = self._find_junctions()
        # The ungrounded junctions as the other families spell them (each a
        # list of `(wire, end)`), which the sector routes' deck rule reads
        # (`_rotational_symmetry.sector_map`, momwire#2323).
        self.junctions = [
            [(int(w), str(e)) for w, e in g["ends"]]
            for g in groups
            if not g["grounded"]
        ]

        # ---- the one-segment wire (momwire#608) --------------------------
        # A one-segment wire used to be refused outright, on the grounds that
        # it "carries no tent" and that two junction tents "would overlap on
        # that one segment".  The second half was simply wrong: a wire
        # junctioned at both ends carries one tent per junction, and two tents
        # sharing a segment is what every INTERIOR segment of every wire
        # already is — they are that segment's two Lagrange bases.  The
        # refusal cost the EZNEC corpus five decks (74 one-segment polylines
        # across them, every one junctioned at one end or both).
        #
        # What is true is the FIRST half, and only for a wire junctioned at
        # NEITHER end: it carries no basis at all, so it holds no current, and
        # a solve including it is bit-identical to one that omits it.  That is
        # not razor's quirk — the licensed engine counts the same wire as an
        # element and gives it no unknown either, and prints the same
        # impedance with and without it.  Reproducing that silently is the one
        # thing this class will not do: the caller declared a scatterer and
        # would get a scatterer-free answer with nothing said.  So the wire is
        # refused, and the message says which wire and what to do about it.
        #
        # This check is also the ONLY one the empty model needs, which is why
        # `_build_geometry` no longer carries a second. It used to raise "no
        # unknowns: every wire needs >= 2 segments" on `n_interior == 0`,
        # counting the interior knots and not the junction tents — so it
        # refused a closed triangle of three one-segment wires, which has no
        # interior knot anywhere and three perfectly good tents. A model with
        # no basis at all is exactly a model whose every wire is one segment
        # and unjoined, so the loop below is that check, per wire and with a
        # wire index in the message.
        joined = {end for g in groups for end in g["ends"]}
        for i, npe in enumerate(self.n_per_edge_per_wire):
            if sum(npe) > 1:
                continue
            if (i, "start") in joined or (i, "end") in joined:
                continue
            raise ValueError(
                f"wire {i}: a one-segment wire junctioned at neither end "
                "carries no basis — it would hold no current and scatter "
                "nothing, and the solve would be identical to one without it "
                "(split it in two, or drop it). A one-segment wire whose end "
                "meets something is fine, whether that is another wire or the "
                "ground plane: the tent such an end carries is the basis an "
                "interior segment carries."
            )

        self.node_gaps = _wire_spec.normalize_node_gaps(
            node_gaps,
            [list(g["ends"]) for g in groups],
            len(self.wires_polylines),
        )
        grounded_members = {end for g in groups if g["grounded"] for end in g["ends"]}
        crossing = self._node_gap_crossing_groups(groups, grounded_members)
        for i, (w_i, end_i, _v) in enumerate(self.node_gaps):
            j = next(
                (
                    j
                    for j, g in enumerate(groups)
                    if (w_i, end_i) in map(tuple, g["ends"])
                ),
                None,
            )
            if j in crossing:
                # momwire#1569: a CROSSING node is grounded by geometry, not
                # shorted to the plane. `_build_geometry` gives it the
                # free-space topology (momwire#813), so the gap's column is
                # the named member's share of the node's through tents: the
                # series EMF between the named wire and the rest, as bspline
                # serves it (#1282) -- at two members the rising wire against
                # the buried one, at more (radials starting at a vertical's
                # base) the rising wire against the radials together, which
                # the source one segment up converges onto under refinement
                # (scratch/1569-crossing-gap/README.md).
                continue
            if (w_i, end_i) in grounded_members:
                raise ValueError(
                    f"node_gaps[{i}]: the source sits where the {end_i} of wire "
                    f"{w_i} meets the ground plane. That end is already "
                    "connected to the ground (momwire#151), so a source there "
                    "would be in series with the ground itself, which is not "
                    "served. Move the source one segment along the wire from "
                    "the ground, or connect the wire to the ground through a "
                    "short wire and put the source on that"
                )

        # ---- wire loading, the house API (momwire#427) -------------------
        # Two kinds, one equation. DISTRIBUTED series impedance Z'_w(ω)
        # [Ω/m] is spelled exactly as `BSplineSolver` / `SinusoidalSolver` /
        # `SinusoidalGalerkinSolver` spell it — same three kwargs, same
        # normalize/validate contract, same `_wire_loading` physics — so a
        # consumer swapping formulations passes the same dict. LUMPED loads
        # are razor's own kwarg, because the siblings serve a lumped load as
        # deck-level port algebra over a zero-volt `feeds` gap a consumer
        # stamps afterwards (see `momwire.deck._solver`), which this
        # formulation does not take: it is keyed by CLASS in
        # `_NATIVE_LOADING` there, not by any refusal — razor has served
        # `node_gaps` since momwire#603. What razor does instead is exact
        # and cheaper —
        # a load at a knot is a delta in Z_s(l) sitting inside exactly one
        # testing path, i.e. one diagonal entry (`_loading_stencil`).
        #
        # Only NORMALISATION happens here, and since momwire#428 not even
        # that is written here: `configure_loading` is the one normaliser
        # all four formulations run, and `_wire_loading.loading_for(self, ω,
        # geom)` is the one producer the fill reads (per-segment Z_s and the
        # resolved lumped sites). What stays razor's is the term —
        # `_loading_stencil` and `_apply_loading`.
        _wire_loading.configure_loading(
            self,
            n_w,
            wire_conductivity,
            insulation_radius,
            insulation_eps_r,
            distributed_rlc,
            insulation_loss_tangent,
        )
        self.lumped_loads = _wire_loading.normalize_lumped_loads(lumped_loads, n_w)

        # An EMPTY list is legal once there is a second kind of port
        # (momwire#603 U4): a deck whose only source is a series EMF at an
        # apex -- 0013's `EX 4,5,-1` -- has no gap feed at all, and inventing
        # one would be a spurious second port. What must not happen is a
        # solve with NO port, which is refused seeing both kinds.
        self.feeds = _wire_spec.normalize_feeds(
            feeds,
            feed_wire_index,
            feed_arclength,
            n_w,
            other_ports=(self.node_gaps,),
            empty_refusal=(
                "no ports: give at least one feeds= gap or one node_gaps= series EMF"
            ),
            empty_after_entries=True,
        )
        # The single-feed convenience attributes, and None when there is no
        # gap feed to describe — a node-gap-only model is a legal shape since
        # momwire#603 U4 and these two were never more than a shorthand for
        # `feeds[0]`.
        self.feed_wire_index = self.feeds[0][0] if self.feeds else None
        self.feed_arclength = self.feeds[0][1] if self.feeds else None

        self.z = None
        self._cached_geometry = None
        if self.exact_kernel_requested == "auto":
            self.exact_kernel = self._resolve_exact_kernel_auto()
        # The advisories read the RESOLVED kernel (momwire#1412/#1433).
        exact_runs, servable = self._exact_kernel_resolved()
        gaps = _wire_spec.solver_gaps(self)
        short_ek, gap_ek = self._exact_kernel_advisory_kernels(
            exact_runs, servable, gaps
        )
        # momwire#1378: any segment under two radii, anywhere (not only at a gap).
        # Advisory, once per solver, on the final mesh; silent where the exact
        # ring kernel runs (on a buried deck, on the wires it reaches).
        _wire_spec.advise_short_segments(
            type(self).__name__,
            self.wires_polylines,
            self.n_per_edge_per_wire,
            self._radius_per_wire,
            exact_kernel=short_ek,
            wire_labels=self._wire_labels,
        )
        if exact_runs and getattr(self, "_crossing", False):
            self._advise_crossing_pairs()
        # momwire#959: segments below the radius AT A GAP. Advisory, once per
        # solver. Razor's gaps are knots of zero width, so under the exact
        # kernel the text states the drift and points at bspline's end-port
        # feed rather than offering one (`EXACT_KERNEL_FIXED_GAP_FEED`).
        _wire_spec.advise_gap_mesh_floor(
            type(self).__name__,
            self.wires_polylines,
            self.n_per_edge_per_wire,
            self._radius_per_wire,
            self.extended_kernel,
            gaps,
            gap_model="knot",
            exact_kernel=gap_ek,
            fixed_gap_feed=self.EXACT_KERNEL_FIXED_GAP_FEED,
        )
        if self.exact_kernel_requested is True and self.feeds:
            warnings.warn(
                _exact_kernel_seam.point_gap_warning(self.EXACT_KERNEL_FIXED_GAP_FEED),
                RuntimeWarning,
                stacklevel=2,
            )
        # momwire#2323: the sector routes (`_razor_sector`), the harmonic
        # reading and the mirror group, as on the point-matched sinusoidal
        # solver. LAST: the check reads the junctions, ports and loading
        # above, and refuses (keyword) or declines (variable) here. None is
        # the whole of the default path: no attribute the dense fill or
        # solve reads changes, and no route code runs.
        self._rotational_map = None
        self._rotational_copy_spread = None
        # Either symmetry switch on, whatever the check decided: the buried
        # front route leaves such a solve to Python (momwire#2344), as the
        # executable refuses both.
        self._rotational_asked = bool(
            bound["rotational_symmetry"] or bound["partial_rotational_symmetry"]
        )
        self.rotational_symmetry, self._rotational_map = _rotational_symmetry.resolve(
            self,
            rotational_symmetry,
            bound["rotational_symmetry"],
            self._rotational_check,
            extra_refusal=(
                "rotational symmetry: the exact kernel does not serve the sector"
                " route's restricted rows (momwire#1408)."
                if self.exact_kernel
                else None
            ),
            partial=(
                None
                if partial_rotational_symmetry is None
                else bool(partial_rotational_symmetry)
            ),
            partial_bound=bound["partial_rotational_symmetry"],
            # The split is bs2's alone (momwire#2238 step 2).
            readings=("harmonic", "mirror"),
            slower=self._sector_route_slower,
        )
        if self._rotational_map is not None and self._rotational_map.symmetric:
            # The idealised polylines `_adopt` swapped in are the deck the
            # C++ routes must build too (the crossing table checks its
            # front's segments against the fill's).
            self._cxx_kwargs["wires"] = list(self.wires_polylines)

    # -- the sector routes (momwire#2323, `_razor_sector`) -------------------

    def _rotational_ground_kind(self):
        """The ground's name for the rotational-symmetry rule, as the other
        families answer it: every ground razor fills is invariant under a
        rotation about a vertical axis."""
        if self.ground_z is None:
            return "free"
        if self.ground_eps is None:
            return "pec"
        return self.ground_model

    def _rotational_check(self):
        """The deck rule (`_rotational_symmetry.sector_map`) and razor's own:
        its tents carried onto tents by the reading (`_razor_sector.reading`).
        Reads the deck's geometry without caching it: `_adopt` may yet swap
        in the idealised polylines."""
        smap = _rotational_symmetry.sector_map(self)
        held = self._cached_geometry
        try:
            _razor_sector.reading(self, smap, self._build_geometry())
        finally:
            self._cached_geometry = held
        return smap

    def _sector_route_slower(self):
        """The sentence a sector route TRIED under its variable declines with
        when it would be slower than the dense fill, or None
        (`_rotational_symmetry.resolve`). Asked before the deck is read for
        sectors, so a deck that would not qualify either is declined with
        this sentence.

        The one such deck: a small crossing deck whose fill the crossing
        table serves (`_crossing_cheb_serves`). A sector's rows read the
        same boxes of the table as the whole deck's (by the symmetry), so
        building them does not shrink with the rows, and under ~160 segments
        what the rows save does not pay for that and the route's own work.
        Measured (Rocketlake avx2, 8 threads, the NEC-5 drop-in, median of
        5 under 16 radials and of 3 from 16, the route marking its own rows;
        scratch/2323-razor-sym/rzrep t2b_small, t2b_after): 3 buried radials (78 segments) 0.97x, 6 under
        a flat head (148) 0.98x and 0.87x under partial_rotational_symmetry;
        8 (168) 1.12x, 10 1.14x, 12 1.16x, 16 1.43x, 32 2.22x, 64 3.64x.
        Before the remainder's pairs and the table's marks shrank
        (momwire#2323 follow-up) the curve crossed at the same place: 0.95x,
        0.93x / 0.85x, then 1.07x at 8 radials, 1.64x at 64. A deck under the
        table's size scope (2 radials, 60 segments: 1.03x) or with no
        crossing (16 elevated radials, 248 segments: 1.14x) keeps the
        route."""
        if not self._crossing_cheb_serves():
            return None
        if self._total_segments() >= _SECTOR_MIN_TABLE_SEGMENTS:
            return None
        # one printout line: the served note cuts at `_served.WIDTH` (132)
        return (
            "rotational symmetry: the crossing table fills this small a deck "
            "faster whole than one sector (momwire#2323)."
        )

    def _total_segments(self):
        """The deck's segment count, its geometry read and left uncached."""
        held = self._cached_geometry
        try:
            return int(self._build_geometry()["n_segs_total"])
        finally:
            self._cached_geometry = held

    def _crossing_cheb_serves(self):
        """Whether the dense fill's cross terms would come from the
        `crossing_cheb` table (`_crossing_cheb_terms`): the feature on, the
        NEC-5 path rule, the kernel built, no jacket, a deck with a tent
        across the plane, inside the table's size scope (asked of the C++
        route's own measure, `razor_crossing_cheb_in_scope`). A table that
        declines inside the fill cannot be known here. Reads the deck's own
        geometry and leaves none cached: the sector route may yet swap in
        its idealised polylines."""
        if not getattr(self, "_crossing_cheb", False) or not self.nec5_quadrature:
            return False
        if not hasattr(_acc, "crossing_cheb_1173") or not hasattr(
            _acc, "razor_crossing_cheb_in_scope"
        ):
            return False
        if self.insulation_radius is not None and np.any(
            np.isfinite(self.insulation_radius)
        ):
            return False
        if self.ground_z is None:
            return False
        try:
            media = self._wire_media()
        except (ValueError, NotImplementedError):
            return False  # refused there, in its own words
        if _medium_spec.BELOW not in media:
            return False
        held = self._cached_geometry
        try:
            geom = self._build_geometry()
            if not self._crossing_tents(geom):
                return False
        finally:
            self._cached_geometry = held
        off = np.asarray(geom["seg_offsets"], dtype=np.int64)
        per_wire = np.diff(off)
        below = np.repeat(
            np.array([m == _medium_spec.BELOW for m in media], dtype=np.int64),
            per_wire,
        )
        radius = np.repeat(
            np.asarray(self._radius_per_wire, dtype=np.float64), per_wire
        )
        p0 = np.asarray(geom["seg_p0"], dtype=np.float64)
        h = np.asarray(geom["seg_h"], dtype=np.float64)
        t = np.asarray(geom["seg_t"], dtype=np.float64)
        return bool(
            _acc.razor_crossing_cheb_in_scope(
                np.ascontiguousarray(p0[:, 2]),
                np.ascontiguousarray(p0[:, 2] + h * t[:, 2]),
                np.ascontiguousarray(h),
                radius,
                below,
                float(self.ground_z),
            )
        )

    # -- the exact-kernel option's hooks (`_exact_kernel_seam`, momwire#1433)
    # Razor's feeds are knots: no gap of fixed width to offer.
    EXACT_KERNEL_FIXED_GAP_FEED = False
    # momwire#1619 stage 1: the above medium's own fill of a crossing or
    # detached deck takes the correction (`_assemble_Z_crossing`).
    _serves_exact_kernel_above_buried = True
    # momwire#2498: and the buried coaxial pairs, at Re(k_m) in the lower
    # medium's permittivity (`_exact_kernel_seam.below_kernel_wavenumber`),
    # on the wholly buried fill and on the below medium's own fill of a
    # crossing or detached deck; so a wholly buried deck is served and
    # "auto" asks every segment.
    _serves_exact_kernel_below_buried = True

    def _exact_kernel_buried(self):
        # Read with defaults: probes that stub `_refuse_buried_geometry` (the
        # wire-media gates) construct a solver whose route flags were never
        # set, and the advisories ask this at construction.
        return bool(
            getattr(self, "_below_plane", False)
            or getattr(self, "_detached", False)
            or getattr(self, "_crossing", False)
        )

    def _exact_kernel_lossy(self):
        return bool(np.iscomplexobj(self.k))

    def _exact_kernel_h_and_a(self):
        geom = self._build_geometry()
        h, a = geom["seg_h"], self._seg_radius(geom)
        seg_off = np.asarray(geom["seg_offsets"], dtype=np.int64)
        wire = np.repeat(np.arange(seg_off.size - 1), np.diff(seg_off))
        if self._exact_kernel_buried() and not self._serves_exact_kernel_below_buried:
            # momwire#1619: only the above medium's segments are corrected.
            above = self._above_segments(geom)
            return h[above], a[above], wire[above]
        return h, a, wire

    def _exact_kernel_any_above(self):
        return any(m == _medium_spec.ABOVE for m in self._wire_media())

    def _advise_crossing_pairs(self):
        """momwire#2498: the coaxial pair spanning the interface at a
        crossing node -- a crossing tent's two wing segments, collinear --
        keeps the fill's kernel under the exact kernel, as every pair across
        the interface does. Where either segment is under `ShortSegments`'
        floor, say so (`ExactKernelNotApplied`), once per solver."""
        geom = self._build_geometry()
        seg_h, seg_t = geom["seg_h"], geom["seg_t"]
        seg_a = self._seg_radius(geom)
        worst = None
        for m, _below in self._crossing_tents(geom):
            s0, s1 = (int(q) for q in geom["wing_seg"][m])
            if abs(float(np.dot(seg_t[s0], seg_t[s1]))) < 1.0 - 1e-9:
                continue
            ratio = min(seg_h[s0] / seg_a[s0], seg_h[s1] / seg_a[s1])
            if ratio < _wire_spec.SHORT_SEGMENT_FLOOR and (
                worst is None or ratio < worst
            ):
                worst = float(ratio)
        if worst is None:
            return
        warnings.warn(
            _wire_spec.ExactKernelNotApplied(
                f"{type(self).__name__}: the coaxial pair spanning the ground "
                f"interface at a crossing node keeps the fill's thin-wire "
                f"kernel under the exact ring kernel, and its segments are "
                f"{worst:.3g} radii long; below "
                f"{_wire_spec.SHORT_SEGMENT_FLOOR:g} radii the thin-wire "
                f"kernels are outside their validity (momwire#2498)."
            ),
            stacklevel=3,
        )

    def _exact_kernel_gap_estimates(self):
        """momwire#2498: ``(0.0, below)``, below the largest
        `_exact_kernel_seam.gap_error_estimate`
        over the BURIED segments at a port's knot -- each feed's two wing
        segments, and each node gap's junction (every member's end segment)
        -- at |k_m|, the lower medium's wavenumber. A buried knot gap fills
        with the reduced kernel, whose excess shunt susceptance there is
        w|eps_m|a f(h/a), ~|eps~| times its free-space size; on momwire#2498's
        decks at h/a 5.05 it held razor2p 1.25-1.62 % off the NEC-5 binary,
        0.02-0.04 % with the correction. f is bs2's measured node-gap excess,
        a proxy here, which over-reads razor2p's real move by about 100x; the
        estimate is compared against `EXACT_KERNEL_AUTO_BURIED_GAP_ERROR`
        (1e-3), under which the kernel's move left the error against NEC-5
        unchanged to two figures (momwire#2498's review sweep). An
        above-ground segment is not asked: every above-ground decision stays
        the 3-radii rule's. The wires "auto" skips are skipped
        here too. The C++ front mirrors it (`Front::exact_gap_estimate`)."""
        if not self._exact_kernel_buried():
            return 0.0, 0.0
        geom = self._build_geometry()
        below = ~self._above_segments(geom)
        if not below.any():
            return 0.0, 0.0
        seg_off = np.asarray(geom["seg_offsets"], dtype=np.int64)
        wire_of = np.repeat(np.arange(seg_off.size - 1), np.diff(seg_off))
        bases = []
        for w, arc, _v in self.feeds:
            (_arc, basis, _k), _t = self._knot_pick(geom, int(w), arc, tap=False)
            bases.append(int(basis))
        for w, end, _v in self.node_gaps:
            for jn in geom["junctions"]:
                if (int(w), end) in jn["ends"]:
                    bases.extend(int(b) for b in jn["bases"])
        skip = set(self.exact_kernel_auto_skip)
        h_all, a_all = geom["seg_h"], self._seg_radius(geom)
        eps_t = _ground_refl.eps_tilde(self.ground_eps, self.omega, self.eps)
        k_abs = abs(_sommerfeld_below.k_medium(eps_t, self.k))
        est = 0.0
        for m in bases:
            for q in geom["wing_seg"][m]:
                q = int(q)
                if not below[q] or int(wire_of[q]) in skip:
                    continue
                h, a = float(h_all[q]), float(a_all[q])
                est = max(est, _exact_kernel_seam.gap_error_estimate(k_abs, a, h))
        return 0.0, est

    def _above_segments(self, geom):
        """(n_seg,) bool: the segments of the wires above the ground."""
        seg_off = np.asarray(geom["seg_offsets"], dtype=np.int64)
        media = np.array([m == _medium_spec.ABOVE for m in self._wire_media()])
        return np.repeat(media, np.diff(seg_off))

    # ------------------------------------------------------------------
    # geometry

    def _node_gap_crossing_groups(self, groups, grounded_members):
        """The CROSSING groups a node gap names (momwire#1569): bspline's
        `_node_gap_crossing_junctions` over razor's detected groups. Empty
        unless a gap names a grounded member and some wire is buried, so no
        other deck reaches the crossing scope (and its refusals) from here."""
        named = {(w, e) for w, e, _v in self.node_gaps}
        if not (named & grounded_members) or self.ground_z is None:
            return frozenset()
        if _medium_spec.BELOW not in self._wire_media():
            return frozenset()
        candidates = {
            j
            for j, g in enumerate(groups)
            if g["grounded"] and set(map(tuple, g["ends"])) & named
        }
        return frozenset(candidates & set(self._crossing_junctions()))

    def _grounded_junction_ends(self):
        """The ``(wire, "start"|"end")`` pairs in a junction whose shared
        point lies IN the ground plane — `_below_interface.grounded_junction_ends`
        over the DETECTED groups (`_find_junctions`), which is the one thing
        this trunk and bspline's may differ by here (momwire#700, #980)."""
        return _below_interface.grounded_junction_ends(
            self.wires_polylines,
            self.ground_z,
            (g["ends"] for g in self._find_junctions()),
        )

    def _wire_media(self):
        """One `_medium_spec` label per wire, cached per instance.

        `BSplineSolver._wire_media`'s twin under its own name (momwire#813),
        so a consumer that wants "which side of the interface is each wire
        on" asks both trunks the same question — antennaknobs' buried
        catalog gate is the first (antennaknobs#1103), and this module's own
        crossing assembly is the second.

        Raises the crossing / no-lower-medium / contact+buried refusals by
        their shared names, exactly as it did inline before this method
        existed.
        """
        if self._cached_wire_media is None:
            self._cached_wire_media = _medium_spec.wire_media(
                self.wires_polylines,
                self.ground_z,
                lower_medium=(
                    self.ground_eps is not None and self.ground_model == "sommerfeld"
                ),
                pec=self.ground_eps is None,
                crossing_ends=self._grounded_junction_ends(),
            )
            # momwire#1946: advisory only, read once per solver from the labels.
            _near_surface.warn_for_solver(self, self._cached_wire_media)
        return self._cached_wire_media

    def _crossing_junctions(self):
        """Indices of the DETECTED junctions that cross the interface, after
        the crossing serve's scope check — `_below_interface.crossing_junctions`,
        the same function bspline's declared groups go through (momwire#524
        phase 2, shared since #980). It is the LABEL the route, the scope
        audit and antennaknobs#1103 all read.

        Razor opts into the TWO-RADIUS node as bspline does (momwire#1149
        U2b; bspline since antennaknobs plan U5): every buried wire at one
        radius and the node's above member at another is served, and the
        shared scope keeps refusing, with bspline's sentences, a spread among
        the buried wires and a two-radius deck with several nodes. Razor's
        fill needs no side table for it: every cross block and the node term
        take their SOURCE wire's radius (`_assemble_Z_crossing`,
        `_crossing_node_charges`), the convention its reduced kernel takes
        everywhere."""
        media = self._wire_media()
        groups = self._find_junctions()
        return _below_interface.crossing_junctions(
            media,
            [g["ends"] for g in groups],
            {j for j, g in enumerate(groups) if g["grounded"]},
            self.wires_polylines,
            self.ground_z,
            self._radius_per_wire,
            two_radius=True,
        )

    def _crossing_node_members(self):
        """A `_crossing_fill.NodeArm` per member of every crossing junction,
        through the shared walk bspline's advisory reads
        (`_below_interface.crossing_node_members`). Razor has no stand-off
        floor (momwire#865 is bspline's), so no arm carries one and the
        advisory's floor clause never binds here."""
        return _below_interface.crossing_node_members(
            self._crossing_junctions(),
            self._wire_media(),
            [g["ends"] for g in self._find_junctions()],
            self.wires_polylines,
            self.n_per_edge_per_wire,
            lambda _w: None,
        )

    def buried_serve_refusal(self):
        """The sentence this deck's buried fill would refuse with, or None
        (momwire#1149 U2b; `BSplineSolver.buried_serve_refusal`'s twin, for
        antennaknobs#1464's exact pre-flight).

        EXACT, not conservative: it asks the fill's own fill-time questions
        through the same calls the fill makes, on the same geometry, and
        stops before any grid. On razor that is one — the jacket on a
        buried wire of a crossing deck that momwire#1149 U3 refused here is
        served since momwire#1154:

        * the below family's grazing floor
          (`_below_plane_grazing_refusal`), over the full geometry of a
          wholly-buried deck, or over the buried SUB-geometry of a crossing
          or detached one with the declared crossing nodes skipped — which
          is what makes it exact where the vertex helper is not: a crossing
          node's vertex sits in the plane, and two of them at different
          nodes pair at theta = 0 (antennaknobs#1464).

        Everything else razor refuses on a buried deck it refuses at
        CONSTRUCTION (`_refuse_buried_geometry` and the shared crossing
        scope), so a solver that exists has passed it; a caller that wants
        those sentences constructs the solver inside its own try. The bundle
        refusal (momwire#846) is a solve-time refusal of any deck, buried or
        not, and is not asked here.

        None when the deck has no ground or no buried wire, or when the fill
        would reach its grids.
        """
        if self.ground_z is None or not (
            self._below_plane or self._detached or self._crossing
        ):
            return None
        try:
            geom = self._build_geometry()
            if self._below_plane:
                return self._below_plane_grazing_refusal(geom)
            tents = self._crossing_tents(geom)
            nodes = self._knot_points(geom)[[m for m, _ in tents]]
            geom_b, _rows, _chop = self._medium_geometry(geom, _medium_spec.BELOW)
            return self._below_plane_grazing_refusal(geom_b, nodes)
        except (ValueError, NotImplementedError) as exc:
            return str(exc)

    def _refuse_buried_geometry(self):
        """The construction-time buried readings, through `_medium_spec`.

        Routed through the shared `_medium_spec.wire_media` so BOTH trunks
        refuse buried geometry with the SAME sentences (momwire#651): it
        raises the crossing, the no-lower-medium and the contact+buried
        refusals by their shared names. What is left sets ONE of three
        routes (momwire#1149): `_crossing` (a junction in the plane, refused
        by name while `_SERVE_CROSSING` is off), `_detached` (above and
        buried wires with no junction in the plane) or `_below_plane` (every
        wire below). All three are False in free space and clear of the
        plane.

        Called from ``__init__`` only: this is validation of the frozen
        geometry-plus-ground state, not part of the `_ground_ends` scan the
        basis build re-asks (and which bare ``__new__`` probes call without
        the ground attributes this reading needs).

        **The crossing exemption is passed now** (momwire#813). It used to
        be withheld, on `wire_media`'s own rule that "a caller with no
        crossing basis (razor) passes nothing and keeps the refusals
        verbatim" — and the cost of that was a refusal that told the reader
        to do what they had already done: a deck SPLIT at the interface into
        a below wire and an above wire with the junction declared, which is
        the shape the crossing refusal asks for, was answered with the
        crossing refusal, because without the exemption the below wire's
        plane-touching anchor reads as a mid-span crossing. While the
        crossing serve is off it refuses still, now for the reason that is
        true.
        """
        self._below_plane = False
        self._detached = False
        self._crossing = False
        gz = self.ground_z
        if gz is None:
            return
        media = self._wire_media()
        if _medium_spec.BELOW in media:
            # The CROSSING deck first, and keyed on the declared junction
            # rather than on the media pair. BELOW + ABOVE is not enough:
            # a DETACHED buried radial under an elevated monopole is also
            # both, and it is not a crossing deck — it has no tent in the
            # plane, and it takes the detached route below (momwire#1149 U1).
            # `_crossing_junctions` is the question, and past the crossing
            # serve's scope it raises the adjudication's own sentences.
            if self._crossing_junctions():
                if not _SERVE_CROSSING:
                    raise ValueError(_CROSSING_NOT_SERVED_REFUSAL)
                self._crossing = True
                return
            w = media.index(_medium_spec.BELOW)
            zmin = float(np.asarray(self.wires_polylines[w])[:, 2].min())
            if not _SERVE_BELOW_PLANE:
                raise ValueError(
                    f"wire {w} lies wholly below the ground plane (min z = "
                    f"{zmin:.6g} < ground_z = {gz:g}), and "
                    f"{_BURIED_FILL_REFUSAL}"
                )
            if _medium_spec.ABOVE in media:
                # momwire#1149 U1: a DETACHED deck — above and buried wires,
                # no junction in the plane. `_assemble_Z_crossing` serves it
                # with ZERO crossing tents: each medium's own fill on its own
                # sub-geometry plus the trunk's two cross blocks on razor's
                # path axes, which is exactly the crossing assembly minus the
                # node. Every piece of that was measured twin-grade and
                # reciprocity-decaying on its own (scratch/razor-buried-
                # scoping probes 5 and 10); the node is what U2 is for.
                # Any mix of wire radii since momwire#1149 U2b: each medium's
                # sub-geometry carries its segments' radii and each cross
                # block takes its source wire's (`_assemble_Z_crossing`).
                self._detached = True
                return
            # momwire#812, unit 1: the lower-medium family serves a deck that
            # is wholly below the plane.
            self._below_plane = True

    # The in-plane-edge refusal, one spelling for `_ground_ends`' vector path
    # and its walk (momwire#1420).
    _IN_PLANE_EDGE = (
        "wire {i} has an edge lying in the ground plane "
        "(both endpoints at ground_z) — degenerate over a "
        "conducting ground"
    )

    def _ground_ends(self):
        """Which wire ENDS lie in the ground plane; everything else refused.

        Returns the frozen set of ``(wire_index, "start" | "end")`` whose
        anchor is in the plane — empty in free space. A member of that set
        is a grounded end, and gets the grounded tent
        (:meth:`_junction_wings`) whose lower wing is its own image.

        The geometries that are NOT ground contact, and stay refused:

        * a wire with points BELOW `ground_z` is refused at construction by
          `_refuse_buried_geometry` (momwire#651) — the shared
          `_medium_spec` sentences, or razor's own buried-fill gap — so no
          such wire reaches this scan;
        * an EDGE lying in the plane (both its anchors at `ground_z`) is
          degenerate over a conducting ground: the edge coincides with its
          own image, so the fold cancels it and it carries no independent
          current. `ValueError`, `BSplineSolver`'s wording again;
        * an INTERIOR anchor in the plane is a wire that touches down
          mid-span. That is real physics — the knot there would carry its
          ordinary tent AND a second unknown for the current leaving into
          the plane — but it is a second basis change on top of this one
          and is not written, so `NotImplementedError`.

        A straight edge takes its minimum z at an anchor, so scanning the
        anchors sees every contact there is.

        The touch tolerance is `_ground_spec.ground_touch_tol`'s: 1e-6 of
        the wire's polyline length, loose enough for deck-import float
        noise at z=0 and far tighter than any deliberate stand-off.
        """
        gz = self.ground_z
        if gz is None:
            return frozenset()
        # momwire#1420: wires that are one straight edge each (every EZNEC
        # card) are asked all at once — the same per-wire tolerance and the
        # same `|z - gz| <= tol` test per anchor; such a wire has no interior
        # anchor, so the only refusal it can meet is the in-plane edge, named
        # for the first wire that has one, as the walk below names it.
        ends = _ground_spec.two_point_ends(self.wires_polylines)
        if ends is not None:
            start, end = ends
            tol = _ground_spec.segment_touch_tols(start, end)
            at_start = np.abs(start[:, 2] - gz) <= tol
            at_end = np.abs(end[:, 2] - gz) <= tol
            in_plane = at_start & at_end
            if in_plane.any():
                raise ValueError(self._IN_PLANE_EDGE.format(i=int(np.argmax(in_plane))))
            # Inserted in the walk's order (wire by wire, start before end),
            # so even the frozenset's iteration order is the walk's.
            touching = set()
            for i in np.flatnonzero(at_start | at_end).tolist():
                if at_start[i]:
                    touching.add((i, "start"))
                if at_end[i]:
                    touching.add((i, "end"))
            return frozenset(touching)
        touching = set()
        for i, pl in enumerate(self.wires_polylines):
            tol = _ground_spec.ground_touch_tol(pl)
            at = np.abs(pl[:, 2] - gz) <= tol
            if np.any(at[:-1] & at[1:]):
                raise ValueError(self._IN_PLANE_EDGE.format(i=i))
            if np.any(at[1:-1]):
                raise NotImplementedError(
                    f"wire {i} touches the ground plane at an interior "
                    "anchor: RazorSolver serves ground contact at a wire END "
                    "only (momwire#398 unit 3). A mid-span touchdown needs a "
                    "second unknown at a knot that already carries a tent — "
                    "split the wire there, so the contact is two wire ends"
                )
            if at[0]:
                touching.add((i, "start"))
            if at[-1]:
                touching.add((i, "end"))
        return frozenset(touching)

    def _find_junctions(self):
        """Group coincident wire ends into junctions, grounded ones marked.

        Returns a list of ``{"ends": [...], "grounded": bool}``; `ends` is a
        list of ``(wire_index, "start" | "end")`` in the order the ends are
        listed — first wire first, and `start` before `end` within a wire.
        The first entry is the reference side A of every junction tent
        there, so this order is part of the basis definition (not that the
        answer depends on it: picking a different reference re-spells the
        same current space).

        A wire whose own two ends coincide is a closed loop and forms a
        group of two on its own. Grouping is by first match within
        `_JUNCTION_TOL`, which is **this module's own** absolute 1e-9 and
        agrees with nothing else in the tree. This paragraph used to claim
        it was "the same 'same point' tolerance the caller-facing geometry
        helpers use"; that was false, and momwire#429 correction 2 caught
        it. The layer that actually produces `junctions=` is the deck
        front end, which fuses span endpoints onto a
        `deck/_polylines._NODE_EPS` = 1e-6 m grid — a THOUSAND times
        looser, and a different algorithm (grid quantization, not
        first-match) under a different norm (per-coordinate rounding, not
        the Euclidean distance used here). Two ends the deck calls one
        node can therefore reach this grouping as two.

        What keeps that from biting today is the deck's own invariant, not
        an agreement between the numbers: `_polylines` documents that "by
        the time a model exists its coincident ends are already exactly
        equal", so the coarse grid is absorbing transform ulps rather than
        deciding connectivity. A caller assembling `junctions=` by hand,
        or a future front end that relaxes that invariant, would see the
        gap.

        Six disagreeing tolerances live across three algorithms and two
        norms in this tree, and unifying them is a deliberate future
        decision, NOT part of momwire#429's pure moves — that unit shared
        the TOUCH tolerance (`_ground_spec.ground_touch_tol`, five
        byte-identical spellings) and changed no value anywhere.

        A group survives if it carries a through-path (K >= 2 ends) or if it
        is GROUNDED, because the plane is then one more branch at the point:
        a lone grounded end is a group of one, and its one tent is the
        current leaving into the ground. `grounded` is `any` over the
        group's ends rather than `all` — the two tolerances differ (the
        touch tolerance scales with each wire's own length, the grouping
        tolerance is absolute), so coincident ends could otherwise disagree
        about a plane they share.
        """
        # momwire#1420: a construction asks this four times of the same
        # wires (the node-gap check, `_wire_media` via the grounded junction
        # ends, `_crossing_junctions`, `_build_geometry`), and on a small deck
        # the grouping was a tenth of the whole call. The answer is kept ON
        # THE SOLVER, stamped with the inputs it was computed from, so it
        # dies with the solver and a pool worker serving many decks holds
        # none of them; every caller gets fresh dicts and lists, since
        # `_build_geometry` rebuilds groups from them.
        stamp = (
            self.wires_polylines,
            len(self.wires_polylines),
            self.ground_z,
            self._declared_junctions,
        )
        kept = self.__dict__.get("_junctions_kept")
        if kept is None or not _same_stamp(kept[0], stamp):
            kept = (stamp, self._detect_junctions())
            self.__dict__["_junctions_kept"] = kept
        return [{"ends": list(g["ends"]), "grounded": g["grounded"]} for g in kept[1]]

    def _detect_junctions(self):
        """:meth:`_find_junctions` itself, uncached."""
        grounded_ends = self._ground_ends()
        labels, points = [], []
        for i, pl in enumerate(self.wires_polylines):
            labels.append((i, "start"))
            points.append(pl[0])
            labels.append((i, "end"))
            points.append(pl[-1])

        # The rule itself is `_junction_rule.grouped` (momwire#590 step 1) —
        # first match against group REPRESENTATIVES, non-transitively. It used
        # to be spelled here and a second time by hand in `harrington.py`.
        # Label and point order are unchanged, so the grouping and the
        # reference side A of every junction tent are what they always were.
        if self._declared_junctions is None:
            groups = grouped(labels, points, _JUNCTION_TOL)
        else:
            groups = canonical_groups(self._declared_junctions)
        out = []
        for g in groups:
            grounded = any(e in grounded_ends for e in g)
            if len(g) >= 2 or grounded:
                out.append({"ends": g, "grounded": grounded})
        return out

    def _junction_wings(self, seg_offsets, group):
        """Wing descriptors for one junction group's tents.

        Yields ``(seg_a, rise_a, sigma_a, seg_b, rise_b, sigma_b)`` per
        tent. `rise` says the junction sits at the segment's far (arc-h)
        end, so the tent rises with the segment's own arc coordinate;
        `sigma` turns +1 A of through-current into a signed multiple of
        that segment's arc direction. Side A carries the current INTO the
        junction (so +1 along arc if the wire joins by its end, −1 if by
        its start) and side B carries it back OUT (the mirror image). A
        free-air group of K ends yields K−1 such tents.

        A GROUNDED group yields K tents instead, one per end (momwire#398
        unit 3): the plane is one more branch, so K real ends meeting there
        carry K independent currents and no through-path is distinguished.
        Each grounded tent is the junction tent between a wire end and its
        OWN IMAGE — the through-current tent of the monopole-plus-image
        dipole, whose upper wing is the real contact segment and whose
        lower wing is that segment mirrored. Only the real wing is spelled
        here: the fold `Z = Z_free − Z_image` already evaluates every basis
        against the mirrored sources, so the image wing arrives with the
        right shape (the mirror preserves each segment's local arc
        coordinate), the right direction (−M·t̂, parallel for a vertical
        contact) and the opposite charge, for free. Side A — the image side
        — is therefore spelled as a wing carrying `sigma = 0`, which zeroes
        its tangent (T1), its charge doublet (T2) and its half of the
        testing path at once; its `(segment, rise)` copy side B's so that
        `_knot_points` still reads the contact point off wing A.
        """
        if group["grounded"]:
            for w, kind in group["ends"]:
                seg = seg_offsets[w + 1] - 1 if kind == "end" else seg_offsets[w]
                rise = kind == "end"
                yield (seg, rise, 0.0, seg, rise, -1.0 if rise else 1.0)
            return
        (w_a, kind_a) = group["ends"][0]
        for w_b, kind_b in group["ends"][1:]:
            seg_a = seg_offsets[w_a + 1] - 1 if kind_a == "end" else seg_offsets[w_a]
            seg_b = seg_offsets[w_b + 1] - 1 if kind_b == "end" else seg_offsets[w_b]
            rise_a = kind_a == "end"
            rise_b = kind_b == "end"
            yield (
                seg_a,
                rise_a,
                1.0 if rise_a else -1.0,
                seg_b,
                rise_b,
                -1.0 if rise_b else 1.0,
            )

    def _build_geometry(self):
        """Discretize every wire into segments and concatenate.

        Segments are stored by start point, unit tangent and length, which
        is the form both the static moments and the testing paths want.

        Every basis — interior tent or junction tent — is described by two
        WINGS, one per side of its knot, in flow order (side A first):

            wing_seg[n, j]    the segment the wing lives on
            wing_rise[n, j]   the knot is at that segment's arc-h end, so
                              the tent shape there is τ/h (else 1 − τ/h)
            wing_sigma[n, j]  ±1: the wing's current direction relative to
                              its segment's own arc direction

        An interior tent at knot n is ``([left, right], [True, False],
        [+1, +1])`` — the unit-1 convention, unchanged. Junction tents are
        appended after all interior bases, junction by junction, and get
        their wings from :meth:`_junction_wings`. A GROUNDED end's tent is
        one of those, with `wing_sigma[n, 0] == 0`: its side-A wing is the
        image's, which the fold supplies, so nothing real lives on it.
        `grounded_bases` lists those tents' indices, which is what the fill
        reads to give their ROW the plane as its potential reference.
        """
        if self._cached_geometry is not None:
            return self._cached_geometry

        per_wire = []
        seg_offsets = [0]
        basis_offsets = [0]
        p0_list, tan_list, h_list = [], [], []
        for w_idx, (pl, npe) in enumerate(
            zip(self.wires_polylines, self.n_per_edge_per_wire)
        ):
            w_p0, w_tan, w_h = [], [], []
            for e_idx in range(pl.shape[0] - 1):
                edge = pl[e_idx + 1] - pl[e_idx]
                edge_len = float(norm3(edge))
                if edge_len < 1e-15:
                    raise ValueError(f"wire {w_idx} edge {e_idx} has zero length")
                tan = edge / edge_len
                n_e = npe[e_idx]
                h_e = edge_len / n_e
                w_p0.append(pl[e_idx][None, :] + np.arange(n_e)[:, None] * h_e * tan)
                w_tan.append(np.tile(tan, (n_e, 1)))
                w_h.append(np.full(n_e, h_e))
            seg_p0 = np.vstack(w_p0)
            seg_t = np.vstack(w_tan)
            seg_h = np.concatenate(w_h)
            n_total = seg_p0.shape[0]
            per_wire.append(
                {
                    "arc_at_knot": np.concatenate([[0.0], np.cumsum(seg_h)]),
                    "n_total": n_total,
                }
            )
            seg_offsets.append(seg_offsets[-1] + n_total)
            basis_offsets.append(basis_offsets[-1] + n_total - 1)
            p0_list.append(seg_p0)
            tan_list.append(seg_t)
            h_list.append(seg_h)

        left = np.concatenate(
            [
                seg_offsets[w] + np.arange(per_wire[w]["n_total"] - 1, dtype=np.int64)
                for w in range(len(per_wire))
            ]
        )
        n_interior = int(basis_offsets[-1])

        groups = self._find_junctions()
        # A DECLARED crossing junction is not a grounded one (momwire#813).
        #
        # `_find_junctions` marks a group grounded when its shared point lies
        # in the plane, and `_junction_wings` then emits K contact tents
        # rather than K-1 through tents — the right basis where the plane is
        # a CONDUCTOR's boundary, because current genuinely leaves there and
        # the image completes it. At a crossing node the plane is the
        # boundary between two MEDIA and not a sink: a buried wire sheds
        # current along its whole buried length through `k_m`, which
        # momwire#812's fill already carries, and the interface point itself
        # has zero measure. A contact tent there injects the base current
        # into the soil AT A POINT — NEC-5's interface-node treatment, whose
        # signature momwire#838 measured: the radial-count law goes flat and
        # the engine reads the same connected or detached.
        #
        # So a crossing group takes the free-space topology: K ends, K-1
        # through-current tents, no contact tent and no ghost wing. Demoting
        # the flag HERE rather than in `_junction_wings` is what makes that
        # one edit: `geom["junctions"]` is what `_feed_knots` and
        # `grounded_bases` (the T2 plane-reference drop) both read, and all
        # three have to agree that this node is not a potential reference.
        # Demoting it in `_find_junctions` instead would recurse, since
        # `_crossing_junctions` reaches `_wire_media` reaches
        # `_grounded_junction_ends` reaches `_find_junctions`.
        #
        # Every grounded end that is NOT a crossing member keeps its contact
        # tent exactly as before, which is what `test_a_grounded_end_that_is_
        # not_a_crossing_member_is_untouched` holds.
        #
        # ONE CONSEQUENCE, NAMED SO IT IS NOT "FIXED" BACK. Dropping the flag
        # also takes this node out of `grounded_bases`, so
        # `_assemble_Z_source_block` no longer applies the plane-reference T2
        # drop there — and that is intended, not fallout. The drop is the
        # CONDUCTOR identity: the folded potential is identically zero on a
        # PEC plane, so a grounded row's path may start there and lose that
        # endpoint exactly. At a medium interface Φ is neither zero nor even
        # single-valued across the two families — each family's (A, Φ) is its
        # own gauge, and the trunk's transmitted V at z = 0 is NOT Φ(node⁻)
        # (momwire#813 derivation (a)) — so no potential reference may be
        # taken at a crossing node at all. That row's T2 comes from
        # momwire#813 unit 2's evaluation AT the node instead, one family per
        # chopped half.
        crossing = (
            set(self._crossing_junctions()) if self.ground_z is not None else set()
        )
        if crossing:
            groups = [
                dict(g, grounded=False) if j in crossing else g
                for j, g in enumerate(groups)
            ]
        j_seg, j_rise, j_sigma = [], [], []
        junctions, grounded_bases = [], []
        for group in groups:
            bases = []
            for sa, ra, ga, sb, rb, gb in self._junction_wings(seg_offsets, group):
                bases.append(n_interior + len(j_seg))
                j_seg.append((sa, sb))
                j_rise.append((ra, rb))
                j_sigma.append((ga, gb))
            # A grounded group's bases run parallel to its ends (one tent
            # per end); a free-air group's run parallel to ends[1:].
            junctions.append(
                {"ends": group["ends"], "bases": bases, "grounded": group["grounded"]}
            )
            if group["grounded"]:
                grounded_bases.extend(bases)

        n_junction = len(j_seg)
        n_basis = n_interior + n_junction
        wing_seg = np.empty((n_basis, 2), dtype=np.int64)
        wing_rise = np.empty((n_basis, 2), dtype=bool)
        wing_sigma = np.empty((n_basis, 2), dtype=np.float64)
        wing_seg[:n_interior, 0] = left
        wing_seg[:n_interior, 1] = left + 1
        wing_rise[:n_interior, 0] = True
        wing_rise[:n_interior, 1] = False
        wing_sigma[:n_interior] = 1.0
        if n_junction:
            wing_seg[n_interior:] = np.asarray(j_seg, dtype=np.int64)
            wing_rise[n_interior:] = np.asarray(j_rise, dtype=bool)
            wing_sigma[n_interior:] = np.asarray(j_sigma, dtype=np.float64)

        geom = {
            "per_wire": per_wire,
            "seg_offsets": seg_offsets,
            "basis_offsets": basis_offsets,
            "n_segs_total": seg_offsets[-1],
            "n_basis_interior": n_interior,
            "n_basis_total": n_basis,
            "seg_p0": np.vstack(p0_list),
            "seg_t": np.vstack(tan_list),
            "seg_h": np.concatenate(h_list),
            "wing_seg": wing_seg,
            "wing_rise": wing_rise,
            "wing_sigma": wing_sigma,
            "junctions": junctions,
            "grounded_bases": np.asarray(grounded_bases, dtype=np.int64),
        }
        self._cached_geometry = geom
        return geom

    def _feed_knots(self, geom, w):
        """Every knot of wire `w` that carries a basis, as (arc, basis, K).

        The interior knots, plus either wire end that meets other ends at a
        junction — a junction knot's basis is that junction's through-
        current unknown, and driving it is the split-wire feed — plus
        either wire end that TOUCHES the plane, whose basis is that end's
        grounded tent: the source then sits in the gap between the plane
        and that wire end, which is how a monopole is driven.

        `K` is the number of ends at the knot (1 for an interior knot),
        which is what the K >= 3 refusal reads. A grounded end reports 1
        whatever else meets it there, and that is not a fudge: the gap a
        source at a grounded end occupies is between the plane and THIS
        wire's end, so there is no branch pair left to name — each end at a
        grounded point has a tent of its own.
        """
        arc_at_knot = geom["per_wire"][w]["arc_at_knot"]
        base = geom["basis_offsets"][w]
        knots = [
            (float(arc_at_knot[j]), base + j - 1, 1)
            for j in range(1, len(arc_at_knot) - 1)
        ]
        for jn in geom["junctions"]:
            for e_i, (w_e, kind) in enumerate(jn["ends"]):
                if w_e != w:
                    continue
                arc = 0.0 if kind == "start" else float(arc_at_knot[-1])
                if jn["grounded"]:
                    knots.append((arc, jn["bases"][e_i], 1))
                else:
                    knots.append((arc, jn["bases"][0], len(jn["ends"])))
        # In ARC ORDER (momwire#672). The interior knots are built in it and
        # the junction and grounded ends are appended, so a wire whose START
        # is a junction reported that knot last. `_snap_to_knot` runs argmin
        # over this list and uses the INDEX, which is invisible wherever one
        # knot is plainly nearest and decisive at a tie — and left the index
        # a property of how the list was built rather than of the geometry.
        # The same two physical knots then read as (9, 10) when a bent wire
        # is one polyline and (9, 0) when it is two, so any rule phrased on
        # the index named different sites in two spellings of one antenna.
        knots.sort(key=lambda knot: knot[0])
        return knots

    def _feed_basis_indices(self, geom):
        """Global basis index of each feed's knot.

        Each feed snaps to the knot of its wire — interior, junction or
        grounded end — whose arc length from that wire's first anchor is
        closest to the requested value (None → the wire's midpoint).
        """
        idx = []
        for i, (w, arc, _v) in enumerate(self.feeds):
            basis, k_ends = self._snap_to_knot(geom, w, arc)
            if k_ends >= 3:
                # The ambiguity is real and it is THIS spelling's: `feeds`
                # names an arclength on a wire, and an arclength cannot say
                # which of the K-1 through-current tents at the node the EMF
                # sits in. It is not a statement that the source has no
                # meaning at a K >= 3 node — NEC-5 serves one (0013's
                # `EX 4,5,-1` at a five-wire apex) and the dialect that
                # writes it names the branch, because "NEC-5 attaches an
                # inserted source not AT a junction but on the wire next to
                # it, named by the tag" (`momwire.deck._nec5.Nec5Node`). A
                # kwarg that carries the branch is what momwire#603 U4 is
                # about; the tents themselves are already built.
                raise NotImplementedError(
                    f"feeds[{i}]: the source snaps to a junction where "
                    f"{k_ends} wire ends meet, and an ARCLENGTH cannot name "
                    "which of that node's branches the gap sits in. Feed an "
                    "interior knot, or model the source on a short bridge "
                    "wire off the junction."
                )
            idx.append(basis)
        return idx

    def _port_columns(self, geom):
        """``(n_basis_total, n_ports)`` — every port's drive AND readout vector.

        Ports run ``[gap feeds..., node gaps...]``, the order
        :class:`~momwire._port_solution.PortSolution` documents (this row
        declares no junction ports, so the middle block is empty).

        A GAP FEED is a one-hot: its delta gap sits inside exactly one
        testing path, so the whole voltage lands in that one row and the
        current read back is that one coefficient.

        A NODE GAP is not, and that is the whole of what momwire#603 U4 had
        to work out.  This formulation's junction unknowns are K−1 PAIR
        tents — tent ``t`` carries +1 A in along the group's first end and
        out along end ``t+1`` (:meth:`_junction_wings`) — so the current
        from the node into member ``ends[j]`` is::

            j >= 1   +c[j-1]                 (one-hot)
            j == 0   -(c[0] + ... + c[K-2])  (dense, over every tent)

        which is KCL: the first end carries whatever the others do not.  No
        sigma appears — the wings already carry it — and both rows were
        measured against :meth:`currents_at_knots` on a three-wire star with
        one wire joining by its ``end`` and two by their ``start``.

        The B-spline row's column is a sigma-signed one-hot on the named
        member's OWN directional basis, which is why this cannot be shared
        and the spec around it can (``_wire_spec.normalize_node_gaps``).
        """
        idx = self._feed_basis_indices(geom)
        n_ports = len(idx) + len(self.node_gaps)
        cols = np.zeros((geom["n_basis_total"], n_ports), dtype=np.float64)
        for j, m_j in enumerate(idx):
            cols[m_j, j] = 1.0
        if not self.node_gaps:
            return cols
        where = {
            member: (jn, pos)
            for jn in geom["junctions"]
            for pos, member in enumerate(jn["ends"])
        }
        for p, (w_i, end_i, _v) in enumerate(self.node_gaps):
            jn, pos = where[(int(w_i), end_i)]
            column = len(idx) + p
            if pos == 0:
                cols[jn["bases"], column] = -1.0
            else:
                cols[jn["bases"][pos - 1], column] = 1.0
        return cols

    def _port_voltages(self):
        """The configured drive of every port, in :meth:`_port_columns` order."""
        return np.array(
            [v for _, _, v in self.feeds] + [v for _, _, v in self.node_gaps],
            dtype=np.complex128,
        )

    def _snap_to_knot(self, geom, w, arc):
        """``(basis index, ends at that knot)`` for one site on wire `w`.

        The site is an arc length from that wire's first anchor, or None for
        the wire's midpoint; it snaps to the nearest knot of wire `w` that
        carries a basis — interior, junction or grounded end
        (:meth:`_feed_knots`). Shared by the feeds and by the lumped loads
        (momwire#427), because a load and a source name a site the same way
        and must land on the same knot when they name the same one: gate 2
        of #427 is precisely `Z_driven == Z_unloaded + Z_L`, and it holds
        only if `feeds` and `lumped_loads` resolve identically. Each caller
        writes its own K >= 3 refusal, since what is ambiguous there differs
        (which branch pair a source drives, which branch pair a load is in).
        """
        (_arc, basis, k_ends), _target = self._knot_pick(geom, w, arc)
        return int(basis), int(k_ends)

    def _knot_pick(self, geom, w, arc, *, tap=True):
        """The :meth:`_feed_knots` entry ``(arc, basis, K)`` a site on wire `w`
        snaps to, and the arclength it asked for (None resolved to the
        midpoint). The one snap the feeds, the lumped loads and the placement
        reports all share."""
        arc_at_knot = geom["per_wire"][w]["arc_at_knot"]
        target = arc if arc is not None else arc_at_knot[-1] / 2.0
        knots = self._feed_knots(geom, w)
        arcs = np.array([a for a, _b, _k in knots])
        pick, _margin = _feed_snap.snap(
            arcs,
            target,
            total_arc=float(arc_at_knot[-1]),
            family=type(self).__name__,
            what="site",
            wire=w,
            tap=tap,
            mirror=lambda a, b: _feed_snap.mirror_images(self, w, a, b),
        )
        return knots[pick], float(target)

    def _knot_placement(self, geom, w, arc):
        (placed, _basis, _k_ends), target = self._knot_pick(geom, w, arc, tap=False)
        return _feed_snap.FeedPlacement(int(w), target, float(placed))

    @_wire_spec.reads_input_wires("placements")
    def feed_placements(self):
        """Where each entry of ``feeds`` lands: the nearest basis-carrying
        knot (:meth:`_snap_to_knot`), as one :class:`~momwire.FeedPlacement`
        per feed, in order (momwire#1059). A request midway between two knots
        reports the half-cell move the smaller-arclength rule made."""
        geom = self._build_geometry()
        return tuple(self._knot_placement(geom, w, arc) for w, arc, _v in self.feeds)

    @_wire_spec.reads_input_wires("placements")
    def load_placements(self):
        """Where each entry of ``lumped_loads`` lands, through the same snap
        as the feeds, so a load and a source naming one site report one knot."""
        geom = self._build_geometry()
        return tuple(
            self._knot_placement(geom, w, arc) for w, arc, _z in self.lumped_loads
        )

    # ------------------------------------------------------------------
    # kernel moments

    def _seg_radius(self, geom):
        """``(n_segs,)`` per-segment radius (`_wire_spec.seg_radius`), off
        the same `seg_offsets` reading `BSplineSolver._seg_radius` uses."""
        seg_off = np.asarray(geom["seg_offsets"], dtype=np.int64)
        return _wire_spec.seg_radius(self._radius_per_wire, np.diff(seg_off))

    def _medium_seg_radius(self, geom):
        """`_seg_radius` on any geometry the fill reads, a per-medium
        sub-geometry included (momwire#1614): its own `seg_a` on a mixed-
        radius deck, the uniform radius per segment on a uniform one (a
        sub-geometry has no `seg_offsets`), else the wire table."""
        if "seg_a" in geom:
            return geom["seg_a"]
        if "seg_offsets" not in geom and self._uniform_radius is not None:
            return np.full(geom["seg_h"].shape[0], float(self._uniform_radius))
        return self._seg_radius(geom)

    def _kernel_radius(self, geom):
        """The `a` the reduced kernel is regularised with, for every source
        segment: the scalar when the model is uniform (the historical fast
        path, bit-identical), else the ``(n_segs,)`` per-source-segment
        column. See :meth:`_seg_moments_prepare` for why it is the SOURCE's.

        Read off the REAL geometry and handed to the mirrored source set
        unchanged: an image segment is its own segment's reflection, so it
        carries that segment's radius, exactly as its length and its local
        arc coordinate are carried across (`_image_sources`).
        """
        if self._uniform_radius is not None:
            return self._uniform_radius
        if "seg_a" in geom:
            # A per-medium sub-geometry (`_medium_geometry`, momwire#1149
            # U2b): it has no `seg_offsets` to repeat the wire table over,
            # so it carries its segments' radii itself.
            return geom["seg_a"]
        return self._seg_radius(geom)

    def _ek_labels(self, geom, mirror=False):
        """Per-segment EK eligibility labels, as ``(source, mirrored source)``.

        The shared rule and nothing else: `_ek_axis_groups` labels every
        segment alike since momwire#1368, so every pair is extended (it used
        to label two segments alike iff COAXIAL and of EQUAL RADIUS). This
        solver does not re-derive it and does not soften it
        — in particular it does NOT reuse `SinusoidalSolver`'s per-END
        IND1/IND2 gating, which is the sinusoidal family's spelling of the
        same NEC rule against per-segment neighbour tables. Razor is
        mixed-potential like the B-spline trunk, its rows are path integrals
        over arbitrary (observer point, source segment) pairs rather than
        per-end brackets, so the PAIR rule is the precedent that fits
        (`_bspline_kernels`, "NEC's per-END gating ... is deliberately NOT
        reused").

        **The mirror policy.** Over a ground the eligibility scan runs ONCE
        over the real segments stacked on the mirrored ones, and the two
        halves of the answer are handed back separately. That is the whole
        of the ground's involvement: the ground object supplies mirrored
        GEOMETRY (`_image_sources`) and the shared rule then reads it exactly
        as it reads any other geometry — the ground has no opinion about the
        kernel, and no ground branch appears in the EK code at all. Scanning
        the two sets JOINTLY rather than separately is what makes the answer
        right, and `BSplineSolver._ek_axis_labels` records the same trap: two
        independent scans would label a wire and its image 0 and 0 and
        declare every real/image pair coaxial, when a HORIZONTAL wire and its
        image are merely parallel, offset by twice the height. Jointly, a
        vertical wire mirrors onto its own axis and IS one group — NEC's
        IND = 0 perpendicular-ground branch, and the case that matters, since
        it is the grounded-contact tent's own lower wing.

        Cached per geometry OBJECT (identity) and per mirror flag, so a
        grounded swept solve pays the O(N·G) scan once rather than per k.
        """
        cached = self._cached_ek_groups
        if cached is None or cached[0] is not geom:
            cached = (geom, {})
            self._cached_ek_groups = cached
        hit = cached[1].get(mirror)
        if hit is not None:
            return hit

        seg_p0, seg_t, seg_h = geom["seg_p0"], geom["seg_t"], geom["seg_h"]
        seg_l = seg_p0
        seg_r = seg_p0 + seg_h[:, None] * seg_t
        seg_a = self._medium_seg_radius(geom)
        img = self._image_sources(geom) if mirror else None
        if img is not None:
            img_l = img["seg_p0"]
            img_r = img["seg_p0"] + seg_h[:, None] * img["seg_t"]
            n = seg_l.shape[0]
            joint = _ek_axis_groups(
                np.vstack([seg_l, img_l]),
                np.vstack([seg_r, img_r]),
                np.vstack([seg_t, img["seg_t"]]),
                np.concatenate([seg_a, seg_a]),
            )
            hit = (joint[:n], joint[n:])
        else:
            labels = _ek_axis_groups(seg_l, seg_r, seg_t, seg_a)
            hit = (labels, labels)
        cached[1][mirror] = hit
        return hit

    def _ek_obs_labels_path(self, geom, labels):
        """The EK label of every TESTING-PATH quadrature point, ``(n_basis·n_path,)``.

        A path point is an observer, and the pair rule wants the label of the
        segment that observer lies ON. Path P_m is two straight halves, the
        first running along wing A's segment and the second along wing B's
        (`_testing_paths`), so each half's points inherit that wing segment's
        label — which is also the honest reading of what the razor row is:
        the field of the source segment tested along the OBSERVER wire's
        axis, and "same axis, same radius" is a statement about those two
        wires.

        Shaped and flattened exactly as `_assemble_Z_prepare` flattens
        `pts[lo:hi]`, so a row chunk's labels are that chunk's slice of this
        array. The two quadrature lanes need no branch: `n_path` is
        2·`n_qp_path` on the Gauss-Legendre path and 2 under
        `nec5_quadrature`, and either way the first half of the columns is
        wing A and the second is wing B.
        """
        s_a, s_b = geom["wing_seg"][:, 0], geom["wing_seg"][:, 1]
        half = self._path_nodes_per_wing()
        return np.concatenate(
            [
                np.repeat(labels[s_a][:, None], half, axis=1),
                np.repeat(labels[s_b][:, None], half, axis=1),
            ],
            axis=1,
        ).reshape(-1)

    def _path_nodes_per_wing(self):
        """Quadrature nodes per testing-path HALF — the one place the two
        lanes differ, and the only thing the EK observer labelling needs to
        know about them."""
        return 1 if self.nec5_quadrature else self.n_qp_path

    def _seg_moments_prepare(self, obs, geom, a, *, ek=None):
        """K-independent ingredients of every segment's kernel moments.

        The closed-form static moments ``(m0s, m1s, see
        :func:`_static_axis_moments`)`` and the source-to-observer distance
        ``R`` itself depend only on geometry — R = sqrt(u² + ρ²) with u, ρ²
        from the axis frame (:func:`_axis_frame`) and the source quadrature
        node's local arc τ, none of which a wavenumber sweep changes. Only
        exp(−jkR) is k-dependent, so R is exactly the boundary: caching it
        (rather than recomputing it from the axis frame every k) moves its
        sqrt out of the per-k path along with the asinh/sqrt of the static
        moments. Chunked exactly as :meth:`_seg_moments` used to chunk
        internally, so a k-sweep can replay the same chunk boundaries
        without recomputing them.

        `a` is the reduced kernel's regularising radius
        (:meth:`_kernel_radius`): the scalar for a uniform model, or a
        ``(n_segs,)`` column indexed by SOURCE segment. **The convention is
        the source's, and — unlike the sinusoidal family's — it is a choice
        rather than an oracle finding, because this formulation's oracle
        cannot see the difference.** Measured against the licensed binary on
        a fat/thin collinear STEP (the geometry where the two candidates
        diverge at all, since a² only matters where the perpendicular
        distance vanishes): source and observer conventions differ by
        3.0e-6 … 1.1e-5 Ω on a 10:1 step and 1.4e-3 … 2.1e-3 Ω on a 100:1
        one, against a twin-lane bar of 0.20 Ω — the difference lives in
        near-diagonal entries worth ~1400 Ω, where 0.1 Ω of it is 2e-5
        relative and the solve absorbs it. The source reading is taken
        because it is the reduced kernel's own derivation (the source
        current averaged over ITS surface ring onto its axis, observed on
        the axis) and because it is chunk-invariant: the chunks split the
        OBSERVER axis, so every chunk sees the whole column and a mesh
        refinement cannot move a chunk boundary into the answer. The
        siblings' observer convention (NEC-2's `EFLD`, PyNEC-oracled for
        `SinusoidalSolver`, where it was worth 11 Ω) is recorded here as
        immaterial for THIS formulation rather than as wrong. See
        `docs/design/solver-architecture.md` §6.9.

        `ek` is the `_EK` spec of the extended kernel (momwire#398 D1) or None,
        which is the default and the reduced kernel. Its `group_i` labels
        THIS call's observers and its `group_j` labels `geom`'s source
        segments; `_ek_pair_mask` turns them into the (observer, segment)
        eligibility mask, and every eligible entry takes
        :func:`_static_axis_moments_ek` in place of
        :func:`_static_axis_moments`. **The EK statics are as k-independent
        as the reduced ones** — the extended kernel's k → 0 limit is a
        function of R and a alone — so they belong on this side of the
        prepare/replay boundary exactly as the reduced ones do, and the mask
        rides along in the chunk so the replay half can weight the smooth
        remainder by the same pairs without re-deriving eligibility per k.

        Returns a list of ``(lo, hi, R, m0s, m1s, ekc)`` chunks. `ekc` is None
        off the extended kernel, and ``(mask, a_ek)`` on it — with `mask`
        itself None when EVERY pair of the chunk is eligible, the common case
        and the one a straight uniform wire is.

        **With the C++ fill built** (momwire#742) this returns a
        :class:`_FusedMoments` instead — the same opaque token to every caller,
        since the only thing anyone does with it is hand it back to
        :meth:`_seg_moments_from_prepared`. It carries the geometry rather
        than the tables built from it, because the tables ARE the problem:
        `R` alone is `n_obs · n_seg · n_qp_source` doubles and the chunk list
        retains every chunk's at once, which is where razor's 52×-the-matrix
        peak comes from. The kernel forms R one scalar at a time instead, so
        the k-independent half has nothing left to cache and the split
        degenerates — deliberately — to a geometry reference. What that costs
        is the statics recomputed at every swept k (the same ~16 % this
        method's caller prices for dropping the image cache); what it buys is
        the whole O(N²·n_qp) transient, on both source sets.
        """
        if _use_razor_fill_accel():
            return _FusedMoments(obs, geom, a, ek, self.n_qp_source)
        return self._seg_moments_prepare_numpy(obs, geom, a, ek=ek)

    def _seg_moments_prepare_numpy(self, obs, geom, a, *, ek=None):
        """The numpy lane's half of :meth:`_seg_moments_prepare`.

        Split out (momwire#796) because it has a SECOND caller now: a
        `_FusedMoments` handed a complex k by a build whose kernel is real-k
        only falls back here, and that fallback cannot go through
        `_seg_moments_prepare` itself — the accelerator branch at its head
        would hand back another `_FusedMoments` and the fallback would be a
        loop.
        """
        seg_p0, seg_t, seg_h = geom["seg_p0"], geom["seg_t"], geom["seg_h"]
        n_seg = seg_h.size
        n_obs = obs.shape[0]
        xg, _wg = leggauss(self.n_qp_source)
        tau = 0.5 * seg_h[:, None] * (1.0 + xg[None, :])

        def _build(lo, hi):
            u_r, rho2 = _axis_frame(obs[lo:hi], seg_p0, seg_t, a)
            m0s, m1s = _static_axis_moments(u_r, rho2, seg_h)
            ekc = None
            if ek is not None:
                # The shared pair rule, restricted to this chunk's observer
                # rows. `a_ek` is the pair's common radius: eligibility
                # REQUIRES equal radii, so the source column `a` already is
                # it, which is what `_EK(a=None, ...)` means here exactly as
                # it means in `BSplineSolver._ek_spec`.
                mask = _ek_pair_mask(
                    _EK(a=ek.a, group_i=ek.group_i[lo:hi], group_j=ek.group_j),
                    hi - lo,
                    n_seg,
                )
                a_ek = _ek_radius(ek, a)
                # Eq 89's source tube b, per OBSERVER here (momwire#1368):
                # razor's R is regularised by the source's radius, so it
                # takes the two-radius factor transposed.
                b_ek = None if ek.b_i is None else np.asarray(ek.b_i)[lo:hi, None]
                m0e, m1e = _static_axis_moments_ek(u_r, rho2, seg_h, a_ek, b=b_ek)
                if mask.all():
                    # Eligibility is GEOMETRY, so "every pair of this chunk
                    # extends" — a straight uniform wire, and the fat twin
                    # lane's own case — is settled here rather than rescanned
                    # at every solved wavenumber. `None` in the chunk means
                    # exactly that, and the replay half then skips the gather
                    # instead of copying the whole array to reach all of it.
                    m0s, m1s, mask = m0e, m1e, None
                else:
                    m0s = np.where(mask, m0e, m0s)
                    m1s = np.where(mask, m1e, m1s)
                ekc = (mask, a_ek, b_ek)
            u = tau[None, :, :] - u_r[:, :, None]
            R = np.sqrt(u * u + rho2[:, :, None])
            return R, m0s, m1s, ekc

        # One checkpoint per observer chunk, as each chunk's tables are built.
        step = _schedule.elem_rows(_CHUNK_ELEMS, n_seg * self.n_qp_source)
        return _PreparedChunks(
            _schedule.prepare(n_obs, step, _build, checkpoint=self._checkpoint), seg_h
        )

    def _seg_moments_from_prepared(self, chunks, k, n_obs, *, need_m1=True):
        """Finish :meth:`_seg_moments_prepare`'s chunks at one wavenumber.

        Only the smooth remainder (exp(−jkR)−1)/(4πR) is computed here —
        everything k-independent (R and the static moments) already sits in
        `chunks`. Returns the same ``(M0, M1)`` shape ``(n_obs, n_seg)``
        that :meth:`_seg_moments` did.

        Under the extended kernel (momwire#398 D1) the eligible pairs' remainder
        is the same object with NEC Eq 89's coaxial factor in it,

            [ (e^{−jkR} − 1)·fac + extra ] / (4πR)

        with `fac = _ek_factor(R, a, k)` and `extra = fac − fac_static =
        _ek_reg_extra(R, a, k)` — the k → 0 part of the factor having already
        been taken analytically by :func:`_static_axis_moments_ek` on the
        other side of the prepare boundary. It is spelled exactly as
        `_bspline_kernels` spells it, term for term, because the two
        formulations must share one kernel for a cross-formulation
        difference-of-columns to mean anything. The eligible entries are
        gathered by the chunk's own mask rather than computed everywhere and
        selected, so an EK fill's transient stays proportional to the
        eligible pairs and a mostly-ineligible model costs almost nothing.

        **The C++ fill (momwire#742) takes the whole method**, statics
        included: what arrives then is a :class:`_FusedMoments`, and the two
        halves of the split run together inside one kernel call. Nothing after
        this line changes shape or meaning — the callers still get two
        ``(n_obs, n_seg)`` complex planes — so the dispatch is exactly this
        `isinstance` and nothing downstream has a branch.
        """
        if isinstance(chunks, _FusedMoments):
            return chunks.evaluate(self, k, need_m1=need_m1, n_obs=n_obs)

        # The SOURCE set prepare was handed, off the token that carries it --
        # never a geometry passed in beside it (momwire#745).
        seg_h = chunks.seg_h
        n_seg = seg_h.size
        xg, wg = leggauss(self.n_qp_source)
        # Source quadrature in each segment's own local arc coordinate.
        tau = 0.5 * seg_h[:, None] * (1.0 + xg[None, :])
        wq = 0.5 * seg_h[:, None] * wg[None, :]

        M0 = np.empty((n_obs, n_seg), dtype=np.complex128)
        M1 = np.empty((n_obs, n_seg), dtype=np.complex128) if need_m1 else None
        inv4pi = 1.0 / (4.0 * np.pi)
        for lo, hi, R, m0s, m1s, ekc in _schedule.replay(chunks, self._checkpoint):
            if ekc is None:
                rem = _expm1_neg_jkR(k, R) / R
            else:
                mask, a_ek, b_ek = ekc
                num = _expm1_neg_jkR(k, R)
                scalar_a = np.ndim(a_ek) == 0
                if mask is None:
                    # `None` = every pair of this chunk is eligible, settled
                    # on the geometry side. Elementwise-identical to the
                    # gathered branch — same operands in the same order, only
                    # the broadcast shape of `a` differs.
                    a_m = a_ek if scalar_a else np.asarray(a_ek)[None, :, None]
                    b_m = None if b_ek is None else b_ek[:, :, None]
                    num = num * _ek_factor(R, a_m, k, b_m) + _ek_reg_extra(
                        R, a_m, k, b_m
                    )
                else:
                    Rm = R[mask]
                    a_m = (
                        a_ek
                        if scalar_a
                        else np.broadcast_to(np.asarray(a_ek)[None, :], mask.shape)[
                            mask
                        ][:, None]
                    )
                    b_m = (
                        None
                        if b_ek is None
                        else np.broadcast_to(b_ek, mask.shape)[mask][:, None]
                    )
                    num[mask] = num[mask] * _ek_factor(Rm, a_m, k, b_m) + _ek_reg_extra(
                        Rm, a_m, k, b_m
                    )
                rem = num / R
            M0[lo:hi] = (m0s + np.einsum("psq,sq->ps", rem, wq)) * inv4pi
            if need_m1:
                M1[lo:hi] = (m1s + np.einsum("psq,sq->ps", rem, tau * wq)) * inv4pi
        return M0, M1

    def _seg_moments_rows(self, chunks, k, r0, r1):
        """Rows ``[r0, r1)`` of :meth:`_seg_moments_from_prepared`'s M0.

        momwire#1173: a consumer that reads a few observers' rows at a time
        need not hold the whole ``(n_obs, n_seg)`` plane. Each observer's row
        is computed from that observer alone, on both lanes, so these are the
        full plane's rows bit for bit: the fused lane slices its observer
        arguments (`_FusedMoments.rows`), and the numpy lane replays exactly
        the prepared chunks that overlap the window, re-based to start at 0,
        and slices the window out of them. (On the numpy lane a chunk that
        several windows overlap is replayed once per window; that lane is the
        no-accelerator fallback, and the trade is time for the plane.)
        """
        if isinstance(chunks, _FusedMoments):
            M0, _ = chunks.rows(r0, r1).evaluate(self, k, need_m1=False, n_obs=r1 - r0)
            return M0
        sub = [c for c in chunks if c[0] < r1 and c[1] > r0]
        base, top = sub[0][0], sub[-1][1]
        shifted = _PreparedChunks(
            [(lo - base, hi - base, *rest) for lo, hi, *rest in sub], chunks.seg_h
        )
        M0, _ = self._seg_moments_from_prepared(shifted, k, top - base, need_m1=False)
        return M0[r0 - base : r1 - base]

    def _seg_moments(self, obs, geom, k, *, need_m1=True, ek=None):
        """Kernel moments of every segment at every observation point.

        Returns ``(M0, M1)`` of shape ``(n_obs, n_seg)`` with

            M0 = ∫_seg g(r, r') dl',   M1 = ∫_seg τ' g(r, r') dl'

        (τ' the source's local arc from its segment start, g the reduced
        kernel *including* the 1/4π). The static 1/(4πR) part is the
        closed form in :func:`_static_axis_moments`; the remainder
        (exp(−jkR)−1)/(4πR) is smooth everywhere the reduced kernel is
        defined and takes plain Gauss-Legendre. `M1` is None when
        `need_m1` is False — the scalar-potential term only needs M0.

        A thin composition of :meth:`_seg_moments_prepare` and
        :meth:`_seg_moments_from_prepared` for a single wavenumber; the
        swept assembly (`compute_impedance_swept`, `compute_y_matrix_swept`)
        calls those two halves directly so the prepare step runs once per
        sweep instead of once per k.

        `ek` is passed straight through. It is not defaulted from
        `self.extended_kernel`, because eligibility is a property of the
        (observer, source) PAIR and `obs` here is an arbitrary point set this
        method cannot label — the fill knows which segment each of its
        observers lies on (`_ek_obs_labels_path`) and supplies the spec.
        """
        chunks = self._seg_moments_prepare(obs, geom, self._kernel_radius(geom), ek=ek)
        return self._seg_moments_from_prepared(chunks, k, obs.shape[0], need_m1=need_m1)

    # ------------------------------------------------------------------
    # assembly

    def _knot_points(self, geom):
        """The knot each basis is centred on, read off its side-A wing."""
        seg_p0, seg_t, seg_h = geom["seg_p0"], geom["seg_t"], geom["seg_h"]
        s_a = geom["wing_seg"][:, 0]
        along = np.where(geom["wing_rise"][:, 0], seg_h[s_a], 0.0)
        return seg_p0[s_a] + along[:, None] * seg_t[s_a]

    def _testing_paths(self, geom):
        """Quadrature points, tangents and weights of every testing path.

        Path P_m runs centroid(wing A) → knot m → centroid(wing B), each
        half traversed in the direction the basis current flows there. For
        an interior tent that is the unit-1 path centroid(left) → knot →
        centroid(right); for a junction tent it is A's terminal segment,
        through the junction, into B's — which may run against either
        wire's own arc direction, hence the ±1 wing signs.

        Each half gets its own `n_qp_path` Gauss-Legendre rule and its own
        tangent: on a kinked wire (or across a junction) the two halves
        point in different directions, which is exactly what T1's tangent
        dot product has to see.

        Returns ``(pts, tans, wts)`` shaped (n_basis, 2·n_qp_path, 3/3/–).
        """
        seg_t, seg_h = geom["seg_t"], geom["seg_h"]
        wing_seg, wing_sigma = geom["wing_seg"], geom["wing_sigma"]
        cent = geom["seg_p0"] + 0.5 * seg_h[:, None] * seg_t
        knot = self._knot_points(geom)

        if self.nec5_quadrature:
            # NEC-5's identified rule (momwire#316): one node per wing, AT
            # the wing's centroid, weighted by that half-path's length —
            # the two-point centroid trapezoid on a uniform mesh. The
            # downstream fill consumes (pts, tans, wts) shape-agnostically.
            s_a, s_b = wing_seg[:, 0], wing_seg[:, 1]
            pts = np.stack([cent[s_a], cent[s_b]], axis=1)
            tans = np.stack(
                [
                    wing_sigma[:, 0][:, None] * seg_t[s_a],
                    wing_sigma[:, 1][:, None] * seg_t[s_b],
                ],
                axis=1,
            )
            wts = 0.5 * np.stack([seg_h[s_a], seg_h[s_b]], axis=1)
            return pts, tans, wts

        xo, wo = leggauss(self.n_qp_path)

        s_a, s_b = wing_seg[:, 0], wing_seg[:, 1]
        pts, tans, wts = [], [], []
        for j, (lo_pt, hi_pt, seg) in enumerate(
            ((cent[s_a], knot, s_a), (knot, cent[s_b], s_b))
        ):
            mid = 0.5 * (lo_pt + hi_pt)
            half = 0.5 * (hi_pt - lo_pt)
            pts.append(mid[:, None, :] + half[:, None, :] * xo[None, :, None])
            # The traversal direction IS the wing's flow direction: σ ±1
            # times the segment's own unit tangent.
            t_dir = wing_sigma[:, j][:, None] * seg_t[seg]
            tans.append(np.repeat(t_dir[:, None, :], xo.size, axis=1))
            # Each half-path is h/2 long, so the Gauss-Legendre Jacobian
            # that maps [-1, 1] onto it is h/4, not h/2.
            wts.append(0.25 * seg_h[seg][:, None] * wo[None, :])
        return (
            np.concatenate(pts, axis=1),
            np.concatenate(tans, axis=1),
            np.concatenate(wts, axis=1),
        )

    def _image_sources(self, geom):
        """The mirrored source geometry, or None in free space.

        The PEC image is a SOURCE-SIDE substitution and nothing else: the
        moment builder is handed the same three arrays it always gets, with
        every segment origin reflected through `z = ground_z` and every
        segment tangent z-flipped. Segment LENGTHS are untouched, and that
        is what makes the substitution total — a mirrored segment's local
        arc coordinate τ maps point-for-point onto the real one's
        (M(p₀ + τ t) = M p₀ + τ M t), so every wing shape, every charge
        doublet ±1/h and every quadrature node index means the same thing on
        both source sets. Observers stay real throughout; only the sources
        move.

        Both operations come from the ground object's `image_geometry()`
        (momwire#398 unit 1, reduced to mirror operations in unit 2), so
        this solver spells no reflection of its own — which is the pilot's
        whole claim: the capability arrives through the shared layer.
        """
        ground = _potential_ground.potential_ground_for(self, geom, self.k, self.omega)
        if ground is None:
            return None
        # The object is a pure mirror map HERE whichever ground it is — even
        # the composing one, whose exact-image half is the same mirrored
        # geometry scaled by C2. The mirrored geometry and its static
        # moments do not know what wavenumber will be asked for, which is
        # what lets a swept solve build them once in the prepare half and
        # replay them at every k.
        #
        # What DOES depend on ω is everything else the finite grounds need:
        # the reflection-coefficient `(w_A, w_Φ)` through ε̃(ω), and — one
        # step further — the Sommerfeld remainder's interpolation grid,
        # whose whole lattice is measured in wavelengths. So this method
        # carries forward only two BITS of the ground, `weighted` and
        # `compose`, both of which are properties of the ground MODEL and
        # not of the frequency; the weights and the grid are built per
        # solved wavenumber in `_assemble_Z_from_prepared`, and all the
        # k-independent half owes them is geometry (`_assemble_Z_prepare`).
        img = ground.image_geometry()
        return {
            "seg_p0": img.mirror_positions(geom["seg_p0"]),
            "seg_t": img.mirror_tangents(geom["seg_t"]),
            "seg_h": geom["seg_h"],
            "mirror_tangents": img.mirror_tangents,
            "weighted": ground.eps_tilde is not None,
            "compose": ground.mode == "compose",
        }

    # ------------------------------------------------------------------
    # wire loading (momwire#427)

    def _wire_of_seg(self, geom):
        """``(n_segs,)`` int array mapping segment index → wire index."""
        off = np.asarray(geom["seg_offsets"], dtype=np.int64)
        return np.repeat(np.arange(off.shape[0] - 1, dtype=np.int64), np.diff(off))

    def _lumped_site_index(self, geom, i, wire, arclength):
        """Basis index a lumped load's site names — the `loading_for` hook.

        The site is resolved through the same `_snap_to_knot` the feeds use,
        because a load and a source name a site the same way and must land
        on the same knot when they name the same one (momwire#427 gate 2 is
        exactly `Z_driven == Z_unloaded + Z_L`). A K >= 3 junction is
        refused here rather than in the shared layer: what is ambiguous
        there is a basis-layer fact, and the sentence differs from the
        feed's (which branch pair a load sits BETWEEN, not which pair a
        source drives).
        """
        basis, k_ends = self._snap_to_knot(geom, wire, arclength)
        if k_ends >= 3:
            raise NotImplementedError(
                f"lumped_loads[{i}]: the load snaps to a junction "
                f"where {k_ends} wire ends meet, and a series "
                "impedance there is ambiguous — it would have to "
                "name which pair of branches it sits between. Load "
                "an interior knot, or model the load on a short "
                "bridge wire off the junction."
            )
        return basis

    def _loading_stencil(self, geom):
        """The k-independent half of the loading term: which (row, column)
        pairs it touches, on which segment, with what geometric weight.

        **The derivation.** A loaded wire's surface condition is not
        E_tan = 0 but E_tan = Z_s(l)·I(l): the tangential field no longer
        vanishes on the conductor, it equals the series impedance per metre
        times the current there. Razor-blade testing enforces the condition
        as a PATH INTEGRAL along P_m (module docstring), so the loaded
        equation tested by row m is

            ∫_{P_m} E_tan dl  =  ∫_{P_m} Z_s(l)·I(l) dl

        and with I(l) = Σ_n I_n Λ_n(l) the extra term is a matrix, not a
        vector:

            L[m, n] = ∫_{P_m} Z_s(l) Λ_n(l) dl,      Z = Z_free + L

        — the testing-path integral of Z_s times each tent. The sign is
        `+`: the fill's Z is the voltage a unit current needs, and a series
        impedance in the path needs Z_s·I more of it. (`SinusoidalSolver` /
        `SinusoidalGalerkinSolver` spell the same physics with a MINUS
        because their G is assembled with the opposite global sign; the
        oracle that fixes it here is #427 gate 2, `Z_driven = Z_unloaded +
        Z_L` — the sign is not a convention this module gets to choose.)

        **In the path/wing idiom it is four numbers.** Both P_m and Λ_n are
        built out of wings. Row m's wings are HALF-segments: the half of
        wing i's segment adjacent to knot m. Column n's wings are the tent's
        two linear ramps. So a (row wing, column wing) pair contributes only
        when they live on the SAME segment, and then the integral is one of
        two numbers on a segment of length h:

            ∫ over the knot-side half of the ramp that peaks at that knot
                = ∫_{h/2}^{h} (τ/h) dτ = 3h/8
            ∫ over the same half of the ramp that peaks at the OTHER end
                = ∫_{h/2}^{h} (1 − τ/h) dτ = h/8

        i.e. `3h/8` when the two wings rise at the same end of the segment
        and `h/8` when they rise at opposite ends — `wing_rise` is exactly
        that bit. The path integral is over |dl| with the traversal
        direction carried in the tangent (`_testing_paths`), and Z_s·I is a
        vector along the wire, so the pair also carries σ_row·σ_col: the dot
        product of the path's direction with the current's. That is the
        whole term:

            L[m, n] = Σ_{wings i of m, j of n on a shared segment s}
                      σ_{m,i} σ_{n,j} · Z_s(segment s) ·
                      (3h_s/8 if rise_i == rise_j else h_s/8)

        Two sanity readings. On a uniform wire the row sums to
        Z'·(3h/4 + h/8 + h/8) = Z'·h, the exact ∫Z' dl over a path of length
        h, which is the statement that a CONSTANT current sees the whole
        path's impedance and no more. And L is SYMMETRIC — swapping row and
        column swaps `rise_i`/`rise_j`, which the comparison above does not
        see — even though razor's field matrix is not: a surface impedance
        is a local, reciprocal object and the testing rule does not spoil
        that. It is not, however, the Galerkin Gram (h/3, h/6 per segment);
        `wire_loss_power` uses that one, because dissipated power is a
        physical integral and does not care which rule tested the equation.

        **razor2p takes the Gram instead** (`nec5_quadrature=True`;
        momwire#2416, Steve 2026-12-18: the twin answers as NEC-5 does AT
        EACH MESH, not only in the limit). The pairs, σ's and segments are
        the ones above; only the two numbers change, to the overlap of the
        two tents on the shared segment,

            ∫_0^h (τ/h)² dτ = h/3          (same end)
            ∫_0^h (τ/h)(1 − τ/h) dτ = h/6  (opposite ends)

        i.e. the series term is Galerkin-tested on the tent rather than
        tested on the razor path. Every other reading here carries over: a
        uniform row still sums to Z'·h (h/6 + 2h/3 + h/6), L is still
        symmetric, and σ = 0 still drops the grounded image wing. The two
        rows differ by (Z'h/24)·(−1, 2, −1), a second difference of the
        current, so both converge to one limit and differ at a finite mesh
        by Z'h³I''/24: invisible on copper (2 mΩ), and 10 % of the drive
        resistance on an `LD 3` of 1e5 Ω/m at 11 segments, up to 22 % on
        heavier loads (`scratch/razor2p-heavy-ld/`). Against licensed NEC-5
        at the same segmentation the Gram reproduces the printout to its
        rounding over that study's 80 decks (worst 0.008 %; no other (A, B)
        does), and on the junction, buried and crossing decks of
        `scratch/razor2p-load-weighting/`, where keeping the path weights on
        the junction and crossing tents alone is worse. A load ON a
        grounded tent's base segment over the PEC plane takes one more
        rule, below (momwire#2440). Plain razor keeps the path weights: it
        has no reference engine to answer as, and the path rule is its own
        consistent test.

        **razor2p over the PEC plane: a grounded tent's ROW takes half its
        load** (momwire#2440; Steve, 2026-12-18: "Razor2p should follow nec5
        on answers, not always on methods"). Licensed NEC-5's loaded
        grounded monopole is not its own mirror dipole: 2779.5 - j2567.6
        against 2676.9 - j2552.0 at 11 segments. Its answer is the Gram
        above with the grounded row's entries halved, (h/6, h/12) where the
        image reading gives (h/3, h/6), and every other row as it was, the
        first tent's included, so L is no longer symmetric there. A
        one-segment vertical reads the coefficient directly (one unknown,
        the loading increment over Z_s·h is 0.166665 on the printout), and
        a free four-coefficient fit of the base block on 14-16 decks per
        segment count returns (2, 1, 2, 4)/12 at 2, 3, 11 and 21 segments.
        Over 400 invented decks (LD 2, 3, 5 at four conductivities; base
        only, base and the next, the next only, the whole wire; 2 to 41
        segments; slanted, top-down, inverted-L and paired verticals) it
        reads the printout to 0.009 % (`scratch/razor2p-grounded-base-load/`).
        It is a statement about NEC-5's answer, not a method razor2p shares:
        the image reading is the physically consistent one, which plain
        razor keeps. Only the PEC plane: over the Sommerfeld ground
        licensed NEC-5's loading increment reads the full real half (within
        1.5 % on the image reading, up to 47 % off on the halved one), so
        `ground_eps` keeps it. A LUMPED load at the contact knot is not
        touched: NEC-5 reads it at full value, as `_apply_loading` adds it.

        **Junction tents need no special case.** A junction tent is two
        wings on two real segments exactly like an interior tent's, with σ
        telling each half which way the through-current runs there; a load
        on either arm of a junction is picked up by whichever wings share
        that arm's terminal segment.

        **The crossing tent is a junction tent, whole** (momwire#1149 U3).
        A tent spanning the interface has its knot IN the plane and one
        wing on each side; `_assemble_Z_crossing` fills it as two half
        tents, and chops its testing path at the knot, because the
        KERNEL differs per medium. None of that reaches this term. The
        loaded row is the same path integral over the whole path, which
        the fill also sums from its two halves:

            ∫_{P_m} Z_s I dl = ∫_{c_A → knot} Z_s I dl + ∫_{knot → c_B} Z_s I dl

        and each half lies on one segment wholly in one medium (the knot is
        a segment endpoint, so no segment straddles the plane). The current
        there is the WHOLE tent's — the half tents' currents sum to it, and
        on each segment only one half is nonzero — so each half-path term is
        this stencil's per-segment closed form, and the two sum to the
        stencil of the unsplit tent. Nothing medium-dependent enters: a
        bare conductor's Z_s is its internal impedance, set by the metal
        and the surface field, not by what lies outside. The node charge
        U2 takes back out and the T2 chop are charge-term facts, and this
        term has no charge term. Two corollaries the gates read: the
        full-geometry stencil equals the sum of the per-medium
        sub-geometries' stencils identically (so building those is not a
        red control), and a lumped load AT the crossing knot is one
        diagonal entry of the crossing tent, as at any junction. A
        DIELECTRIC jacket's series term is the same kind of object and goes
        through here unchanged; on a buried wire the jacket ALSO needs a
        charge-side term, which is `_charge_stencil`'s (momwire#1154).

        **The grounded-end tent takes the real half, and nothing else.**
        Its side-A wing is its own IMAGE (`_junction_wings`), spelled with
        σ_A = 0 — so entries with σ = 0 are dropped here, and both the
        grounded ROW (its testing path is the real half only) and the
        grounded COLUMN (only the real wing is a conductor) reduce to the
        contact segment. That is the physically right answer and it needs no
        branch: loading ON a grounded tent means loading the real base
        segment, at half the equivalent dipole's tented length, which is the
        same halving that makes a base-fed monopole return Z_dipole/2. A
        lumped load at the contact knot is likewise the base GAP's load, in
        series with the base gap's source, and lands on that tent's diagonal
        at full value — the same convention as the feed voltage there.
        That is plain razor's reading everywhere and razor2p's over the
        Sommerfeld ground; razor2p over the PEC plane then halves the
        grounded ROW's distributed entries, licensed NEC-5's answer
        (momwire#2440, above), and leaves the lumped one at full value.

        **Lumped loads are the delta case of the same integral.** A load at
        knot p is Z_s(l) = Z_L·δ(l − l_p). Only P_p contains knot p (its
        neighbours' paths stop at the bounding centroids), and Λ_n(l_p) =
        δ_np because a tent is 1 at its own knot and 0 at every other, so
        the integral collapses to L[p, p] += Z_L — one diagonal entry, no
        stencil, no geometry. `_apply_loading` adds it directly.

        **The closed form is exact in both lanes; the lanes differ only in
        WHICH integral.** `nec5_quadrature` swaps the path rule for NEC-5's
        identified two-point centroid trapezoid (momwire#316), but that is a
        quadrature choice about a KERNEL integrand; the loading integrand is
        a product of two linear ramps, so each weighting is integrated
        exactly, never by the trapezoid. (Applying the trapezoid to the
        loading integral moves the `LD 5` copper increment by ~0.002 Ω,
        0.8180 → 0.8162 + …j at N=24, which the binary cannot see.) The
        copper rows could not tell the path weights from the Gram either;
        the heavy-load rows could, and chose the Gram for the twin lane.

        Returns ``(rows, cols, seg, vals)`` arrays for the distributed term;
        `vals` is the real geometric weight above, so the per-solve work is
        one gather of Z_s and one unbuffered scatter-add. Pure geometry, so
        this lives on the k-independent side of `_assemble_Z_prepare` even
        though the VALUES it is multiplied by are not (skin effect moves
        with ω, and the swept gate in `tests/test_razor_loading.py` is what
        proves the split is on the right side).
        """
        wing_seg, wing_rise = geom["wing_seg"], geom["wing_rise"]
        wing_sigma = geom["wing_sigma"]
        n_basis, n_seg = wing_seg.shape[0], geom["n_segs_total"]

        ent_basis = np.repeat(np.arange(n_basis, dtype=np.int64), 2)
        ent_seg = wing_seg.reshape(-1)
        ent_rise = wing_rise.reshape(-1)
        ent_sigma = wing_sigma.reshape(-1)
        # σ == 0 is the grounded tent's image wing: no conductor lives there,
        # so it is dropped rather than multiplied by zero. Structural, not
        # arithmetic — the same standard the ground blocks are held to.
        keep = ent_sigma != 0.0
        ent_basis, ent_seg = ent_basis[keep], ent_seg[keep]
        ent_rise, ent_sigma = ent_rise[keep], ent_sigma[keep]

        order = np.argsort(ent_seg, kind="stable")
        ent_basis, ent_seg = ent_basis[order], ent_seg[order]
        ent_rise, ent_sigma = ent_rise[order], ent_sigma[order]
        starts = np.searchsorted(ent_seg, np.arange(n_seg + 1))

        # Every ORDERED pair of entries sharing a segment, by ragged
        # expansion of the segment-major runs — the same construction
        # `SinusoidalGalerkinSolver._shared_segment_pairs` uses on its own
        # CSR, written out here because the two solvers share no view type.
        counts = np.diff(starts)
        nnz = int(starts[-1])
        seg_of_entry = np.repeat(np.arange(n_seg, dtype=np.int64), counts)
        reps = counts[seg_of_entry]
        left = np.repeat(np.arange(nnz, dtype=np.int64), reps)
        ramp = np.arange(int(reps.sum()), dtype=np.int64) - np.repeat(
            np.cumsum(reps) - reps, reps
        )
        right = np.repeat(starts[seg_of_entry], reps) + ramp

        seg = seg_of_entry[left]
        h = np.asarray(geom["seg_h"], dtype=np.float64)[seg]
        same_end = ent_rise[left] == ent_rise[right]
        a, b = _LOAD_WEIGHTS_GRAM if self.nec5_quadrature else _LOAD_WEIGHTS_PATH
        vals = np.where(same_end, a, b) * h
        vals *= ent_sigma[left] * ent_sigma[right]
        if self._grounded_row_half_load():
            # momwire#2440: the grounded tents' rows take half (docstring).
            vals[np.isin(ent_basis[left], geom["grounded_bases"])] *= 0.5
        return {
            "rows": ent_basis[left],
            "cols": ent_basis[right],
            "seg": seg,
            "vals": vals,
        }

    def _grounded_row_half_load(self):
        """Whether a grounded tent's row takes half its series load
        (momwire#2440, `_loading_stencil`): razor2p over the PEC plane.
        `Front::loading_stencil` asks the same, `has_ground && !compose`."""
        return (
            self.nec5_quadrature
            and self.ground_z is not None
            and self.ground_eps is None
        )

    def _load_in_place(self, Z, prepared, geom, omega, *, restrict=None):
        """Add the wire loading and its charge term to `Z` in place, from the
        prepared stencils, when the deck carries any — the one spelling of the
        three `_assemble_Z_from_prepared` exits (free space / folding ground,
        the crossing deck, the all-below deck). Always LAST and outside any
        fold: the term is the conductor's own, with no image and no weight.

        Under `restrict` (momwire#1337) the stencil's rows go through its
        `loading_map`: a requested row lands in its target row and every
        other entry is dropped, so the square target's unrequested rows stay
        zero and the compact target is written in its own row numbering."""
        if prepared["loading"] is None:
            return
        # Unrestricted, the calls are the ones they always were (no extra
        # argument), so a seam patched with the old signature still serves.
        kw = {} if restrict is None else {"row_of": restrict.loading_map}
        spec = _wire_loading.loading_for(self, omega, geom)
        self._apply_loading(Z, prepared["loading"], spec, **kw)
        self._apply_charge(Z, prepared["charge"], spec, **kw)

    @staticmethod
    def _stencil_rows(stencil, vals, row_of):
        """`(rows, cols, vals)` of a stencil's entries, with the rows mapped
        through `row_of` and the unmapped (-1) entries dropped. The kept
        entries keep their order, so each target entry takes the same
        addends in the same order `np.add.at` gave the unrestricted one."""
        rows, cols = stencil["rows"], stencil["cols"]
        if row_of is None:
            return rows, cols, vals
        mapped = row_of[rows]
        keep = mapped >= 0
        return mapped[keep], cols[keep], vals[keep]

    @staticmethod
    def _apply_loading(Z, stencil, spec, *, row_of=None):
        """`Z += L` in place: the loading term at one ω (`_loading_stencil`).

        `spec` is the shared `_wire_loading.LoadingSpec` (momwire#428) — the
        per-segment Z_s(ω) and the resolved lumped sites, neither of which
        names a testing rule; the stencil is this formulation's whole share
        of the term.

        Unbuffered on both halves — a basis pair recurs once per shared
        segment, and two lumped loads may name the same knot (they are in
        series there, so they add).
        """
        z_seg = spec.z_seg
        if z_seg is not None:
            rows, cols, vals = RazorSolver._stencil_rows(
                stencil, z_seg[stencil["seg"]] * stencil["vals"], row_of
            )
            np.add.at(Z, (rows, cols), vals)
        if spec.lumped is not None:
            idx, z_l = spec.lumped
            if row_of is None:
                np.add.at(Z, (idx, idx), z_l)
            else:
                idx = np.asarray(idx)
                mapped = row_of[idx]
                keep = mapped >= 0
                z_l = np.broadcast_to(np.asarray(z_l), idx.shape)[keep]
                np.add.at(Z, (mapped[keep], idx[keep]), z_l)
        return Z

    def _has_jacket_charge(self):
        """Whether `loading_for` can serve a charge-side term — a finite
        jacket on a wire in the lower medium (momwire#1154) or a jacket with
        tan δ > 0 anywhere (momwire#765): the decks `_charge_stencil` exists
        for. Asks nothing of the geometry unless a lossy jacket, or a jacket
        and a finite ground, are present, so every other deck's prepare is
        what it was."""
        if _wire_loading.has_lossy_jacket(self):
            return True
        if self.insulation_radius is None or self.ground_eps is None:
            return False
        jacketed = np.isfinite(self.insulation_radius)
        media = self._wire_media()
        return any(j and m == _medium_spec.BELOW for j, m in zip(jacketed, media))

    def _charge_stencil(self, geom):
        """The k-independent half of a jacket's CHARGE-side term
        (momwire#1154, `_wire_loading.jacket_elastance`; and a lossy
        jacket's, momwire#765, `_wire_loading.jacket_loss_elastance`).

        **The derivation.** On a jacketed wire in the soil the thin-wire
        kernel at the equivalent radius a′ misses a local elastance ΔS′, so
        the conductor carries an extra scalar potential Φ_x = ΔS′·q on top
        of the kernel's, with q = −(1/jω)·dI/dl. Razor tests the scalar
        potential by differencing it between the testing path's two ends
        (the module docstring's T2), and Φ_x is local, so row m picks up

            Z_x[m, n] = Φ_x(c_B) − Φ_x(c_A)
                      = zq_A·Λ_n′(A) − zq_B·Λ_n′(B),     zq = ΔS′/(jω)

        where A and B are the segments holding the path's two centroids
        (side A first, the flow order) and Λ_n′(s) is tent n's derivative on
        segment s in the segment's own arc coordinate, signed by its flow —
        the same `q_a`/`q_b` the kernel's T2 uses. The path's direction
        drops out: a potential is a scalar, and the tent's charge on a
        segment does not depend on which way the row traverses it. That is
        the kernel's own T2 with g/ε replaced by ΔS′·δ, which is why the
        sign matches it: a positive ΔS′ adds elastance, as a thinner kernel
        radius would.

        **In the wing idiom** a row's side-j wing names segment s = the
        centroid's segment with sign +1 (side A) or −1 (side B), a column's
        wing on s contributes its Λ′; so the entries are every ordered pair
        of wings sharing a segment — the same pairs `_loading_stencil`
        builds — with value sign(row wing)·Λ′(column wing).

        **Grounded and crossing tents.** A grounded tent's image wing has
        σ = 0 and is dropped as in `_loading_stencil`: its row's potential
        reference is the plane, and no charge lives on the image. A crossing
        tent's row is the whole path c_A → knot → c_B; the crossing fill
        chops it at the knot for the KERNEL, but Φ_x(knot) cancels between
        the two halves, so the full-geometry stencil applied once after the
        crossing assembly is the crossing row's term — the argument
        `_loading_stencil` makes for the series term. Each segment lies
        wholly in one medium, and the buried term's zq is zero on every
        ABOVE segment; a lossy jacket's is not, and needs nothing different —
        the derivation never asked which medium is outside the shell.

        Returns ``(rows, cols, seg, vals)``; `seg` is the segment whose zq
        scales the entry.
        """
        wing_seg, wing_rise = geom["wing_seg"], geom["wing_rise"]
        wing_sigma = geom["wing_sigma"]
        n_basis, n_seg = wing_seg.shape[0], geom["n_segs_total"]
        seg_h = np.asarray(geom["seg_h"], dtype=np.float64)

        ent_basis = np.repeat(np.arange(n_basis, dtype=np.int64), 2)
        ent_seg = wing_seg.reshape(-1)
        ent_sigma = wing_sigma.reshape(-1)
        ent_side = np.tile(np.array([1.0, -1.0]), n_basis)
        ent_dq = ent_sigma * np.where(wing_rise.reshape(-1), 1.0, -1.0) / seg_h[ent_seg]
        keep = ent_sigma != 0.0
        ent_basis, ent_seg = ent_basis[keep], ent_seg[keep]
        ent_side, ent_dq = ent_side[keep], ent_dq[keep]

        order = np.argsort(ent_seg, kind="stable")
        ent_basis, ent_seg = ent_basis[order], ent_seg[order]
        ent_side, ent_dq = ent_side[order], ent_dq[order]
        starts = np.searchsorted(ent_seg, np.arange(n_seg + 1))
        counts = np.diff(starts)
        nnz = int(starts[-1])
        seg_of_entry = np.repeat(np.arange(n_seg, dtype=np.int64), counts)
        reps = counts[seg_of_entry]
        left = np.repeat(np.arange(nnz, dtype=np.int64), reps)
        ramp = np.arange(int(reps.sum()), dtype=np.int64) - np.repeat(
            np.cumsum(reps) - reps, reps
        )
        right = np.repeat(starts[seg_of_entry], reps) + ramp
        return {
            "rows": ent_basis[left],
            "cols": ent_basis[right],
            "seg": seg_of_entry[left],
            "vals": ent_side[left] * ent_dq[right],
        }

    @staticmethod
    def _apply_charge(Z, stencil, spec, *, row_of=None):
        """`Z += zq_seg ∘ stencil` in place (`_charge_stencil`, momwire#1154).

        Refuses the one inconsistent pairing rather than dropping a term: a
        spec carrying a jacket's zq with no stencil prepared would be a
        jacketed buried wire served with the free-space pair, or a lossy
        jacket served lossless."""
        if spec.zq_seg is None:
            return Z
        if stencil is None:
            raise RuntimeError(
                "a jacket's charge term has no prepared stencil (momwire#1154, "
                "#765): the prepare half and the loading spec disagree about "
                "which wires carry one"
            )
        rows, cols, vals = RazorSolver._stencil_rows(
            stencil, spec.zq_seg[stencil["seg"]] * stencil["vals"], row_of
        )
        np.add.at(Z, (rows, cols), vals)
        return Z

    def _assemble_Z_prepare(self, geom, **kwargs):
        """`_assemble_Z_prepare_filled`, its seconds part of the fill's time in
        the fill report (momwire#2016)."""
        with _fill_report.fill_time(self):
            return self._assemble_Z_prepare_filled(geom, **kwargs)

    def _assemble_Z_prepare_filled(
        self, geom, *, chop=None, loading=True, restrict=None, extended_kernel=None
    ):
        """K-independent work for the razor-blade fill: stencils and moments.

        Everything `_assemble_Z_from_prepared` needs that does not depend on
        the wavenumber — the wing/path stencils built once in unit 1/2, and
        the static (:meth:`_seg_moments_prepare`) halves of the segment
        moments at both observation sets the fill uses (segment centroids
        for T2, testing-path quadrature points for T1). A wavenumber sweep
        calls this once and replays it through `_assemble_Z_from_prepared`
        for every k, instead of rebuilding it per k the way a plain loop
        over single solves would.

        Over a PEC ground the same work is done a SECOND time against the
        mirrored sources (:meth:`_image_sources`) and cached beside the
        first, under `prepared["image"]`. **Doubling the cache rather than
        rebuilding the image half per k is a deliberate schedule decision**
        (momwire#398 unit 2), because the mirrored static moments are
        exactly as k-independent as the real ones: R, `asinh` and `sqrt`
        over mirrored sources do not know what wavenumber will be asked
        for. Caching them keeps the prepare/replay contract whole — a swept
        point pays only the smooth remainder, on both source sets — and it
        keeps the two halves of the fold symmetric, which is what lets
        `_assemble_Z_source_block` serve both with one body.

        **What is NOT cached here, deliberately: the reflection-coefficient
        weights** (momwire#398 unit 4). `(w_A, w_Φ)` are functions of ε̃(ω),
        so caching them would be caching a wavenumber — the one thing this
        half must not hold. What the weighted fill takes from here instead
        is pure geometry: the testing-path quadrature POINTS (`obs_pts`,
        which free space and PEC never keep past this method) with their
        tangents, and the segment centroids and tangents the source side's
        specular rays are reflected from. The weights themselves are built
        per solved wavenumber in `_assemble_Z_from_prepared`, which is what
        `tests/test_razor_refl_coef_ground.py`'s swept gate proves by
        sweeping a ground whose ε̃ moves with ω. A weighted fill also takes
        a smaller row chunk (`_WEIGHTED_CHUNK_ELEMS`), because a weight
        window costs an order of magnitude more per (observer, source) pair
        than a moment window does; that is a memory decision and the answer
        does not depend on it.

        **And nothing at all of the Sommerfeld remainder** (momwire#398
        unit 5), which is the sharper form of the same rule. Its weights
        are constant (C₂ does not vary over the geometry), but its
        interpolation grid is a k-dependent object from top to bottom — the
        lattice is spaced in wavelengths, `max_image_distance` is bucketed
        in wavelengths, and the surfaces carry an ωμ normalisation — so a
        grid on this side of the boundary would be a wavenumber cached in
        the one place that must hold none. The composing fill therefore
        takes exactly two more arrays from here, both of them geometry: the
        REAL source segment endpoints (`src_l` / `src_r` — unmirrored, since
        the plane enters the remainder through the grid rather than through
        a mirrored source). Grid, source nodes and moment weights are built
        per solved wavenumber inside the producer
        `Remainder.field_windows` returns, and the swept gate in
        `tests/test_razor_sommerfeld_ground.py` is what proves it.

        Priced on the ByDipole1 N=96 deck at h = 5 m over PEC, so the
        trade is on the record rather than asserted:

        | lane               | image cache | rebuild-per-k costs |
        |--------------------|-------------|---------------------|
        | `nec5_quadrature`  | 3.1 MB      | +15.8 % per swept k |
        | default GL path    | 66.4 MB     | +15.6 % per swept k |

        The cache is *exactly* the size of the free-space one it sits
        beside — a grounded razor solve is a 2x-residency solve, in the same
        proportion the grounded fill already doubles the arithmetic — and
        the alternative buys that memory back at about a sixth of every
        swept point. On the 16 GB working assumption the doubling is
        affordable at any mesh this formulation is used at (a 4,000-segment
        GL fill is the first place it would matter, and razor's O(N²) dense
        LU bites first). Should that stop being true, the switch is local:
        drop `prepared["image"]`'s chunk lists and rebuild them inside
        `_assemble_Z_source_block`. `scripts/capture_razor_pec_nec5_lane.py`
        does not measure this — the numbers above come from the unit's
        report, and re-measuring is a ten-line script against
        `_seg_moments_prepare`.

        **`chop` — T2 evaluated AT the node** (momwire#813 unit 2). Razor's
        charge term differences the scalar potential between a testing
        path's two CENTROIDS, which is every row this formulation has ever
        filled. A row whose path is chopped at the interface does not have
        two centroids: one of its endpoints IS the knot, and the crossing
        assembly needs Φ(node) there. `chop` is the mapping
        ``{row: "A" | "B"}`` naming those rows and which HALF survives, in
        `_path_test_rows`' own vocabulary — ``"A"`` is centroid(A) → knot,
        ``"B"`` is knot → centroid(B) — and it adds ONE observer set here:
        the knot of each named row, prepared exactly as the centroids are,
        against both source sets when there is an image.

        `None` (the default) is every fill that exists today and builds
        nothing: `prepared["t2_chop"]` is absent, `_assemble_Z_source_block`
        takes no branch, and an unchopped row is bit-identical to what it
        was before this argument existed. That is the gate
        `tests/test_razor_t2_at_node_813.py` gets, on three anchors, rather
        than an argument that it must be.

        Under the extended kernel (momwire#1614, the above medium of a
        crossing deck) the centroid and path observers take it and the KNOT
        observer keeps the reduced kernel, the kernel of the cross blocks
        and the node-charge correction that meet it in the plane (extended
        there, it drifts away from NEC-5 under refinement). One thing it
        refuses rather than guesses: a row that is already
        GROUNDED, whose T2 the fill rewrites for the plane-is-the-reference
        reason below — two rules for one row's endpoints is a silent
        contradiction, so it raises.

        `extended_kernel` (momwire#1614): the kernel this prepare builds,
        None for the solver's own (reduced on a buried route's whole-geometry
        prepare); the crossing assembly passes it per medium.

        **`restrict`** (momwire#1337 phase 2): an :class:`_ObserverRows`, and
        the prepare builds the T1 windows of its rows R ONLY -- each dense
        window cut to its `basis_windows`, on both source sets, at the dense
        windows' boundaries (`_schedule.prepare(restrict=)`). An unrequested
        row's observer tokens are never built, which is where the restricted
        fill's memory goes: building the dense windows and dropping rows at
        replay would hold the whole token set. The window lists are bound to
        the restriction (:class:`_PreparedRows`), so a replay under another
        one raises. The centroid (T2) tokens stay whole: a requested row
        reads centroids of whatever wings it has, and `_seg_moments_rows`
        evaluates only the ones a window reads. `chop` composes with it (PR
        6): the knot observers are a T2 set, prepared whole like the
        centroids, and a chopped row reads its knot by basis row inside the
        window that holds it (`_source_block_rows`), wherever that window
        falls. So does `loading=False`, which builds no stencil at all.
        """
        seg_t, seg_h = geom["seg_t"], geom["seg_h"]
        wing_seg, wing_sigma, wing_rise = (
            geom["wing_seg"],
            geom["wing_sigma"],
            geom["wing_rise"],
        )
        n_basis = wing_seg.shape[0]
        s_a, s_b = wing_seg[:, 0], wing_seg[:, 1]
        h_a, h_b = seg_h[s_a], seg_h[s_b]
        # dΛ/dτ in the segment's own arc coordinate, signed by the flow.
        q_a = wing_sigma[:, 0] * np.where(wing_rise[:, 0], 1.0, -1.0) / h_a
        q_b = wing_sigma[:, 1] * np.where(wing_rise[:, 1], 1.0, -1.0) / h_b

        # The kernel's `a`, per SOURCE segment (or the scalar, when the model
        # is uniform). Read once off the real geometry and reused for the
        # mirrored source set: an image segment carries its own segment's
        # radius, the same way it carries its length. Under the extended
        # kernel it is also the EK radius, because eligibility requires equal
        # radii and the pair's common radius is therefore the source column's
        # (`_EK(a=None, ...)`).
        a_src = self._kernel_radius(geom)

        # The extended kernel's eligibility labels (momwire#398 D1), or None
        # when it is off — in which case nothing below builds a spec and no
        # EK code is entered at all. `src_lab` labels the REAL source
        # segments and `img_lab` the mirrored ones; the observers are real in
        # both blocks, so the observer labels are read off `src_lab` either
        # way and only the source half of the spec moves. That is the mirror
        # policy in one line: the ground supplies mirrored geometry, the
        # shared rule reads it, and the kernel has no ground branch.
        #
        # `extended_kernel` (momwire#1614) is the crossing assembly's per-
        # medium choice: True for the above medium's own fill, False for the
        # below one's. None -- every other caller -- is the solver's kernel,
        # except on a buried route, whose whole-geometry prepare feeds the
        # loading and the below family only and so never takes it.
        if extended_kernel is None:
            extended_kernel = self.extended_kernel and not self._exact_kernel_buried()
        src_lab = img_lab = None
        if extended_kernel:
            src_lab, img_lab = self._ek_labels(geom, mirror=self.ground_z is not None)

        # --- scalar potential's observation set: segment centroids.
        # Centroid i lies on segment i, so the centroid observers' labels ARE
        # the segment labels.
        cent = geom["seg_p0"] + 0.5 * seg_h[:, None] * seg_t
        # Eq 89's source tube b per OBSERVER (momwire#1368, razor's transposed
        # two-radius spelling): the radius of the segment the observer lies
        # on. None on a uniform-radius mesh, where b = a on every pair.
        obs_rad = None
        if src_lab is not None:
            seg_rad = np.asarray(self._medium_seg_radius(geom), dtype=float)
            obs_rad = None if np.all(seg_rad == seg_rad[0]) else seg_rad
        ek_cent = None if src_lab is None else _EK(None, src_lab, src_lab, obs_rad)
        ek_cent_img = None if img_lab is None else _EK(None, src_lab, img_lab, obs_rad)
        t2_chunks = self._seg_moments_prepare(cent, geom, a_src, ek=ek_cent)

        # --- the CHOPPED rows' second observation set: the knot itself
        # (momwire#813 unit 2). Same producer, same source column, same
        # k-independence — a knot is a point like a centroid — so this is one
        # more `_seg_moments_prepare` and no new machinery. Absent entirely
        # when nothing is chopped, which is what keeps every existing fill
        # bit-identical rather than merely equal.
        t2_chop = None
        if chop:
            chop_rows = np.array(sorted(int(m) for m in chop), dtype=np.int64)
            bad = np.intersect1d(chop_rows, geom["grounded_bases"])
            if bad.size:
                raise ValueError(
                    f"row(s) {bad.tolist()} are both GROUNDED and chopped "
                    "(momwire#813): a grounded row's T2 already drops its "
                    "plane endpoint because the folded potential is zero "
                    "there, and a chopped row replaces an endpoint with the "
                    "knot -- two rules for one row's endpoints. Chop the "
                    "crossing rows only"
                )
            sides = [str(chop[int(m)]) for m in chop_rows]
            if any(s not in ("A", "B") for s in sides):
                raise ValueError(
                    f"chop sides must be 'A' or 'B' (momwire#813), got {sides}"
                )
            keep_a = np.array([s == "A" for s in sides])
            knot_pts = self._knot_points(geom)[chop_rows]
            t2_chop = {
                "rows": chop_rows,
                # True when the surviving half is centroid(A) -> knot, so the
                # knot is the path's AFTER endpoint; False when it is
                # knot -> centroid(B) and the knot is the BEFORE endpoint.
                "keep_a": keep_a,
                "n_obs": chop_rows.size,
                "pts": knot_pts,
                # Only ever handed to a w_Phi producer, which never reads a
                # tangent (`PotentialGround.weight_windows`: "Both axes'
                # tangents enter only through the A-term dyad"). The
                # surviving wing's is the honest one to carry anyway.
                "tans": np.where(
                    keep_a[:, None],
                    seg_t[s_a[chop_rows]],
                    seg_t[s_b[chop_rows]],
                ),
            }

        # --- vector potential's observation set: the outer path, row-chunked.
        pts, tans, wts = self._testing_paths(geom)
        n_path = pts.shape[1]
        # σ folded into the source-side tangent, so the dot product carries
        # the wing's current direction with it.
        tan_a = wing_sigma[:, 0][:, None] * seg_t[s_a]
        tan_b = wing_sigma[:, 1][:, None] * seg_t[s_b]
        td_a = tan_a.T  # (3, n_basis)
        td_b = tan_b.T
        # Columns whose wing falls (knot at the segment's arc-0 end) need
        # M0 − M1/h instead of M1/h. On a junction-free model that is every
        # B wing and no A wing, so patching the exceptions in place keeps
        # the no-junction fill exactly as cheap as it was in unit 1.
        fall_a = np.flatnonzero(~wing_rise[:, 0])
        fall_b = np.flatnonzero(~wing_rise[:, 1])
        # The image, if there is one: the SAME observers and the SAME row
        # windows, against mirrored sources. Built inside the one loop so
        # free space allocates nothing extra and keeps no reference to
        # `pts` past this method — the ground layer is structurally absent
        # when off, not skipped (architecture doc §6, gate (b)).
        img_src = self._image_sources(geom)
        weighted = img_src is not None and img_src["weighted"]
        budget = _WEIGHTED_CHUNK_ELEMS if weighted else _CHUNK_ELEMS
        rows = _schedule.elem_rows(budget, n_path * n_basis)
        # Each path point's EK label is the label of the wing segment it lies
        # on, in the same flattening the observers themselves take.
        path_lab = None if src_lab is None else self._ek_obs_labels_path(geom, src_lab)
        path_rad = None if obs_rad is None else self._ek_obs_labels_path(geom, obs_rad)

        def _t1_window(sources, labels):
            # One basis-row window's T1 observers, prepared against one source
            # set: `(n_obs, token)`, the payload `_source_block_rows` replays.
            def build(lo, hi):
                obs = pts[lo:hi].reshape(-1, 3)
                ek_path = None
                if path_lab is not None:
                    o_lab = path_lab[lo * n_path : hi * n_path]
                    o_rad = (
                        None
                        if path_rad is None
                        else path_rad[lo * n_path : hi * n_path]
                    )
                    ek_path = _EK(None, o_lab, labels, o_rad)
                return obs.shape[0], self._seg_moments_prepare(
                    obs, sources, a_src, ek=ek_path
                )

            return build

        # `restrict` cuts each dense window to its requested rows, so an
        # unrequested row's tokens are never built (momwire#1337).
        key = _schedule.restriction_key(restrict)
        t1_row_chunks = _PreparedRows(
            _schedule.prepare(
                n_basis, rows, _t1_window(geom, src_lab), restrict=restrict
            ),
            key,
        )
        t1_row_chunks_img = (
            None
            if img_src is None
            else _PreparedRows(
                _schedule.prepare(
                    n_basis, rows, _t1_window(img_src, img_lab), restrict=restrict
                ),
                key,
            )
        )

        # Under NEC-5's path rule every T1 observer is a wing centroid, the
        # very point (and EK label) T2 observes there, so the block evaluates
        # each window's centroids once for both terms (`_source_block_rows`).
        on_cent = (
            self.nec5_quadrature
            and n_path == 2
            and _CENTROID_SHARE
            and isinstance(t2_chunks, _FusedMoments)
            and all(isinstance(c[3], _FusedMoments) for c in t1_row_chunks)
            and (
                path_lab is None
                or np.array_equal(
                    path_lab.reshape(n_basis, 2), src_lab[np.stack([s_a, s_b], 1)]
                )
            )
        )
        prepared = {
            # The restriction the T1 windows were cut by (momwire#1337).
            "restrict_key": key,
            "t1_on_centroids": on_cent,
            "n_basis": n_basis,
            "n_seg": seg_h.size,
            "s_a": s_a,
            "s_b": s_b,
            "h_a": h_a,
            "h_b": h_b,
            "q_a": q_a,
            "q_b": q_b,
            "n_cent": cent.shape[0],
            "t2_chunks": t2_chunks,
            # `None` unless a caller named chopped rows; the block branches on
            # it and on nothing else.
            "t2_chop": t2_chop,
            "n_path": n_path,
            "tans": tans,
            "wts": wts,
            "td_a": td_a,
            "td_b": td_b,
            "fall_a": fall_a,
            "fall_b": fall_b,
            "t1_row_chunks": t1_row_chunks,
            "grounded": geom["grounded_bases"],
            "image": None,
            # Wire loading's k-independent half (momwire#427). The stencil
            # is pure geometry — which path half meets which tent ramp on
            # which segment, and the two weights that is — so it belongs
            # here; the Z_s(ω) it is scaled by does NOT, because the
            # skin-effect internal impedance and the insulation reactance
            # both move with ω, so they are built per solved wavenumber in
            # `_assemble_Z_from_prepared` exactly as the refl-coef weights
            # are. `None` when nothing is loaded, so an unloaded fill is
            # structurally unchanged rather than adding a zero.
            # `loading=False` is the crossing assembly's per-medium
            # sub-geometries (momwire#1149 U1): they carry only the seven
            # keys the fill reads, and the loading goes on once, on the full
            # geometry, after the four terms are summed.
            "loading": (
                self._loading_stencil(geom)
                if loading and (self._loading_active or self.lumped_loads)
                else None
            ),
            # A jacket's charge-side term — a BURIED jacket's (momwire#1154)
            # or a lossy one's (momwire#765): the same split — the stencil is
            # geometry, its ΔS′/(jω) is built per solved ω — and the same
            # `loading` flag, so the crossing assembly's sub-geometries never
            # carry it. `None` on every deck without such a wire, which is
            # every deck that existed before.
            "charge": (
                self._charge_stencil(geom)
                if loading and self._has_jacket_charge()
                else None
            ),
        }
        if t2_chop is not None:
            # Keyed off `sources` in the block, exactly as `t2_chunks` is, so
            # the real and mirrored source sets are served by one body.
            # Reduced kernel at the knot under any kernel (momwire#1614).
            # The knot sits in the plane, at the end of its wing's segment,
            # and the terms that meet it there -- the cross blocks and
            # `_crossing_node_charges` -- are reduced, so the knot keeps
            # their kernel. Measured on a 16-radial hub refined to x16
            # (vertical Delta/a 0.55): reduced at the knot lands within
            # 0.1 ohm of NEC-5; extended at the knot drifts 4 ohm low in R.
            prepared["t2_chop_chunks"] = self._seg_moments_prepare(
                t2_chop["pts"], geom, a_src, ek=None
            )

        if img_src is not None:
            mirror = img_src["mirror_tangents"]
            prepared["image"] = {
                "t2_chunks": self._seg_moments_prepare(
                    cent, img_src, a_src, ek=ek_cent_img
                ),
                # The image sign, in razor's own (3, n_basis) idiom: M·t on
                # the SOURCE tangent table only. Nothing N² is formed, and
                # nothing on the observer side moves.
                "td_a": mirror(tan_a).T,
                "td_b": mirror(tan_b).T,
                "t1_row_chunks": t1_row_chunks_img,
                "weighted": weighted,
                "t1_on_centroids": on_cent,
            }
            if t2_chop is not None:
                prepared["image"]["t2_chop_chunks"] = self._seg_moments_prepare(
                    t2_chop["pts"], img_src, a_src, ek=None
                )
            if weighted:
                # What the ω-dependent half needs from the k-independent
                # one: the two OBSERVER SETS the specular rays are drawn to
                # — the testing-path quadrature points with the path's own
                # tangent there (T1), and the segment centroids the charge
                # term differences between (T2) — and the SOURCE set, the
                # real segment centroids and tangents the pair's image
                # midpoint is reflected from. All geometry, all views or
                # arrays already built above; the weights themselves are
                # not here, because ε̃(ω) is not.
                prepared["image"]["obs_pts"] = pts.reshape(-1, 3)
                prepared["image"]["obs_tans"] = tans.reshape(-1, 3)
                prepared["image"]["src_c"] = cent
                prepared["image"]["src_t"] = seg_t
            if img_src["compose"]:
                # The composing ground's remainder integrates over the REAL
                # source segments — the plane enters its field through the
                # interpolation grid, not through a mirrored source — so
                # these endpoints are unmirrored even though they ride in
                # the image block's dict, which is where the term is summed
                # (`_assemble_Z_source_block`). Endpoints rather than
                # centroids because that axis is integrated, not sampled.
                prepared["image"]["src_l"] = geom["seg_p0"]
                prepared["image"]["src_r"] = geom["seg_p0"] + seg_h[:, None] * seg_t
        return prepared

    def _fill_report_plan(self, ref, stats, built, remainder_unplanned):
        """The running fill's reuse plan, for the fill report (momwire#2016):
        held weakly, so the report keeps nothing the process's cache dropped."""
        ledger = _fill_report.ledger_of(self)
        if built:
            ledger.census_s += stats["census_seconds"]
        ledger.pending = (ref, stats, remainder_unplanned)

    def _fill_report_end(self, ledger, route="dense"):
        """The last fill's reuse, from the plan it read (momwire#2016)."""
        ledger.route = route
        if not self._pair_reuse and self.pair_reuse_declined is None:
            ledger.reuse = None
            return
        if ledger.pending is None or self.pair_reuse_declined is not None:
            ledger.reuse = _fill_report.declined_entry(self.pair_reuse_declined)
            ledger.last = None
            return
        ref, st, remainder_unplanned = ledger.pending
        n2 = st["n_seg"] ** 2
        names = ("direct", "image") if st["has_image"] else ("direct",)
        families = {
            name: _fill_report.family(
                n2,
                st["dcls_block"][b] - st["dnear_block"][b],
                st["dnear_block"][b],
                st["devals_block"][b],
            )
            for b, name in enumerate(names)
        }
        if st["remainder"]:
            families["remainder"] = _fill_report.family(
                st["q_pairs"], st["q_classes"], 0, st["q_rep_evals"]
            )
        ledger.reuse = _fill_report.reuse_entry(
            "partial" if remainder_unplanned else "served",
            declined=(
                "the composing ground's remainder is filled directly"
                if remainder_unplanned
                else None
            ),
            families=families,
            uncounted=("remainder",) if remainder_unplanned else (),
            plan_bytes=st["budget_bytes"],
            census_peak_bytes=st["census_peak_bytes"],
        )
        ledger.last = ref

    def _fill_report_wires(self, ledger):
        """The last plan's wire map, in one C++ pass (momwire#2016)."""
        ref = ledger.last
        geom = self._cached_geometry
        if ref is None or geom is None:
            return {"unavailable": _fill_report.PLAN_GONE}
        sizes = np.diff(np.asarray(geom["seg_offsets"], dtype=np.int64))
        n_wires = int(sizes.size)
        counts = ref.wire_map(
            np.repeat(np.arange(n_wires, dtype=np.int32), sizes), n_wires
        )
        if counts is None:
            return {"unavailable": _fill_report.PLAN_GONE}
        dedup = self._wire_dedup
        labels = _fill_report.wire_labels(
            n_wires, None if dedup is None else dedup.kept
        )
        return _fill_report.wire_block(labels, counts.sum(axis=0))

    def _pair_reuse_refusal(self, prepared, k, restrict):
        """Why fill-pair reuse does not serve this fill, or None
        (momwire#1971). It serves the fill `_source_block_rows` runs on its
        centroid-sharing branch: the NEC-5 path rule with the fused kernels'
        tokens, a real k, unrestricted and unchopped; free space or any
        plane (the remainder of a composing one too)."""
        if not _HAVE_PAIR_REUSE:
            return "no-kernel"
        if restrict is not None or prepared.get("restrict_key") is not None:
            return "restricted"
        if not prepared["t1_on_centroids"] or prepared["n_path"] != 2:
            return "path-rule"
        if prepared["t2_chop"] is not None:
            return "chop"
        if _complex_k(k):
            return "complex-k"
        t2 = prepared["t2_chunks"]
        if not isinstance(t2, _FusedMoments):
            return "numpy-route"
        image = prepared["image"]
        if image is not None:
            ti = image["t2_chunks"]
            if not isinstance(ti, _FusedMoments) or not all(
                np.array_equal(getattr(t2, f), getattr(ti, f))
                for f in ("obs", "seg_h", "a", "xg", "wg", "group_i", "b_obs")
            ):
                return "image-token"
        # Last, so a deck the reuse could not serve anyway keeps its reason:
        # a small deck, whose census costs about what its fill saves
        # (`_razor_pair_reuse_core.h`, SMALL_DECK_SEGS_FREE / _GROUND, the
        # finite ground's for Sommerfeld or a reflection coefficient).
        # `verify` ignores it.
        small = _acc.razor_reuse_small_deck_segs(self.ground_eps is not None)
        if self._pair_reuse != 2 and t2.seg_h.shape[0] < small:
            return f"too few segments to repay the plan (N < {small})"
        return None

    def _pair_reuse_begin(self, geom, prepared, k, restrict):
        """The plan (from the process's cache, `razor_reuse_plan`) and this
        k's class values, or None when reuse is off or does not serve."""
        if not self._pair_reuse:
            return None
        reason = self._pair_reuse_refusal(prepared, k, restrict)
        self.pair_reuse_declined = reason
        if reason is not None:
            _PAIR_REUSE_ROUTE[reason] = _PAIR_REUSE_ROUTE.get(reason, 0) + 1
            return None
        t2 = prepared["t2_chunks"]
        image = prepared["image"]

        def source_set(tok):
            return (tok.seg_p0, tok.seg_t, tok.group_j, tok.a_ek)

        # The composing ground's remainder is planned when every path row is
        # its wing centroid along its wing's signed tangent: the rows the plan
        # gathers are then the rows `field_windows` would project.
        composing = q = image is not None and "src_l" in image and "obs_pts" in image
        if q:
            s_ab = np.stack([prepared["s_a"], prepared["s_b"]], axis=1).ravel()
            sig = geom["wing_sigma"].ravel()
            q = bool(
                np.array_equal(image["obs_pts"], t2.obs[s_ab])
                and np.array_equal(
                    image["obs_tans"], sig[:, None] * geom["seg_t"][s_ab]
                )
                and np.all(np.abs(sig) == 1.0)
            )
            if not q:
                _PAIR_REUSE_ROUTE["q-observers"] = (
                    _PAIR_REUSE_ROUTE.get("q-observers", 0) + 1
                )
        plan = _acc.razor_reuse_plan(
            t2.obs,
            t2.group_i,
            t2.b_obs,
            t2.seg_h,
            t2.a,
            source_set(t2),
            None if image is None else source_set(image["t2_chunks"]),
            q,
            float(self.ground_z) if q else 0.0,
            # THE COST RULE (momwire#2047, `_razor_pair_reuse_core.h`): a
            # free-space plan, `verify` excepted.
            self._pair_reuse != 2 and image is None,
        )
        _PAIR_REUSE_STATS[0] = plan.stats()
        self._fill_report_plan(
            plan.ref(), _PAIR_REUSE_STATS[0], plan.built, composing and not q
        )
        if plan.declined is not None:
            # A deck the census cannot code (`Plan::declined`): the fill runs
            # as without reuse, and says why.
            self.pair_reuse_declined = plan.declined
            _PAIR_REUSE_ROUTE["declined"] = _PAIR_REUSE_ROUTE.get("declined", 0) + 1
            return None
        _PAIR_REUSE_ROUTE["reuse"] = _PAIR_REUSE_ROUTE.get("reuse", 0) + 1
        values = plan.values(float(k), t2.xg, t2.wg, self._cancel_flag)
        return _ReuseNow(
            plan, values, self._pair_reuse, q, t2.obs, geom["seg_t"], t2.seg_h
        )

    @_near_interface.under_levers
    def _assemble_Z_from_prepared(self, geom, prepared, k, omega, *, restrict=None):
        """`_assemble_Z_from_prepared_scoped` under this solver's
        near-interface levers (`_near_interface.under_levers`: momwire#1860,
        #1956, set in one place since #1980)."""
        with _fill_report.fill_clock(self):
            return self._assemble_Z_from_prepared_scoped(
                geom, prepared, k, omega, restrict=restrict
            )

    def _assemble_Z_from_prepared_scoped(
        self, geom, prepared, k, omega, *, restrict=None
    ):
        """Fill the razor-blade impedance matrix at one wavenumber.

        Free space is one source block. Over a ground it is that block
        minus the image's:

            Z = Z_free − Z_image

        one global minus at the very end, exactly as the mixed-potential
        trunk's other solvers spell their fold (`PotentialGround.mode ==
        "fold"`, architecture doc §2.2) — and the same one minus whether
        the image is the PEC one or the Fresnel-weighted one, because a
        weight is a per-pair scale on the image block and cannot move a
        sign the fold takes once. It is the same one minus over the
        COMPOSING ground too (unit 5), and that is the point of composing
        rather than a coincidence: `C₂·img + Q` is associated inside
        `_assemble_Z_source_block`, so what arrives here is one block
        again. Both halves of the minus are real
        physics and they arrive together: the horizontal image current runs
        anti-parallel and the image charge is opposite, so *both* the
        vector-potential term and the charge term change sign — which is
        why the sign can be taken once on the assembled block instead of
        term by term. What the mirrored tangent table supplies is the rest:
        M·t restores the +z component the global minus would otherwise have
        flipped the wrong way, so a vertical current's image stays parallel.

        Only `k` and `omega` (=c·k, passed separately so a swept caller can
        reuse one `omega_array` without recomputing it) vary here; every
        other ingredient comes from `prepared` (`_assemble_Z_prepare`).

        `restrict` (momwire#1337 phase 2) is the :class:`_ObserverRows`
        `prepared` was built under, and it names the target: square with
        every unrequested row exactly zero, or row-compact. It must be the
        prepare's restriction (or one with the same R and another target);
        anything else is refused here, before a row is written (and again
        by `_source_block_rows`, against each source set's windows). Both
        blocks write only R, through `restrict.target`, and the loading goes
        through `loading_map`.

        Every route takes it (PR 6 for the buried three): the all-below
        deck's two blocks exactly as above; the crossing and detached decks
        through `_assemble_Z_crossing(restrict=)`, which restricts each
        medium's own fill and the cross blocks' rows. The crossing route
        fills from its own per-medium prepares, so this `prepared` holds
        only its loading for it -- and its binding, which is why the check
        is made here and not left to the source blocks.
        """
        _refuse_other_restriction(prepared.get("restrict_key"), restrict)
        # The exact ring kernel (momwire#1433): refused by name on a route it
        # does not serve under True, skipped under "auto"; False reads nothing.
        use_exact = self._exact_kernel_fill_gate(restrict, False)
        crossing = getattr(self, "_crossing", False)
        detached = getattr(self, "_detached", False)
        below = getattr(self, "_below_plane", False)
        buried_bend = self._bend_exact_kernel and (crossing or detached or below)
        if self._bend_exact_kernel:
            # Per fill: each medium's own fill adds its pairs
            # (`_add_bend_exact_kernel`).
            self.bend_exact_kernel_declined = None
            self.bend_exact_kernel_pairs = 0
        if buried_bend and not use_exact:
            # The buried routes correct each medium's own fill where the
            # coaxial correction does (momwire#2498), and only there.
            self._bend_exact_kernel_steps_aside(
                "the coaxial exact-kernel correction does not run on this fill"
                + ("" if restrict is None else " (a restricted-row fill)")
            )
        if crossing or detached:
            # momwire#1149: the crossing assembly (U2), or the same with zero
            # crossing tents (U1's detached deck). Loading goes on AFTER it,
            # once, on the FULL geometry, exactly as below (U3 for the
            # crossing deck). The term has no kernel: row m's entry is the
            # path integral of Z_s times each tent, a sum of per-SEGMENT
            # closed forms, and every segment lies wholly in one medium (a
            # crossing node is a knot, so no segment straddles the plane).
            # So the full-geometry stencil is exactly the sum of the two
            # per-medium stencils, and a crossing tent -- two wings on two
            # segments, one per medium -- needs no special case: the fill
            # splits it into half tents because its KERNEL differs per
            # medium, the loading reads no kernel, and the two half tents'
            # stencils sum to the whole tent's (`_loading_stencil`, "The
            # crossing tent").
            # Unrestricted, the calls are the ones they always were (no extra
            # argument), so a seam patched with the old signature still serves.
            rkw = {} if restrict is None else {"restrict": restrict}
            # momwire#1619: the exact kernel on the above medium's own fill,
            # passed only when it runs, so a seam patched with the old
            # signature still serves every other solve.
            if use_exact:
                rkw["exact"] = True
            Z = self._assemble_Z_crossing(geom, k, omega, detached=detached, **rkw)
            if buried_bend and use_exact:
                self._bend_buried_declines()
            self._load_in_place(Z, prepared, geom, omega, restrict=restrict)
            return Z
        if getattr(self, "_below_plane", False):
            rkw = {} if restrict is None else {"restrict": restrict}
            # momwire#2498: the buried coaxial pairs' correction, passed only
            # when it runs, so a seam patched with the old signature still
            # serves every other solve.
            if use_exact:
                rkw["exact"] = True
            self._advise_ek_above()
            return self._assemble_Z_below_plane(geom, prepared, k, omega, **rkw)
        # momwire#1971: this fill's reuse, when it is on and serves it; the
        # two source blocks read it (`_source_block_rows`), and nothing else.
        self._reuse_now = self._pair_reuse_begin(geom, prepared, k, restrict)
        try:
            return self._assemble_Z_plain(geom, prepared, k, omega, restrict, use_exact)
        finally:
            self._reuse_now = None

    def _assemble_Z_plain(self, geom, prepared, k, omega, restrict, use_exact):
        """`_assemble_Z_from_prepared_scoped`'s free-space / plane route: the
        real block, the exact kernel's correction, the image fold, the
        loading."""
        Z = self._assemble_Z_source_block(
            geom, prepared, prepared, k, omega, restrict=restrict
        )
        if use_exact:
            self._checkpoint()
            self._add_exact_kernel_correction(Z, geom, k, omega)
        if self._bend_exact_kernel:
            if use_exact:
                self._add_bend_exact_kernel(Z, geom, k, omega)
            else:
                self._bend_exact_kernel_steps_aside(
                    "the coaxial exact-kernel correction does not run on this fill"
                    + (
                        ""
                        if restrict is None
                        else " (a restricted-row fill: the sector route)"
                    )
                )
        image = prepared["image"]
        if image is not None:
            # The ground object is built HERE, not carried from the prepare
            # half, because this is the ω-dependent side of the split and a
            # reflection-coefficient ground's weights are ω-dependent: ε̃(ω)
            # is hoisted into the factory, so one object per solved
            # wavenumber is exactly one ε̃ per wavenumber. Over PEC it is a
            # handful of scalar stores and the block ignores it.
            ground = _potential_ground.potential_ground_for(self, geom, k, omega)
            # The image block folds into Z window by window (momwire#1173):
            # `Z -= block`, without the block ever existing whole.
            self._assemble_Z_source_block(
                geom, prepared, image, k, omega, ground=ground, out=Z, restrict=restrict
            )
        # Loading last, and OUTSIDE the fold: `Z = (Z_free − Z_image) + L`.
        # The loading term is a property of the conductor's surface, not of
        # the field, so it takes no image and no weight — the plane's
        # presence changes which fields the wire sees, never the impedance
        # per metre of the wire itself. That is also why it needs no branch
        # per ground: this one line serves free space, both folding grounds
        # and the composing one.
        self._load_in_place(Z, prepared, geom, omega, restrict=restrict)
        return Z

    # ------------------------------------------------------------------
    # the exact ring kernel on coaxial pairs (momwire#1433)
    # ------------------------------------------------------------------

    def _exact_kernel_series_on(self):
        """Whether the exact kernel's k-series is on for this solver
        (momwire#1454): the keyword when one was passed, else
        `_exact_kernel_series.ENABLED`. A native feature: on outside its
        reach it raises `FeatureNotCertified`, whichever asked."""
        kw = getattr(self, "_exact_kernel_series_kw", None)
        if kw is None:
            on = bool(_exact_kernel_series.ENABLED)
            # The import-time switch is checked only when the environment
            # asked for it, as before the keyword: a test that sets the
            # module flag runs the route wherever it is.
            if on and "exact_kernel_series" in _features.active():
                _features.check("exact_kernel_series")
            return on
        return _features.enabled("exact_kernel_series", kw)

    def _add_exact_kernel_correction(
        self, Z, geom, k, omega, chop=None, medium=None, eps=None
    ):
        """Z += (Z_exact - Z_base) over every coaxial equal-radius group,
        and over the cross-radius pairs of every line with a radius step
        (momwire#1438): there the observer point's ring is on ITS segment's
        surface and the source's on the source's (`_exact_kernel.
        PointCrossRows`), and the base is masked to those pairs. Those are
        the plan's cross jobs (`_razor_exact_plan.build_plan`), after the
        groups; they always take the direct rule, and their moment source is
        rebuilt each call and never kept.

        Razor's matrix element is linear in two moment tables, M0[o, j] =
        ∫_seg_j g dl' and M1[o, j] = ∫_seg_j τ' g dl', taken at observer
        POINTS o (`_seg_moments`): the testing-path nodes for T1 (under
        `nec5_quadrature` the wing centroids) and the segment centroids for
        T2. On a coaxial pair the observer lies on the source's own line at
        its own radius, so the exact ring kernel replaces g there exactly,
        and the replacement is the kernel layer's 1-D point moments
        (`_exact_kernel.point_rows`: τ'^q, q = 0, 1, against K, the log
        singularity integrated in closed form). Nothing two-dimensional is
        needed: a path-tested row has no outer integral. The derivation is
        `scratch/1433/DERIVATION.md`.

        Per group the correction is the fill's own algebra applied to
        ΔM = M_exact - M_base on the group's pairs, M_base recomputed through
        `_seg_moments` with the fill's kernel spec (reduced or EK) at the
        same observer points, so it removes what the fill put there to
        roundoff:

            ΔT1[m, n] = Σ_nodes w (t_obs·axis) Σ_wings (σ t_src·axis) Δmom
            ΔT2[m, n] = Σ_wings q (ΔM0[c_after(m)] - ΔM0[c_before(m)])
            ΔZ        = jωμ ΔT1 - ΔT2 / (jωε)

        with Δmom = ΔM1/h on a rising wing and ΔM0 - ΔM1/h on a falling one
        (`_source_block_rows`' wing algebra); a grounded row has no before
        centroid. The free-space block only: an image keeps the fill's
        kernel, as bs2's does. Walked by observer windows of each group, so
        the transient is a window's (rows, n_group) tables; the assembly is
        C++ (`exact_kernel_point_assemble`) where built.

        On a buried deck (momwire#1619 stage 1) `geom` is the ABOVE medium's
        own sub-geometry (`_medium_geometry`) and `Z` its direct block,
        before the image, exactly where the free-space fill corrects: every
        pair the plan sees is two above-ground segments, so no pair touching
        a buried wire is corrected. `chop` is that sub-geometry's chopped
        rows (`{row: "A" | "B"}`): a crossing tent's half whose T2 ends at
        the KNOT in the plane. The knot observer keeps the fill's kernel --
        the kernel of the cross blocks and node charges that meet it there,
        which is why the fill keeps it reduced under the extended kernel
        (momwire#1614) -- so the plan zeroes that endpoint's T2 coefficient
        (`_razor_exact_plan.build_plan`'s `chop`) and corrects the surviving
        centroid endpoint and the live half path only.

        `medium="below"` (momwire#2498): `geom` is a buried fill's geometry
        (the wholly buried deck's, or the below medium's sub-geometry of a
        crossing or detached deck), `Z` its direct block before the image,
        `k` the real wavenumber both halves are evaluated at
        (`_exact_kernel_seam.below_kernel_wavenumber`: Re(k_m), the error
        bound derived there) and `eps` the lower medium's permittivity ε_m,
        which the charge term divides by. The base is the reduced kernel's,
        as the below fill never extends.

        The geometry-only half -- the groups, their frames, the wing and row
        tables, the observer windows -- is `_razor_exact_plan`'s, kept across
        calls on the same inputs, and each group's point-moment source is
        kept with its pair cache for the wavenumber it was built at
        (momwire#1454: the resident server's repeat calls). Both are reused
        only on exactly the inputs they were computed from, so a hit adds the
        same bits a fresh call does.

        With the k-series on (`_exact_kernel_series_on`, step 3 of
        momwire#1454, off by default) a group whose segments are short
        enough at this k takes its exact moments from the k-series on
        geometry-only coefficients instead: the plan keeps that source for
        its lifetime, whatever the frequency, so a sweep integrates each
        pair once. Derivation and measurements:
        `docs/design/exact-kernel-static-dynamic-split.md`.
        """
        seg_a = np.asarray(self._medium_seg_radius(geom), dtype=float)
        pts, tans, wts = self._testing_paths(geom)
        on_cent = bool(self.nec5_quadrature and pts.shape[1] == 2)
        c_A = 1j * omega * self.mu
        c_Phi = 1j * omega * (self.eps if eps is None else eps)
        # The fill's kernel spec, so the base moments are the fill's.
        below = medium == "below"
        src_lab = None
        if self.extended_kernel and not below:
            src_lab, _img = self._ek_labels(geom, mirror=self.ground_z is not None)
        accel = _HAVE_EXACT_POINT_ASSEMBLE_ACCEL and _exact_kernel.point_accel_serves(
            k, 2
        )
        # The ground is not in the key: the correction is the free-space
        # block only, and what the ground does reach (the grounded rows, the
        # mirrored EK labels) is already in the arrays compared.
        context = (
            type(self).__qualname__,
            repr((self.nec5_quadrature, self.n_qp_path, self.extended_kernel)),
        )
        if below:
            context += ("below",)
        chop_rows = None
        if chop:
            chop_rows = np.array(sorted(int(m) for m in chop), dtype=np.int64)
        plan, cached = _razor_exact_plan.plan_for(
            geom,
            seg_a,
            pts,
            tans,
            wts,
            src_lab,
            on_cent,
            _CHUNK_ELEMS,
            context,
            chop=chop_rows,
            series=self._exact_kernel_series_on(),
        )
        # Which rule serves each group's exact moments: the k-series on
        # geometry-only coefficients where the group is short enough at this
        # k (`_exact_kernel_series.serves`), the direct rule otherwise. The
        # choice reads the geometry and k alone, never what is cached.
        ser_on = self._exact_kernel_series_on() and _exact_kernel_series.accel_serves(
            k, 2
        )
        # A cross-radius job (momwire#1438, `g.lab` set) is never the
        # series': its coefficients are written for one radius.
        by_series = [
            ser_on and g.lab is None and _exact_kernel_series.serves(k, g.reach)
            for g in plan.groups
        ]
        one = [g.lab is None for g in plan.groups]
        n_groups = len(plan.groups)
        keep_ser = cached and any(by_series)
        skey = _razor_exact_plan.series_key() if keep_ser else None
        series = plan.take_series(skey) if keep_ser else None
        if series is None:
            series = [None] * n_groups
        ser_count = [(s.built, s.reused, s.evaluated) for s in series if s is not None]
        keep = (
            cached
            and not all(ser for ser, o in zip(by_series, one) if o)
            and _razor_exact_plan.rows_cacheable(k)
        )
        rkey = _razor_exact_plan.rows_key(k) if keep else None
        sources = plan.take_rows(rkey) if keep else None
        if sources is None:
            sources = [None] * n_groups
        for i, g in enumerate(plan.groups):
            r_A = _razor_exact_plan.row_cA(g, c_A)
            r_P = _razor_exact_plan.row_cP(g, c_Phi)
            cross_lab = None
            if g.lab is not None:
                # A cross job: the two-radius moments, the observer's ring on
                # its own segment's surface and the source's on its own
                # (`_exact_kernel.point_cross_rows`: C++ where it serves, the
                # numpy `PointCrossRows` otherwise), on the direct rule. Built
                # each call and never kept, so `sources[i]` stays None.
                cross = _exact_kernel.point_cross_rows(
                    g.x0, g.sgn, g.h, g.a, g.lab, k, 2, max_cached=4 * g.n + 1024
                )
                # the windows below take the observers in order (momwire#2291)
                cross.observe(g.obs_x, g.obs_a, g.obs_lab)

                def exact_rows(x, o0, o1, _c=cross, _g=g):
                    return _c.rows(x, _g.obs_a[o0:o1], _g.obs_lab[o0:o1])

                cross_lab = g.lab
            elif by_series[i]:
                if series[i] is None:
                    series[i] = _exact_kernel_series.PointSeriesAccel(
                        g.x0, g.sgn, g.h, g.a, 2, max_cached=4 * g.n + 1024
                    )
                exact_rows = _window_rows(functools.partial(series[i].rows, k=k))
            else:
                if sources[i] is None:
                    sources[i] = _exact_kernel.point_rows(
                        g.x0, g.sgn, g.h, g.a, k, 2, max_cached=4 * g.n + 1024
                    )
                exact_rows = _window_rows(sources[i].rows)
            for o0, o1, e0, e1, r_o_win, ek_win in g.windows:
                self._checkpoint()
                mom = exact_rows(g.obs_x[o0:o1], o0, o1)  # (2, rows, n)
                ek = None
                if ek_win is not None:
                    ek = _EK(None, *ek_win)
                M0b, M1b = self._seg_moments(g.obs_pt[o0:o1], dict(g.sub), k, ek=ek)
                if cross_lab is not None:
                    # The same-radius pairs are the one-radius groups'.
                    on = g.obs_lab[o0:o1, None] == cross_lab[None, :]
                    M0b[on] = 0.0
                    M1b[on] = 0.0
                    del on
                dM0 = np.subtract(mom[0], M0b, out=M0b)
                dM1 = np.subtract(mom[1], M1b, out=M1b)
                del mom
                args = (g.r_m[e0:e1], r_o_win, r_A[e0:e1], r_P[e0:e1])
                if accel:
                    _acc.exact_kernel_point_assemble(
                        np.ascontiguousarray(dM0),
                        np.ascontiguousarray(dM1),
                        *args,
                        g.col_ptr,
                        g.B64,
                        *g.ent,
                        g.h,
                        Z,
                    )
                else:
                    _point_assemble_numpy(
                        dM0, dM1, *args, g.col_ptr, g.B, *g.ent, g.h, Z
                    )
        # Only a completed correction's sources go back: a cancelled one may
        # stop mid-window, and a group it never reached has none.
        direct = [s for s, ser, o in zip(sources, by_series, one) if o and not ser]
        if keep and all(isinstance(s, _exact_kernel.PointRowsAccel) for s in direct):
            plan.give_rows(rkey, sources)
        if any(by_series):
            now = [(s.built, s.reused, s.evaluated) for s in series if s is not None]
            was = np.sum(ser_count, axis=0) if ser_count else np.zeros(3, dtype=int)
            _razor_exact_plan.count_series(*(np.sum(now, axis=0) - was).tolist())
            if keep_ser:
                plan.give_series(skey, series)

    # ------------------------------------------------------------------
    # the exact ring kernel on near non-coaxial pairs (momwire#2494)
    # ------------------------------------------------------------------

    def _add_bend_exact_kernel(
        self, Z, geom, k, omega, chop=None, medium=None, eps=None
    ):
        """Z += (Z_exact - Z_base) over the near non-coaxial pairs
        (`_bend_exact_kernel`: the kernel, the region and the algebra), on
        the free-space block, after the coaxial correction. The geometry-only
        plan is kept per geometry object, and across solvers per geometry
        (`_bend_exact_kernel.plan_for`); the moments are per wavenumber.

        On a buried deck `geom`, `chop`, `medium` and `eps` are the coaxial
        correction's own for the same medium's fill
        (`_add_exact_kernel_correction`): `k` is then Re(k_m) below, the
        charge term divides by eps_m, and the base is the reduced kernel's,
        as the below fill never extends. Each call adds its pairs to
        `bend_exact_kernel_pairs`, which the fill resets."""
        seg_a = np.asarray(self._medium_seg_radius(geom), dtype=float)
        plan = self._bend_plan_of(geom, chop)
        self.bend_exact_kernel_pairs += plan.n_pairs
        if plan.n_pairs == 0:
            return
        src_lab = obs_rad = None
        if self.extended_kernel and medium != "below":
            src_lab, _img = self._ek_labels(geom, mirror=self.ground_z is not None)
            # The fill's observer-radius column (`_razor_exact_plan`'s rule).
            obs_rad = None if np.all(seg_a == seg_a[0]) else seg_a
        exact = _bend_exact_kernel.exact_moments(plan, k)
        base = _bend_exact_kernel.base_moments(
            self, plan, geom, seg_a, k, src_lab, obs_rad
        )
        self._checkpoint()
        c_Phi = 1j * omega * (self.eps if eps is None else eps)
        _bend_exact_kernel.assemble(plan, exact - base, 1j * omega * self.mu, c_Phi, Z)
        _bend_exact_kernel.STATS["corrections"] += 1
        _bend_exact_kernel.STATS["pairs"] += plan.n_pairs

    def _bend_plan_of(self, geom, chop=None):
        """This geometry's pair plan, held on the solver (the last one asked
        for; `plan_for`'s cache serves the media of a buried deck in turn)."""
        chop_rows = None
        if chop:
            chop_rows = np.array(sorted(int(m) for m in chop), dtype=np.int64)
        ckey = None if chop_rows is None else tuple(chop_rows.tolist())
        held = self._bend_plan
        if held is None or held[0] is not geom or held[1] != ckey:
            seg_a = np.asarray(self._medium_seg_radius(geom), dtype=float)
            pts, tans, wts = self._testing_paths(geom)
            on_cent = bool(self.nec5_quadrature and pts.shape[1] == 2)
            plan = _bend_exact_kernel.plan_for(
                geom, seg_a, pts, tans, wts, on_cent, chop_rows
            )
            self._bend_plan = held = (geom, ckey, plan)
        return held[2]

    def _bend_medium_plans(self):
        """The plans of the fills a buried deck's correction runs on: the
        wholly buried deck's own, or each medium's sub-geometry with its
        chopped rows (`_medium_geometry`), the below one only where the
        coaxial correction serves it."""
        geom = self._build_geometry()
        if getattr(self, "_below_plane", False):
            return [self._bend_plan_of(geom)]
        sides = [_medium_spec.ABOVE]
        if self._serves_exact_kernel_below_buried:
            sides.append(_medium_spec.BELOW)
        plans = []
        for side in sides:
            sub, _rows, chop = self._medium_geometry(geom, side)
            if sub["seg_h"].size:
                plans.append(self._bend_plan_of(sub, chop))
        return plans

    def _bend_unserved_pairs(self):
        """The bent pairs of the whole deck that no medium's own fill holds:
        a pair spanning the air/soil interface (the cross blocks, whose
        kernel the coaxial correction leaves too), and a buried pair where
        the below fill is not served. Zero above ground."""
        if not self._exact_kernel_buried():
            return 0
        geom = self._build_geometry()
        plan = self._bend_plan_of(geom)
        if not plan.n_pairs or getattr(self, "_below_plane", False):
            return 0
        media = self._wire_media()
        served = {_medium_spec.ABOVE}
        if self._serves_exact_kernel_below_buried:
            served.add(_medium_spec.BELOW)
        # Every segment lies wholly in its wire's medium (a crossing node is
        # a knot), and a crossing tent's path nodes take their wing's segment.
        per_seg = np.diff(np.asarray(geom["seg_offsets"], dtype=np.int64))
        side = np.repeat([m == _medium_spec.BELOW for m in media], per_seg)
        ok = np.repeat([m in served for m in media], per_seg)
        so, sj = plan.obs_seg[plan.po], plan.pj
        held = (side[so] == side[sj]) & ok[so]
        return int(np.count_nonzero(~held))

    def _bend_buried_declines(self):
        """After a buried fill: name the bent pairs it left on the fill's
        kernel, and warn once where any is fat (`_bend_exact_kernel_steps_
        aside`'s rule), keeping the pairs it did correct."""
        if not self._bend_unserved_pairs():
            return
        why = "a pair spanning the air/soil interface"
        if not self._serves_exact_kernel_below_buried:
            why = "the buried pairs (the below fill is not served)"
        self.bend_exact_kernel_declined = why
        if not self._bend_warned and _bend_exact_kernel.coaxial_wanted(self):
            self._bend_warned = True
            warnings.warn(
                f"bend_exact_kernel: not applied: {why} (momwire#2494)",
                BendExactKernelDeclined,
                stacklevel=3,
            )

    def _bend_exact_kernel_takes_pairs(self):
        """Whether the correction would change this exact-kernel fill, which
        the C++ routes (no bent-pair correction) must then leave to Python.
        A straight wire has no such pair and keeps them: the flag alone says
        nothing about that, and declining on it would take every
        exact-kernel solve off the core. On a buried deck the pairs are the
        media's own fills' (`_bend_medium_plans`); a deck whose only bent
        pairs span the interface keeps the core, and is named and warned
        for here, since the Python fill that would otherwise say so does
        not run. The geometry built to ask is the cached one the Python
        route reads."""
        if self._exact_kernel_buried():
            if any(p.n_pairs for p in self._bend_medium_plans()):
                return True
            self.bend_exact_kernel_declined = None
            self.bend_exact_kernel_pairs = 0
            self._bend_buried_declines()
            return False
        if self._bend_plan_of(self._build_geometry()).n_pairs:
            return True
        self.bend_exact_kernel_declined = None
        self.bend_exact_kernel_pairs = 0
        return False

    def _bend_exact_kernel_steps_aside(self, why):
        """Record why `bend_exact_kernel` did not act on this fill, and warn,
        once per solver, only where that loses something: bent fat pairs,
        and only when it was asked for rather than on by its default."""
        self.bend_exact_kernel_declined = why
        self.bend_exact_kernel_pairs = 0
        if (
            self._bend_asked
            and not self._bend_warned
            and _bend_exact_kernel.coaxial_wanted(self)
            and self._bend_plan_of(self._build_geometry()).n_pairs
        ):
            self._bend_warned = True
            warnings.warn(
                f"bend_exact_kernel: not applied: {why} (momwire#2494)",
                BendExactKernelDeclined,
                stacklevel=3,
            )

    # ------------------------------------------------------------------
    # the crossing trunk's view of this solver (momwire#813)
    # ------------------------------------------------------------------

    def _crossing_context(self, geom, k=None, omega=None, *, ground_eps=None):
        """What `_crossing_fill` reads off this solver, as data (momwire#801):
        razor's tents as per-segment polynomials, the five geometry
        columns, the buried medium, and the four scalars.

        The tent basis in `BasisPolynomials`' language is one line per wing:
        `σ·u/h` on a rising wing (value 1 at the knot end), `σ·(1 − u/h)` on
        a falling one, read straight off `wing_seg` / `wing_rise` /
        `wing_sigma`. A wing with σ = 0 (a grounded tent's image side) is a
        zero polynomial, which is the padding case `axis_data` guards.
        Measured through the trunk against razor's own free-space fill at
        ε̃ = 1 (momwire#651's probe): the interior cross block to 6.6e-6.

        `ground_eps` overrides the solver's, so a gate can ask for the ε̃ = 1
        collapse on a free-space solver whose geometry is the same.
        """
        k = self.k if k is None else k
        omega = self.omega if omega is None else omega
        eps_spec = self.ground_eps if ground_eps is None else ground_eps
        n_basis = geom["n_basis_total"]
        seg_h, seg_t, seg_p0 = geom["seg_h"], geom["seg_t"], geom["seg_p0"]
        wing_seg, wing_rise = geom["wing_seg"], geom["wing_rise"]
        wing_sigma = geom["wing_sigma"]
        supp = np.zeros((n_basis, 2), dtype=np.int64)
        polys = np.zeros((n_basis, 2, 2))
        for n in range(n_basis):
            for j in range(2):
                seg = int(wing_seg[n, j])
                h = seg_h[seg]
                sig = float(wing_sigma[n, j])
                supp[n, j] = seg
                if wing_rise[n, j]:
                    polys[n, j] = (0.0, sig / h)
                else:
                    polys[n, j] = (sig, -sig / h)
        return _crossing_fill.CrossingContext(
            basis=_crossing_fill.BasisPolynomials(supp, polys, 1),
            geom=_crossing_fill.AxisGeometry(
                seg_p0,
                seg_p0 + seg_h[:, None] * seg_t,
                seg_h,
                seg_t,
                np.asarray(geom["seg_offsets"], dtype=np.int64),
            ),
            medium=_crossing_fill.buried_medium(eps_spec, omega, self.eps, k),
            ground_z=0.0 if self.ground_z is None else float(self.ground_z),
            # The deck's radius when it has one. On a mixed-radius deck no
            # razor consumer reads this field as it stands: the cross blocks
            # replace it per source partition (`_assemble_Z_crossing`) and
            # the node term per crossing tent (`_crossing_node_charges`), both
            # by the source rule. The smallest radius is the conservative
            # default for anything that grades toward the plane on it.
            a_wire=float(np.min(self._radius_per_wire)),
            omega=omega,
            mu=self.mu,
            eps=self.eps,
            cancel=self._cancel,
            near_factor=self._near_plane_factor(geom),
        )

    def _near_plane_factor(self, geom):
        """`_crossing_fill.near_plane_factor` on a deck with both media and
        no crossing node (momwire#2354 follow-up, shared with bs2): a source
        segment nearer the other medium than its own length takes the field
        form's raised order. None on every other deck, so a crossing deck's
        fill is the shipped one bit for bit. The C++ route computes the same
        factors from its front (`_razor_crossing_core.cpp`)."""
        if self.ground_z is None or self._crossing_junctions():
            return None
        media = self._wire_media()
        wire_of = self._wire_of_seg(geom)
        below = np.array([media[w] == _medium_spec.BELOW for w in wire_of], dtype=bool)
        seg_p0, seg_h = geom["seg_p0"], geom["seg_h"]
        return _crossing_fill.near_plane_factor(
            seg_p0,
            seg_p0 + seg_h[:, None] * geom["seg_t"],
            seg_h,
            below,
            float(self.ground_z),
        )

    def _path_test_rows(
        self, geom, rows, *, halves="both", paths=None, knot=None, cent=None
    ):
        """`_crossing_fill.path_test_axis` records for razor's testing paths.

        One record per row in `rows` — the path's quadrature points, tangents
        and weights from `_testing_paths`, the segment each point lies on,
        and the two centroids the T2 term differences between. `halves`
        selects the whole path (`"both"`), or one half of it with the KNOT
        as the shared endpoint (`"A"`: centroid(A) → knot, `"B"`: knot →
        centroid(B)) — how a row whose path crosses the plane is chopped at
        it (momwire#813), since the trunk's tables take an observer on one
        side only.

        `paths` and `knot` let a caller that visits many rows on the same
        `geom` (`_crossing_path_axis`, momwire#1168 U2) hand in the
        `_testing_paths(geom)` / `_knot_points(geom)` it already computed
        once, instead of this method recomputing them per row — the whole
        geometry's worth of work, thrown away and redone for a single
        row's slice out of it. Left `None` (every direct test caller today),
        it computes them itself, exactly as before. `cent` is the segment
        centroids, handed in the same way (the same expression, so the same
        floats).

        Each record's `before`/`after` is a COPY of its 3-vector, never a
        row view (momwire#1940 U1): a view keeps its whole base array alive,
        and `cent` was rebuilt per call, so every record of the crossing axis
        pinned an (n_seg, 3) array of its own -- about 24·N² bytes at hub x32
        (N = 5602, +632 MB), above the dense Z itself. Same floats, so the
        same Z bit for bit.
        """
        if paths is None:
            paths = self._testing_paths(geom)
        pts, tans, wts = paths
        q = pts.shape[1] // 2
        seg_h, seg_t, seg_p0 = geom["seg_h"], geom["seg_t"], geom["seg_p0"]
        wing_seg = geom["wing_seg"]
        if cent is None:
            cent = seg_p0 + 0.5 * seg_h[:, None] * seg_t
        if knot is None:
            knot = self._knot_points(geom)
        out = []
        for m in rows:
            self._checkpoint()  # a row's paths: the x32 crossing axis is ~0.6 s of them
            s_a, s_b = int(wing_seg[m, 0]), int(wing_seg[m, 1])
            if halves == "both":
                sl = slice(0, 2 * q)
                seg = np.concatenate([np.full(q, s_a), np.full(q, s_b)])
                before, after = cent[s_a], cent[s_b]
            elif halves == "A":
                sl, seg, before, after = (
                    slice(0, q),
                    np.full(q, s_a),
                    cent[s_a],
                    knot[m],
                )
            elif halves == "B":
                sl, seg, before, after = (
                    slice(q, 2 * q),
                    np.full(q, s_b),
                    knot[m],
                    cent[s_b],
                )
            else:
                raise ValueError(f"halves must be 'both', 'A' or 'B', got {halves!r}")
            out.append(
                (
                    m,
                    pts[m, sl],
                    tans[m, sl],
                    wts[m, sl],
                    seg,
                    before.copy(),
                    after.copy(),
                )
            )
        return out

    def _below_plane_grazing_refusal(self, geom, plan_skip=None, *, k_m=None):
        """The below family's serve-plan refusal for `geom`, or None: the
        grazing floor θ = atan2(d + d′, ρ), the same θ
        `BSplineSolver._buried_serve_plan` asks over its nodes, over the
        pairs INSIDE the below/below R1 cap only (momwire#1187) — past it the
        remainder is served as zero and reads no surface. The cap is in
        in-medium wavelengths, so this reads the medium: the fill hands in
        its own `k_m`, and the pre-flight (`buried_serve_refusal`, `k_m`
        None) derives it at the solver's frequency the way the fill does.

        Asked over TWO point sets, refusing if either reaches below the
        floor. The first is the historical one, segment endpoints and
        centroids (with the declared crossing nodes skipped, below). The
        second is the pairs the below remainder ACTUALLY evaluates —
        `RemainderBelow.field_windows`' observers (the testing-path
        quadrature points) against its sources (Gauss–Legendre nodes of
        order `n_qp_sommerfeld` on every segment) — whose grid refuses
        below the same floor in its own words at fill time. The first set
        alone is not that: a path point on a node segment sits shallower
        than the segment's centroid, so on two crossing nodes ~100 m apart
        the endpoint plan passed and the grid then refused mid-fill
        (momwire#1149 U2b, `scratch/razor-buried-u2b/` probe 3g), and a
        pre-flight asking the plan would have said "served". With both,
        every deck the grid would refuse is refused here first, by this
        sentence, and no deck the plan served before is refused now except
        those the grid refused anyway.
        """
        gz = float(self.ground_z)
        seg_h, seg_t, seg_p0 = geom["seg_h"], geom["seg_t"], geom["seg_p0"]
        pts = np.concatenate(
            [
                seg_p0,
                seg_p0 + seg_h[:, None] * seg_t,
                seg_p0 + 0.5 * seg_h[:, None] * seg_t,
            ]
        )
        if plan_skip is not None and len(plan_skip):
            # `plan_skip` is the DECLARED crossing nodes (momwire#813), and
            # only those. A point sitting exactly in the interface has depth
            # 0, so its pair with ITSELF has rho = 0 and d + d' = 0 and
            # `atan2(0, 0)` reads 0 deg — below any floor, from a pair that
            # is not a physical pair at all. That is a sampling artefact of a
            # point the CROSSING block owns rather than a grazing geometry,
            # and one nanometre lower the same deck fills without complaint
            # (measured, `scratch/813-crossing-assembly-a/probe1_plane_end.py`).
            #
            # Keyed on the declared node and NEVER on "any point at depth 0":
            # a wholly-below wire that merely touches the plane at an end
            # which is not a crossing member has no crossing block to carry
            # its current, and must keep refusing exactly as it does today.
            # `test_a_plane_touching_end_that_is_not_a_crossing_member_still_
            # refuses` holds the construction side of that line (its deck is
            # refused earlier, as a mid-span crossing, and never gets here);
            # `test_razor_grazing_shared_1168`'s zero-depth decks hold THIS
            # side: a plane point that survives the skip and is refused here.
            skip = np.asarray(plan_skip, dtype=float).reshape(-1, 3)
            keep = np.ones(pts.shape[0], dtype=bool)
            for node in skip:
                keep &= norm3(pts - node[None, :]) > _JUNCTION_TOL
            pts = pts[keep]
        d = gz - pts[:, 2]
        # `np.min` first: on an empty point set it raises the same ValueError
        # the all-pairs spelling did, which `buried_serve_refusal` reports.
        depth = 2.0 * float(np.min(d))
        if k_m is None:
            k_m = _sommerfeld_below.k_medium(
                _ground_refl.eps_tilde(self.ground_eps, self.omega, self.eps),
                float(self.k),
            )
        # The all-pairs minimum of atan2(d + d', rho), through the shared,
        # chunked (C++-backed) extents bs2, sin and SG ask (momwire#1168 U3):
        # an (n, n) rho / hh / angle triple was live here before, 1.35 GB of
        # transient at hub x16. `self_pairs` keeps the one pair rule the
        # shared walk drops: a kept point exactly IN the plane (or above it)
        # meets itself at atan2(0, 0) = 0 (or -pi/2), which is the refusal of
        # a plane-touching (or poking) end that is not a declared crossing
        # node, per the comment above. `test_razor_grazing_shared_1168` holds
        # the sentence.
        _r1_max, th_min, r1_cap, floor = _below_interface.below_grazing(
            pts[:, 0],
            pts[:, 1],
            d,
            k_m,
            _below_geometry.pair_extents_below,
            self_pairs=True,
        )
        # The remainder's own pairs, by a bound first (momwire#1173 design B):
        # proven clear of the floor they cannot change the answer, so the
        # all-pairs walk runs only when the bound is inconclusive
        # (`_below_remainder_clear_of_floor` says why that is exact).
        if _GRAZING_BOUND and self._below_remainder_clear_of_floor(geom, floor):
            _GRAZING_ROUTES["bound"] += 1
        else:
            _GRAZING_ROUTES["exact"] += 1
            th_eval, depth_eval = self._below_remainder_th_min(geom, r1_cap=r1_cap)
            if th_eval < th_min:
                th_min, depth = th_eval, depth_eval
        # momwire#2209 G1: on a crossing deck (`plan_skip` names its nodes) a
        # pair under the floor but above the plane is served AT the floor
        # (`_below_interface.grazing_clamp_rule`; razor has no raised orders
        # to halve first), and the fill's projection is told so. A point in
        # or above the plane (th_min <= 0) still refuses.
        self._grazing_clamped = bool(
            _below_interface.GRAZING_CLAMP
            and plan_skip is not None
            and np.asarray(plan_skip).size > 0
            and 0.0 < th_min < floor
        )
        if th_min < floor and not self._grazing_clamped:
            return _below_interface.grazing_refusal(th_min, depth)
        return None

    def _below_remainder_clear_of_floor(self, geom, floor):
        """True only when EVERY pair `_below_remainder_th_min` walks provably
        has atan2(h_o + h_s, ρ) above `floor` by `_GRAZING_BOUND_MARGIN`
        (momwire#1173 design B), from O(n · K) work instead of O(n_obs ·
        n_src). False is "not proven", never "refuses": the caller then runs
        the exact walk, which answers with its own numbers.

        Why skipping the walk on True is EXACT. The walk's result enters the
        refusal only through `if th_eval < th_min: th_min, depth = ...` and
        then `th_min < floor`. With th_eval >= floor, either th_min < floor
        already (the replacement cannot happen, th_eval being larger, so the
        same sentence with the same numbers is printed) or th_min >= floor
        (and min(th_min, th_eval) >= floor serves, as the walk would).

        The bound. Per observer o, every source e has ρ(o, e) <= R(o) =
        max_k (u_k·o − min_e u_k·e) / cos(π/K), K = `_GRAZING_DIRECTIONS`
        unit vectors 2π/K apart (every horizontal vector lies within π/K of
        one), and h_s >= min h_s, so the pair's sum h >= h_o + min h_s. For
        h > 0, atan2(h, ρ) rises in h and falls in ρ, so atan2(h_o + min h_s,
        R(o)) is below every pair of o. The computed angles round at a few
        ulps; the slack on R (1e-9 relative, 1e-9 of the coordinate scale
        absolute) and the 1e-9 rad margin dwarf that. A non-positive sum or
        a non-finite value anywhere answers False."""
        obs, src, d_o, d_s = self._below_remainder_pairs(geom)
        if obs.shape[0] == 0 or src.shape[0] == 0:
            return False
        th = 2.0 * np.pi * np.arange(_GRAZING_DIRECTIONS) / _GRAZING_DIRECTIONS
        u = np.stack([np.cos(th), np.sin(th)], axis=1)
        m = np.min(src[:, :2] @ u.T, axis=0)  # (K,)
        reach = np.max(obs[:, :2] @ u.T - m[None, :], axis=1)  # (n_obs,)
        scale = float(max(np.max(np.abs(obs[:, :2])), np.max(np.abs(src[:, :2])), 1.0))
        r = (np.maximum(reach, 0.0) + 1e-9 * scale) * (
            (1.0 + 1e-9) / math.cos(math.pi / _GRAZING_DIRECTIONS)
        )
        hh = d_o + float(np.min(d_s))
        with np.errstate(invalid="ignore"):
            ok = (hh > 0.0) & (np.arctan2(hh, r) > floor + _GRAZING_BOUND_MARGIN)
        return bool(np.all(ok))

    def _below_remainder_pairs(self, geom):
        """``(obs, src, d_obs, d_src)``: the testing-path points and the
        Gauss nodes of every segment the below remainder evaluates on `geom`,
        at the order it evaluates them (`_remainder_qp`, momwire#1672), with
        their depths below the plane."""
        gz = float(self.ground_z)
        obs = self._testing_paths(geom)[0].reshape(-1, 3)
        seg_h, seg_t, seg_p0 = geom["seg_h"], geom["seg_t"], geom["seg_p0"]
        q = _remainder_qp_per_source(
            obs, seg_p0, seg_p0 + seg_h[:, None] * seg_t, gz, self.n_qp_sommerfeld
        )
        # The fill's own nodes (momwire#1688): each segment at its own
        # order, grouped by order as `RemainderBelow.field_windows` lays
        # them. The extents this feeds are a min/max over the set, so the
        # node order does not matter.
        parts = []
        for qq in np.unique(q):
            idx = np.flatnonzero(q == qq)
            xg, _wg = leggauss(int(qq))
            tq = 0.5 * (xg + 1.0)
            parts.append(
                (
                    seg_p0[idx][:, None, :]
                    + (tq[None, :, None] * seg_h[idx][:, None, None])
                    * seg_t[idx][:, None, :]
                ).reshape(-1, 3)
            )
        src = parts[0] if len(parts) == 1 else np.concatenate(parts)
        return obs, src, gz - obs[:, 2], gz - src[:, 2]

    def _below_remainder_th_min(self, geom, *, r1_cap=None):
        """``(θ_min, d + d′ there)`` over the pairs the below remainder
        evaluates on `geom`: testing-path points × `_remainder_qp`-order
        Gauss nodes of every segment, exactly as `_assemble_Z_source_block`
        hands them to `RemainderBelow.field_windows`. The pair set is the
        remainder's own size, so it is walked in observer chunks by
        `_below_geometry.pair_extents_below_rect`, the rectangular twin of the
        plan's shared extents (momwire#1168 U3: this loop used to be
        spelled here by hand, at 4 M pairs a chunk; the answer does not
        depend on the chunking, and is the same bit for bit). `r1_cap`
        (momwire#1187) keeps the pairs inside the cap only."""
        obs, src, d_o, d_s = self._below_remainder_pairs(geom)
        return _below_geometry.pair_extents_below_rect(
            obs, src, d_o, d_s, r1_cap=r1_cap
        )

    def _assemble_Z_below_plane(
        self,
        geom,
        prepared,
        k,
        omega,
        *,
        plan_skip=None,
        into=None,
        restrict=None,
        exact=False,
        chop=None,
    ):
        """The razor-blade matrix of a WHOLLY-below deck (momwire#812, unit 1
        of the razor buried arc), in the lower-medium family:

            Z = Z_direct(k_m, ε_m) − [ A_m·Z_image(k_m, ε_m) + Q_below ] + L

        It is the composing ground's fold with the medium's numbers in it —
        the kernel at `k_m = k₂·√ε̃` (the fused moments kernel takes a complex
        k since momwire#796), Φ under `ε_m = ε₀·ε̃`, the image weighted by
        `A_m = image_coefficient_below(ε̃)` THROUGH the windows (never applied
        here: `BelowMediumGround` hands it over as C₂ is handed over), and the
        below remainder in place of the above one. Nothing else in the fill
        changes, which is the point: `_assemble_Z_source_block` is called
        twice exactly as it is over a Sommerfeld ground, with `eps` and the
        ground object swapped.

        The serve-plan refusal a buried grid can hit
        (`_BURIED_GRAZING_REFUSAL`) is asked here, before any grid is
        filled, over segment endpoints and centroids — the same
        θ = atan2(d + d′, ρ) `BSplineSolver._buried_serve_plan` asks over
        its nodes. The R₁ cap is not a refusal since momwire#1053: past it
        `remainder_field_proj_below` serves the remainder as zero.

        `into=(Z, rows)` (momwire#1173 design C phase 2) ADDS the block into
        `Z[np.ix_(rows, rows)]` instead of returning it, so the below block
        never exists beside the matrix it folds into: the crossing
        assembly's `Z_b`, 105 MB at razor hub_deck(16) x16 and the fill's
        process peak. The direct and image sources are walked in lockstep
        over their common row windows (`_assemble_Z_prepare` builds both
        from ONE window list), and each window becomes `(D − I)` in a
        window buffer before `Z[rows_w, rows] += ` it. BIT-IDENTICAL to
        `_ix_accumulate(Z, rows, rows, <the returned block>)`:

          * the returned block's entry is `D` written, then `−= I` — the
            image block's `out[lo:hi] -= rows` — and the window buffer's is
            the same two operands in the same one subtraction (every
            operation of `_source_block_rows` is elementwise on the row
            axis, so a window's rows are the whole block's, whatever array
            holds them);
          * the fold is then one IEEE add per entry, `Z + (D − I)`, on the
            same two operands `_ix_accumulate` added (a window of rows is
            a slab of the same index sets, which have no repeats).

        Walking the two source sets interleaved rather than one after the
        other changes no operand: each window's rows depend only on the
        prepared tables and the ground's windows over those rows. The
        caller's loading is refused here: it is applied to the whole block
        after the fold (`_load_in_place`), and a crossing deck applies its
        loading once on the full geometry instead (momwire#1149 U3).

        `restrict` (momwire#1337 phase 2, PR 6) is the
        :class:`_schedule.ObserverRows` `prepared` was built under, as for
        the above-ground fill: both blocks write only its rows R, into its
        target, and the loading goes through its `loading_map`. With `into`
        it is the crossing assembly's per-medium restriction, and `into` is
        ``(Z, rows, z_rows)``: window rows ``[d0, d1)`` of the restriction's
        compact target fold into Z's rows ``z_rows[d0:d1]`` (the requested
        sub-rows' places in the crossing deck's own target), against the
        same columns `rows`. Unrestricted, ``z_rows`` is `rows` and the
        windows are basis rows, so the fold is the one above.

        **`exact`** (momwire#2498): the exact ring kernel on the buried
        coaxial pairs, added to the direct block before the image, as the
        above-ground fill adds it (`_add_exact_kernel_correction` with
        `medium="below"`: both of its halves at Re(k_m), assembled under
        ε_m). `chop` is the sub-geometry's chopped rows on a crossing deck,
        whose knot observers keep the fill's kernel. With `into` the block
        is then filled whole and folded once, `_ix_accumulate`'s fold, which
        the windowed walk is bit-identical to; the correction needs the
        direct block before the image is taken from it, and the windowed
        walk takes both in one subtraction. That holds a below-sized block
        beside Z while the correction runs, and only then. Never with
        `restrict`: the fill gate refuses a restricted-row fill first."""
        if exact and restrict is not None:
            raise ValueError(
                "the exact-kernel correction serves the dense fill only (momwire#2498)"
            )
        if into is not None and exact:
            if prepared["loading"] is not None:
                raise ValueError("into= folds an unloaded block; load the whole Z")
            Z, rows, *z_rows = into
            z_rows = rows if not z_rows else z_rows[0]
            Z_b = self._assemble_Z_below_plane(
                geom, prepared, k, omega, plan_skip=plan_skip, exact=True, chop=chop
            )
            _ix_accumulate(Z, z_rows, rows, Z_b)
            return None
        eps_t = _ground_refl.eps_tilde(self.ground_eps, omega, self.eps)
        ground = _potential_ground.BelowMediumGround(
            self, geom, k, omega, eps_tilde=eps_t
        )
        k_m, eps_m = ground.k_m, ground.eps_m

        # The plan's refusal, over endpoints + centroids, before any grid.
        refusal = self._below_plane_grazing_refusal(geom, plan_skip, k_m=k_m)
        if refusal is not None:
            raise ValueError(refusal)

        if into is not None:
            if prepared["loading"] is not None:
                raise ValueError("into= folds an unloaded block; load the whole Z")
            Z, rows, *z_rows = into
            z_rows = rows if not z_rows else z_rows[0]
            if restrict is not None and restrict.row_of is None:
                raise ValueError("into= under rows= folds a compact target")
            direct = self._source_block_rows(
                geom, prepared, prepared, k_m, omega, eps=eps_m, restrict=restrict
            )
            image = self._source_block_rows(
                geom,
                prepared,
                prepared["image"],
                k_m,
                omega,
                ground=ground,
                eps=eps_m,
                restrict=restrict,
            )
            # The kernel takes `Z[z_rows[lo:hi], rows] += D − I` whole: the
            # same two componentwise operations on the same operands, each
            # entry written once (`razor_fold_rows_diff`), so no thread
            # count moves a bit.
            fused = _HAVE_RAZOR_FOLD_ACCEL and _BELOW_FOLD_FUSED and not _FORCE_NUMPY
            if fused:
                z_rows = np.ascontiguousarray(z_rows, dtype=np.int64)
                cols = np.ascontiguousarray(rows, dtype=np.int64)
            for (lo, hi, d_rows), (lo_i, hi_i, i_rows) in zip(
                direct, image, strict=True
            ):
                if (lo, hi) != (lo_i, hi_i):
                    raise AssertionError("the image walks other row windows")
                if _BELOW_FOLD_CONTROL == "shift":
                    i_rows = np.roll(i_rows, 1, axis=0)  # TEST-ONLY: misaligned
                _BELOW_FOLD_ROUTES["windows"] += 1
                if fused:
                    _acc.razor_fold_rows_diff(Z, z_rows[lo:hi], cols, d_rows, i_rows)
                    _BELOW_FOLD_ROUTES["fused"] += 1
                else:
                    d_rows -= i_rows
                    _ix_accumulate(Z, z_rows[lo:hi], rows, d_rows)
                del d_rows, i_rows
            return None
        Z = self._assemble_Z_source_block(
            geom, prepared, prepared, k_m, omega, eps=eps_m, restrict=restrict
        )
        if exact:
            self._checkpoint()
            k_re = _exact_kernel_seam.below_kernel_wavenumber(k_m)
            self._add_exact_kernel_correction(
                Z, geom, k_re, omega, chop=chop, medium="below", eps=eps_m
            )
            if self._bend_exact_kernel:
                # The bent pairs of the same fill, at the same Re(k_m) and
                # eps_m, after the coaxial correction as above ground.
                self._add_bend_exact_kernel(
                    Z, geom, k_re, omega, chop=chop, medium="below", eps=eps_m
                )
        self._assemble_Z_source_block(
            geom,
            prepared,
            prepared["image"],
            k_m,
            omega,
            ground=ground,
            eps=eps_m,
            out=Z,
            restrict=restrict,
        )
        # Loading last and outside the fold, exactly as above.
        self._load_in_place(Z, prepared, geom, omega, restrict=restrict)
        return Z

    # ------------------------------------------------------------------
    # the crossing fill (momwire#813 unit 2)
    # ------------------------------------------------------------------

    def extended_kernel_wires(self):
        """Per wire, whether its pairs take the extended kernel: a tuple of
        bools, one per wire, all False with `extended_kernel=False`
        (`BSplineSolver.extended_kernel_wires`' twin, momwire#1614).

        All True on a deck with no buried wire. On a buried deck a wire
        below the plane is False: the below medium's fill and the two cross
        blocks keep the reduced kernel, and the extended kernel acts on the
        above medium's own fill, direct and image.
        """
        n = len(self.wires_polylines)
        if not self.extended_kernel:
            return (False,) * n
        if not self._exact_kernel_buried():
            return (True,) * n
        return tuple(m != _medium_spec.BELOW for m in self._wire_media())

    def _advise_ek_above(self):
        """Say, once per solver, that this buried deck's extended kernel is
        the above-ground one (`ExtendedKernelAboveGround`, momwire#1614). A
        front end that has already said it in its own words sets
        `_warned_ek_above` and this stays silent."""
        if not self.extended_kernel or getattr(self, "_warned_ek_above", False):
            return
        self._warned_ek_above = True
        wires = self.extended_kernel_wires()
        if all(wires):
            return
        warnings.warn(
            _below_interface.extended_kernel_above_advisory(wires),
            _below_interface.ExtendedKernelAboveGround,
            stacklevel=4,
        )

    def _crossing_tents(self, geom):
        """``[(basis, below_wing)]`` for every tent whose wings span the plane.

        `below_wing` is 0 or 1 — which wing sits on a BELOW segment. A tent
        with both wings in one medium is not here; it is an ordinary row of
        that medium's fill. Which tents are crossing ones depends on the
        deck's WIRE ORDER, because `_junction_wings` pairs every member
        against `ends[0]`: on `fan_rise_deck()` as written the above riser is
        the last wire, so one tent crosses and three are below-family, while
        with the riser listed first all four cross. Both spell the same
        current space, and the assembly serves either.
        """
        media = self._wire_media()
        seg_off = np.asarray(geom["seg_offsets"])
        below = set()
        for w, label in enumerate(media):
            if label == _medium_spec.BELOW:
                below.update(range(int(seg_off[w]), int(seg_off[w + 1])))
        out = []
        for m in range(geom["n_basis_total"]):
            sides = [int(geom["wing_seg"][m, j]) in below for j in (0, 1)]
            if sides[0] != sides[1]:
                out.append((m, 0 if sides[0] else 1))
        return out

    def _medium_geometry(self, geom, side):
        """``(geom, rows, chop)`` for ONE medium's own fill.

        The medium's segments, the bases it owns, and — for each crossing
        tent — that tent's wing on THIS side as a half tent, the other wing
        becoming a ghost at ``sigma = 0``, which is razor's own contact-tent
        shape. `rows` is each sub-row's index in the FULL basis, in order,
        and is therefore the basis map; `chop` moves each crossing row's T2
        endpoint to the node (momwire#813 unit 2), which the ghost alone does
        NOT do — zeroing a wing chops T1 and the doublet and leaves T2
        spanning both centroids, the trap
        `test_the_sigma_trick_does_not_chop_the_path` pins.

        Seven keys, because seven is all the fill reads — eight on a deck
        with more than one wire radius: no `seg_offsets`, no `per_wire`, no
        junction table, so `_kernel_radius` cannot repeat the wire table over
        this geometry, and a mixed-radius deck hands it `seg_a`, the medium's
        own segments' radii, instead (momwire#1149 U2b). A uniform deck
        carries no `seg_a` and keeps the scalar fast path bit for bit.
        `grounded_bases` is EMPTY on purpose — see the demotion note in
        `_build_geometry` for why no potential reference may be taken at a
        medium interface.
        """
        media = self._wire_media()
        seg_off = np.asarray(geom["seg_offsets"])
        bas_off = np.asarray(geom["basis_offsets"])
        seg_i, bas_i = [], []
        for w, label in enumerate(media):
            if label == side:
                seg_i.append(np.arange(int(seg_off[w]), int(seg_off[w + 1])))
                bas_i.append(np.arange(int(bas_off[w]), int(bas_off[w + 1])))
        seg_i = np.concatenate(seg_i) if seg_i else np.zeros(0, dtype=np.int64)
        mine = set(seg_i.tolist())
        remap = {int(s): i for i, s in enumerate(seg_i)}
        ws, wr, wg = geom["wing_seg"], geom["wing_rise"], geom["wing_sigma"]

        rows = list(np.concatenate(bas_i) if bas_i else np.zeros(0, dtype=np.int64))
        for m in range(int(bas_off[-1]), geom["n_basis_total"]):
            if any(int(ws[m, j]) in mine for j in (0, 1)):
                rows.append(m)
        n = len(rows)
        g_ws = np.empty((n, 2), dtype=np.int64)
        g_wr = np.empty((n, 2), dtype=bool)
        g_wg = np.empty((n, 2), dtype=np.float64)
        chop = {}
        for i, m in enumerate(rows):
            sides = [int(ws[m, j]) in mine for j in (0, 1)]
            for j in (0, 1):
                src = j if sides[j] else (1 - j)
                g_ws[i, j] = remap[int(ws[m, src])]
                g_wr[i, j] = bool(wr[m, src])
                g_wg[i, j] = float(wg[m, j]) if sides[j] else 0.0
            if not all(sides):
                # the surviving wing names the surviving half, in
                # `_path_test_rows`' vocabulary
                chop[i] = "A" if sides[0] else "B"
        sub = {
            "seg_p0": geom["seg_p0"][seg_i],
            "seg_t": geom["seg_t"][seg_i],
            "seg_h": geom["seg_h"][seg_i],
            "wing_seg": g_ws,
            "wing_rise": g_wr,
            "wing_sigma": g_wg,
            "grounded_bases": np.zeros(0, dtype=np.int64),
            "n_basis_total": n,
        }
        if self._uniform_radius is None:
            sub["seg_a"] = self._seg_radius(geom)[seg_i]
        return sub, np.asarray(rows, dtype=np.int64), chop

    def _crossing_path_axis(self, geom, tents, side, held=None):
        """The path-test axis of one medium's rows over the FULL geometry:
        its own tents whole, plus each crossing tent's `side` half.

        `held` (momwire#1337 phase 2), a boolean mask over the full basis,
        keeps only the rows it marks: a row-restricted crossing fill tests
        only its requested rows, so the axis -- and every cross-block
        structure built over its points -- holds no other row's path.
        A kept row's record is the one the whole axis holds."""
        media = self._wire_media()
        seg_off = np.asarray(geom["seg_offsets"])
        mine_seg = set()
        for w, label in enumerate(media):
            if label == side:
                mine_seg.update(range(int(seg_off[w]), int(seg_off[w + 1])))
        crossing = {m for m, _ in tents}
        # `_testing_paths`/`_knot_points` are whole-geometry quantities —
        # every row's slice comes out of the SAME arrays — so this loop
        # visiting them once per row was recomputing the whole geometry's
        # paths per row: O(N^2) (momwire#1168 U2, 1,406 calls at
        # hub_deck(16) x8). Computed once here and handed to every
        # `_path_test_rows` call below instead.
        paths = self._testing_paths(geom)
        knot = self._knot_points(geom)
        cent = geom["seg_p0"] + 0.5 * geom["seg_h"][:, None] * geom["seg_t"]
        recs = []
        for m in range(geom["n_basis_total"]):
            if held is not None and not held[m]:
                continue
            if m in crossing:
                alive = [j for j in (0, 1) if int(geom["wing_seg"][m, j]) in mine_seg][
                    0
                ]
                recs += self._path_test_rows(
                    geom,
                    [m],
                    halves="A" if alive == 0 else "B",
                    paths=paths,
                    knot=knot,
                    cent=cent,
                )
            elif int(geom["wing_seg"][m, 0]) in mine_seg:
                recs += self._path_test_rows(
                    geom, [m], paths=paths, knot=knot, cent=cent
                )
        return _crossing_fill.path_test_axis(geom["n_basis_total"], recs)

    def _assemble_Z_crossing(
        self, geom, k, omega, *, detached=False, restrict=None, exact=False
    ):
        """The razor-blade matrix of a deck that CROSSES the interface, as
        four masked terms indexed by (row HALF) x (column WING):

            Z[R_a, C_a] += the above fill at k_p, on the above geometry
            Z[R_b, C_b] += the below fill at k_m, on the below geometry
            Z[R_a, C_b] -= the trunk's cross block          (corner=False)
            Z[R_b, C_a] -= the trunk's REVERSED cross block (momwire#832)

        Every crossing tent is in all four, so its (jn, jn) entry is the sum
        of its four half-x-wing pieces and every other entry takes exactly
        one term. The crossing tents' COLUMNS then take one more:
        `_crossing_node_charges` (momwire#1149 U2), which takes back out the
        node charge the two same-medium remainders carry for a half tent and
        nothing else does. Without it the assembly converges to a
        non-reciprocal limit with a spurious node resistance.

        Each same-medium block is filled on its OWN geometry rather than
        sliced out of a whole-deck fill, and that is not tidiness: the below
        family's remainder refuses any observer or source that is not
        strictly below the plane, so a whole-deck fill cannot be computed and
        then restricted. `_medium_geometry` builds the seven keys the fill
        reads and hands back the basis map.

        `corner=False` on both trunk blocks: the corner is a Galerkin
        by-parts term and a path-tested row has no by-parts to do. The SW end
        term STAYS, which is momwire#813 derivation (b) — and the eps~ = 1
        collapse this method is gated on cannot see that choice, because W
        vanishes there. Soil is what reads it.

        `detached=True` is momwire#1149 U1: a deck with above and buried
        wires and NO junction in the plane, so there are no crossing tents
        and the four terms are the two same-medium fills plus the two cross
        blocks, with nothing chopped. On either deck the caller applies the
        loading afterwards, once, on the full geometry (momwire#1149 U3),
        a buried jacket's charge-side term included (momwire#1154).

        **`restrict`** (momwire#1337 phase 2, PR 6): the deck's
        :class:`_ObserverRows`, whose target Z is (square, every other row
        zero, or row-compact). Each of the four terms is restricted by ROW
        and keeps every column, so each requested entry takes the same
        addends in the same order, from the same zero:

        * each medium's own fill is prepared and filled for the sub-rows
          whose full row is in R only (`_medium_restriction`, a compact
          transient), and folded into Z's rows for them;
        * the cross blocks' `support` keeps the requested rows of their
          test axis and every column, and a streamed block folds into Z
          through `into_row_of`; a block with no requested row is not
          formed;
        * the node charges' requested rows are added to the crossing
          tents' columns.

        A crossing tent is a row of BOTH media (two half tents, one full
        row number), so it is requested in both or neither. The path axes
        `A` and `P` hold the requested rows only (`_crossing_path_axis(held=)`):
        every cross-block structure is sized by its axis, so a whole axis
        would hold a dense fill's working memory for a sector's rows.

        **`exact`**: the exact ring kernel on each medium's own fill, added
        to its direct block before the image (`_add_exact_kernel_correction`
        over the sub-geometry, its chopped rows' knot observers left as they
        are): the above medium's at its real k (momwire#1619 stage 1), the
        below medium's at Re(k_m) under ε_m (momwire#2498,
        `_assemble_Z_below_plane(exact=True)`). The cross blocks and the node
        charges keep their kernels. Never with `restrict`: the fill gate
        refuses a restricted-row fill first.
        """
        if exact and restrict is not None:
            raise ValueError(
                "the exact-kernel correction serves the dense fill only (momwire#1619)"
            )
        tents = self._crossing_tents(geom)
        if detached and tents:
            # Unreachable by construction: a tent spanning the plane needs a
            # junction whose point is in it, which `_refuse_buried_geometry`
            # routes as a crossing. Said loudly, because a detached fill that
            # silently dropped a node would be a wrong answer.
            raise RuntimeError(
                f"detached route reached with {len(tents)} crossing tent(s)"
            )
        nodes = self._knot_points(geom)[[m for m, _ in tents]]
        if tents:
            # The node-mesh advisory, as bspline raises it once per fill
            # where its crossing serve engages (momwire#696), with razor's
            # own sentences for what the node costs (momwire#1149 U2b).
            _crossing_fill.warn_coarse_node(
                self._crossing_node_members(),
                worth=_RAZOR_NODE_WORTH,
                levers=_RAZOR_NODE_LEVERS,
                wire_labels=self._wire_labels,
            )

        n = geom["n_basis_total"]
        # The deck's target row of each full basis row (momwire#1337): the
        # identity unrestricted, the restriction's `loading_map` (-1 where a
        # row is not requested) under `restrict`.
        z_of = None if restrict is None else restrict.loading_map

        geom_a, rows_a, chop_a = self._medium_geometry(geom, _medium_spec.ABOVE)
        sub_a, z_a = (
            (None, rows_a) if z_of is None else _medium_restriction(z_of, rows_a)
        )
        # Unrestricted, every call below is the one it always was (no extra
        # argument), so a seam patched with the old signature still serves.
        akw = {} if sub_a is None else {"restrict": sub_a}
        # momwire#1614: the extended kernel, when asked, on the above
        # medium's own fill only -- each of its pairs is two above-ground
        # segments, direct or image, which is the case the tube expansion
        # was derived for. The below fill and the cross blocks stay reduced.
        self._advise_ek_above()
        prep_a = self._assemble_Z_prepare(
            geom_a,
            chop=chop_a,
            loading=False,
            extended_kernel=self.extended_kernel,
            **akw,
        )
        Z_a = self._assemble_Z_source_block(geom_a, prep_a, prep_a, k, omega, **akw)
        if exact:
            # momwire#1619 stage 1: every pair here is two above-ground
            # segments, the upper medium, where k is real.
            self._checkpoint()
            self._add_exact_kernel_correction(Z_a, geom_a, k, omega, chop=chop_a)
            if self._bend_exact_kernel:
                self._add_bend_exact_kernel(Z_a, geom_a, k, omega, chop=chop_a)
        if prep_a["image"] is not None:
            ground_a = _potential_ground.potential_ground_for(self, geom_a, k, omega)
            self._assemble_Z_source_block(
                geom_a,
                prep_a,
                prep_a["image"],
                k,
                omega,
                ground=ground_a,
                out=Z_a,
                **akw,
            )

        geom_b, rows_b, chop_b = self._medium_geometry(geom, _medium_spec.BELOW)
        sub_b, z_b = (
            (None, rows_b) if z_of is None else _medium_restriction(z_of, rows_b)
        )
        bkw = {} if sub_b is None else {"restrict": sub_b}
        if exact and self._serves_exact_kernel_below_buried:
            # momwire#2498: and on the below medium's own fill, its pairs two
            # buried segments, at Re(k_m), its chopped rows' knot observers
            # left as they are.
            bkw.update(exact=True, chop=chop_b)
        prep_b = self._assemble_Z_prepare(
            geom_b,
            chop=chop_b,
            loading=False,
            extended_kernel=False,
            **({} if sub_b is None else {"restrict": sub_b}),
        )
        # Column-major, so the solve can factor it in place (momwire#1173);
        # every write below is an elementwise += / -= into index blocks.
        # Under `restrict` it is the restriction's target, zeroed.
        Z, _row_kw = _schedule.new_target(n, restrict)
        _ix_accumulate(Z, z_a, rows_a, Z_a)
        del Z_a
        # The below block is folded in a row window at a time (momwire#1173
        # design C phase 2): it never exists beside Z. After the above block,
        # as the whole-block fold was, so an entry both blocks write (a
        # crossing tent's) is `(0 + Z_a) + Z_b` as it was.
        if _BELOW_FOLD_INTO:
            self._assemble_Z_below_plane(
                geom_b,
                prep_b,
                k,
                omega,
                plan_skip=nodes,
                into=(Z, rows_b) if sub_b is None else (Z, rows_b, z_b),
                **bkw,
            )
        else:
            Z_b = self._assemble_Z_below_plane(
                geom_b, prep_b, k, omega, plan_skip=nodes, **bkw
            )
            _ix_accumulate(Z, z_b, rows_b, Z_b)
            del Z_b

        # The cross blocks and the node charges, or (the opt-in
        # crossing_anchors) their interpolant across the sweep's anchors.
        if not self._crossing_anchors_now(geom, tents, k, Z, restrict, rows_a, rows_b):
            self._crossing_cross_terms(
                geom, tents, k, omega, Z, restrict, z_of, rows_a, rows_b
            )
        return Z

    def _crossing_cross_terms(
        self, geom, tents, k, omega, Z, restrict, z_of, rows_a, rows_b
    ):
        """`_assemble_Z_crossing`'s cross blocks and crossing node charges
        at (k, omega), folded into Z: `Z[R_a, C_b] -= cross`, `Z[R_b, C_a]
        -= reversed cross`, then the tents' columns `+= charges`."""
        if self._crossing_cheb_terms(geom, k, Z, z_of):
            return
        ctx = self._crossing_context(geom, k=k, omega=omega)
        axis_kw = dict(
            growth=_CROSSING_GROWTH,
            panel_order=_CROSSING_PANEL_ORDER,
            q=_CROSSING_Q,
        )
        # Under `restrict` each test axis holds the requested rows only
        # (momwire#1337): the cross blocks' supports read no other row.
        held = None if z_of is None else z_of >= 0
        A = self._crossing_path_axis(geom, tents, _medium_spec.ABOVE, held)
        P = self._crossing_path_axis(geom, tents, _medium_spec.BELOW, held)
        seg_off = np.asarray(geom["seg_offsets"])
        media = self._wire_media()
        seg_of = {
            side: np.concatenate(
                [
                    np.arange(int(seg_off[w]), int(seg_off[w + 1]))
                    for w, m in enumerate(media)
                    if m == side
                ]
            )
            for side in (_medium_spec.ABOVE, _medium_spec.BELOW)
        }
        seg_a = self._seg_radius(geom)
        # The cross blocks' rows: every test row, or under `restrict` the
        # requested ones, folded into Z through `z_of` (momwire#1337).
        fold_kw = {} if z_of is None else {"into_row_of": z_of}
        test_a = rows_a if z_of is None else rows_a[z_of[rows_a] >= 0]
        test_b = rows_b if z_of is None else rows_b[z_of[rows_b] >= 0]
        for src, rows, cols, block, test_axis in (
            (
                _medium_spec.BELOW,
                test_a,
                rows_b,
                _crossing_fill.cross_complete_block,
                A,
            ),
            (
                _medium_spec.ABOVE,
                test_b,
                rows_a,
                _crossing_fill.cross_complete_block_reversed,
                P,
            ),
        ):
            if not rows.size:
                # No requested row reads this block (momwire#1337): it adds
                # nothing to Z's target, so it is not formed.
                continue
            # Each cross block at its SOURCE wire's radius (momwire#1149
            # U2b), the convention razor's reduced kernel takes everywhere
            # (`_seg_moments_prepare`): the source axis is partitioned by
            # radius and each part filled with its own `a_wire`, so a side
            # carrying several radii is several calls. A partition is a set
            # of WHOLE wires, and `axis_data`'s end table is per wire, so a
            # junction between two radii on one side keeps both wires'
            # by-parts end terms, each at its own radius — exactly what the
            # direct form over the two wires leaves. One radius is one call
            # with the deck's radius, which is the shipped fill bit for bit.
            for r in np.unique(seg_a[seg_of[src]]):
                ctx_r = ctx._replace(a_wire=float(r))
                part = seg_of[src][seg_a[seg_of[src]] == r]
                ax = _crossing_fill.axis_data(
                    ctx_r, part, grade_near_plane=True, **axis_kw
                )
                # Only the (rows, cols) sub-block is read, so only it is
                # formed (`support=`, momwire#1173 design B): the full block
                # was (n, n) and 92 % structural zeros at hub_deck(16). A
                # streamed block folds each finished column (or row) into Z
                # itself and answers None (`into=`, design C phase 2): the
                # same one subtraction per entry, never the whole block.
                t = block(
                    ctx_r,
                    test_axis,
                    ax,
                    corner=False,
                    support=(rows, cols),
                    into=Z,
                    **fold_kw,
                )
                if t is not None:
                    _ix_accumulate(
                        Z, rows if z_of is None else z_of[rows], cols, t, sign=-1
                    )
                del t
                _trim_heap()

        if tents:
            cols = np.array([m for m, _ in tents], dtype=np.int64)
            charges = self._crossing_node_charges(geom, tents, ctx, A, P, omega)
            if restrict is None:
                Z[:, cols] += charges
            else:
                # The requested rows' share, into their target rows: the
                # same one add per entry (momwire#1337).
                R = restrict.basis_rows
                _ix_accumulate(Z, z_of[R], cols, charges[R])
            del charges

    def _crossing_cheb_terms(self, geom, k, Z, z_of):
        """`crossing_cheb` (on by default): the cross blocks and node charges at k
        from the C++ fill's table route (`razor_crossing_cheb`), added into Z
        in place, so this fill's matrix is the nec5-razor2p executable's bit
        for bit. False, and Z untouched, for this route's own cross terms under
        its own levers: off, a restricted fill (`z_of`) on an accelerator
        without the restricted serve, the Gauss path rule
        ("path-rule": the table route tests on NEC-5's), a front the C++ route
        does not build as this fill's or refuses ("front-refused": a bundle,
        say), a jacketed wire ("insulated": the C++ front carries no
        jacket), a fill under the size scope ("small", decided in the C++
        route, `ni_eval::crossing_cheb_in_scope`), or a deck that declines
        the table ("declined"). `_CROSSING_CHEB_ROUTE` counts which.

        A restricted fill (`z_of`, a sector route's rows, momwire#2323) is
        served by the same table: every table call the square fill makes is
        made, and only the points a kept row reads are read, so each kept
        row is the square fill's bit for bit -- unless the fill asked for no
        replay (`_table_replay_kw`, the sector routes' own rows), when only
        the kept rows' points are marked. It counts under its reason
        suffixed "_rows" ("table_rows" where it served)."""
        if not getattr(self, "_crossing_cheb", False):
            return False
        if z_of is not None and not hasattr(_acc, "razor_crossing_cheb_rows_2323"):
            why = "restricted"
        elif not self.nec5_quadrature:
            # The C++ route tests on NEC-5's two-point path rule (its
            # `crossing_path_axis`: one point per wing, at the centroid), the
            # only rule its front builds. Under the Gauss path rule
            # (`nec5_quadrature=False`, the default) its cross blocks would
            # sit beside in-medium blocks tested another way: Zin moved
            # 4.6e-3 on crossing_deck(1), 1.5e-2 on a vertical into a rod.
            why = "path-rule"
        elif not hasattr(_acc, "crossing_cheb_1173"):
            why = "no-kernel"
        elif self.insulation_radius is not None and np.any(
            np.isfinite(self.insulation_radius)
        ):
            # The C++ front is built from `_cxx_kwargs`, which carry no
            # jacket, so its table would fill a jacketed wire's cross terms
            # bare (2 ohm on test_jacket_in_soil_1154's hub4 at m = 4). The
            # executables never meet one: the nec5 dialect refuses IS.
            why = "insulated"
        else:
            why = _acc.razor_crossing_cheb(
                self._cxx_kwargs,
                float(k),
                Z,
                np.ascontiguousarray(geom["seg_p0"], dtype=np.float64),
                np.ascontiguousarray(geom["wing_seg"], dtype=np.int64),
                bool(_near_interface._FACTORED_COLUMNS.get()),
                _CHUNK_ELEMS,
                self._cancel_flag,
                **(
                    {}
                    if z_of is None
                    else {
                        "z_rows": np.ascontiguousarray(z_of, dtype=np.int64),
                        **self._table_replay_kw(),
                    }
                ),
            )
        # "restricted" names the restricted fill itself: no suffix
        rows = z_of is not None and why != "restricted"
        route = (why or "table") + ("_rows" if rows else "")
        _CROSSING_CHEB_ROUTE[route] = _CROSSING_CHEB_ROUTE.get(route, 0) + 1
        return not why

    # Whether a restricted table serve replays the square fill's marks (the
    # default) or marks its kept rows alone: the sector routes set it False
    # for their one fill (`_razor_sector._fill`), see `_table_replay_kw`.
    _table_replay = True

    def _table_replay_kw(self):
        """The restricted serve's `replay` argument: `{}` (replay, the
        exact default) unless a sector route's fill asked for none and the
        accelerator takes it. A sector's rows (or a mirror group's
        representatives') ask the table for the same boxes, in the same
        calls, as the whole deck's by the symmetry itself, so on those rows
        the replay is redundant: kept rows the square fill's bit for bit on
        every deck measured (momwire#2323 follow-up). Rows that are no
        sector keep the replay, which is what makes them exact
        (`test_the_check_reads_the_replays_bits`)."""
        if self._table_replay or not hasattr(_acc, "razor_crossing_cheb_rows_noreplay"):
            return {}
        return {"replay": False}

    def _crossing_anchors_now(self, geom, tents, k, Z, restrict, rows_a, rows_b):
        """The opt-in `crossing_anchors` (`_razor_crossing_core.h`): when it
        is on and this fill is a point of the sweep plan the seam handed the
        solver (`_crossing_anchor_plan`, a stepping FR's wavelengths and its
        anchor cache), add the cross blocks' and node charges' interpolant
        at k to Z and return True. The anchors are this route's own cross
        terms at the plan's anchor wavenumbers, filled once per geometry;
        the interpolation is the C++ fill's (`crossing_anchor_apply`), so
        both routes write the same bits. False, and Z untouched, for the
        exact cross terms: off, a restricted fill, no plan, a plan that
        declines, or a k outside it."""
        if not getattr(self, "_crossing_anchors", False):
            return False
        sweep = getattr(self, "_crossing_anchor_plan", None)
        if (
            restrict is not None
            or sweep is None
            or not hasattr(_acc, "crossing_anchors_1117")
        ):
            _crossing_anchor_trace("declined", sweep)
            return False
        plan = sweep.get("plan")
        if plan is None:
            # The error rule's view of the deck (`anchors::Size`), as the
            # C++ seam forms it (`RazorSeamEngine::seam_done`): the span from
            # this geometry, the lower medium, and c.
            eps_r, sigma = self._crossing_anchor_ground()
            span = _acc.crossing_anchor_span(
                geom["seg_p0"],
                geom["seg_t"],
                geom["seg_h"],
                0.0 if self.ground_z is None else float(self.ground_z),
            )
            plan = sweep["plan"] = _acc.crossing_anchor_plan(
                list(sweep["wavelengths"]), span, eps_r, sigma, float(self.c)
            )
        if not plan["ok"]:
            _crossing_anchor_trace("declined", sweep)
            return False
        if float(k) not in plan["k"]:
            _crossing_anchor_trace("outside-plan", sweep)
            return False
        n = geom["n_basis_total"]
        cols = [int(m) for m, _ in tents]
        key = (
            _geometry_key(geom),
            tuple(int(r) for r in rows_a),
            tuple(int(r) for r in rows_b),
            tuple(cols),
            repr(self.ground_eps),
            float(self.ground_z),
            float(self.c),
        )
        cache = sweep.setdefault("anchors", {})
        built = cache.get(key)
        if built is None:
            if cache:
                # One sweep, one geometry: another one takes the exact terms.
                _crossing_anchor_trace("other-geometry", sweep)
                return False
            idx = _acc.crossing_anchor_entries(
                int(n),
                [int(r) for r in rows_a],
                [int(r) for r in rows_b],
                cols,
            )
            if not _acc.crossing_anchor_fits(len(plan["anchor_k"]), idx.size, int(n)):
                # Too large to hold (the C++ fill's budget): the plan
                # declines for the rest of the sweep.
                sweep["plan"] = dict(plan, ok=False, why="memory")
                _crossing_anchor_trace("declined", sweep)
                return False
            raw = np.empty((len(plan["anchor_k"]), idx.size), dtype=complex)
            for j, kj in enumerate(plan["anchor_k"]):
                scratch = np.zeros((n, n), dtype=complex, order="F")
                self._crossing_cross_terms(
                    geom, tents, kj, self.c * kj, scratch, None, None, rows_a, rows_b
                )
                raw[j] = scratch.ravel(order="F")[idx]
                del scratch
                sweep["built"] = sweep.get("built", 0) + 1
            built = cache[key] = (idx, raw)
        idx, raw = built
        how = _acc.crossing_anchor_apply(
            Z, idx, raw, list(sweep["wavelengths"]), float(k), *plan["size"]
        )
        name = "copied" if how == 0 else "interpolated"
        sweep[name] = sweep.get(name, 0) + 1
        _crossing_anchor_trace(name, sweep)
        return True

    def _crossing_anchor_ground(self):
        """The lower medium's (eps_r, sigma) as the C++ front holds them
        (`ground_eps_r_`, `ground_sigma_`), for `crossing_anchors`' error
        rule; (0, 0) when the solver has none."""
        eps = self.ground_eps
        if isinstance(eps, (tuple, list)) and len(eps) == 2:
            return float(eps[0]), float(eps[1])
        return 0.0, 0.0

    def _crossing_node_charges(self, geom, tents, ctx, A, P, omega):
        """The node charge the same-medium REMAINDERS carry, taken back out
        (momwire#1149 U2). Returns the ``(n_basis, len(tents))`` addition to
        the crossing tents' columns.

        The assembly splits a crossing tent into two HALF tents, one per
        medium, and a half tent is not charge-conserving: its current is
        σ at the node and stops there, so it implies a point charge at the
        node, of proxy ``Q = −σ`` where the live wing rises into the knot
        and ``+σ`` where it falls away from it — minus the wing's integrated
        doublet ``q·h`` — in the same current-derivative units T2 carries
        its line charges in. The two halves' proxies are equal and opposite
        (``Qa = −Qb``), so the node charge of the WHOLE tent is zero, and
        every term of the assembly may either carry both or drop both.

        All but one drop it. The direct and image terms of each family spell
        a half tent's charge as its wing's doublet alone; the trunk's cross
        blocks do too, on a path axis (``Fd = 0`` empties SQ, and the corner
        is off). The exception is the family's Sommerfeld remainder: Q is
        the field of the half tent's CURRENT, integrated through the fields
        of unit current moments (`Remainder.field_windows`), and such a field
        includes every charge the current implies — the node's with the
        rest. So the remainder alone carries ``Q·(Φ_exact − Φ_dir+img)`` for
        the node charge, where every other term carries nothing, and the two
        families' pieces do not cancel because they are two different
        remainders. That is the defect momwire#1149 localised: it needs an
        end in the plane, is flat in mesh (a unit charge whatever the
        segment), vanishes at ε̃ = 1 (no remainder), grows with contrast, and
        radiates nothing (a near-field potential).

        This removes it. Over each row's T2 endpoints ``e`` (razor's
        signs, the path axes `A` and `P` the cross blocks already read):

            above rows:  −Qa·[fam_a(e) − c1·V(e; z′ = 0)]
            below rows:  −Qb·[fam_b(e) − c1·V(z = 0; e)]

        ``fam`` is the family's direct+image potential of a unit node proxy
        (``(1 − C₂)·g_k(R)/jωε₀`` above, ``(1 − A_m)·g_km(R)/jωε_m`` below,
        the image of an in-plane node being the node, R carrying the wire
        radius as the reduced kernel does) and ``c1·V`` the same charge's
        EXACT potential, the transmitted V the cross blocks' BT terms read,
        which is continuous across the plane — so ``fam − c1·V`` is minus the
        remainder's own node-charge potential. Read the other way it is the
        complete convention BSplineSolver fills in (its self completions give
        each family's direct+image the node charge, its SQ and corner give it
        to the cross blocks): the two conventions differ by terms that cancel
        exactly between a family and its cross block, and this is their sum.

        **The radius** (momwire#1149 U2b). What the term removes, the
        remainder's own node-charge potential, carries no wire radius: the
        remainders are radius-free (`Remainder.field_windows` reads none).
        ``fam`` and ``c1·V`` each diverge as 1/R at the node, with the same
        coefficient (``1 − C₂ = (1 − A_m)/ε̃ = 2/(ε̃ + 1)``), so their
        difference is finite there and the radius in R only regularises
        the evaluation of each at the one endpoint that sits AT the node.
        It is therefore not a choice to fit, and the one this uses is the
        source rule every other razor term follows: each half tent's charge
        at its OWN wire's radius — the above rows see the above half's
        charge at the above wing's radius, the below rows the below half's
        at the below wing's. Measured on the two-radius rod at x4
        (`scratch/razor-buried-u2b/`, probe 2c): every node radius at the
        other side's value moves Z by at most 1.1e-3 ohm, every radius /10
        or /100 by at most 1.4e-3 ohm (the /10 -> /100 step by 1.3e-4, i.e.
        the a -> 0 limit is reached at O(a)). On a one-radius deck it is
        the deck's radius, as before.

        At ε̃ = 1, ``c1·V ≡ g/jωε₀`` and C₂ = A_m = 0, so the term is
        identically zero and the collapse to free space is untouched.
        Measured on `crossing_deck(1)`'s two-port (`scratch/razor-buried-u2/`):
        non-reciprocity 3.2e-2 flat → 6.5e-4, 1.6e-4, 4.0e-5 at soil A.
        """
        eps_t, eps_m, k_p, k_m, c2, a_m = ctx.medium
        c1 = _sommerfeld_below._c1_moment(omega, self.mu)
        gz = float(ctx.ground_z)
        n = geom["n_basis_total"]
        cols = np.array([m for m, _ in tents], dtype=np.int64)
        jb = np.array([j for _, j in tents], dtype=np.int64)
        ja = 1 - jb
        wr, wg = geom["wing_rise"], geom["wing_sigma"]
        # Each half tent's charge at its OWN wire's radius (momwire#1149
        # U2b): the source rule, per crossing tent. The above rows see the
        # above half's charge (its live wing is on an above wire), the below
        # rows the below half's. See the docstring for why this is a
        # regulariser of a radius-free quantity rather than a fitted choice.
        seg_a = self._seg_radius(geom)
        a_half = {
            True: seg_a[geom["wing_seg"][cols, ja]],
            False: seg_a[geom["wing_seg"][cols, jb]],
        }
        # The above half's node proxy, minus its live wing's integrated
        # doublet: -sigma where the wing rises into the knot, +sigma where
        # it falls away from it. The below half's is its negative.
        q_a = -wg[cols, ja] * np.where(wr[cols, ja], 1.0, -1.0)
        q_b = -wg[cols, jb] * np.where(wr[cols, jb], 1.0, -1.0)
        if not np.allclose(q_a, -q_b):
            raise RuntimeError(
                "crossing tent whose half tents' node charges do not cancel "
                f"(momwire#1149 U2): {q_a} vs {q_b}"
            )
        nodes = self._knot_points(geom)[cols]
        out = np.zeros((n, cols.size), dtype=np.complex128)
        memo = _near_interface.TripleMemo()
        for ax, above in ((A, True), (P, False)):
            ends = ax["ends"]
            if not ends:
                continue
            pts = np.array([np.asarray(e[0], dtype=float) for e in ends])
            sgn = np.array([float(e[1]) for e in ends])
            row = np.array([int(np.flatnonzero(e[2])[0]) for e in ends])
            self._checkpoint()
            d = pts[:, None, :] - nodes[None, :, :]  # (E, T, 3)
            rho = np.hypot(d[..., 0], d[..., 1])
            self._checkpoint()  # (E, T) blocks, ~0.2 s at x32: between them
            a = a_half[above]
            R = np.sqrt(np.einsum("etk,etk->et", d, d) + (a * a)[None, :])
            side = "above" if above else "below"
            zt = _crossing_fill._on_plane_side(pts[:, 2] - gz, side, "T2 endpoint")
            zt = np.broadcast_to(zt[:, None], rho.shape)
            zn = np.zeros_like(rho)
            if above:
                fam = (1.0 - c2) * np.exp(-1j * k_p * R) / (4.0 * np.pi * R)
                fam = fam / (1j * omega * self.eps)
                z_slot, zp_slot, q = zt, zn, q_a
            else:
                fam = (1.0 - a_m) * np.exp(-1j * k_m * R) / (4.0 * np.pi * R)
                fam = fam / (1j * omega * eps_m)
                z_slot, zp_slot, q = zn, zt, q_b
            V = np.empty(rho.shape, dtype=np.complex128)
            for r in np.unique(a):
                # One table call per radius (the tables fold ONE radius into
                # rho); a one-radius deck is one call, as before.
                t = np.flatnonzero(a == r)
                V[:, t] = _crossing_fill._tables(
                    ctx._replace(a_wire=float(r)),
                    eps_t,
                    k_p,
                    rho[:, t],
                    z_slot[:, t],
                    zp_slot[:, t],
                    _crossing_fill._CROSS_RTOL,
                    memo=memo,
                )["V"]
            np.add.at(out, row, -sgn[:, None] * q[None, :] * (fam - c1 * V))
        return out

    def _assemble_Z_source_block(
        self,
        geom,
        prepared,
        sources,
        k,
        omega,
        *,
        ground=None,
        eps=None,
        out=None,
        restrict=None,
    ):
        """One source set's contribution to the razor-blade matrix.

        `sources` supplies the three source-side pieces — the two moment
        chunk lists and the `(3, n_basis)` tangent tables — and is either
        `prepared` itself (the real sources) or `prepared["image"]` (the
        mirrored ones). Everything else is shared: the observers, the
        testing paths and their weights, the wing stencils, the charge
        doublets. That split IS the PEC image: same rows, same test
        functions, moved sources.

        Both terms are built from the same two segment moments. A wing on
        segment s of length h contributes to the vector potential

            A_n += σ · (M1[s] / h)              when the knot is at arc h
            A_n += σ · (M0[s] − M1[s] / h)      when it is at arc 0

        carried by σ times that segment's tangent, so the outer path
        point's tangent contracts with each wing separately. The charge
        doublet is the constant dσΛ/dτ on each wing — which works out to
        +1/h_A on side A and −1/h_B on side B whichever way round the two
        wires are spelled, i.e. the unit charge that leaves A and lands on
        B — differenced between the path's two bounding centroids.

        A GROUNDED tent (momwire#398 unit 3) is that with side A carried by
        the image instead of by a wire: σ_A = 0 empties its half of both
        terms, and the fold's second pass supplies the mirrored wing with
        the opposite charge, so the through-basis's two doublet halves are
        −1/h on the real segment and +1/h on its image. The unit of current
        that flows into the plane leaves no net charge at the contact point
        — the image takes exactly the charge the real wing deposits, which
        is the same statement as Φ = 0 on the conductor.

        `ground` is the caller's `PotentialGround` when this block is the
        IMAGE one, and `None` for the real sources. Over PEC nothing here
        reads it. Over the reflection-coefficient ground (momwire#398 unit
        4) it supplies the two `(w_A, w_Φ)` window producers this block's
        two terms consume, and the branch is on the OBJECT — `eps_tilde is
        None` is `PotentialGround`'s own tell for "PEC" — not on the
        solver's `ground_eps` string. Their physics, per term:

        * **T1 takes w_A.** The Fresnel field dyad is not a scalar on the
          image current: it scales the in-plane components by ρ_v and the
          out-of-plane horizontal one by −ρ_h, and `a_term_weights` has
          already resolved that into a single number per (observer, source
          segment) pair by contracting it with BOTH tangents. So w_A is
          exactly what the PEC fill spells as `t_out · M·t_n` — the same
          slot, generalised — and the PEC limit ρ_v → 1, ρ_h → −1 returns
          it to that number identically. Razor's `(3, n_basis)` tangent
          table cannot carry it (a table of that shape has no room for the
          pair's specular angle), which is why the weights arrive as
          windows over the path points instead, and why the wing's σ — the
          only part of that table that is not a tangent — is applied here,
          after the gather. w_A is linear in the source tangent, so σ
          multiplying it is the same physics as σ multiplying the tangent.
        * **T2 takes w_Φ,** applied to the image kernel at each centroid
          BEFORE the two centroids are differenced, because each end of a
          testing path has its own specular geometry. The PEC path leaves
          this term unweighted (w_Φ ≡ 1) and this is the term with no
          field-trunk analogue at all: `ground_phi_mode` is a modelling
          choice about the image CHARGE, which only a formulation that
          separates the charge term can express. This one separates it
          explicitly, so the choice applies to T2's image-side doublets
          directly.

        Neither term multiplies `ground.image_coefficient`: on this trunk
        the coefficient enters THROUGH the weights (`PotentialGround`'s
        class docstring is explicit that applying it again is the obvious
        bug), and for a folding ground it is 1 in any case. Over the
        composing ground it is C₂ and the same sentence holds — the
        constant `(w_A, w_Φ)` pair `weight_windows` returns for
        `mode == "compose"` IS C₂ times the PEC mirror table, so the two
        terms above assemble the scaled exact image with no branch of their
        own. The seam's single global minus stays exactly where it was.

        **The composing ground's third term** (momwire#398 unit 5) is the
        one thing here that is not a weighting of the fold. Q is the smooth
        Sommerfeld remainder FIELD, tested by this formulation's own rule:
        the testing-path integral of the field of each source segment's
        tent moments, projected on the path's tangent. It rides T1's
        observer windows — same chunks, same path weights — and reaches
        them through `Remainder.field_windows`, the operation unit 5 split
        out of the Galerkin block `Remainder.evaluate` returns (razor's
        rows are not Galerkin projections, so the block was unusable at any
        shape). Three properties of Q are worth naming, because each is a
        way to get it wrong:

        * **no prefactor.** F is already an E-field (theory manual eq 123's
          unit current moment), so Q takes neither jωμ nor 1/jωε; it is
          added to the assembled block, not to T1 or T2;
        * **real sources.** Q integrates over the REAL segments — the plane
          is inside F, through the interpolation grid — even though it is
          summed into the IMAGE block, which is simply where the
          composition happens;
        * **before the minus.** `C₂·img + Q` is associated here so the
          caller's `Z -=` lands both terms; distributing it would be a
          different float64 answer, which is the whole content of the
          `"compose"` mode contract.

        **`out`** (momwire#1173): when given, the finished block is
        SUBTRACTED from `out` one row window at a time (`out[lo:hi] -=
        rows`) and `out` is returned, so the image block never exists at
        full size beside the matrix it folds into. Elementwise, so it is
        the same float64 matrix as `out -= block` on the returned block;
        the composition above is complete within each window before its
        rows leave.

        The body is `_source_block_rows`, which yields the finished rows a
        window at a time; this is its whole-block and `out=` spelling.

        Under `restrict` (momwire#1337 phase 2) the whole block is
        `_schedule.new_target`'s -- square and zeroed, or row-compact -- and
        only R's rows are written; `out` is such a target too.
        """
        if out is not None:
            return _schedule.fold_rows(
                out,
                self._source_block_rows(
                    geom,
                    prepared,
                    sources,
                    k,
                    omega,
                    ground=ground,
                    eps=eps,
                    restrict=restrict,
                ),
            )
        n = prepared["n_basis"]
        if restrict is None:
            T1 = np.empty((n, n), np.complex128, order="F")
        else:
            # Zeroed: the square target's unrequested rows are never written.
            T1, _row_kw = _schedule.new_target(n, restrict)
        for _window in self._source_block_rows(
            geom,
            prepared,
            sources,
            k,
            omega,
            ground=ground,
            eps=eps,
            into=T1,
            restrict=restrict,
        ):
            pass  # each window's rows are written into T1 in place
        return T1

    def _source_block_rows(
        self,
        geom,
        prepared,
        sources,
        k,
        omega,
        *,
        ground=None,
        eps=None,
        into=None,
        restrict=None,
    ):
        """Yield `(lo, hi, rows)`: rows [lo, hi) of one source set's finished
        block (`_assemble_Z_source_block`, whose docstring is this body's),
        one `t1_row_chunks` window at a time, in ascending windows.

        `into` is an (n_basis, n_basis) array whose row windows the rows are
        written in (and yielded as views of); without it each window is a
        fresh array, so only one window of the block exists at a time.
        Every operation below is elementwise on the row axis (momwire#1173),
        so a window's rows are the whole block's rows bit for bit, whatever
        the layout of the array they are written in.

        Under `restrict` (momwire#1337 phase 2) the windows are the
        restricted prepare's -- basis rows of R, cut at the dense windows'
        boundaries -- and each lands at `restrict.target(lo, hi)`, which is
        what `lo, hi` are on the way out: the destination's rows. The
        prepared windows must have been cut by this restriction's R
        (:class:`_PreparedRows`); a replay under any other is refused here,
        before a row is written."""
        _refuse_other_restriction(sources["t1_row_chunks"].key, restrict)
        s_a, s_b = prepared["s_a"], prepared["s_b"]
        h_a, h_b = prepared["h_a"], prepared["h_b"]
        q_a, q_b = prepared["q_a"], prepared["q_b"]
        n_basis = prepared["n_basis"]

        w_A_fn = w_Phi_fn = rem_fn = w_Phi_knot_fn = None
        if ground is not None and ground.eps_tilde is not None:
            # Two observer sets, one source set. T2's observers ARE the
            # source set, which is what the producer's square default
            # means, so it is spelled by omitting them.
            src = (sources["src_c"], sources["src_t"])
            w_A_fn = ground.weight_windows(
                observers=(sources["obs_pts"], sources["obs_tans"]), sources=src
            )
            w_Phi_fn = ground.weight_windows(sources=src)
            if prepared["t2_chop"] is not None:
                # The chopped rows' knot observers have their own specular
                # geometry -- a knot is not a centroid -- so they get their
                # own window over the same source set. Only the Phi half is
                # read; the tangents carried in are the surviving wing's and
                # do not enter it.
                w_Phi_knot_fn = ground.weight_windows(
                    observers=(
                        prepared["t2_chop"]["pts"],
                        prepared["t2_chop"]["tans"],
                    ),
                    sources=src,
                )
            remainder = ground.remainder()
            if remainder is not None:
                # The composing ground's second term, over the SAME observer
                # windows T1 already walks and the REAL source segments.
                # `n_moment=2` is the tent: ∫Λ and ∫τΛ, from which the same
                # two combinations the reduced-kernel moments take (M1/h on
                # a rising wing, M0 − M1/h on a falling one) fall out below.
                # momwire#510: the order is keyed to grazing height rather
                # than taken flat from the kwarg. A deck with nothing near the
                # plane gets `self.n_qp_sommerfeld` exactly and is unchanged.
                # Below the plane too (momwire#1672): a buried wire within a
                # segment's length of the surface sees its own mirror there,
                # the same spike, and the flat order missed it by tens of
                # ohms on shallow radials.
                # Below the plane the order is per source segment
                # (momwire#1688): the spike is the pair's own, and one hub
                # segment of a shallow screen asking for 103 no longer
                # charges every segment of the fill 103 nodes.
                # Above the plane the order is PER PAIR (momwire#2298): every
                # pair at the base order, and the pairs the remainder's
                # per-pair rule lists (the one bs2 lists its Galerkin pairs
                # by, `_remainder_graded.point_pairs`) on their own rule --
                # graded panels for a narrow spike. The deck-wide order it
                # replaced was keyed to the worst pair at c = 1, ~3x short for
                # the near-singular ones (R1 ~ 2h), and charged every pair.
                below = isinstance(remainder, _potential_ground.RemainderBelow)
                rem_fn = remainder.field_windows(
                    (sources["obs_pts"], sources["obs_tans"]),
                    (sources["src_l"], sources["src_r"], sources["src_t"]),
                    n_moment=2,
                    n_qp=(
                        _remainder_qp_per_source(
                            sources["obs_pts"],
                            sources["src_l"],
                            sources["src_r"],
                            self.ground_z,
                            self.n_qp_sommerfeld,
                        )
                        if below
                        else self.n_qp_sommerfeld
                    ),
                    **(
                        {}
                        if below
                        else {
                            "raise_pairs": True,
                            # each path point is its wing segment's centroid
                            "observer_segments": _path_segments(
                                prepared["s_a"],
                                prepared["s_b"],
                                sources["obs_pts"].shape[0],
                            ),
                        }
                    ),
                )

        w_step = _schedule.elem_rows(_WEIGHTED_CHUNK_ELEMS, prepared["n_seg"])
        # One slot: the current window's (lo, hi, centroids, their M0 rows)
        # when its T1 and T2 share the centroid evaluation.
        shared = [None] if sources.get("t1_on_centroids") else None
        # momwire#1971: this block's reuse, when the fill has one -- block 0
        # the real sources, 1 the image -- and the composing ground's
        # remainder classes evaluated through this block's own producer.
        reuse = self._reuse_now if shared is not None else None
        block = None
        if reuse is not None:
            if sources is prepared:
                block = 0
            elif sources is prepared.get("image"):
                block = 1
            else:
                reuse = None
        q_reuse = reuse is not None and block == 1 and reuse.q and rem_fn is not None
        if q_reuse and not reuse.q_ready:
            for g, (o_idx, s_idx) in enumerate(reuse.plan.q_groups()):
                reuse.plan.store_q(
                    reuse.values,
                    g,
                    rem_fn.pair_moments(reuse.cent[o_idx], reuse.seg_t[o_idx], s_idx),
                )
            reuse.q_ready = True

        def _m0c_rows(c0, c1, M0c=None):
            # Rows [c0, c1) of the (weighted) centroid moments M0c
            # (momwire#1173): the moment rows from `_seg_moments_rows` (or
            # `M0c`, those rows already in hand), then w_Phi on the same rows.
            # Both are elementwise on the centroid axis, so any window gives
            # the whole plane's rows bit for bit, and the (n_cent, n_seg)
            # plane never exists.
            if M0c is None:
                M0c = self._seg_moments_rows(sources["t2_chunks"], k, c0, c1)
            elif w_Phi_fn is not None:
                M0c = M0c.copy()
            if w_Phi_fn is not None:
                for a, b in _schedule.chunks([(c0, c1)], w_step, self._checkpoint):
                    _w_A_unused, w_Phi = w_Phi_fn(a, b)
                    M0c[a - c0 : b - c0] *= w_Phi
            return M0c

        # momwire#1173: T2 is never formed whole. `_t2_rows` below builds it
        # one T1 row window at a time, from the centroid rows that window
        # reads, by elementwise operations on the row axis, so the window
        # changes no entry's float64 value and neither M0c nor the
        # (n_basis, n_seg) difference and its two (n_basis, n_basis) gathers
        # ever exist at full size.
        grounded = prepared["grounded"]
        # Grounded rows, applied per row window in `_t2_rows` below:
        # A grounded row's testing path starts AT the plane, where the
        # folded scalar potential is identically zero: a point in the
        # plane is equidistant from every source and its image, so the
        # two blocks' contributions there are the same number and the
        # fold's minus cancels them. Dropping the term in each block is
        # therefore exact rather than approximate — and it is what makes
        # the plane this formulation's potential reference, the discrete
        # form of Φ = 0 on a perfect conductor.
        #
        # **Over a FINITE ground the drop is NOT exact, and it stays.**
        # This block's plane term has been scaled by w_Φ above and the
        # real block's has not, so the pair of drops discards
        # (1 − w_Φ)·M0(plane) rather than zero. The study's §4.3 read
        # that as the defect behind razor's contact refusal and §5.5
        # named the experiment; momwire#624 ran it, and the term does
        # not survive its own instrument:
        #
        #   * on the STUBBED LADDER — momwire against momwire, no binary,
        #     a self-consistent contact node must give an h-independent
        #     answer — coefficient 0 is flattest on every row by an order
        #     of magnitude, on both soils and BOTH ground models. At 0.4
        #     the ladder slides 42.18+25.82j → 33.58+16.50j as the stub
        #     shrinks, converging back onto the coefficient-0 answer: the
        #     term's contribution evaporates with the contacting element,
        #     so no SCALE makes it self-consistent;
        #   * against the binary it is worse at full strength (poor soil
        #     3.384 → 3.906 Ω at N = 61). One coefficient ≈ 0.4 is the
        #     argmin at a fixed mesh on every lossy ground, but that is a
        #     fit at one mesh, not a derivation, and the ladder above is
        #     the instrument that needs no reference.
        #
        # So the reference the plane gives this row is kept as it stands.
        # What the ladder DOES leave is a residual with a target: the
        # finite-ground ladders spread 0.21-0.55 Ω where PEC holds 0.002,
        # so the contact node is internally inconsistent over a finite
        # ground by about half an ohm. `test_razor_contact_finite_ground`
        # pins that, and it is the thing to attack next — not this term.
        chop = prepared["t2_chop"]
        if chop is not None:
            # momwire#813 unit 2: a chopped row's path ends at the KNOT, so
            # one of the two potentials differenced above is Phi(node) rather
            # than Phi(centroid). Same moments, same source column, one
            # different observer -- and the difference keeps its orientation,
            # `after - before`, because that is what carries T2's sign.
            M0k, _ = self._seg_moments_from_prepared(
                sources["t2_chop_chunks"], k, chop["n_obs"], need_m1=False
            )
            if w_Phi_knot_fn is not None:
                _w_A_unused, w_Phi_k = w_Phi_knot_fn(0, chop["n_obs"])
                M0k = M0k * w_Phi_k
            rows, keep_a = chop["rows"], chop["keep_a"]
            # "A": centroid(A) -> knot, the knot is AFTER.
            # "B": knot -> centroid(B), the knot is BEFORE.

        def _m0w(lo, hi):
            # Exactly the centroids rows [lo, hi) read (every grounded and
            # chopped row in it reads its own s_a / s_b too), evaluated one
            # contiguous run at a time, so a junction row reaching a far
            # segment costs that segment's row and not the span between.
            # Returns them sorted, with their M0c rows. A single run (any
            # window of a plain wire) is returned as built: concatenating it
            # would only copy it.
            sa, sb = s_a[lo:hi], s_b[lo:hi]
            need = np.unique(np.concatenate([sa, sb]))
            cuts = np.flatnonzero(np.diff(need) > 1) + 1
            held = shared[0] if shared is not None and shared[0][0] == lo else None
            if held is not None and held[1] == hi:
                # This window's T1 already evaluated exactly these centroids'
                # rows (`shared`): the same observers, the same token.
                M0U = held[3]
                parts = [
                    _m0c_rows(int(r[0]), int(r[-1]) + 1, M0U[p0 : p0 + r.size])
                    for r, p0 in zip(
                        np.split(need, cuts), np.concatenate(([0], cuts)).tolist()
                    )
                ]
            else:
                parts = [
                    _m0c_rows(int(r[0]), int(r[-1]) + 1) for r in np.split(need, cuts)
                ]
            return need, parts[0] if len(parts) == 1 else np.concatenate(parts)

        def _t2_rows(lo, hi):
            # Rows [lo, hi) of T2 (momwire#1173). Every operation is
            # elementwise on the row axis, so restricting it to a window
            # changes no entry's arithmetic. The numpy spelling, and the
            # reference `_t2_tables` + `razor_t2_rows` reproduce.
            need, M0w = _m0w(lo, hi)

            def at(seg):
                return M0w[np.searchsorted(need, seg)]

            dM0 = at(s_b[lo:hi]) - at(s_a[lo:hi])  # (row, source segment)
            if grounded.size:
                g = grounded[(grounded >= lo) & (grounded < hi)]
                dM0[g - lo] = at(s_b[g])
            if chop is not None:
                sel = (rows >= lo) & (rows < hi)
                if sel.any():
                    r = rows[sel]
                    dM0[r - lo] = np.where(
                        keep_a[sel][:, None],
                        M0k[sel] - at(s_a[r]),
                        at(s_b[r]) - M0k[sel],
                    )
            return dM0[:, s_a] * q_a[None, :] + dM0[:, s_b] * q_b[None, :]

        def _t2_tables(lo, hi):
            # `_t2_rows`'s dM0 as row references, for `razor_t2_rows`
            # (momwire#1290): row r of the window is tab[plus[r]] -
            # tab[minus[r]] over the stacked table [M0w; M0k], and minus < 0
            # is a row with nothing subtracted. The same three cases as the
            # numpy spelling above, in its order -- a grounded row drops the
            # A centroid, then a chopped row (which may also be grounded)
            # sets both of its ends.
            need, M0w = _m0w(lo, hi)
            n_w = need.size
            plus = np.searchsorted(need, s_b[lo:hi])
            minus = np.searchsorted(need, s_a[lo:hi])
            if grounded.size:
                g = grounded[(grounded >= lo) & (grounded < hi)]
                minus[g - lo] = -1
            if chop is not None:
                sel = np.flatnonzero((rows >= lo) & (rows < hi))
                if sel.size:
                    r = rows[sel]
                    ka = keep_a[sel]
                    # "A": knot (M0k) - centroid(A); "B": centroid(B) - knot.
                    plus[r - lo] = np.where(
                        ka, n_w + sel, np.searchsorted(need, s_b[r])
                    )
                    minus[r - lo] = np.where(
                        ka, np.searchsorted(need, s_a[r]), n_w + sel
                    )
            return M0w, plus, minus

        tans, wts = prepared["tans"], prepared["wts"]
        n_path = prepared["n_path"]
        td_a, td_b = sources["td_a"], sources["td_b"]
        fall_a, fall_b = prepared["fall_a"], prepared["fall_b"]
        # The kernel wants per-basis flags rather than the index arrays numpy
        # fancy-indexes with; the branch then hoists out of its observer loop.
        fall_mask_a = np.zeros(n_basis, dtype=bool)
        fall_mask_b = np.zeros(n_basis, dtype=bool)
        if fall_a.size:
            fall_mask_a[fall_a] = True
        if fall_b.size:
            fall_mask_b[fall_b] = True
        # The wings' current directions, needed on their own only by the
        # weighted branch: the unweighted one has them fused into `td_a` /
        # `td_b`, which the weight window replaces wholesale.
        sig_a, sig_b = geom["wing_sigma"][:, 0], geom["wing_sigma"][:, 1]
        # momwire#744, routed by #806: the window the fused weighted assembler
        # will apply, asked ONCE per block rather than per chunk -- it is a
        # property of the ground, not of the row window. None keeps the numpy
        # closure. Every parameter the kernel needs travels inside the rule,
        # so nothing below reads the ground's attributes.
        w_rule = (
            _weighted_window_rule(ground)
            if (w_A_fn is not None and _use_razor_weighted_accel())
            else None
        )

        # `eps` is the medium's (momwire#812's lower medium hands ε_m); the
        # default is the free-space ε₀ every other call passes implicitly.
        eps_here = self.eps if eps is None else eps
        # The two prefactors, spelled exactly as the whole-matrix expression
        # `1j * omega * self.mu * T1 - T2 / (1j * omega * eps_here)` evaluated
        # them (left to right), so each row window's combination is the same
        # float64 number that expression produced (momwire#1173).
        c_A = 1j * omega * self.mu
        c_Phi = 1j * omega * eps_here
        # momwire#1290's kernel serves when c_A is purely imaginary (it is
        # 1j*omega*mu): `c_A * t1` then rounds the same two products whatever
        # the operand order or the loop numpy picks. It FUSES the division
        # too when c_Phi is purely imaginary as well -- free space and every
        # block over a real eps -- and otherwise hands back T2 alone.
        t2_accel = _use_razor_t2_accel() and complex(c_A).real == 0.0
        t2_fuse = t2_accel and complex(c_Phi).real == 0.0 and c_Phi != 0
        M0k_tab = (
            np.asarray(M0k, dtype=np.complex128)
            if chop is not None
            else np.empty((0, prepared["n_seg"]), dtype=np.complex128)
        )
        # momwire#2144: a reused block's rows straight from the class values,
        # where the three-kernel route below would run its C++ kernels on them
        # (the T1 assemblers on centroid rows, the fused T2): unweighted, or
        # the composing ground's constant-mirror window, whose w_Phi is the
        # same C2 (`PotentialGround.weight_windows`). `verify` keeps the
        # three kernels, which it checks.
        rows_direct = (
            reuse is not None
            and reuse.mode == 1
            and _HAVE_REUSE_ROWS
            and _HAVE_RAZOR_T1_ROWS_ACCEL
            and t2_fuse
            and chop is None
            and n_path == 2
            and (
                (w_A_fn is None and _use_razor_assemble_accel())
                or (
                    w_rule is not None
                    and w_rule.kind == _potential_ground.WINDOW_RULE_CONSTANT_MIRROR
                )
            )
        )
        if rows_direct:
            wts_flat = wts.reshape(-1)
            if w_A_fn is None:
                rows_tabs = {"tans": tans.reshape(-1, 3), "td_a": td_a, "td_b": td_b}
            else:
                rows_tabs = {
                    "obs_tans": sources["obs_tans"],
                    "src_t": sources["src_t"],
                    "sig_a": sig_a,
                    "sig_b": sig_b,
                    "c2": complex(w_rule.coefficient),
                }
        # Each window's T1 rows (`t1`, the window's own C-order array) are
        # combined with T2 into `rows_T1`, which holds the finished block's
        # rows. Without `into`, only one window of the block exists at a
        # time, and the consumer takes its finished rows before the next
        # window is built.
        # `_assemble_Z_source_block`'s whole block is Fortran order
        # (momwire#1173): it is the matrix the solve factors, and
        # `_bspline._lu_solve(overwrite_a=True)` factors in place only on a
        # column-major array; a C-order Z is silently copied first. A row
        # window of a column-major matrix is still one contiguous run per
        # column, and every write below is elementwise, so the layout
        # changes no value.
        for lo, hi, n_obs_chunk, static in _schedule.replay(
            sources["t1_row_chunks"], self._checkpoint
        ):
            # The destination's rows: these basis rows themselves, or under
            # `restrict` their image in its target (momwire#1337).
            d0, d1 = (lo, hi) if restrict is None else restrict.target(lo, hi)
            rows_T1 = _schedule.row_window(into, d0, d1, n_basis)
            if rows_direct:
                # momwire#2144: the window's finished rows straight from the
                # class values (`reuse::assemble_rows`): the gather, T1 and the
                # fused T2 below give these entries bit for bit, through two
                # (n_need, n_seg) moment planes and a T1 this never forms.
                reuse.plan.assemble_rows(
                    reuse.values,
                    block,
                    lo,
                    hi,
                    rows_T1,
                    s_a,
                    s_b,
                    h_a,
                    h_b,
                    q_a,
                    q_b,
                    fall_mask_a,
                    fall_mask_b,
                    wts_flat,
                    grounded,
                    c_A.imag,
                    c_Phi.imag,
                    **rows_tabs,
                )
                _REUSE_ROWS_COUNT[0] += 1
                t1 = None
            else:
                if shared is not None:
                    # Under NEC-5's path rule the window's T1 observers are the
                    # centroids of its wings (`_testing_paths`), each one twice
                    # (once per basis it ends), and T2 reads the same centroids:
                    # each is evaluated once, by the centroid token, and T1 reads
                    # its observers' rows through `obs_row` (the assemblers) or a
                    # gather (numpy). A moment row is a function of its observer
                    # alone (`_FusedMoments.rows`), and these are the same floats
                    # `cent` gives both prepares.
                    need = np.unique(np.concatenate([s_a[lo:hi], s_b[lo:hi]]))
                    if reuse is not None:
                        # momwire#1971: the window's rows from the class values.
                        M0, M1 = reuse.plan.gather(reuse.values, block, need)
                        if reuse.mode == 2:
                            R0, R1 = (
                                sources["t2_chunks"]
                                .take(need)
                                .evaluate(self, k, need_m1=True, n_obs=need.size)
                            )
                            _reuse_check(R0, R1, M0, M1, reuse.seg_h, "moment")
                            del R0, R1
                    else:
                        M0, M1 = (
                            sources["t2_chunks"]
                            .take(need)
                            .evaluate(self, k, need_m1=True, n_obs=need.size)
                        )
                    obs_row = np.searchsorted(
                        need, np.stack([s_a[lo:hi], s_b[lo:hi]], axis=1).ravel()
                    )
                    shared[0] = (lo, hi, need, M0)
                else:
                    M0, M1 = self._seg_moments_from_prepared(static, k, n_obs_chunk)
                    obs_row = None
                by_rows = obs_row is not None and _HAVE_RAZOR_T1_ROWS_ACCEL
                if obs_row is not None and not (
                    by_rows
                    and (
                        (w_A_fn is None and _use_razor_assemble_accel())
                        or w_rule is not None
                    )
                ):
                    M0, M1 = M0[obs_row], M1[obs_row]
                    obs_row = None
                t1_rows = {} if obs_row is None else {"obs_row": obs_row}
                if w_A_fn is None and _use_razor_assemble_accel():
                    # momwire#780: the gather, the falling-wing correction, the
                    # tangent contraction, the weighting and the path-point sum in
                    # ONE pass, so the (n_obs, n_basis) complex intermediate the
                    # numpy branch builds and immediately reduces is never formed.
                    # At n_path = 64 on a 200-segment deck that temporary is ~32 MB
                    # per chunk, and the assembly around it measured 52-76% of
                    # razor's wall time (both lanes, both grounds).
                    #
                    # Both lanes come through here. `n_path` is a loop bound in the
                    # kernel, not a branch: 2 under `nec5_quadrature`, 2*n_qp_path
                    # under Gauss-Legendre.
                    t1 = _acc.razor_assemble_t1(
                        M0,
                        M1,
                        s_a,
                        s_b,
                        h_a,
                        h_b,
                        fall_mask_a,
                        fall_mask_b,
                        tans[lo:hi].reshape(-1, 3),
                        td_a,
                        td_b,
                        wts[lo:hi].reshape(-1),
                        n_path,
                        **t1_rows,
                    )
                elif w_rule is not None:
                    # momwire#744, extended to the composing ground by #806: the
                    # weighted twin of the branch above. The per-pair A-term
                    # window is formed INSIDE the tile from the same geometry the
                    # numpy closure reads, so the (n_obs_chunk, n_seg) window
                    # plane is never materialised -- at N=801 over a refl-coef
                    # ground that plane and the contraction around it were 40%
                    # and 28% of the fill.
                    #
                    # WHICH window is the ground's own answer, arriving as a rule
                    # rather than as attributes this fill reads. That is the whole
                    # of #806: C2 reaches Z through the windows, and #804's draft
                    # doubled the exact-image half by reading the coefficient
                    # here.
                    #
                    # The observer rows are this chunk's path points, sliced out
                    # of the SAME arrays `w_A_fn` closes over, so the kernel and
                    # the closure cannot disagree about which observers these are.
                    t1 = _acc.razor_assemble_t1_weighted(
                        M0,
                        M1,
                        s_a,
                        s_b,
                        h_a,
                        h_b,
                        fall_mask_a,
                        fall_mask_b,
                        sig_a,
                        sig_b,
                        sources["obs_pts"][lo * n_path : hi * n_path],
                        sources["obs_tans"][lo * n_path : hi * n_path],
                        sources["src_c"],
                        sources["src_t"],
                        wts[lo:hi].reshape(-1),
                        n_path,
                        w_rule.kind,
                        w_rule.eps_t,
                        w_rule.ground_z,
                        w_rule.coefficient,
                        **t1_rows,
                    )
                else:
                    mom_a = M1[:, s_a] / h_a[None, :]
                    mom_b = M1[:, s_b] / h_b[None, :]
                    if fall_a.size:
                        mom_a[:, fall_a] = M0[:, s_a[fall_a]] - mom_a[:, fall_a]
                    if fall_b.size:
                        mom_b[:, fall_b] = M0[:, s_b[fall_b]] - mom_b[:, fall_b]
                    if w_A_fn is None:
                        t_out = tans[lo:hi].reshape(-1, 3)
                        integrand = (t_out @ td_a) * mom_a + (t_out @ td_b) * mom_b
                    else:
                        # The window's observer rows are this chunk's path points,
                        # which are rows [lo, hi) of the path table flattened by
                        # `n_path` — the same reshape the unweighted branch takes
                        # on `tans`.
                        w_A, _w_Phi_unused = w_A_fn(lo * n_path, hi * n_path)
                        wA_a = w_A[:, s_a] * sig_a[None, :]
                        wA_b = w_A[:, s_b] * sig_b[None, :]
                        integrand = wA_a * mom_a + wA_b * mom_b
                    integrand *= wts[lo:hi].reshape(-1)[:, None]
                    t1 = integrand.reshape(hi - lo, n_path, n_basis).sum(axis=1)
            if rem_fn is not None:
                # The remainder rides the same window, and the same wing
                # algebra one axis over: the moment axis carries ∫Λ and ∫τΛ of
                # the projected field where `mom_a` / `mom_b` carry M0 and M1.
                if q_reuse:
                    # momwire#1971: each path row is its wing segment's row of
                    # the remainder classes, times the wing's sign.
                    f_q = reuse.plan.gather_q(
                        reuse.values,
                        np.stack([s_a[lo:hi], s_b[lo:hi]], axis=1).ravel(),
                        np.stack([sig_a[lo:hi], sig_b[lo:hi]], axis=1).ravel(),
                    )
                    # the classes are the base order's: the listed pairs take
                    # their own moments, as the window's own rows do
                    # (momwire#2298)
                    raise_rows = getattr(rem_fn, "raise_rows", None)
                    if raise_rows is not None:
                        f_q = raise_rows(f_q, lo * n_path)
                    if reuse.mode == 2:
                        ref = rem_fn(lo * n_path, hi * n_path)
                        _reuse_check(
                            ref[..., 0],
                            ref[..., 1],
                            f_q[..., 0],
                            f_q[..., 1],
                            reuse.seg_h,
                            "remainder row",
                        )
                        del ref
                if q_reuse and _use_razor_q_accel():
                    Q_rows = _acc.razor_q_rows(
                        f_q,
                        np.arange(f_q.shape[0]),
                        s_a,
                        s_b,
                        h_a,
                        h_b,
                        fall_mask_a,
                        fall_mask_b,
                        sig_a,
                        sig_b,
                        wts[lo:hi].reshape(-1),
                        n_path,
                    )
                    del f_q
                elif _use_razor_q_accel():
                    # momwire#1290: the wing algebra below in one pass over
                    # the window's distinct observers' moments (`razor_q_rows`,
                    # whose header derives it is numpy's arithmetic), with no
                    # (n_obs, n_basis) temporaries.
                    f_u, inv = rem_fn(lo * n_path, hi * n_path, distinct=True)
                    Q_rows = _acc.razor_q_rows(
                        f_u,
                        np.arange(f_u.shape[0]) if inv is None else inv,
                        s_a,
                        s_b,
                        h_a,
                        h_b,
                        fall_mask_a,
                        fall_mask_b,
                        sig_a,
                        sig_b,
                        wts[lo:hi].reshape(-1),
                        n_path,
                    )
                    del f_u, inv
                else:
                    Q_rows = _q_rows_numpy(
                        f_q if q_reuse else rem_fn(lo * n_path, hi * n_path),
                        s_a,
                        s_b,
                        h_a,
                        h_b,
                        fall_a,
                        fall_b,
                        sig_a,
                        sig_b,
                        wts[lo:hi].reshape(-1),
                        n_path,
                    )
            if rows_direct:
                pass  # T2 is in `rows_T1` already
            elif t2_accel:
                # momwire#1290: T2's gathers, the two prefactors and the write
                # into Z's window in one pass, instead of seven
                # (rows, n_basis) temporaries and a copy into column-major
                # rows. The kernel's header derives why each entry is the
                # numpy spelling's: q is real, and with both prefactors purely
                # imaginary every product the numpy route rounds once is
                # rounded once here. A lossy medium's c_Phi is not purely
                # imaginary; its division stays numpy's own, on the kernel's
                # T2, so that half is the numpy route by construction.
                M0w, plus, minus = _t2_tables(lo, hi)
                tabs = (M0w, M0k_tab, plus, minus, s_a, s_b, q_a, q_b)
                pre = (c_A.imag, c_Phi.imag)
                if t2_fuse:
                    _acc.razor_t2_rows(rows_T1, t1, *tabs, *pre)
                else:
                    t2 = np.empty((hi - lo, n_basis), dtype=np.complex128)
                    _acc.razor_t2_rows(t2, None, *tabs, *pre)
                    # `c_A * t1 - t2 / c_Phi`, each ufunc writing into an
                    # operand it alone owns (momwire#1290): the same three
                    # elementwise operations on the same operands, so the
                    # same floats, without the three (rows, n_basis)
                    # temporaries and the copy into Z's window.
                    if _COMBINE_IN_PLACE:
                        np.multiply(c_A, t1, out=t1)
                        np.divide(t2, c_Phi, out=t2)
                        np.subtract(t1, t2, out=rows_T1)
                    else:
                        rows_T1[...] = c_A * t1 - t2 / c_Phi
                    _COMBINE_COUNT[0] += 1
                    del t2
                del M0w, tabs
            else:
                rows_T1[...] = t1
                rows_T1[...] = c_A * rows_T1 - _t2_rows(lo, hi) / c_Phi
            del t1
            if shared is not None:
                shared[0] = None
            if rem_fn is not None:
                # `C2·img + Q`, associated BEFORE the seam's single minus —
                # the whole content of `mode == "compose"`, since
                # `free − (C2·img + Q) ≠ (free − C2·img) − Q` in float64. The
                # two halves meet HERE and the caller's `Z -=` is untouched.
                rows_T1 += Q_rows
            yield d0, d1, rows_T1

    def _assemble_Z(self, geom, k):
        """Fill the razor-blade impedance matrix at one wavenumber.

        A thin composition of `_assemble_Z_prepare` and
        `_assemble_Z_from_prepared` for a single solve; `compute_impedance`
        and `compute_y_matrix` call this one k at a time, while
        `compute_impedance_swept` / `compute_y_matrix_swept` call the two
        halves directly so the prepare step runs once per sweep.
        """
        prepared = self._assemble_Z_prepare(geom)
        return self._assemble_Z_from_prepared(geom, prepared, k, self.c * k)

    def _compute_Z_operator(
        self,
        geom,
        supp_seg=None,
        polys=None,
        same_edge_prep=None,
        rows=None,
        compact=False,
    ):
        """The loaded Z at `self.k`, optionally restricted to observer `rows`
        -- the call the sector route makes (`_rotational_symmetry`,
        momwire#1029/#1131), on razor (momwire#1337 phase 2, the prerequisite
        of #1251).

        `rows=None` is `_assemble_Z` itself. `rows` is a sorted array of
        global segments made of whole wires, and the fill computes only the
        tent rows R of :class:`_ObserverRows` -- square with every other row
        exactly zero, or with `compact=True` as ``(Z[R], R)``, the B-spline
        route's contract. A requested row is the dense fill's row BIT FOR BIT:
        each prepared window is the dense window cut to its requested rows,
        and a window's rows do not depend on where the window falls
        (`_source_block_rows`, momwire#1173).

        `supp_seg`, `polys` and `same_edge_prep` are the route's positional
        shape -- bspline's basis tables and its same-edge hoist. Razor's
        basis is `geom`'s wings and it has no same-edge hoist, so they are
        accepted and not read.

        Every route takes it: free space and the folding and composing
        grounds (PR 5), and the all-below, detached and crossing fills (PR
        6). On the crossing deck a crossing tent's row is requested when
        both of its wires are, like any junction tent.
        """
        if rows is None:
            if compact:
                raise ValueError("compact=True restricts rows: pass rows= as well")
            return self._assemble_Z(geom, self.k)
        restrict = _ObserverRows(rows, geom, compact=compact)
        prepared = self._assemble_Z_prepare(geom, restrict=restrict)
        Z = self._assemble_Z_from_prepared(
            geom, prepared, self.k, self.c * self.k, restrict=restrict
        )
        return (Z, restrict.basis_rows) if compact else Z

    # ------------------------------------------------------------------
    # solve

    def _refuse_coincident_segments(self, geom):
        """Refuse a bundle BY NAME before the solve dies in LAPACK
        (momwire#846).

        Called from the solve entry points and NOT from `_build_geometry` or
        the assembly: the fill on such a deck is well defined and
        momwire#813's collapse gates measure it against bspline's to 7.3e-11.
        It is the solve that has no answer, so this is where the sentence
        belongs.

        The test is exact rather than tolerant — two segments with the same
        pair of endpoints, rounded to nanometres. A bundle is authored as
        coincident geometry, not arrived at by drift, and a tolerant test
        would start refusing merely CLOSE conductors, which are a different
        (and served) thing.
        """
        p0 = np.asarray(geom["seg_p0"], dtype=float)
        p1 = p0 + np.asarray(geom["seg_h"], dtype=float)[:, None] * np.asarray(
            geom["seg_t"], dtype=float
        )
        # Rounded once as whole arrays and walked as Python floats
        # (momwire#1445): two `np.round` calls PER SEGMENT were this check's
        # whole cost -- 3.3 ms of a 30 ms warm solve at 400 segments, more
        # than the LU. The same elementwise rounding, so the same keys.
        seen = {}
        ends = zip(np.round(p0, 9).tolist(), np.round(p1, 9).tolist())
        for i, (a, b) in enumerate(ends):
            a = tuple(a)
            b = tuple(b)
            key = (a, b) if a <= b else (b, a)
            if key in seen:
                raise ValueError(
                    f"segments {seen[key]} and {i} run between the same two "
                    f"points: {_BUNDLE_REFUSAL}"
                )
            seen[key] = i

    def compute_impedance(self):
        """Drive-point impedance(s) and the solved tent coefficients.

        Returns ``(z, coeffs)``. With one feed `z` is the scalar
        V / I at the feed knot; with N feeds it is the length-N vector
        V_i / I_i, one entry per feed, from the single solve against the
        superposed right-hand side Σ_i V_i e_{m_i}. `coeffs` is the solved
        coefficient vector — on a tent basis the coefficient at a knot IS
        the current there (amperes), so `coeffs` is the knot-current
        distribution in basis order: per wire, interior knots in arc order,
        then the junction through-currents (junctions in detection order,
        K−1 per junction), each measured from its junction's side A into
        that tent's side B. A GROUNDED point contributes K of them instead,
        one per wire end there, each the current flowing out of the plane
        into that end.
        """
        refuse_undriven(self._port_voltages())  # momwire#1164
        if self._rotational_map is not None:
            return _point_gap.advised(
                self, _razor_sector.compute_impedance(self), ("feeds", "node_gaps")
            )
        geom = self._build_geometry()
        self._checkpoint()
        Z = self._assemble_Z(geom, self.k)

        self._refuse_coincident_segments(geom)
        cols = self._port_columns(geom)
        # NEC-5's EX at a knot: the delta gap sits inside exactly one
        # testing path, so the whole voltage lands in that one row.  A node
        # gap spreads over its junction's tents instead (`_port_columns`).
        rhs = cols @ self._port_voltages()

        self._checkpoint()
        # Z is dead after this solve, so LAPACK factors it in place
        # (momwire#1173): on the column-major Z the fill returns, that saves
        # a full n_basis² copy and is the same factorisation of the same
        # numbers, bit for bit. (Nothing ever read the old `self.z` stash,
        # which would now hold the factors; it is gone, as in bspline.)
        with _lapack.mixed_lu_scope(self._mixed_lu):
            coeffs = _bspline._lu_solve(Z, rhs, overwrite_a=True)
        voltages = self._port_voltages()
        port_currents = cols.T @ coeffs
        z_per_port = port_impedances(voltages, port_currents)
        n_ports = cols.shape[1]
        return _point_gap.advised(
            self,
            ((z_per_port[0] if n_ports == 1 else z_per_port), coeffs),
            ("feeds", "node_gaps"),
        )

    def compute_y_matrix(self):
        """Short-circuit admittance matrix [Y_sc] at the configured feeds.

        Ports are the `feeds` entries; their voltages are ignored here.
        ``Y[i, j]`` is the current at port i when port j is driven with
        1 V and every other port is held at 0 V — which on this delta-gap
        model is simply an all-zero row entry, so the N columns are N
        back-substitutions on one factored Z. Returns an
        ``(n_ports, n_ports)`` complex array; invert it for the
        open-circuit Z matrix of network analysis.

        The result is NOT symmetric, and that is the formulation talking:
        razor-blade testing weights the E-field boundary condition with
        path integrals rather than with the basis itself, so reciprocity
        is only recovered as the mesh refines (momwire#309). A Galerkin
        scheme on the same basis would be symmetric to machine precision.
        `tests/test_razor_junctions.py` pins the decay.

        This is the `y` field of `compute_port_solution()` and nothing else
        — see there for the per-port solution columns this throws away
        (momwire#232, #429 rank-9).
        """
        return self.compute_port_solution().y

    def _port_count(self):
        """Ports `compute_port_solution` returns: [gap feeds…, node gaps…],
        from the configuration alone. Junction ports are refused at
        construction (`_OUT_OF_SCOPE`); node gaps are served (#603), and
        leaving them out sized the swept Y block too small: empty for one
        gap, a broadcast error for two (#1861)."""
        return len(self.feeds) + len(self.node_gaps)

    def compute_port_solution(self, prepared=None) -> PortSolution:
        """Solve every port from ONE fill and ONE factorisation (#429 rank-9).

        Returns a `PortSolution` whose `y` is identical to
        `compute_y_matrix()` — that method is implemented as
        `compute_port_solution().y`, so the two cannot drift apart — and
        whose `coeffs` column j is the tent/junction coefficient vector for
        a 1 V drive at port j with every other port shorted. On this basis
        the coefficient AT a knot IS the current there, so `port_currents`
        (== `y`) is read straight off `coeffs` at the feed rows, with no
        separate readout function the way the segment-basis families need
        one. Ports run ``[gap feeds..., node gaps...]``, the order
        :meth:`_port_columns` builds and :class:`PortSolution` documents —
        this formulation refuses `junction_ports` at construction, so it is
        the MIDDLE block that is empty here, not the tail (unlike the
        B-spline / sinusoidal-Galerkin families, whose ports run
        feeds-then-junction-ports-then-node-gaps). A node gap has been a
        razor port since momwire#603 gave this basis the apex port it always
        had the through-current unknown for.

        The fill is exactly `_assemble_Z`'s own composition — one
        k-independent `_assemble_Z_prepare` and one `_assemble_Z_from_prepared`
        at `(self.k, self.c * self.k)`, the same omega expression `_assemble_Z`
        itself uses rather than the separately-stashed `self.omega` — so this
        method's `Z` cannot diverge from `compute_impedance` /
        `compute_y_matrix`'s, not even by the 1-ULP omega drift a bare
        `self.omega` read would cost it. Each call factors and
        solves fresh (`_bspline._lu_solve`, not a stashed LU): no
        factorisation is reused ACROSS `compute_impedance` /
        `compute_y_matrix` / `compute_port_solution` calls on one instance,
        but WITHIN this call every port shares the one fill and the one
        `_lu_solve` over all `n_ports` right-hand-side columns at
        once — the "one fill, one factorisation" the swept generator below
        relies on.

        `prepared` is the sweep's hoisted `_assemble_Z_prepare` result (see
        `_port_solutions_swept`); it changes nothing about the answer, it
        just spares the per-k rebuild of the wing/path stencils and the
        closed-form static segment moments when the sweep drives this
        method frequency by frequency — the same schedule
        `compute_impedance_swept` / `compute_y_matrix_swept` already use.

        `basis` is an opaque `_RazorBasis` handle, stable across the ports
        of this one solution and NOT across solves.
        """
        if self._rotational_map is not None:
            # The sector routes (momwire#2323) fill one sector's rows; a
            # sweep's prepared square stencils are not theirs to read.
            Y, X, geom = _razor_sector.compute_port_solution(self)
            return PortSolution(
                y=Y,
                coeffs=X,
                port_currents=Y,
                basis=_RazorBasis(geom=geom, k=self.k),
            )
        if prepared is None and _CXX_FRONT and _razor_cxx_wanted():
            solution = self._cxx_front_port_solution()
            if solution is not None:
                return solution
        geom = self._build_geometry()
        self._checkpoint()
        if prepared is None:
            prepared = self._assemble_Z_prepare(geom)
        if _razor_cxx_wanted():
            solution = self._cxx_port_solution(geom, prepared)
            if solution is not None:
                return solution
        # `self.c * self.k`, not `self.omega`: `_assemble_Z` (and every
        # existing entry point built on it — `compute_impedance`, the old
        # `compute_y_matrix`, both swept loops) computes omega this way,
        # never from the stashed `self.omega`. The two are mathematically
        # identical but not bit-identical (`2·π·(c/λ)` at `__init__` time vs
        # `c·(2·π/λ)` here), so reading `self.omega` would cost this method
        # the branch point's bit-for-bit answer over a 1-ULP omega drift.
        Z = self._assemble_Z_from_prepared(geom, prepared, self.k, self.c * self.k)

        self._refuse_coincident_segments(geom)
        cols = self._port_columns(geom)

        self._checkpoint()
        # In place, as in `compute_impedance`: Z is dead after this solve.
        with _lapack.mixed_lu_scope(self._mixed_lu):
            X = _bspline._lu_solve(Z, cols.astype(np.complex128), overwrite_a=True)
        Y = _lapack.matmul(cols.T, X)
        return PortSolution(
            y=Y,
            coeffs=X,
            port_currents=Y,  # the same object: the readout IS the Y matrix
            basis=_RazorBasis(geom=geom, k=self.k),
        )

    def _fill_report_cxx(self, ctx, before, buried=False):
        """A solve a C++ route ran whole: its own clocks' share of it and the
        plan the core read (momwire#2016). A buried fill reads no plan
        (`_cxx_front_buried_refusal`), so the context's last one, an earlier
        fill's, is not this solve's."""
        after = ctx.counters
        ledger = _fill_report.ledger_of(self)
        ledger.pending = None
        _fill_report.add_stage_times(
            self,
            after["fill_seconds"] - before["fill_seconds"],
            after["lu_seconds"] - before["lu_seconds"],
        )
        last = None if buried else ctx.reuse_last
        if last is not None:
            ref, stats, built, q = last
            self._fill_report_plan(
                ref, stats, built, self.ground_eps is not None and not q
            )
        if self._pair_reuse:
            # A buried fill reads no plan and declines none, as on the Python
            # route (the report says `_fill_report.NO_PLAN_READ`).
            self.pair_reuse_declined = (
                None if buried else ctx.reuse_declined_reason or None
            )
        self._fill_report_end(ledger, route="cxx")
        _fill_report.fill_ended(self, ledger)
        ledger.pending = None

    def _cxx_front_refusal(self):
        """Why the C++ front half does not take this solve, or None.

        Read off the CONSTRUCTED solver, so it costs nothing: the routes the
        core does not serve (`_razor_front_core.h`'s scope) as `__init__`
        resolved them. The core then reads the constructor's own arguments
        and may still decline by name (an order past the frozen quadrature
        table, the exact kernel engaging, ...), which is counted the same
        way. A buried deck is served through the core's buried fill
        (momwire#2344) as far as `_cxx_front_buried_refusal` says.
        """
        if not _HAVE_RAZOR_FRONT_CXX:
            return "no-kernel"
        if not (
            _use_razor_fill_accel()
            and _use_razor_assemble_accel()
            and _use_razor_t2_accel()
            and _HAVE_RAZOR_T1_ROWS_ACCEL
        ):
            return "numpy-route"
        if type(self) is not RazorSolver:
            return "subclass"
        if not (self.nec5_quadrature and _CENTROID_SHARE):
            return "path-rule"
        if self.eps != RazorSolver.eps or self.mu != RazorSolver.mu:
            return "medium"
        buried = (
            getattr(self, "_crossing", False)
            or getattr(self, "_detached", False)
            or getattr(self, "_below_plane", False)
        )
        if buried:
            why = self._cxx_front_buried_refusal()
            if why is not None:
                return why
        elif self._loading_active or self.lumped_loads or self._has_jacket_charge():
            # Above ground the front route adds no loading (its binding fills
            # with `fill_front` alone).
            return "loading"
        if self.ground_eps is not None and self.ground_model != "sommerfeld":
            # The composing ground is the C++ front half's (momwire#1479 S3);
            # the reflection-coefficient one's weighted fold is not.
            return "finite-ground"
        if self.ground_eps is not None and not (
            _use_razor_weighted_accel()
            and _use_razor_q_accel()
            and _sommerfeld._PROJ_LANES
            and _potential_ground._MOMENT_REDUCE
        ):
            # The composing fill's own kernels, which the core is the twin of.
            return "numpy-route"
        if self.ground_phi_mode != "normal":
            return "ground-phi-mode"
        if self._wire_dedup is not None:
            return "duplicated-wire"
        if self._declared_junctions is not None:
            return "declared-junctions"
        if _complex_k(self.k):
            return "complex-k"
        # The exact ring kernel: the core replays the C++ point route (the
        # direct rule, `PointRowsAccel`, `PointCrossRowsAccel` and
        # `exact_kernel_point_assemble`) and the k-series' C++ route
        # (`PointSeriesAccel`, momwire#1454); the numpy routes stay Python's.
        if self.exact_kernel:
            if self._exact_kernel_series_on() and not (
                _exact_kernel_series.accel_serves(self.k, 2)
            ):
                return "exact-kernel-series-numpy"
            if not (
                _HAVE_EXACT_POINT_ASSEMBLE_ACCEL
                and _exact_kernel._HAVE_POINT_CROSS_ACCEL
                and _exact_kernel.point_accel_serves(self.k, 2)
            ):
                return "exact-kernel-numpy"
        if self._bend_exact_kernel:
            # momwire#2494: the core has no bent-pair correction, above
            # ground or buried (reach 1: the Python route serves it). Where
            # the feature is a no-op on every route (no coaxial correction,
            # no bent pair in a fill it corrects) the core keeps the fill.
            if not self.exact_kernel:
                self._bend_exact_kernel_steps_aside(
                    "the coaxial exact-kernel correction does not run on this fill"
                )
            elif self._bend_exact_kernel_takes_pairs():
                return "bend-exact-kernel"
        if os.environ.get(_feed_snap._TAP):
            return "snap-tally"
        return None

    def _cxx_front_buried_refusal(self):
        """Why the front route does not take this BURIED solve, or None
        (momwire#2344).

        The core's buried fill (`_razor_buried_core.h`, the executable's) is
        the Python route's bit for bit on what it serves: the media's
        blocks, the cross terms and node charges under the requested
        near-interface levers, and the LD 5 / LD 2-3 wire loading. What it
        does not serve stays Python's, by name.
        """
        if self.insulation_radius is not None:
            # No jacket reaches the C++ front (`_cxx_kwargs` carry none), and
            # a jacket in the soil adds a charge-side term (momwire#1154).
            return "loading-jacket"
        if self.lumped_loads:
            return "loading-lumped"
        if self._has_jacket_charge():
            return "loading-jacket"
        if self._rotational_asked:
            # Neither symmetry is the executable's; the sector routes and
            # the dense fill they decline to stay Python's.
            return "rotational-symmetry"
        # `pair_reuse` is served as the Python route serves it here: neither
        # buried fill reads a plan (`_assemble_Z_from_prepared_scoped` takes
        # its buried branches before `_pair_reuse_begin`; the core's medium
        # fronts carry none), so on or off the matrix is the same.
        if self._crossing_anchors:
            return "crossing-anchors"
        if self.exact_kernel_requested and not self._serves_exact_kernel_below_buried:
            # The core corrects each medium's own fill (momwire#2498); a
            # solver held to the above-ground half stays Python's.
            return "exact-kernel-above-only"
        if self._mixed_lu:
            return "mixed-lu"
        requested = _acc.near_interface_feature_sets()["requested"]
        for name, attr in _BURIED_FRONT_LEVERS:
            if bool(getattr(self, attr, False)) != bool(requested[name]):
                return "levers"
        return None

    def _cxx_front_port_solution(self):
        """`compute_port_solution` with the front half in C++ too, or None.

        The core takes the constructor's arguments (`self._cxx_kwargs`), so
        nothing the Python front half builds -- `_build_geometry`,
        `_assemble_Z_prepare`, `_refuse_coincident_segments`, `_port_columns`
        -- runs on this route. It returns the geometry as `_build_geometry`'s
        own dict (the readouts read it), the port columns and the solved
        coefficients; Y is `cols.T @ X` here, as on the Python route. The
        Gauss-Legendre rules are the frozen table `leggauss` reads, through
        the header generated from it. Refusals the Python front half
        raises at construction or at the solve, the core raises with the same
        type and message.
        """
        reason = self._cxx_front_refusal()
        if reason is None:
            self._checkpoint()
            # The k-series as this solver resolved it (`_exact_kernel_series_on`),
            # read only where the exact kernel engages, as the correction does.
            self._cxx_kwargs["exact_kernel_series"] = (
                bool(self.exact_kernel) and self._exact_kernel_series_on()
            )
            # The core factors with SciPy's own zgetrf, reached through the
            # capsule it imports on first use. That import is what loads
            # SciPy's OpenBLAS, after the answer's pools were set, so the
            # first LU ran at the library's default width. The Python route
            # holds the pools before each LU (`_lapack.lu_factor`); this route
            # has no such call, so load the library here and hold (#2353).
            import scipy.linalg.cython_lapack

            _thread_policy.hold()
            ctx = _cxx_context()
            clocks = ctx.counters
            kwargs = self._cxx_kwargs
            if self._loading_active:
                # The loading as `configure_loading` normalised it (one entry
                # per wire), which only a buried deck reaches here with.
                kwargs = dict(
                    kwargs,
                    wire_conductivity=self.wire_conductivity,
                    distributed_rlc=self.distributed_rlc,
                )
            out = ctx.front_port_solution(
                kwargs,
                _CHUNK_ELEMS,
                self._cancel_flag,
                _CXX_WANT_Z,
                _CXX_WANT_FRONT,
            )
            reason = out["decline"]
        if reason is not None:
            _CXX_FRONT_ROUTE[reason] = _CXX_FRONT_ROUTE.get(reason, 0) + 1
            return None
        _CXX_FRONT_ROUTE["front"] = _CXX_FRONT_ROUTE.get("front", 0) + 1
        _CXX_ROUTE["cxx-front"] = _CXX_ROUTE.get("cxx-front", 0) + 1
        buried = out.get("buried")
        if buried is not None:
            _CXX_FRONT_BURIED[buried] = _CXX_FRONT_BURIED.get(buried, 0) + 1
        self._fill_report_cxx(ctx, clocks, buried=buried is not None)
        cols = out["cols"]
        if cols.shape[0] > _CXX_POOL_MAX_BASIS:
            ctx.release()
        if self._cached_geometry is None:
            self._cached_geometry = out["geom"]
        geom = self._cached_geometry
        if _CXX_WANT_Z:
            self._cxx_z = out["Z"]
        if _CXX_WANT_FRONT:
            self._cxx_front = out["front"]
            self._cxx_cols = cols
            self._cxx_geom = out["geom"]
        # An ambiguous snap warns exactly as `_feed_snap.snap` would have.
        for _feed, w, target, lo, hi, picked in out["ties"]:
            if not _feed_snap.mirror_images(self, w, lo, hi):
                _feed_snap.warn_tie(
                    type(self).__name__, "site", target, w, lo, hi, picked, stacklevel=2
                )
        if out["info"]:
            # `lu_factor`'s warning, then `_bspline._lu_solve`'s refusal.
            import scipy.linalg

            warnings.warn(
                f"Diagonal number {out['info']} is exactly zero. Singular matrix.",
                scipy.linalg.LinAlgWarning,
                stacklevel=3,
            )
            raise np.linalg.LinAlgError("singular matrix")
        X = out["X"]
        Y = cols.T @ X
        return PortSolution(
            y=Y,
            coeffs=X,
            port_currents=Y,
            basis=_RazorBasis(geom=geom, k=self.k),
        )

    def _cxx_route_refusal(self, prepared):
        """Why the C++ solve prototype does not cover this solve, or None.

        It covers the fill `_source_block_rows` runs on its centroid-sharing
        branch (`t1_on_centroids`: razor2p's two-point path rule with the
        fused kernels built), at a real k, over free space or a PERFECT
        ground, with or without the extended kernel, and nothing more.
        """
        if not _HAVE_RAZOR_SOLVE_CXX:
            return "no-kernel"
        if not (
            _use_razor_fill_accel()
            and _use_razor_assemble_accel()
            and _use_razor_t2_accel()
            and _HAVE_RAZOR_T1_ROWS_ACCEL
        ):
            return "numpy-route"
        if (
            getattr(self, "_crossing", False)
            or getattr(self, "_detached", False)
            or getattr(self, "_below_plane", False)
        ):
            return "buried-route"
        if prepared.get("restrict_key") is not None:
            return "restricted"
        if self._pair_reuse:
            # momwire#1971: the prototype takes no reuse plan; the Python
            # route (and the front route before it) does.
            return "pair-reuse"
        if (
            self._bend_exact_kernel
            and self.exact_kernel
            and self._bend_exact_kernel_takes_pairs()
        ):
            # momwire#2494: the prototype has no bent-pair correction.
            return "bend-exact-kernel"
        if not prepared["t1_on_centroids"] or prepared["n_path"] != 2:
            return "path-rule"
        if prepared["t2_chop"] is not None:
            return "chop"
        if prepared["loading"] is not None or prepared["charge"] is not None:
            return "loading"
        if _complex_k(self.k):
            return "complex-k"
        image = prepared["image"]
        if image is not None and (
            image["weighted"] or self.ground_eps is not None or "src_l" in image
        ):
            return "finite-ground"
        omega = self.c * self.k
        c_A = 1j * omega * self.mu
        c_Phi = 1j * omega * self.eps
        if complex(c_A).real != 0.0 or complex(c_Phi).real != 0.0 or c_Phi == 0:
            return "lossy-medium"
        t2 = prepared["t2_chunks"]
        if not isinstance(t2, _FusedMoments):
            return "numpy-route"
        if image is not None:
            ti = image["t2_chunks"]
            if not isinstance(ti, _FusedMoments) or not all(
                np.array_equal(getattr(t2, f), getattr(ti, f))
                for f in ("obs", "seg_h", "a", "xg", "wg", "group_i", "b_obs")
            ):
                return "image-token"
        # Last, because it is the one check with a side effect: "auto" drops
        # to False when the route is unserved, exactly as the Python fill's
        # own call does.
        if self._exact_kernel_fill_gate(None, False):
            return "exact-kernel"
        return None

    def _cxx_port_solution(self, geom, prepared):
        """`compute_port_solution` through the C++ prototype, or None (and
        the Python route) when `_cxx_route_refusal` names a reason.

        The arguments are the Python route's own: the prepared tables and
        the moment tokens `_assemble_Z_prepare` built, the prefactors spelled
        as `_source_block_rows` spells them, the window size `prepare` cut,
        and the port columns. So the C++ call reruns the same kernels on the
        same operands; what it leaves out is the Python between them.
        """
        reason = self._cxx_route_refusal(prepared)
        route = "cxx" if reason is None else f"python:{reason}"
        _CXX_ROUTE[route] = _CXX_ROUTE.get(route, 0) + 1
        if reason is not None:
            return None
        n_basis = prepared["n_basis"]
        omega = self.c * self.k
        c_A = 1j * omega * self.mu
        c_Phi = 1j * omega * self.eps
        fall_a = np.zeros(n_basis, dtype=bool)
        fall_b = np.zeros(n_basis, dtype=bool)
        fall_a[prepared["fall_a"]] = True
        fall_b[prepared["fall_b"]] = True
        t2 = prepared["t2_chunks"]

        def source_set(src):
            tok = src["t2_chunks"]
            return (
                tok.seg_p0,
                tok.seg_t,
                tok.group_j,
                tok.a_ek,
                src["td_a"],
                src["td_b"],
            )

        image = prepared["image"]
        self._refuse_coincident_segments(geom)
        cols = self._port_columns(geom)
        self._checkpoint()
        ctx = _cxx_context()
        clocks = ctx.counters
        X, info, Z = ctx.port_solution(
            t2.obs,
            t2.group_i,
            t2.b_obs,
            t2.seg_h,
            t2.a,
            t2.xg,
            t2.wg,
            prepared["s_a"],
            prepared["s_b"],
            prepared["h_a"],
            prepared["h_b"],
            prepared["q_a"],
            prepared["q_b"],
            fall_a,
            fall_b,
            prepared["tans"].reshape(-1, 3),
            prepared["wts"].reshape(-1),
            np.asarray(prepared["grounded"], dtype=np.int64),
            float(self.k),
            complex(c_A).imag,
            complex(c_Phi).imag,
            source_set(prepared),
            None if image is None else source_set(image),
            _schedule.elem_rows(_CHUNK_ELEMS, prepared["n_path"] * n_basis),
            cols.astype(np.complex128),
            self._cancel_flag,
            _CXX_WANT_Z,
        )
        self._fill_report_cxx(ctx, clocks)
        if n_basis > _CXX_POOL_MAX_BASIS:
            ctx.release()
        if Z is not None:
            self._cxx_z = Z
        if info:
            # `lu_factor`'s warning, then `_bspline._lu_solve`'s refusal.
            import scipy.linalg

            warnings.warn(
                f"Diagonal number {info} is exactly zero. Singular matrix.",
                scipy.linalg.LinAlgWarning,
                stacklevel=2,
            )
            raise np.linalg.LinAlgError("singular matrix")
        Y = cols.T @ X
        return PortSolution(
            y=Y,
            coeffs=X,
            port_currents=Y,
            basis=_RazorBasis(geom=geom, k=self.k),
        )

    # ------------------------------------------------------------------
    # field readout

    def _end_wings(self, geom):
        """``(wire, knot, wing indices)`` for every wire END that junction
        wings sit on: ``knot`` is 0 or -1, and the indices (ascending) select
        the flattened junction wings whose ``(segment, rise)`` is that end's
        — exactly the boolean masks :meth:`currents_at_knots` used to build
        per wire per call, so the sums over them are the same sums.

        A function of the geometry alone, so it is kept beside it ON THE
        SOLVER (momwire#1420), stamped with the geometry dict it came from:
        a run reads its knot currents several times, and each read paid two
        masks per wire."""
        kept = self.__dict__.get("_end_wings_kept")
        if kept is not None and kept[0] is geom:
            return kept[1]
        n_interior = geom["n_basis_interior"]
        seg_offsets = geom["seg_offsets"]
        j_seg = geom["wing_seg"][n_interior:].reshape(-1)
        j_rise = geom["wing_rise"][n_interior:].reshape(-1)
        by_end: dict[tuple[int, bool], list[int]] = {}
        for k, (seg, rise) in enumerate(zip(j_seg.tolist(), j_rise.tolist())):
            by_end.setdefault((int(seg), bool(rise)), []).append(k)
        table = []
        for w_idx in range(len(geom["per_wire"])):
            start = by_end.get((int(seg_offsets[w_idx]), False))
            if start:
                table.append((w_idx, 0, np.asarray(start, dtype=np.intp)))
            end = by_end.get((int(seg_offsets[w_idx + 1]) - 1, True))
            if end:
                table.append((w_idx, -1, np.asarray(end, dtype=np.intp)))
        self.__dict__["_end_wings_kept"] = (geom, table)
        return table

    @_wire_spec.reads_input_wires("per_wire")
    def currents_at_knots(self, coeffs, s_array=None):
        """Per-wire complex current at every mesh knot (momwire#309 unit 3).

        Returns a list of 1-D arrays, one per wire in `wires_polylines`
        order, each of length ``n_segments_of_wire + 1`` — one value per
        KNOT, not per basis.

        Interior knot j of wire w reads straight off the tent coefficient:
        interior tent n peaks at value 1 on its own knot and is zero at
        every other knot, so the current there is
        ``coeffs[basis_offsets[w] + j - 1]``.

        A FREE wire end (no junction there, and not in the ground plane) is
        0 — the open-circuit BC the tent basis already builds in.

        A GROUNDED wire end reads its grounded tent the same way a
        junctioned end reads its junction tents: the tent's real wing sits
        on that end with `wing_sigma` ±1, and the ghost wing carrying the
        image contributes 0 by construction (`wing_sigma` 0), so the sum
        below is that one term — the current crossing the plane into the
        wire, in the wire's own arc direction.

        A JUNCTIONED wire end is not itself a basis's home knot the way an
        interior knot is: this formulation's junction tents (unlike the
        retired triangular-family solver's directional end-bases) are
        through-current unknowns shared between two DIFFERENT wires, each
        carrying its own wing sign onto that shared knot. The current at a
        junctioned end knot, expressed in THAT WIRE'S OWN ARC DIRECTION, is
        therefore the signed sum of every junction tent with a wing sitting
        on that (wire, end): each such wing contributes
        ``wing_sigma · coeff`` — `wing_sigma` already carries the sign that
        turns the tent's through-current into a multiple of this wire's own
        arc-length direction (see the module docstring's "Junctions"
        section and `_junction_wings`). At a K=2 junction (an ordinary
        two-wire join, or an interior knot re-spelled as a split) exactly
        one wing sits on each side and the sum is a single term; at a K>=3
        junction, side A carries a wing from every one of the K−1 tents
        there, so its knot sums all of them (Kirchhoff's law falling out of
        the wing bookkeeping — `tests/test_razor_junctions.py`'s
        `_currents_into_junction` helper is the same sum, used there to
        check KCL rather than to read off a knot current).

        With `s_array` given as a list of 1-D per-wire arc-length arrays,
        the tent's own piecewise-linear shape means this is exactly a
        linear interpolation of the knot values along the wire's cumulative
        arc (`per_wire[w]["arc_at_knot"]`), not a re-solve of anything.
        """
        coeffs = np.asarray(coeffs)
        geom = self._build_geometry()
        per_wire = geom["per_wire"]
        basis_offsets = geom["basis_offsets"]
        n_interior = geom["n_basis_interior"]
        wing_seg, wing_sigma = geom["wing_seg"], geom["wing_sigma"]

        out = []
        for w_idx, pw in enumerate(per_wire):
            n_knots = pw["arc_at_knot"].shape[0]
            I = np.zeros(n_knots, dtype=np.complex128)
            I[1:-1] = coeffs[basis_offsets[w_idx] : basis_offsets[w_idx + 1]]
            out.append(I)

        n_basis_total = wing_seg.shape[0]
        if n_basis_total > n_interior:
            # Flatten the junction tents' two wings into one (seg, rise,
            # sigma, coeff) list per side, so a wire's end knot is just
            # "every wing whose (segment, rise) is that end's".
            j_sigma = wing_sigma[n_interior:].reshape(-1)
            j_coeff = np.repeat(coeffs[n_interior:], 2)
            for w_idx, knot, wings in self._end_wings(geom):
                out[w_idx][knot] = (j_sigma[wings] * j_coeff[wings]).sum()

        if s_array is None:
            return out

        sampled = []
        for w_idx, sv in enumerate(s_array):
            arc = per_wire[w_idx]["arc_at_knot"]
            knot_I = out[w_idx]
            sv = np.asarray(sv, dtype=np.float64)
            Ire = np.interp(sv, arc, knot_I.real)
            Iim = np.interp(sv, arc, knot_I.imag)
            sampled.append(Ire + 1j * Iim)
        return sampled

    @_wire_spec.reads_input_wires("per_wire")
    def current_slopes(self, coeffs, s_array=None):
        """Per-wire ``dI/ds`` — the solved current's arc-length derivative.

        The twin of :meth:`currents_at_knots`, with the same signature and
        the same two calling conventions as
        :meth:`~momwire.bspline.BSplineSolver.current_slopes`: a list of 1-D
        complex arrays, one per wire in ``wires_polylines`` order, at the mesh
        knots (``s_array=None``) or at the per-wire arc positions given,
        clipped into the wire's own arc range.

        **Why it exists** (momwire#497, and momwire#603 for this family): the
        linear charge density a NEC printout reports is ``q = -(1/jw)·dI/ds``
        at each element's centre.  The EZNEC seam reads it through this
        method, and until it existed here that seam could not run on this
        family at all — every deck that reached the readout died on a missing
        attribute rather than on anything about the physics.

        Here it is not merely exact, it is trivial.  A tent expansion IS the
        piecewise-linear interpolant of its own knot currents, so on the
        segment between two knots the current is a straight line and ``dI/ds``
        is the CONSTANT rise over run.  Nothing is differenced that was not
        already a difference: this is the same "differentiated in the basis
        rather than around it" argument the B-spline twin makes, at the one
        degree where the two readings coincide.

        The derivative therefore JUMPS at a knot, and a sample taken exactly
        on one has to pick a side.  This picks the span to the RIGHT, and the
        left span at the final knot — which is what scipy's ``BSpline``
        derivative does at ``degree == 1``, so a caller cannot tell the two
        implementations apart by their tie-break either.  As over there, the
        honest thing to ask for is element CENTRES, and that is what the seam
        asks for.
        """
        coeffs = np.asarray(coeffs)
        per_wire = self._build_geometry()["per_wire"]
        knot_currents = self.currents_at_knots(coeffs, _solved=True)

        out = []
        for w_idx, pw in enumerate(per_wire):
            arc = pw["arc_at_knot"]
            # One constant per segment, and the whole of the derivative.
            # (Spelled as the slices `np.diff` computes, without its wrapper:
            # momwire#1420.)
            knots = knot_currents[w_idx]
            slope = (knots[1:] - knots[:-1]) / (arc[1:] - arc[:-1])
            s_eval = (
                arc if s_array is None else np.asarray(s_array[w_idx], dtype=np.float64)
            )
            if s_eval.shape[0] == 0:
                out.append(np.zeros(0, dtype=np.complex128))
                continue
            s_eval = np.clip(s_eval, arc[0], arc[-1])
            # `side="right"` is the right-hand span; the clip puts the final
            # knot back on the last one.
            span = np.minimum(
                np.maximum(np.searchsorted(arc, s_eval, side="right") - 1, 0),
                slope.shape[0] - 1,
            )
            out.append(np.asarray(slope[span], dtype=np.complex128))
        return out

    # ------------------------------------------------------------------
    # swept solve

    @_wire_spec.reads_input_wires("loss")
    def wire_loss_power(self, coeffs, omega=None):
        """Power dissipated in the wire — its metal and its jacket — from a
        solve's coeffs.

        P_wire = ½ Σ_w Re[Z'_w(ω)] · ∫_w |I(l)|² dl — the readout the
        downstream power budget reports, with the same signature and the
        same ``(total_watts, per_wire_watts)`` return as
        `BSplineSolver.wire_loss_power` and `SinusoidalSolver`'s. A lossless
        jacket contributes nothing; one with tan δ > 0 (momwire#765) adds
        ½·Re(zq_loss)·∫|dI/dl|² dl, and dI/dl is the constant (b − a)/h on
        each segment, so its integral there is |b − a|²/h.

        This is a PHYSICAL integral over the conductor, so it is the
        Galerkin overlap of the tent basis with itself, not the testing-path
        stencil `_loading_stencil` builds: on a segment of length h carrying
        end currents a (at arc 0) and b (at arc h) the linear current
        interpolates between them and

            ∫_0^h |a(1−τ/h) + b τ/h|² dτ = h(|a|² + Re[a b̄] + |b|²)/3.

        A grounded end's tent contributes its REAL wing only (σ = 0 empties
        the image wing), which is right: the image is not metal. Lumped
        loads are not counted — they are components, not wire; their own
        watts are `lumped_load_power`, right below.
        """
        n_w = len(self.wires_polylines)
        per_wire = np.zeros(n_w, dtype=np.float64)
        if not self._loading_active:
            return 0.0, per_wire
        if omega is None:
            omega = self.omega
        geom = self._build_geometry()
        alpha = np.asarray(coeffs, dtype=np.complex128)[: geom["n_basis_total"]]

        n_seg = geom["n_segs_total"]
        ent_seg = geom["wing_seg"].reshape(-1)
        ent_rise = geom["wing_rise"].reshape(-1)
        ent_val = np.repeat(alpha, 2) * geom["wing_sigma"].reshape(-1)
        # The knot current each wing deposits at its segment's two ends: a
        # rising wing peaks at arc h, a falling one at arc 0.
        i_lo = np.zeros(n_seg, dtype=np.complex128)
        i_hi = np.zeros(n_seg, dtype=np.complex128)
        np.add.at(i_hi, ent_seg[ent_rise], ent_val[ent_rise])
        np.add.at(i_lo, ent_seg[~ent_rise], ent_val[~ent_rise])

        h = np.asarray(geom["seg_h"], dtype=np.float64)
        # |I| through libm's hypot (`_far_readout._libm(abs, ...)`), not numpy's
        # complex absolute, whose AVX-512 and AVX2 loops disagree in the last
        # bit: the WIRE LOSS line is a printed number (momwire#1479).
        int_abs_i2 = (
            h
            * (
                _libm(abs, i_lo) ** 2
                + np.real(i_lo * np.conj(i_hi))
                + _libm(abs, i_hi) ** 2
            )
            / 3.0
        )
        # zeros where switched off. `geom` goes in even though only `z_wire`
        # is read from the spec: `loading_for` ALSO resolves the lumped sites,
        # and `_lumped_site_index` needs the geometry to snap them — omitting
        # it raised `TypeError` on any solver carrying BOTH a conductivity and
        # a `lumped_loads` entry, which is every lossy loaded deck.
        r_w = np.real(_wire_loading.loading_for(self, omega, geom).z_wire)
        wire_of = self._wire_of_seg(geom)
        np.add.at(per_wire, wire_of, 0.5 * r_w[wire_of] * int_abs_i2)
        zq_loss = _wire_loading.jacket_loss_charge(self, omega)
        if zq_loss is not None:
            int_abs_di2 = _libm(abs, i_hi - i_lo) ** 2 / h
            np.add.at(per_wire, wire_of, 0.5 * np.real(zq_loss)[wire_of] * int_abs_di2)
        return float(per_wire.sum()), per_wire

    def lumped_load_power(self, coeffs):
        """Ohmic power dissipated in each LUMPED load, from a solve's coeffs
        (momwire#433, following on #427/#431).

        P_load[i] = ½·Re(Z_Li)·|I(knot_i)|², read through
        `momwire._load_power.lumped_load_power` — the one definition the
        port algebra's loads on every other family read too (momwire#1340),
        so this is razor's knot current handed to the shared readout, not a
        second formula. The same ``(total_watts, per_load_watts)``
        convention as `wire_loss_power`, but this is a
        SUM over the loads' own delta terms, not a physical integral over
        the wire: `_loading_stencil`'s "Lumped loads are the delta case of
        the same integral" reading says a load at knot p is Z_s(l) =
        Z_L·δ(l − l_p), so its readout is one term per load, not a Gram.

        **Why `coeffs[idx]` is already I(knot) in amps — no wing_sigma.**
        `wire_loss_power` reconstructs current as `repeat(alpha, 2) *
        wing_sigma` because it needs each wire SEGMENT's own local-arc
        current for a per-segment integral. A knot current is a simpler
        question the tent basis answers directly: `_loading_stencil`
        collapses the loading integral at a lumped site because "Λ_n(l_p)
        = δ_np — a tent is 1 at its own knot and 0 at every other", i.e.
        I(l_p) = Σ_n I_n Λ_n(l_p) = I_p. The coefficient IS the nodal
        current; `wing_sigma` only re-expresses that same current in a
        segment's own arc direction for a different (segment-length)
        integral, and does not change here because |σ| = 1 on every wing a
        load can reach: an interior knot's two wings are both σ = 1; a K=2
        junction's real wing is ±1; a grounded end's side-A wing is its
        image (σ = 0, unused) and side-B — the real base segment — is ±1.
        (`_lumped_site_index` refuses K >= 3, so no other shape reaches
        here.) ±1 flips a sign that |I|² erases, so `coeffs[idx]` —
        NOT `coeffs[idx] * wing_sigma` — is exactly right, and a grounded
        load lands on its tent's diagonal at full value, the same
        convention as the feed voltage there (`_loading_stencil`).

        Two loads named at the same knot (`_apply_loading` sums both Z_L
        onto one diagonal entry) share that knot's current, so their
        shares ½·Re(Z_L1)|I|² and ½·Re(Z_L2)|I|² sum to
        ½·Re(Z_L1+Z_L2)|I|² — the series-equivalent load's own reading,
        because Re is linear. No special case is needed for it here.

        No loads configured ⇒ the structurally absent shape `(0.0, empty
        array)`, matching `wire_loss_power`'s "zeros, not a crash": there
        is no `omega` parameter because Z_L is a fixed complex constant
        from construction (`_wire_loading.normalize_lumped_loads`), unlike
        Z'_w(ω), so there is nothing to rebuild per solved wavenumber.
        That is also why the `(indices, Z_L)` resolution is taken straight
        off `_wire_loading.loading_for` — the SAME read the fill's own
        stamp used (momwire#428's "one shared resolution, four rows"), so
        a site this readout charges can never be a different knot from the
        site the matrix was bumped at, whatever `_lumped_site_index` later
        decides about snapping. `loading_for`'s ω-dependent half is the
        DISTRIBUTED one; the lumped branch it hands back does not read
        `omega` at all, so passing `self.omega` here is a formality, not a
        claim about when this readout is valid.

        ONE solve's coefficients only: `coeffs` must be a 1-D vector, and
        a 2-D multi-port block raises rather than broadcasting. `alpha[idx]`
        on an `(n_basis, n_ports)` block is `(n_loads, n_ports)`, and the
        power expression would silently sum ONE load's watts across EVERY
        port excitation whenever `n_loads` is 1 or equals `n_ports` — a
        wrong number with a right-looking shape. `wire_loss_power` refuses
        the same input already (its `repeat`/`wing_sigma` product cannot
        line up), so this only spells that shared contract out loud rather
        than narrowing it. The check runs BEFORE the no-loads early return:
        a contract that holds only when the solver happens to be loaded is
        not a contract a caller can rely on.

        **The power-budget closure, and where razor's own gap lives.**
        Razor's rows are PATH integrals, not Galerkin projections (module
        docstring), so `Re(Z)` does not exactly satisfy the power/reaction
        theorem a Galerkin `Z` would — #427's gate notes measured this as a
        gap between ΔR_in from RE-SOLVING a loaded system and ΔR predicted
        by `wire_loss_power`/|I_feed|², ~5.4 % on all four solvers; this
        readout's own test module reproduces that comparison at 5.36 % on
        the copper (`wire_conductivity=5.8e7`) 24-segment dipole gate
        `tests/test_razor_loading.py` already runs. That gap belongs to
        `wire_loss_power` and a RE-SOLVE, not to this readout: because a
        lumped stamp is Sherman-Morrison-exact on one diagonal entry,
        `P_in − P_wire − P_lumped` equals `½·Re(I^H · Z_rad · I)` — the
        bilinear reaction power of the UNLOADED radiation matrix at the
        LOADED current — to 1.5e-15 relative, an algebraic identity
        (`Z = Z_rad + diag(Z_L)` exactly) that contributes zero error of
        its own. Whether that
        number equals the true Poynting-flux radiated power cannot be
        checked directly — momwire keeps no far-field power reader — but
        it inherits whatever razor-vs-Galerkin gap `Z_rad` itself carries,
        at roughly the distributed term's few-percent scale, not this
        readout's.
        """
        alpha = np.asarray(coeffs, dtype=np.complex128)
        if alpha.ndim != 1:
            raise ValueError(
                "lumped_load_power: coeffs must be ONE solve's coefficient "
                f"vector, got shape {alpha.shape} — a multi-port block would "
                "sum each load's watts across every excitation. Read one "
                "column at a time."
            )
        if not self.lumped_loads:
            return 0.0, np.zeros(0, dtype=np.float64)
        geom = self._build_geometry()
        idx, z_l = _wire_loading.loading_for(self, self.omega, geom).lumped
        i_knot = alpha[: geom["n_basis_total"]][idx]
        # The shared definition every route reads (momwire#1340): the port
        # algebra's loads and these are the same ½·Re(Z_L)·|I|².
        return _load_power.lumped_load_power(z_l, i_knot)

    def compute_impedance_swept(self, k_array):
        """Drive-point impedance(s) over a batch of wavenumbers.

        Same return convention as `compute_impedance` (scalar per k with
        one feed, `(n_k, n_feeds)` with several), stacked over `k_array`
        into shape `(n_k,)` / `(n_k, n_feeds)`. Shares every k-independent
        piece of the fill — geometry, the wing/path stencils, and the
        closed-form static segment moments — across the sweep via
        `_assemble_Z_prepare`, so only the smooth kernel remainder and the
        jωμ / 1/jωε prefactors (ω = c·k) are recomputed per k; each k still
        gets its own dense solve.
        """
        k_array = np.asarray(k_array, dtype=np.float64)
        refuse_undriven(self._port_voltages())  # momwire#1164, before any fill
        if self._rotational_map is not None:
            # The sector routes (momwire#2323): one sector fill and solve per
            # k, as `_rotational_symmetry.compute_impedance_swept` loops.
            n_p = self._port_count()
            out = np.empty((k_array.shape[0], n_p), dtype=np.complex128)
            with self._k_restored():
                for i, kk in enumerate(k_array):
                    self._checkpoint()
                    self._set_k(float(kk))
                    out[i] = np.atleast_1d(_razor_sector.compute_impedance(self)[0])
            return _point_gap.advised_swept(
                self,
                out[:, 0] if len(self.feeds) == 1 else out,
                k_array,
                ("feeds", "node_gaps"),
            )
        geom = self._build_geometry()
        self._refuse_coincident_segments(geom)
        self._checkpoint()
        prepared = self._assemble_Z_prepare(geom)

        cols = self._port_columns(geom)
        rhs = cols @ self._port_voltages()

        voltages = self._port_voltages()
        feed_currents = np.empty((k_array.shape[0], cols.shape[1]), dtype=np.complex128)
        for i, k in enumerate(k_array):
            self._checkpoint()
            k = float(k)
            Z = self._assemble_Z_from_prepared(geom, prepared, k, self.c * k)
            with _lapack.mixed_lu_scope(self._mixed_lu):
                coeffs = _bspline._lu_solve(Z, rhs, overwrite_a=True)
            feed_currents[i] = cols.T @ coeffs

        z_per_feed = port_impedances(voltages[None, :], feed_currents)
        return _point_gap.advised_swept(
            self,
            z_per_feed[:, 0] if len(self.feeds) == 1 else z_per_feed,
            k_array,
            ("feeds", "node_gaps"),
        )

    def _port_solutions_swept(self, k_array):
        """Per-k `PortSolution` generator behind `compute_y_matrix_swept` and
        `compute_port_solution_swept` (momwire#252, #429 rank-9).

        Shares the k-independent fill work the same way
        `compute_impedance_swept` does: geometry, the wing/path stencils and
        the closed-form static segment moments are built ONCE via
        `_assemble_Z_prepare` and replayed at every k through
        `compute_port_solution(prepared=...)`, which is exactly the
        composition `_assemble_Z` documents — prepare once, finish per k —
        so this loop cannot diverge from calling `compute_port_solution()`
        fresh at every point. The old hand-rolled `compute_y_matrix_swept`
        this replaces did the identical fill-and-solve inline; routing it
        through the single-k entry point instead means the swept Y and the
        stacked single-k Y are the SAME code path evaluated in a loop, not
        two copies of the port algebra that could drift apart (the
        sharing-audit #429 rank-9 finding this closes).

        `self.k` is the mutated frequency `compute_port_solution` reads
        implicitly (matching `compute_impedance` / `compute_y_matrix`'s own
        convention — it derives omega as `self.c * self.k`, so `self.omega`
        never has to be read); `_set_k` / `_k_restored`
        (`_SweptPortSolutions`) rebind the whole frequency triple per k and
        put it back — including on an exception or an abandoned generator —
        so a caller who only consumes part of the sweep leaves the instance
        exactly as it found it.
        """
        k_array = np.asarray(k_array, dtype=np.float64)
        geom = self._build_geometry()
        self._refuse_coincident_segments(geom)
        self._checkpoint()
        # The sector routes read no square stencils (momwire#2323).
        prepared = (
            None if self._rotational_map is not None else self._assemble_Z_prepare(geom)
        )
        with self._k_restored():
            for kk in k_array:
                self._checkpoint()
                self._set_k(float(kk))
                yield self.compute_port_solution(prepared=prepared)
