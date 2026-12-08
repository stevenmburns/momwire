"""Designed near-interface evaluation of the transmitted family — the
crossing serve's kernel layer (momwire#524 phase 2).

The six scalars {U_T, V_T, W_T, ∂zW_T, ∂z∂z′V_T, ∂z′W_T} evaluated at ONE
(ρ, z, z′) each, with the corner z, z′ → 0, ρ → 0 reached by DESIGN, not
clamp (`scratch` derivation `DERIVATION-NEAR-INTERFACE.md`, pinned by its
probes 21–22 to machine class including the corner):

  head [0, 1.1K]   : the shipped first-quadrant detour (`_head`) — branch
                     points + transmitted pole handled as production does;
  mid  [1.1K, 8K]  : real-axis adaptive Gauss (smooth, pole/cut-free);
  tail [8K, ∞)     : rotated rays λ = Λ + t·e^{±jπ/4}. ρ = 0 uses one
                     up-ray (J₀ = 1); ρ > 0 splits J₀ into Hankel halves,
                     H1 up / H2 down. |integrand| ~ e^{−t(s+ρ)/√2} —
                     uniform through the corner, z′ = 0 and z = 0 exact.

Two scope guards ride the tail (both measured on the high-σ adjudication
ladder, neither moving anything pinned):

  * exact-underflow ray panels count as QUIET — at σ-class |k_m| the whole
    tail can underflow e^{−1330} to exactly 0.0 for far pairs, and an
    all-zero panel is the tail being zero, not a stall;
  * the far-pair kill cap λ ≤ 60/s — beyond it the integrand is e^{−60}
    of the total, dead range the adaptive head/mid would otherwise grind
    at full depth. Inactive for every near-interface pair.

This module deliberately has no grid: every value is a direct contour
evaluation, because the corner cannot be interpolated from a grid that
must exclude it. Two ROUTES evaluate that same integrand on that same
path and differ only in where the panels come from (momwire#895):

  point   : `six_point` (or its C++ twin) — panels chosen adaptively per
            (ρ, z, z′) triple, O(ms)/point;
  column  : `six_columns` (or its C++ twin) — panels fixed ONCE per ρ
            column and shared by every (z, z′) in it, converged for the
            column's smallest s, O(µs)/point after the column's setup.

Each route has a C++ twin and each twin is the twin of ITS OWN numpy walk,
gated against it and against nothing else (momwire#680 U2, #899 item 1);
both live in `_near_interface_accel` behind their own capability flags, and
`MOMWIRE_NEAR_INTERFACE_FORCE_NUMPY` turns both off together, because
"the numpy walks are the machine" is one question and not two. The column
twin carries the RULE as well as the sum — a third of the numpy column
route's wall is `_column_rule` + `_column_factors` — and it parallelises
across columns, which is where the column route's thread scaling comes
from (the numpy one has none; momwire#898 is why).

The column route is not an approximation and not a grid: in `_core` the
only z and z′ dependence is e^{γ₋z′ − γ₊z} and the only ρ dependence is
the Bessel / Hankel factor, so a column shares the path, the nodes, the
weights, the path derivative AND the Bessel factor exactly, and a point is
one exponential per node plus a (6 × K)·K product. The corner is served by
the same contour as everything else, which is why it does not bite.

Measured (#895): every point of a real crossing set sits in a column of
≥ 32 mast heights, so on BLE 45 ft the route runs 17.9× (N = 4)
and 19.3× (N = 16) the C++ point twin over the same unique triples,
single-threaded — 47 µs/point against 0.84 ms — for the same impedance to
every printed digit.

Convention gate: e^{+jωt}, ε̃ = ε_r − jσ/ωε₀, asserted at import.
"""

from __future__ import annotations

import collections
import contextlib
import contextvars
import functools
import os
import threading

import numpy as np
from threadpoolctl import ThreadpoolController

from . import _accel, _cancel, _features, _thread_policy
from ._quadrature import leggauss
from ._sommerfeld_below import _adaptive_segment, _head
from ._sommerfeld_transmitted import (
    _ADAPT_DEPTH,
    _DETOUR,
    _GW,
    _GX,
    _bessel_j0_j1x,
    _gamma,
    k_medium,
)

# The C++ twin (momwire#680 U2) is optional; this walk is the reference.
#
# Imported through `_accel` rather than directly (momwire#1032) so it comes
# from the SAME instruction-set variant `_accelerators` did. The two are
# separate .so files: pairing an AVX2 one with an SSE2 one would fault on
# exactly the CPU the split exists for, and it would fault from the module
# nobody was looking at. `import_companion` returns None on a pure-Python
# install exactly as the old `except ImportError` did.
_nia = _accel.import_companion("_near_interface_accel")

# The hash grouping (momwire#1224, `_accel_factorize.cpp`): the dedups'
# first-appearance classes in one pass instead of a lexsort. Flagged on its
# OWN symbol, as `razor_fill_742` is: a .so built before it exports
# everything else and not this. `_FACTORIZE = False` takes the sorted numpy
# spelling, the reference the kernel is gated against
# (tests/test_factorize_1224.py); the answer is integers that depend only
# on the equality classes, so the two agree exactly, not to a tolerance.
_HAVE_FACTORIZE_ACCEL = _accel.acc is not None and bool(
    getattr(_accel.acc, "exact_factorize_1224", False)
)
_FACTORIZE = True
# `TripleMemo`'s store on the same kernel (its `TripleTable`); False keeps
# the sorted runs, the reference the table is gated against.
_HASH_MEMO = True
# The kernel numbers groups in 32 bits.
_FACTORIZE_MAX_ROWS = 2**31 - 2


_HAVE_ROW_GROUPS_ACCEL = _accel.acc is not None and bool(
    getattr(_accel.acc, "row_groups_1224", False)
)


def _row_groups():
    """A fresh `RowGroups` (the hash kernel's running first-appearance
    grouping of (n, 3) rows fed a part at a time), or None when it cannot
    serve -- the caller then dedups each part and merges."""
    if not (_FACTORIZE and _HAVE_ROW_GROUPS_ACCEL):
        return None
    return _accel.acc.RowGroups()


def _factorize(cols, *, ints=False):
    """`(first, inverse)` of the rows of equal-length 1-D columns (1 to 3)
    by the hash kernel -- groups by exact equality in first-appearance
    order, `first` ascending -- or None when it cannot serve (no kernel,
    `_FACTORIZE` off, or too many rows), for the caller's sorted spelling.
    Float columns group under `!=` (-0.0 with 0.0, a NaN row alone), int
    columns by value."""
    if not (_FACTORIZE and _HAVE_FACTORIZE_ACCEL):
        return None
    if cols[0].shape[0] > _FACTORIZE_MAX_ROWS:
        return None
    if ints:
        return _accel.acc.factorize_ints(list(cols), cancel_flag=_cancel.ptr())
    return _accel.acc.factorize_rows(list(cols), cancel_flag=_cancel.ptr())


KEYS = ("U", "V", "W", "dzW", "dzpV", "dzpW")
# The table layer's WIDTH (momwire#1221). Everything that stores or moves the
# kernels as rows — `TripleMemo`, `ProductMemo`, the scatters, the sheets —
# sizes itself from `KEYS` rather than from a literal six, so the
# point-observer surfaces a later stage adds (#1220 stage 2: dρV_T, dzV_T,
# dρW_T) join by appending here and to the evaluators, with no edit to the
# memo or the sheet. `KEY_RPOW` is each kernel's power of R, the factor a
# sheet tabulates it times (the potentials fall as 1/R, their derivatives as
# 1/R^2); it is per key so a new key states its own. The point family
# (`POINT_KEYS`, momwire#1224) was kept out of this tuple -- it has its own
# twin and memo-free route -- and joins the sheets as a second FAMILY instead
# (`_SHEET_FAMILIES`), at its own width and R powers on the same grid.
N_KEYS = len(KEYS)
KEY_RPOW = (1, 1, 1, 2, 2, 2)
if len(KEY_RPOW) != N_KEYS:  # pragma: no cover - a module-level invariant
    raise AssertionError("KEY_RPOW needs one power per KEYS entry")
_LAM_MULT = 8.0
_RAY = np.exp(1j * np.pi / 4.0)
_MAX_RAY_PANELS = 90
_FAR_PAIR_KILL = 60.0

# Column-rule resolution: each seeded interval (`_sub_seed`) is split into
# 2^p fixed Gauss panels. p carries no structure — `_sub_seed` does — so it
# is pure margin, and the measured margin at p = 0 is already four decades:
# the #680 ledger reads 1.5e-15 against the reference walk, a 240-point
# random ladder over 1.8–50 MHz, ε_r 1.5–30, σ 1e-4–5, ρ 1e-5–60 m reads
# 2.0e-11 worst, and BLE N = 4/16 whole-deck reads 2.1e-14 against the C++
# twin. p = 1 costs 2.3× the wall and moves none of those numbers, which is
# what the converged-pair gate says: the rule is converged AT p = 0.
_COLUMN_P = 0

# Where a column's Hankel rays start (momwire#1595 D1). The real-axis mid,
# [a_head, lam_top], is sub-seeded at one J0 oscillation per interval
# (`_sub_seed`), so its node count grows LINEARLY with rho: 72 nodes at
# rho = 0.5 m, 14,736 at 500 m (14 MHz, soil 13 / 0.005), where Ward AE6TY's
# 1 km probe spends its fill (momwire#1582). Every singularity of the
# integrand -- the gamma_p / gamma_m branch points and the transmitted pole --
# sits below a_head = 1.1 max(k_p, |k_m|), and the cuts run off toward the
# imaginary axis, so the +-45 degree wedge from a_head holds none of them and
# the tail's Hankel split can start THERE: J0 = (H1 + H2) / 2, H1 decaying on
# the up-ray and H2 on the down-ray as e^{-t (s + rho) / sqrt 2}. The rays'
# panels are sized by (s + rho) alone, so the column's K stops depending on
# rho's oscillation count: 21,720 -> 3,480 nodes at 619 m.
#
# Gated on rho * a_head because the split is a CANCELLATION where the
# Hankel argument is small: H1 and H2 are each ~(2j/pi) ln near zero and
# J0 is their small difference. Measured against `six_point` at rtol 1e-13
# (AK scratch/table-feasibility-1595/probe_d1.py): no change in the worst
# error down to a threshold of 0.1, over 80 near-node columns (rho 1e-3 to
# 0.6 m, s 1e-4 to 0.5 m) and 100 Slant / long-wire columns (rho 0.3 m to
# 1 km); the worst column fell from 8.3e-10 to 8.6e-11. 1.0 is that with a
# decade of margin: rho >~ 0.8 m at 14 MHz on that soil.
_RAYS_FROM_HEAD = 1.0

# The TAIL rays' Gauss order per panel (momwire#1595 D2). The rule was built
# on the adaptive walk's 24-point `_GX` / `_GW` everywhere, and `_COLUMN_P`'s
# note already says p = 0 carries four decades of margin. On the rays the
# margin is in the ORDER too: the integrand there is smooth and decaying
# (e^{-t (s + rho) / sqrt 2}, no branch point or pole on the path), so 16
# points per geometric panel pass every gate in tests/
# test_near_interface_columns_895.py (the eps = 1 identity, the p / p+1
# converged pair at 1e-12, the ledger) where 12 already fails one.
# The HEAD and MID keep 24: tried at 16, the eps = 1 head -- where gamma_p
# and gamma_m coincide -- reads p / p+1 at 2.2e-9 against the 1e-12 gate.
# The tail is 384 of a near-node column's 816 nodes, so this is 128 nodes
# off every column with rho > 0, on every CPU. The C++ twin carries the same
# 16 numbers (MW_TAIL_GX / MW_TAIL_GW in _near_interface_columns_inline.h),
# copied from this frozen table (`_quadrature.leggauss`, the same numbers
# as `_leggauss_table.h`) so the two rules agree bit for bit.
_COLUMN_NG = 16
_COLUMN_GX, _COLUMN_GW = leggauss(_COLUMN_NG)

# The steepest-descent route for FAR columns (momwire#1595 D1b). With
# lam = k_p sin w and gamma_p = j k_p cos w (analytic in w), the H0^(2) half of
# the J0 integral carries the phase e^{-j k_p R cos(w - theta)}, R = hypot(rho,
# z), theta = atan2(rho, z): one saddle at w = theta, and on the path
# cos(w - theta) = 1 - j s^2 the integrand is a Gaussian e^{-k_p R s^2}. A
# column 640 m from a probe 770 m up (Ward AE6TY's, momwire#1582) needs ~100
# nodes there against ~3,900 on the head / mid / tail rule, which has to
# resolve ~140 J0 oscillations of a non-decaying propagating band.
#
# Two singularities can sit near that path, and both are removed exactly,
# so one fixed node count serves every soil and angle (no fallback, so no
# cost cliff when an observation point moves):
#   * the Zenneck pole (k_m^2 gamma_p + k_p^2 gamma_m = 0), within the
#     Gaussian's width of the saddle for high-contrast ground at grazing:
#     subtracted (Van der Waerden) with its residue from a contour integral
#     round it, and added back as the Faddeeva function;
#   * k_m's branch cut, which the path passes on the left of when the ground
#     is near lossless: the jump of gamma_m integrated down the cut (the
#     keyhole), as extra nodes on the cut's two sides.
# Measured against `six_point` at rtol 1e-14 (AK scratch/d1b-sdp): six soils
# (eps 1 to sea 80 / 5) x 3.6 / 14 / 29.7 MHz x k_p R 30..3000 x theta
# 10..89.9 deg x z' -0.1 / -1 m, k_p rho >= 20: worst 4e-12.
# below k_p R = 30 the propagating band is a few oscillations: nothing to win
_SDP_KR_MIN = 30.0
_SDP_KRHO_MIN = 20.0  # and k_p rho at least this (H0's large-argument side)
_SDP_SPREAD = 2.0  # members' theta within this many Gaussian widths of the path's
_SDP_N = 96
_SDP_NCUT = 32
_SDP_TAIL = 60.0  # the Gaussian run out to e^{-60}, the rule's own dead-range constant
_SDP_CUT_T = 80.0  # the keyhole run down to e^{-80 / rho * rho}
_SDP_A_MAX = 6.0  # a pole further than this many Gaussian widths is not subtracted
_SDP = True

# Largest (nz × K) exponential block a column materialises at once. K grows
# with ρ (one panel per J₀ oscillation), so a long-radial column times a tall
# mast is the shape that would allocate hundreds of MB in one go. Rows are
# independent, so chunking z is invisible to the answer.
_COLUMN_Z_CHUNK = 1 << 22

# The twins' capability flags — each its OWN symbol (`near_interface_680`,
# `near_interface_columns_899`), never a shared one: a .so built at an earlier
# arc exports the #568 entries but not the point twin's, and one built between
# the two arcs exports the point twin's but not the column twin's. A shared
# flag would claim a contract it cannot serve.
_HAVE_NEAR_INTERFACE_ACCEL = _nia is not None and bool(
    getattr(_nia, "near_interface_680", False)
)
_HAVE_NEAR_INTERFACE_COLUMNS_ACCEL = _nia is not None and bool(
    getattr(_nia, "near_interface_columns_899", False)
)
# The point-observer column twin (momwire#1224): its own extension (the xsf
# headers cannot link twice into one module) and its own flag.
_nipa = _accel.import_companion("_near_interface_point_accel")
_HAVE_POINT_COLUMNS_ACCEL = _nipa is not None and bool(
    getattr(_nipa, "point_columns_1224", False)
)

# momwire#1441 step 3: the column rule's Bessel pairs and spectral factors run
# four nodes at a time, the same floats as the scalar walk
# (tests/test_somm_lanes_1441.py). False passes `lanes=False`, the reference;
# tests flip it, nothing else should.
_SIX_COLUMNS_LANES = True


def _point_sdp_kw():
    """`near_interface_point_columns`' steepest-descent switch (momwire#1653),
    for a binding that has it."""
    if not _SDP and _nipa is not None and hasattr(_nipa, "point_columns_sdp_1653"):
        return {"sdp": False}
    return {}


# momwire#1860 L1, the opt-in feature `factored_columns` (`_features`, reach
# 1, native): a grid-shaped column -- few distinct z and z' over many members,
# the coaxial rod x vertical column of a buried rod under a vertical -- takes
# each exponential factor once per distinct value (`mw899::Grid` in
# `_near_interface_core.cpp`). A solver asked for it sets this around its
# fill (`factored_columns_scope`); off, the default, the twin is called as
# before and answers bit for bit as before.
_FACTORED_COLUMNS: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "momwire_factored_columns", default=False
)


@contextlib.contextmanager
def factored_columns_scope(on):
    """Run the body with the factored column route on (`on` truthy) or off."""
    token = _FACTORED_COLUMNS.set(bool(on))
    try:
        yield
    finally:
        _FACTORED_COLUMNS.reset(token)


# momwire#1860 L2, the opt-in feature `height_sheet_recal` (`_features`, reach
# 1, python): the height census at the measured worth of a horizontal wire's
# rows, and heights a few ulp apart taken as one sheet (`_census`,
# `_SHEET_HEIGHT_LONE_WORTH`, `_SHEET_HEIGHT_SNAP_ULPS`). A solver asked for it
# sets this around its fill (`height_sheet_recal_scope`); off, the default,
# `sheet_plan` decides as before, bit for bit.
_HEIGHT_SHEET_RECAL: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "momwire_height_sheet_recal", default=False
)


@contextlib.contextmanager
def height_sheet_recal_scope(on):
    """Run the body with the recalibrated height census on (`on` truthy) or
    off."""
    token = _HEIGHT_SHEET_RECAL.set(bool(on))
    try:
        yield
    finally:
        _HEIGHT_SHEET_RECAL.reset(token)


# momwire#1956, the opt-in feature `crossing_sheet_retune` (`_features`,
# reach 1, python): the census's build weights retuned
# (`_SHEET_RETUNE_BUILD_WEIGHT`, `_SHEET_RETUNE_HEIGHT_WEIGHT`). A solver asked
# for it sets this around its fill; off, the default, the shipped weights.
_CROSSING_SHEET_RETUNE: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "momwire_crossing_sheet_retune", default=False
)


@contextlib.contextmanager
def crossing_sheet_retune_scope(on):
    """Run the body with the retuned sheet build weights (`on` truthy) or
    the shipped ones."""
    token = _CROSSING_SHEET_RETUNE.set(bool(on))
    try:
        yield
    finally:
        _CROSSING_SHEET_RETUNE.reset(token)


# momwire#1980: the scopes above (four; bs2's keyed cross family, momwire#2237
# step 6, is not one of them: it is `pair_reuse`, which the solver hands the
# crossing fill as `CrossingContext.cross_keyed`), set in ONE place
# for every buried route. A solver's fill entry is decorated with
# `under_levers`, which opens all of them around it at the solver's own
# choices (`solver_levers`): a lever
# is on only where the solver's family honours it in the feature registry
# (`_features.Feature.solvers`) AND the solver resolved it on
# (`self._<name>`, `_features.bind`). The sinusoidal and sinusoidal-Galerkin
# families honour none of them today, so their fills run with every lever
# explicitly off -- the state the contextvars' defaults gave them before,
# bit for bit. Turning one on for a family is a registry edit plus the
# constructor's kwarg (the maintainer's call, after a same-machine base vs
# change measurement against the lever's declared drift).
LEVERS = (
    "factored_columns",
    "height_sheet_recal",
    "crossing_table",
    "crossing_sheet_retune",
)


def solver_levers(solver):
    """``{lever: on}`` for every name in `LEVERS`, as `solver` fills: on
    only where its family (`FEATURE_SOLVER`) honours the lever and the
    instance has it on. A solver of no registered family has every lever
    off."""
    kind = getattr(solver, "FEATURE_SOLVER", None)
    return {
        name: bool(
            kind is not None
            and _features.honours(name, kind)
            and getattr(solver, f"_{name}", False)
        )
        for name in LEVERS
    }


@contextlib.contextmanager
def levers_scope(levers):
    """Run the body (one fill) under `levers`, ``{lever: on}`` naming every
    lever in `LEVERS` (`solver_levers`)."""
    if set(levers) != set(LEVERS):
        raise ValueError(f"levers_scope needs exactly {LEVERS}, got {sorted(levers)}")
    with (
        factored_columns_scope(levers["factored_columns"]),
        height_sheet_recal_scope(levers["height_sheet_recal"]),
        crossing_table_scope(levers["crossing_table"]),
        crossing_sheet_retune_scope(levers["crossing_sheet_retune"]),
    ):
        yield


def under_levers(method):
    """Decorate a solver's fill entry so its body runs under the solver's
    near-interface levers (`levers_scope` of `solver_levers`)."""

    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        with levers_scope(solver_levers(self)):
            return method(self, *args, **kwargs)

    return wrapper


def _sheet_weights():
    """The census's (plane, height) build weights: the retuned pair inside a
    `crossing_sheet_retune_scope`, else the shipped `_SHEET_BUILD_WEIGHT`,
    `_SHEET_HEIGHT_WEIGHT` (read at call time, the tests' handle)."""
    if _CROSSING_SHEET_RETUNE.get():
        return _SHEET_RETUNE_BUILD_WEIGHT, _SHEET_RETUNE_HEIGHT_WEIGHT
    return _SHEET_BUILD_WEIGHT, _SHEET_HEIGHT_WEIGHT


# momwire#1860 L5, the opt-in feature `crossing_table` (`_features`, reach 1,
# native): the crossing rows a fill would send to the column twin are read
# instead from ONE table per frequency, the approach of the NEC-4 theory
# manual sec. 5.1.3 at a finer grid and a higher order. The grid is uniform
# and fixed in free-space wavelengths -- rho in [0, 0.5], z in [0, 0.25],
# |z'| in [0, 0.06], spacing 1/100 (1/200 in z') -- so its node count (51 x
# 26 x 13) does not depend on the deck, and it has no refinement: the part
# singular at the corner rho = z = z' = 0 is taken out in closed form before
# storing and put back on reading (`_crossing_table_inline.h` has the forms
# and their derivation; they are this module's own expansion, not the
# manual's), and the remainder is stored times R, which then goes to zero at
# the corner. Read tricubically. Rows outside the extents stay with the twin.
#
# Measured (momwire#1860, Skylake, against the exact route): printed Zin moves
# <= 0.12 ohm on the EFHW decks (~6 kohm), 0.05 ohm on d3_hub, 0.04 ohm on the
# Beverage; diag(Z^-1) <= 1e-3 relative. Coarse by design: the accuracy class
# Steve accepted ("lambda/100"), not the twin's.
#
# Whether a fill takes it is decided on what the fill asks, never on what is
# cached (`_CrossingFill`): a call's twin rows inside the extents are counted
# at their cost (a column setup is `_CROSSING_TABLE_SETUP` members), and when
# one call's pass the build's own cost (a column per rho node, each node
# `_CROSSING_TABLE_NODE` members) the table serves that call's rows and every
# later call's in the fill. A fill with few crossing rows keeps the twin throughout. Off,
# the default, the twin is called exactly as before.
#
# The weights are fitted (Skylake, T1, the dumped column calls of eight
# fills): twin wall = 0.13 ms a column + 1.9 us a member, so a setup is ~68
# members; the build (51 columns, 17,238 nodes, factored) is 43 ms, ~1.1
# members a node past its setups. The Beverage's crossing rows inside the
# extents come to less than the build, and it keeps the twin.
_CROSSING_TABLE_D = 0.01
_CROSSING_TABLE_ZFAC = 0.5
_CROSSING_TABLE_EXTENT = (0.5, 0.25, 0.06)
_CROSSING_TABLE_SETUP = 68.0
_CROSSING_TABLE_NODE = 1.1
_CROSSING_TABLE_CACHE_MAX = 8
_CROSSING_TABLE_CACHE = collections.OrderedDict()
_CROSSING_TABLE_LOCK = threading.Lock()
# Route proof: rows the table served and rows inside it the twin kept, tables
# built, fills that took it.
_CROSSING_TABLE_STATS = dict.fromkeys(
    ("table_rows", "kept_rows", "tables_built", "fills_taken"), 0
)


class _CrossingFill:
    """Whether one fill has taken the table."""

    __slots__ = ("taken",)

    def __init__(self):
        self.taken = False


_CROSSING_TABLE: contextvars.ContextVar[_CrossingFill | None] = contextvars.ContextVar(
    "momwire_crossing_table", default=None
)


def _have_crossing_table():
    return _nia is not None and hasattr(_nia, "crossing_table_1860")


@contextlib.contextmanager
def crossing_table_scope(on):
    """Run the body (one fill) with the crossing table on (`on` truthy) or
    off."""
    token = _CROSSING_TABLE.set(
        _CrossingFill() if on and _have_crossing_table() else None
    )
    try:
        yield
    finally:
        _CROSSING_TABLE.reset(token)


def crossing_table_grid(k_p):
    """The table's spacing h (3,) in metres and node counts n (3,) at k_p."""
    lam0 = 2.0 * np.pi / float(k_p)
    step = np.array(
        [_CROSSING_TABLE_D, _CROSSING_TABLE_D, _CROSSING_TABLE_D * _CROSSING_TABLE_ZFAC]
    )
    n = np.array(
        [int(round(e / s)) + 1 for e, s in zip(_CROSSING_TABLE_EXTENT, step)],
        dtype=np.intp,
    )
    return step * lam0, n


def _crossing_table_vals(k_p, k_m, lam_mult):
    """The cached table at (k_p, k_m): (h, n, vals). A node's value depends
    on its key alone, so sharing it across fills cannot move a bit."""
    h, n = crossing_table_grid(k_p)
    key = (
        float(k_p),
        complex(k_m),
        float(lam_mult),
        int(_COLUMN_P),
        float(_DETOUR),
        _CROSSING_TABLE_D,
        _CROSSING_TABLE_ZFAC,
        _CROSSING_TABLE_EXTENT,
    )
    with _CROSSING_TABLE_LOCK:
        vals = _CROSSING_TABLE_CACHE.pop(key, None)
        if vals is None:
            vals = np.asarray(
                _nia.crossing_table_build(
                    float(k_p),
                    complex(k_m),
                    h,
                    n,
                    float(lam_mult),
                    int(_COLUMN_P),
                    float(_DETOUR),
                    _table_threads(),
                    _GX,
                    _GW,
                    cancel_flag=_cancel.ptr(),
                )
            )
            _CROSSING_TABLE_STATS["tables_built"] += 1
        _CROSSING_TABLE_CACHE[key] = vals
        while len(_CROSSING_TABLE_CACHE) > _CROSSING_TABLE_CACHE_MAX:
            _CROSSING_TABLE_CACHE.popitem(last=False)
    return h, n, vals


def crossing_singular(rho, z, zp, k_p, k_m):
    """The closed-form part the table takes out, (m, 6): the numpy walk of
    `mw1860::crossing_singular` (`_crossing_table_inline.h`)."""
    rho, z, zp = (np.asarray(a, dtype=float) for a in (rho, z, zp))
    s = z - zp
    R = np.hypot(rho, s)
    al = float(k_p) ** 2
    be = complex(k_m) ** 2
    tot = al + be
    A = 2.0 / tot
    C = (be - al) / tot
    tau = 0.5 * (al * z - be * zp)
    L = -np.log(s + R)
    c3 = 0.5 * tau * tau + al * be / tot - 0.5 * tot
    tL = tau * L
    return np.stack(
        [
            1.0 / R + tL,
            A / R + A * tL,
            C * L,
            -C / R - C * tL,
            -A * (2.0 * s * s - rho * rho) / R**5 - A * (tau * s / R**3 + c3 / R),
            C / R + C * tL,
        ],
        axis=1,
    )


def crossing_table_lookup_numpy(k_p, k_m, h, n, vals, rho, z, zp):
    """The numpy walk of `crossing_table_lookup`: tricubic in R (f - S) on
    the uniform grid, divided by R, plus S."""
    rho, z, zp = (np.asarray(a, dtype=float) for a in (rho, z, zp))

    def stencil(t, hh, nn):
        u = t / hh
        i = np.clip(np.floor(u).astype(np.intp) - 1, 0, nn - 4)
        x = u - i
        w = np.stack(
            [
                -(x - 1.0) * (x - 2.0) * (x - 3.0) / 6.0,
                x * (x - 2.0) * (x - 3.0) / 2.0,
                -x * (x - 1.0) * (x - 3.0) / 2.0,
                x * (x - 1.0) * (x - 2.0) / 6.0,
            ],
            axis=1,
        )
        return i, w

    i, wr = stencil(rho, h[0], n[0])
    j, wz = stencil(z, h[1], n[1])
    k, wp = stencil(-zp, h[2], n[2])
    g = np.zeros((rho.size, 6), dtype=complex)
    for a in range(4):
        for b in range(4):
            for c in range(4):
                w = wr[:, a] * wz[:, b] * wp[:, c]
                g += w[:, None] * vals[i + a, j + b, k + c]
    R = np.hypot(rho, z - zp)
    return g / R[:, None] + crossing_singular(rho, z, zp, k_p, k_m)


def _twin_columns(k_p, k_m, rho_c, offsets, zs, zps, lam_mult, cache=None):
    """`near_interface_six_columns` over a fill's columns, the crossing table
    serving the members inside it when the fill's scope has taken it
    (momwire#1860 L5). Off, exactly the twin's call as it always was."""
    extra = {} if cache is None else {"cache": cache}

    def twin(rc, off, z_, zp_):
        return _nia.near_interface_six_columns(
            k_p,
            k_m,
            rc,
            off,
            z_,
            zp_,
            float(lam_mult),
            int(_COLUMN_P),
            float(_DETOUR),
            _table_threads(),
            _GX,
            _GW,
            cancel_flag=_cancel.ptr(),
            **extra,
            **_columns_lanes_kw(),
        )

    fill = _CROSSING_TABLE.get()
    if fill is None:
        return twin(rho_c, offsets, zs, zps)
    h, n = crossing_table_grid(k_p)
    lim = h * (n - 1)
    sizes = np.diff(offsets)
    col = np.repeat(np.arange(sizes.size), sizes)
    rho = np.asarray(rho_c, dtype=float)[col]
    inside = (rho <= lim[0]) & (zs <= lim[1]) & (-zps <= lim[2])
    n_in = int(np.count_nonzero(inside))
    if not fill.taken:
        # A call takes the table on its OWN work inside the extents: what an
        # earlier call already spent on the twin is spent, and counting it
        # took the table for a late call that a build did not pay for
        # (aca_vertical_screen under nec5-bs2: 816 rows for a 40 ms
        # build). Once a call has taken it, the fill keeps it.
        cost = 0.0
        if n_in:
            cols_in = int(
                np.count_nonzero(np.bincount(col[inside], minlength=sizes.size))
            )
            cost = cols_in * _CROSSING_TABLE_SETUP + n_in
        if n_in and cost >= n[0] * _CROSSING_TABLE_SETUP + _CROSSING_TABLE_NODE * float(
            np.prod(n)
        ):
            fill.taken = True
            _CROSSING_TABLE_STATS["fills_taken"] += 1
        else:
            _CROSSING_TABLE_STATS["kept_rows"] += n_in
            return twin(rho_c, offsets, zs, zps)
    if not n_in:
        return twin(rho_c, offsets, zs, zps)
    h, n, vals_t = _crossing_table_vals(k_p, k_m, lam_mult)
    out = np.empty((zs.size, N_KEYS), dtype=np.complex128)
    out[inside] = _nia.crossing_table_lookup(
        float(k_p),
        complex(k_m),
        h,
        n,
        vals_t,
        np.ascontiguousarray(rho[inside]),
        np.ascontiguousarray(zs[inside]),
        np.ascontiguousarray(zps[inside]),
        _table_threads(),
    )
    _CROSSING_TABLE_STATS["table_rows"] += n_in
    rest = ~inside
    if rest.any():
        cnt = np.bincount(col[rest], minlength=sizes.size)
        keep = cnt > 0
        off2 = np.zeros(int(keep.sum()) + 1, dtype=np.intp)
        off2[1:] = np.cumsum(cnt[keep])
        out[rest] = twin(
            np.ascontiguousarray(np.asarray(rho_c, dtype=float)[keep]),
            off2,
            np.ascontiguousarray(zs[rest]),
            np.ascontiguousarray(zps[rest]),
        )
    return out


def _columns_lanes_kw():
    """`near_interface_six_columns`' lanes and steepest-descent switches, for
    a binding that has them, and its factored route (`grid`) when the
    caller's scope asks for it."""
    kw = {}
    if not _SIX_COLUMNS_LANES and hasattr(_nia, "six_columns_lanes_1441"):
        kw["lanes"] = False
    if not _SDP and hasattr(_nia, "six_columns_sdp_1595"):
        kw["sdp"] = False
    if _FACTORED_COLUMNS.get() and hasattr(_nia, "six_columns_grid_1860"):
        kw["grid"] = True
    return kw


# The tests' handle on the dispatch — parity gates drive BOTH machines inside
# one process. `MOMWIRE_NEAR_INTERFACE_FORCE_NUMPY` is the whole-run switch (a
# timing comparison, a bisect); `monkeypatch.setattr(ni, "_FORCE_NUMPY", True)`
# is the per-test one. `_use_near_interface_accel` reads both at CALL time.
_FORCE_NUMPY = bool(os.environ.get("MOMWIRE_NEAR_INTERFACE_FORCE_NUMPY"))

# The route `designed_tables` fills through (momwire#895). Same switch shape
# as `_FORCE_NUMPY` one level up: `MOMWIRE_NEAR_INTERFACE_ROUTE` is the
# whole-run spelling (a timing comparison, a bisect),
# `monkeypatch.setattr(ni, "_ROUTE", "point")` the per-test one, and both are
# read at CALL time. `point` selects the per-point walk — the C++ twin when
# built, else `six_point` — which is also the parity gates' reference.
_ROUTES = ("column", "point")
_ROUTE = os.environ.get("MOMWIRE_NEAR_INTERFACE_ROUTE", "column")


def _use_near_interface_accel():
    """The C++ walk twin serves when built and not forced off."""
    return _HAVE_NEAR_INTERFACE_ACCEL and not _FORCE_NUMPY


def _use_column_accel():
    """The C++ COLUMN twin serves the column route when built and not forced
    off. Same switch as the point twin's, deliberately: `_FORCE_NUMPY` means
    "the numpy walks are the machine", and a timing comparison or a bisect
    that turned off one twin and not the other would answer neither
    question."""
    return _HAVE_NEAR_INTERFACE_COLUMNS_ACCEL and not _FORCE_NUMPY


def _use_column_route():
    """The fixed per-column rule serves unless the point route is asked for.

    An unrecognised spelling REFUSES rather than falling back: a typo in the
    whole-run env switch would otherwise silently select the route it was
    set to avoid, which is exactly the bisect this switch exists for.
    """
    if _ROUTE not in _ROUTES:
        raise ValueError(
            f"near-interface route {_ROUTE!r} is not one of {_ROUTES} "
            "(MOMWIRE_NEAR_INTERFACE_ROUTE)"
        )
    return _ROUTE == "column"


# The BLAS pool is held to the PHYSICAL core count for the length of a
# column fill (momwire#898). The column route's only BLAS call is the small
# (nz × K)·(K × 6) complex gemm per column; OpenBLAS threads it across the
# logical count, and the pool then SPINS after the call on the hyperthread
# siblings of the core running the next column's numpy / scipy work (the
# exponential, the Bessel and Hankel factors), which is where the route's
# time goes. Measured on a 4c/8t box, one 109-z column: BLAS limited to 1,
# 2 and 4 threads all read ~6 ms; 8 reads ~11 ms; the gemm itself is
# 0.06 ms either way. So the artifact is the siblings, not threading as
# such, and physical cores is the fix — the same policy antennaknobs'
# server applies process-wide (its thread-policy block; antennaknobs#1050,
# #1051, #1052 are the measurements behind it).
#
# The limit never RAISES a count: a caller who already pinned lower (the
# served app at physical, a bisect at OPENBLAS_NUM_THREADS=1) keeps theirs.
# The controller is built once (a library scan, ~0.7 ms) and the context
# costs ~20 µs to enter and leave, so it wraps a whole fill call, not a
# column. It sets the process-wide OpenBLAS count and restores it on exit.


@functools.lru_cache(maxsize=1)
def _blas_controller():
    """The process's one `ThreadpoolController`, built on first use — after
    numpy and scipy have loaded their BLAS, which is what it scans for."""
    return ThreadpoolController()


@functools.lru_cache(maxsize=1)
def _physical_cpu_count():
    """Physical cores, not HT siblings: psutil when present (portable), else
    the logical count — never "logical / 2", which misfires on parts
    without HT (antennaknobs' server has the history)."""
    try:
        import psutil  # noqa: PLC0415 — optional, imported on use
    except ImportError:
        return max(1, os.cpu_count() or 1)
    return psutil.cpu_count(logical=False) or max(1, os.cpu_count() or 1)


def _requested_threads(n):
    """`n` held to OMP_NUM_THREADS where the caller pinned one: the rule
    `_bspline_kernels._reg_cplx_pool` applies to its pool. Read per call, so
    a caller (the hosted app, an optimiser worker) that sets it between
    solves is heard; an unset, empty, non-numeric or non-positive value
    leaves `n` alone."""
    # A drop-in answer's own count, which the deck may have set (momwire#2023).
    n = min(n, _thread_policy.used("openmp") or n)
    try:
        want = int(os.environ.get("OMP_NUM_THREADS", "") or 0)
    except ValueError:
        return n
    return min(n, want) if want > 0 else n


def _table_threads():
    """The thread count every crossing / near-interface / near-buried table
    build is handed: the physical cores, held to the requested thread count
    (momwire#1894). Scheduling only: the tables do not depend on it."""
    return _requested_threads(_physical_cpu_count())


def _blas_physical_cores():
    """Context manager holding every loaded BLAS to at most the physical
    core count, and to no more than it already has."""
    ctl = _blas_controller()
    n = _physical_cpu_count()
    for lib in ctl.lib_controllers:
        if lib.user_api == "blas":
            n = min(n, lib.num_threads)
    return ctl.limit(limits=n, user_api="blas")


# --- convention gate (e^{+jωt}: the lossy k_m must make e^{−jk_m R} decay) --
_kp_gate = 2.0 * np.pi / 42.831
_km_gate = k_medium(13.0 - 12.84j, _kp_gate)
assert _km_gate.imag < 0.0, "e^{+j omega t} broken: e^{-j k_m R} must decay"
assert abs(np.exp(-1j * _km_gate * 5.0) / 5.0) < abs(
    np.exp(-1j * _km_gate * 1.0) / 1.0
), "lossy-medium decay gate failed"


def _core(lam, z, zp, k_p, k_m):
    """The six spectral factors × (2 Ẽ λ), WITHOUT the Bessel factor.

    z′ ≤ 0, so e^{−γ_m |z′|} = e^{+γ_m z′}. Stacked (6, n):
    0 U, 1 V, 2 W, 3 ∂zW (= −γ₊W̃ under the integral), 4 ∂z∂z′V (= −γ₊γ₋Ṽ),
    5 ∂z′W (= +γ₋W̃). Derivative bookkeeping: ∂z ↔ −γ₊, ∂z′ ↔ +γ₋.
    """
    lam = np.asarray(lam, dtype=np.complex128)
    g_p = _gamma(lam, k_p)
    g_m = _gamma(lam, k_m)
    e = 2.0 * np.exp(g_m * zp - g_p * z) * lam
    u = e / (g_p + g_m)
    v = e / (k_m * k_m * g_p + k_p * k_p * g_m)
    w = (g_p - g_m) * v
    return np.stack([u, v, w, -g_p * w, -g_p * g_m * v, g_m * w])


def _ray_integral(f_core, factor, lam0, direction, scale, rtol):
    """∫ f_core(λ)·factor(λ) over λ = λ0 + t·direction, t ∈ [0, ∞).
    Geometric panels, each adaptive Gauss; stops when two consecutive
    panels contribute < rtol of the running total.

    Two length scales coexist on the ray: the 1/λ (log-family) structure
    at scale ~λ0 near t = 0, and the e^{−t(s+ρ)/√2} decay at `scale`.
    Panels START at the λ0 scale and double toward the decay scale —
    starting at the decay scale under-resolves the log content when s + ρ
    is tiny (measured: 44 % on dW/dln s at s = 1e-5).
    """

    def ft(t):
        t = np.asarray(t, dtype=float)
        lam = lam0 + t * direction
        return f_core(lam) * factor(lam) * direction

    acc = None
    t_lo = 0.0
    step = min(0.25 * scale, lam0)
    quiet = 0
    for _ in range(_MAX_RAY_PANELS):
        t_hi = t_lo + step
        part = _adaptive_segment(ft, t_lo, t_hi, rtol, _ADAPT_DEPTH, _GX, _GW)
        acc = part if acc is None else acc + part
        ref = float(np.max(np.abs(acc)))
        # ref == 0.0: the whole ray underflows to exact 0 (high-σ far
        # pairs); consecutive all-zero panels are quiet, the tail IS zero.
        if ref == 0.0 or float(np.max(np.abs(part))) < rtol * ref:
            quiet += 1
            if quiet >= 2:
                return acc if acc is not None else part
        else:
            quiet = 0
        t_lo = t_hi
        step *= 2.0
    raise RuntimeError("rotated tail did not go quiet inside the panel budget")


def six_point_served(eps_t, k2, rho, z, zp, rtol=1e-10, lam_mult=_LAM_MULT):
    """`six_point` through its C++ twin when it is built, else the numpy walk.

    The twin is the same walk, term for term, with different rounding (1e-15
    relative). It is what every other designed evaluation here takes when
    built (`designed_tables`' point route, the memo fill). The crossing
    corner's V reads it too (momwire#1517 step 4), so that a C++ caller can
    reproduce it bit for bit: a process with no Python has the twin and
    nothing else.
    """
    if not _use_near_interface_accel():
        return six_point(eps_t, k2, rho, z, zp, rtol=rtol, lam_mult=lam_mult)
    k_p = float(k2)
    k_m = k_medium(complex(eps_t), k_p)
    rho, z, zp = float(rho), float(z), float(zp)
    if not (z >= 0.0 and zp <= 0.0):
        raise ValueError(f"need z >= 0 >= zp, got {(z, zp)!r}")
    if rho < 0.0 or (z - zp) + rho <= 0.0:
        raise ValueError(f"need R > 0, got rho={rho!r}, s={z - zp!r}")
    return np.asarray(
        _nia.near_interface_six_batch(
            k_p,
            k_m,
            np.array([rho]),
            np.array([z]),
            np.array([zp]),
            float(rtol),
            float(lam_mult),
            _ADAPT_DEPTH,
            _DETOUR,
            _GX,
            _GW,
        )
    )[0]


def six_point(eps_t, k2, rho, z, zp, rtol=1e-10, lam_mult=_LAM_MULT):
    """The six designed integrals at ONE (ρ, z, z′), z ≥ 0 ≥ z′,
    R = hypot(ρ, z − z′) > 0. Returns (6,) complex."""
    from scipy.special import hankel1, hankel2

    k_p = float(k2)
    k_m = k_medium(complex(eps_t), k_p)
    rho, z, zp = float(rho), float(z), float(zp)
    if not (z >= 0.0 and zp <= 0.0):
        raise ValueError(f"need z >= 0 >= zp, got {(z, zp)!r}")
    s = z - zp
    if rho < 0.0 or s + rho <= 0.0:
        raise ValueError(f"need R > 0, got rho={rho!r}, s={s!r}")

    kk = max(k_p, abs(k_m))
    a_head = 1.1 * kk
    lam_top = lam_mult * kk
    # Far-pair kill cap (σ = 5 class, |k_m| ≫ k_p): beyond λ ~ 60/s the
    # integrand is e^{−60} of the total — dead range. Cap the extents
    # there, keeping the k_p branch point + transmitted pole (|λ_p| ~ k_p)
    # inside the head. Inactive for s ≤ 60/λ_top — every near-interface
    # pair — so nothing the corner probes pinned changes.
    if s > 0.0 and _FAR_PAIR_KILL / s < lam_top:
        lam_kill = _FAR_PAIR_KILL / s
        a_head = max(2.2 * k_p, min(a_head, lam_kill))
        lam_top = max(1.5 * a_head, lam_kill)

    def f_core(lam):
        return _core(lam, z, zp, k_p, k_m)

    def f_j0(lam):
        b0, _ = _bessel_j0_j1x(lam * rho)
        return f_core(lam) * b0

    head, _hp = _head(
        f_j0,
        a_head,
        rho,
        (k_p, abs(k_m.real)),
        rtol,
        _ADAPT_DEPTH,
        _DETOUR,
        _GX,
        _GW,
    )
    mid = _adaptive_segment(f_j0, a_head, lam_top, rtol, _ADAPT_DEPTH, _GX, _GW)

    scale = np.sqrt(2.0) / (s + rho)
    if rho == 0.0:
        tail = _ray_integral(f_core, lambda lam: 1.0, lam_top, _RAY, scale, rtol)
    else:
        up = _ray_integral(
            f_core,
            lambda lam: 0.5 * hankel1(0, lam * rho),
            lam_top,
            _RAY,
            scale,
            rtol,
        )
        dn = _ray_integral(
            f_core,
            lambda lam: 0.5 * hankel2(0, lam * rho),
            lam_top,
            np.conj(_RAY),
            scale,
            rtol,
        )
        tail = up + dn
    return head + mid + tail


def _fixed_gauss(edges, p, gx=None, gw=None):
    """Gauss nodes/weights on each [e_i, e_{i+1}], split into 2^p panels.

    The fixed stand-in for `_adaptive_segment`: the same per-interval scope,
    bisection depth read off `p` instead of off the integrand, on the
    column's own `_COLUMN_GX` / `_COLUMN_GW` (16 points, momwire#1595 D2)
    rather than the walk's 24. p = 0 is one panel per seeded interval.
    """
    xs, ws = [], []
    for e0, e1 in zip(edges[:-1], edges[1:]):
        sub = np.linspace(e0, e1, 2**p + 1)
        for a, b in zip(sub[:-1], sub[1:]):
            mid, half = 0.5 * (a + b), 0.5 * (b - a)
            xs.append(mid + half * (_GX if gx is None else gx))
            ws.append((_GW if gw is None else gw) * half)
    return np.concatenate(xs), np.concatenate(ws)


def _sub_seed(edges, rho):
    """Sub-seed a sorted edge list so no interval spans more than a doubling
    in λ or one oscillation of J₀(λρ).

    The adaptive walk gets both of these for free by bisecting on the
    integrand; a FIXED rule has to seed them, and both rules are already in
    the house rather than invented here:

      * doubling — `_ray_integral`'s own panel rule ("panels START at the λ0
        scale and double"), for its own stated reason: the structure scale
        of the log family is λ itself. It is what resolves γ_p's branch
        point at λ = k_p, which `_head` seeds edges AROUND (±15 %, ±40 %)
        and then leaves in a single interval reaching the first seventh of
        a_head — a factor 12.5 in λ at σ = 3 S/m class, measured 1.8e-8;
      * one oscillation — `_tail_below`'s J₀ zero lattice, read at 2π/ρ
        (every second zero) rather than π/ρ. Without it a 41 m radial puts
        12 oscillations in one 24-point panel and reads 110 % wrong; 4 per
        panel, which is a 13.6 m one, already costs 8e-14.

    On a BLE 45 ft column neither fires in the HEAD — `_head`'s own edges
    already satisfy both — so the whole of this is the mid's seeding there,
    and the head only starts paying where it was genuinely under-resolved.
    """
    lat = (2.0 * np.pi / rho) if rho > 0.0 else np.inf
    out = [edges[0]]
    for e in edges[1:]:
        while True:
            lo = out[-1]
            step = min(e - lo, lat, lo) if lo > 0.0 else min(e - lo, lat)
            if lo + step >= e:
                break
            out.append(lo + step)
        out.append(e)
    return out


def _column_rule(rho, k_p, k_m, s_min, lam_mult=_LAM_MULT, p=None):
    """Nodes λ_k and weights w_k for one (ρ, z′) column, path derivative and
    Bessel/Hankel factor folded in. Returns (λ, w), both (K,) complex.

    Every path decision below is `six_point`'s, cited by the line it
    mirrors, evaluated ONCE for the column instead of once per point. The
    only thing the column has to choose for itself is `s_min`: the smallest
    s = z − z′ in the column, which is the slowest-decaying member and so
    the one the extents must be converged for. Points with larger s then
    carry nodes past their own decay, where the integrand underflows to
    exact 0.0 — the tail being zero, the walk's own quiet rule.
    """
    from scipy.special import hankel1, hankel2

    # `_COLUMN_P` is read at CALL time, like the two route switches: a
    # default argument would bind it at import and the resolution ladder
    # could not be driven from a test or a probe.
    p = _COLUMN_P if p is None else int(p)
    # `six_point`: kk / a_head / lam_top, verbatim.
    kk = max(k_p, abs(k_m))
    a_head = 1.1 * kk
    lam_top = lam_mult * kk
    # `six_point`'s far-pair kill cap, on the column's SMALLEST s: that is
    # the largest 60/s, so the extents are the least capped any member
    # would ask for and no member loses range it needed.
    if s_min > 0.0 and _FAR_PAIR_KILL / s_min < lam_top:
        lam_kill = _FAR_PAIR_KILL / s_min
        a_head = max(2.2 * k_p, min(a_head, lam_kill))
        lam_top = max(1.5 * a_head, lam_kill)
    # The rays from the head's end where rho allows (momwire#1595 D1, see
    # `_RAYS_FROM_HEAD`): no real-axis mid at all.
    if rho > 0.0 and rho * a_head >= _RAYS_FROM_HEAD:
        lam_top = a_head

    # --- head: `_head`'s detour, H rule and seeded edges. H depends on ρ
    # alone, so it is column-shared exactly.
    H = min(0.35 * a_head, _DETOUR / max(rho, 1e-12))
    H = max(H, 1e-6 * a_head)
    edges = {0.0, a_head}
    for i in range(1, 7):
        edges.add(a_head * i / 7.0)
    for mk in (k_p, abs(k_m.real)):  # `six_point`'s `marks` argument
        for w in (0.0, -0.15, 0.15, -0.4, 0.4):
            v = mk * (1.0 + w)
            if 0.0 < v < a_head:
                edges.add(v)
    t, wt = _fixed_gauss(_sub_seed(sorted(edges), rho), p)
    lam_h = t + 1j * H * np.sin(np.pi * t / a_head)
    dl_h = 1.0 + 1j * H * (np.pi / a_head) * np.cos(np.pi * t / a_head)
    b0, _ = _bessel_j0_j1x(lam_h * rho)  # `six_point`'s `f_j0`
    w_h = wt * dl_h * b0

    # --- mid: the real axis [a_head, lam_top], same J₀ factor. `six_point`
    # hands the WHOLE range to one `_adaptive_segment`, so unlike the head
    # it carries no seeding at all and `_sub_seed` supplies all of it.
    if lam_top > a_head:
        t, wt = _fixed_gauss(_sub_seed([a_head, lam_top], rho), p)
        lam_m = t.astype(np.complex128)
        b0, _ = _bessel_j0_j1x(lam_m * rho)
        w_m = wt * b0
    else:  # the rays start at a_head (`_RAYS_FROM_HEAD`): no mid
        lam_m = np.empty(0, np.complex128)
        w_m = np.empty(0, np.complex128)

    # --- tail: `_ray_integral`'s geometric panels — starting at the λ₀
    # scale and doubling toward the decay scale, which is what resolves the
    # 1/λ log content when s + ρ is tiny — run out to 60 decay lengths
    # instead of to the adaptive quiet test. e^{−60} = 9e−27 of the total:
    # the same dead-range constant `_FAR_PAIR_KILL` uses, 16 decades inside
    # any rtol a caller asks for, which is why this rule is rtol-free.
    scale = np.sqrt(2.0) / (s_min + rho)
    step = min(0.25 * scale, lam_top)
    t_edges = [0.0]
    while t_edges[-1] < _FAR_PAIR_KILL * scale:
        t_edges.append(t_edges[-1] + step)
        step *= 2.0
    tt, wtt = _fixed_gauss(t_edges, p, _COLUMN_GX, _COLUMN_GW)
    if rho == 0.0:
        # `six_point`: the single up-ray, J₀(0) = 1, no Hankel split.
        lam_t = lam_top + tt * _RAY
        w_t = wtt * _RAY
    else:
        up = lam_top + tt * _RAY
        dn = lam_top + tt * np.conj(_RAY)
        lam_t = np.concatenate([up, dn])
        w_t = np.concatenate(
            [
                wtt * _RAY * 0.5 * hankel1(0, up * rho),
                wtt * np.conj(_RAY) * 0.5 * hankel2(0, dn * rho),
            ]
        )
    return np.concatenate([lam_h, lam_m, lam_t]), np.concatenate([w_h, w_m, w_t])


def _column_factors(lam, w, k_p, k_m, g_p=None, g_m=None):
    """`_core` at every node with its z-dependent exponential factored out
    and the weights folded in: F (6, K) and the two γ (K,), such that
    six(z, z′) = F @ exp(γ_m z′ − γ_p z). Index order is `_core`'s.

    `g_p` overrides γ_p where the path leaves the real-axis sheet: the
    steepest-descent route continues it analytically as j k_p cos w, and
    `g_m` gives the other side of k_m's cut (its keyhole)."""
    if g_p is None:
        g_p = _gamma(lam, k_p)
    if g_m is None:
        g_m = _gamma(lam, k_m)
    u = 2.0 * lam / (g_p + g_m)
    v = 2.0 * lam / (k_m * k_m * g_p + k_p * k_p * g_m)
    wv = (g_p - g_m) * v
    return np.stack([u, v, wv, -g_p * wv, -g_p * g_m * v, g_m * wv]) * w, g_p, g_m


def _refuse_bad_members(rho, zs, zps):
    """`six_point`'s domain contract over a SET of members: z ≥ 0 ≥ z′ and
    R > 0, refused in the walk's own words with the offending member's own
    numbers. Returns s = z − z′ for the caller that needs it.

    One copy, because two machines evaluate columns (`six_columns` and the
    C++ twin) and a refusal is part of the contract, not an implementation
    detail: a second spelling could drift into refusing a different set.
    """
    bad = (zs < 0.0) | (zps > 0.0)
    if np.any(bad):
        i = int(np.argmax(bad))
        raise ValueError(f"need z >= 0 >= zp, got {(float(zs[i]), float(zps[i]))!r}")
    s = zs - zps
    rhos = np.broadcast_to(np.asarray(rho, dtype=float), s.shape)
    bad = (rhos < 0.0) | (s + rhos <= 0.0)
    if np.any(bad):
        i = int(np.argmax(bad))
        raise ValueError(f"need R > 0, got rho={float(rhos[i])!r}, s={float(s[i])!r}")
    return s


def _sdp_path(theta, s):
    """w and dw/ds on the steepest-descent path cos(w - theta) = 1 - j s^2,
    psi = w - theta ~ (1 + j) s through the saddle."""
    psi = np.arccos(1.0 - 1j * s * s)
    psi = np.where(psi.real * s < 0.0, -psi, psi)
    return theta + psi, 2j * s / np.sin(psi)  # even Gauss n never samples s = 0


def _sdp_factors(s, theta, rho, k_p, k_m):
    """`_column_factors` at path points s, with 1/2 H0^(2) and dlam/ds folded
    in and no quadrature weight: the integrand in s, its exponential apart."""
    from scipy.special import hankel2

    w, dpsi = _sdp_path(theta, s)
    lam = k_p * np.sin(w)
    wn = 0.5 * hankel2(0, lam * rho) * (k_p * np.cos(w) * dpsi)
    return _column_factors(lam, wn, k_p, k_m, g_p=1j * k_p * np.cos(w))


def _sdp_theta(rho, zs, k_p):
    """The column's path angle and k_p R, or None when the column is not a
    far one: rho > 0, k_p rho and every member's k_p R large enough, and
    every member's angle within `_SDP_SPREAD` Gaussian widths 1/sqrt(k_p R)
    of the path's (members of a column share rho, so this is their z
    spread)."""
    if not _SDP or rho <= 0.0 or k_p * rho < _SDP_KRHO_MIN:
        return None
    r = np.hypot(rho, zs)
    kr = k_p * float(np.min(r))
    if kr < _SDP_KR_MIN:
        return None
    th = np.arctan2(rho, zs)
    theta = 0.5 * (float(np.min(th)) + float(np.max(th)))
    if (float(np.max(th)) - float(np.min(th))) * 0.5 * np.sqrt(kr) > _SDP_SPREAD:
        return None
    return theta, kr


def _sdp_pole(k_p, k_m, theta, rho, factors=None):
    """The Zenneck pole's path coordinate s_p and its residue (6,) in s, or
    None when there is no pole on this sheet (the formula's root is the
    other branch) or the contour round it does not settle. `factors` is the
    family's path integrand (`_sdp_factors`, the six; `_sdp_point_factors`,
    the point family's four, momwire#1653)."""
    if factors is None:
        factors = _sdp_factors
    lam = k_p * k_m / np.sqrt(k_p * k_p + k_m * k_m)
    cw = 1j * k_p * _gamma(lam, k_m) / (k_m * k_m)
    wp = complex(-1j * np.log(cw + 1j * lam / k_p))  # the w with this sine and cosine
    sp = complex(np.sqrt(-1j * (1.0 - np.cos(wp - theta))))
    guess = (wp - theta) / (1.0 + 1j)
    if abs(-sp - guess) < abs(sp - guess):
        sp = -sp
    w, _ = _sdp_path(theta, np.array([sp]))
    lam_p = k_p * np.sin(w[0])
    d = k_m * k_m * (1j * k_p * np.cos(w[0])) + k_p * k_p * _gamma(lam_p, k_m)
    if abs(d) > 1e-9 * abs(k_m) ** 2 * k_p:
        return None

    def contour(radius, m=64):
        ang = 2.0 * np.pi * (np.arange(m) + 0.5) / m
        ss = sp + radius * np.exp(1j * ang)
        # Where the formula's root is spurious (eps 1: no interface at all)
        # the circle can cross gamma_p + gamma_m = 0 exactly; that contour is
        # not finite, and a contour that is not finite is no pole.
        with np.errstate(divide="ignore", invalid="ignore"):
            f, _, _ = factors(ss, theta, rho, k_p, k_m)
            res = (f * (ss - sp)).mean(axis=1)
        return res if np.all(np.isfinite(res)) else None

    # A trapezoid contour integral is spectrally accurate where a symmetric
    # difference was off by ~1e-9 at sea grazing; two radii must agree, so a
    # contour that reaches k_m's branch point is caught.
    radius = min(1e-2, 0.5 * abs(sp)) if sp != 0 else 1e-2
    res = contour(radius)
    for _ in range(6):
        half = contour(0.5 * radius)
        if res is None or half is None:
            return None
        if np.max(np.abs(half - res)) <= 1e-12 * max(
            float(np.max(np.abs(res))), 1e-300
        ):
            return sp, res
        radius *= 0.5
        res = half
    return None


def _sdp_nodes(rho, k_p, k_m, theta, kr):
    """F (6, K) with weights folded and the two gamma (K,) for the whole
    far-column rule: the path's Gauss nodes, a pseudo-node carrying the
    subtracted pole's Faddeeva term, and the keyhole's two cut sides."""
    from scipy.special import hankel2, wofz

    S = np.sqrt(_SDP_TAIL / kr)
    x, gw = leggauss(_SDP_N)
    s = S * x
    ws = S * gw
    F, g_p, g_m = _sdp_factors(s, theta, rho, k_p, k_m)
    F = F * ws
    parts = [(F, g_p, g_m)]
    pole = _sdp_pole(k_p, k_m, theta, rho)
    if pole is not None and abs(np.sqrt(kr) * pole[0]) <= _SDP_A_MAX:
        sp, res = pole
        a = np.sqrt(kr) * sp
        g_sub = np.exp(-kr * (s * s - sp * sp)) / (s - sp)
        whole = 1j * np.pi * wofz(a) if a.imag > 0 else -1j * np.pi * wofz(-a)
        # each member's residue is res times its own exponential at s_p: one
        # node at s_p carrying res (A - sum G w) is the subtraction plus the
        # analytic term, for every member at once
        corr = np.exp(kr * sp * sp) * whole - np.sum(g_sub * ws)
        _, gp1, gm1 = _sdp_factors(np.array([sp]), theta, rho, k_p, k_m)
        parts.append((res[:, None] * corr, gp1, gm1))
        # the Gauss nodes then carry the integrand minus the pole term: the
        # pole term's own sum is folded into `corr` above, so they are as is
    if k_m.imag < 0.0 and _sdp_encloses(k_p, k_m, theta, S):
        t_max = _SDP_CUT_T / rho
        xc, wc = leggauss(_SDP_NCUT)
        u = 0.5 * (xc + 1.0) * np.sqrt(t_max)
        dt = 2.0 * u * 0.5 * np.sqrt(t_max) * wc  # t = u^2
        lam = k_m.real + 1j * (k_m.imag - u * u)
        gp = _gamma(lam, k_p)
        gm = _gamma(lam, k_m)
        h = 0.5 * hankel2(0, lam * rho) * 1j * dt
        parts.append(_column_factors(lam, h, k_p, k_m, g_p=gp, g_m=gm))
        parts.append(_column_factors(lam, -h, k_p, k_m, g_p=gp, g_m=-gm))
    return (
        np.concatenate([p[0] for p in parts], axis=1),
        np.concatenate([p[1] for p in parts]),
        np.concatenate([p[2] for p in parts]),
    )


def _sdp_encloses(k_p, k_m, theta, S):
    """Whether the path passes left of k_m: where its s > 0 branch reaches
    Im lam = Im k_m, Re lam < Re k_m."""

    def im_gap(q):
        w, _ = _sdp_path(theta, np.array([complex(q)]))
        return float((k_p * np.sin(w[0])).imag - k_m.imag)

    hi = S
    while im_gap(hi) > 0.0 and hi < 1e3:
        hi *= 2.0
    if im_gap(hi) > 0.0:
        return False
    # Bisection, as the C++ twin: the answer is the sign of a real part at
    # the crossing, not the crossing, and scipy.optimize would pull
    # scipy.interpolate onto the render path (momwire#1494).
    lo = 0.0
    for _ in range(200):
        if hi - lo <= 1e-15 + 8.88e-16 * hi:
            break
        mid = 0.5 * (lo + hi)
        if im_gap(mid) > 0.0:
            lo = mid
        else:
            hi = mid
    sc = 0.5 * (lo + hi)
    w, _ = _sdp_path(theta, np.array([complex(sc)]))
    return float((k_p * np.sin(w[0])).real) < k_m.real


def _columns_apply(F, g_p, g_m, zs, zps, size):
    """`six_columns`' member sum for a built rule: F @ exp(g_m z' - g_p z),
    per distinct z', in `_COLUMN_Z_CHUNK` blocks."""
    out = np.empty((zs.size, 6), dtype=np.complex128)
    step = max(1, _COLUMN_Z_CHUNK // size)
    with np.errstate(under="ignore"):
        for zp_one in np.unique(zps):
            rows = np.flatnonzero(zps == zp_one)
            base = g_m * zp_one  # (K,)
            for i0 in range(0, rows.size, step):
                sel = rows[i0 : i0 + step]
                e = np.exp(base[None, :] - g_p[None, :] * zs[sel, None])  # (nz, K)
                out[sel] = e @ F.T
    return out


def _six_columns_sdp(k_p, k_m, rho, zs, zps):
    """The far column on the steepest-descent path, or None when the column
    is not a far one (the caller then takes the head / mid / tail rule)."""
    got = _sdp_theta(rho, zs, k_p)
    if got is None:
        return None
    theta, kr = got
    F, g_p, g_m = _sdp_nodes(rho, k_p, k_m, theta, kr)
    return _columns_apply(F, g_p, g_m, zs, zps, g_p.size)


def _point_column_factors(lam, w0, w1, k_p, k_m, g_p=None, g_m=None):
    """The point family's `_column_factors`: F (4, K) in POINT_KEYS order
    with the J0 weights `w0` on the z rows and the J1 weights `w1` on the
    rho rows (momwire#1653), and the two gammas."""
    if g_p is None:
        g_p = _gamma(lam, k_p)
    if g_m is None:
        g_m = _gamma(lam, k_m)
    v = 2.0 * lam / (k_m * k_m * g_p + k_p * k_p * g_m)
    wv = (g_p - g_m) * v
    return (
        np.stack([-lam * v * w1, -g_p * v * w0, -lam * wv * w1, g_m * v * w0]),
        g_p,
        g_m,
    )


def _sdp_point_factors(s, theta, rho, k_p, k_m):
    """`_sdp_factors` for the point family (momwire#1653): the J0 rows take
    1/2 H0^(2) on the path, as the six do, and the J1 rows 1/2 H1^(2). The
    J1 integrands are EVEN in lambda (a lambda times the odd v~), the J0 ones
    odd, and H1^(1)(-x) = +H1^(2)(x) where H0^(1)(-x) = -H0^(2)(x): both fold
    the half-line onto the whole real axis the same way, so one path and
    one rule serve both."""
    from scipy.special import hankel2

    w, dpsi = _sdp_path(theta, s)
    lam = k_p * np.sin(w)
    d = k_p * np.cos(w) * dpsi
    w0 = 0.5 * hankel2(0, lam * rho) * d
    w1 = 0.5 * hankel2(1, lam * rho) * d
    return _point_column_factors(lam, w0, w1, k_p, k_m, g_p=1j * k_p * np.cos(w))


def _sdp_point_nodes(rho, k_p, k_m, theta, kr):
    """`_sdp_nodes` for the point family: the same path rule, pole
    subtraction and keyhole, on its four rows (momwire#1653)."""
    from scipy.special import hankel2, wofz

    S = np.sqrt(_SDP_TAIL / kr)
    x, gw = leggauss(_SDP_N)
    s = S * x
    ws = S * gw
    F, g_p, g_m = _sdp_point_factors(s, theta, rho, k_p, k_m)
    F = F * ws
    parts = [(F, g_p, g_m)]
    pole = _sdp_pole(k_p, k_m, theta, rho, factors=_sdp_point_factors)
    if pole is not None and abs(np.sqrt(kr) * pole[0]) <= _SDP_A_MAX:
        sp, res = pole
        a = np.sqrt(kr) * sp
        g_sub = np.exp(-kr * (s * s - sp * sp)) / (s - sp)
        whole = 1j * np.pi * wofz(a) if a.imag > 0 else -1j * np.pi * wofz(-a)
        corr = np.exp(kr * sp * sp) * whole - np.sum(g_sub * ws)
        _, gp1, gm1 = _sdp_point_factors(np.array([sp]), theta, rho, k_p, k_m)
        parts.append((res[:, None] * corr, gp1, gm1))
    if k_m.imag < 0.0 and _sdp_encloses(k_p, k_m, theta, S):
        t_max = _SDP_CUT_T / rho
        xc, wc = leggauss(_SDP_NCUT)
        u = 0.5 * (xc + 1.0) * np.sqrt(t_max)
        dt = 2.0 * u * 0.5 * np.sqrt(t_max) * wc  # t = u^2
        lam = k_m.real + 1j * (k_m.imag - u * u)
        gp = _gamma(lam, k_p)
        gm = _gamma(lam, k_m)
        h0 = 0.5 * hankel2(0, lam * rho) * 1j * dt
        h1 = 0.5 * hankel2(1, lam * rho) * 1j * dt
        parts.append(_point_column_factors(lam, h0, h1, k_p, k_m, g_p=gp, g_m=gm))
        parts.append(_point_column_factors(lam, -h0, -h1, k_p, k_m, g_p=gp, g_m=-gm))
    return (
        np.concatenate([p[0] for p in parts], axis=1),
        np.concatenate([p[1] for p in parts]),
        np.concatenate([p[2] for p in parts]),
    )


def _point_columns_sdp(k_p, k_m, rho, zs, zps):
    """The point family's far column on the steepest-descent path
    (momwire#1653: the D1b route of `_six_columns_sdp`, the same crossover
    `_sdp_theta`), or None when the column is not a far one."""
    got = _sdp_theta(rho, zs, k_p)
    if got is None:
        return None
    theta, kr = got
    F, g_p, g_m = _sdp_point_nodes(rho, k_p, k_m, theta, kr)
    out = np.empty((zs.size, N_POINT_KEYS), dtype=np.complex128)
    step = max(1, _COLUMN_Z_CHUNK // g_p.size)
    with np.errstate(under="ignore"):
        for zp_one in np.unique(zps):
            rows = np.flatnonzero(zps == zp_one)
            base = g_m * zp_one
            for i0 in range(0, rows.size, step):
                sel = rows[i0 : i0 + step]
                e = np.exp(base[None, :] - g_p[None, :] * zs[sel, None])
                out[sel] = e @ F.T
    return out


def six_columns(eps_t, k2, rho, zs, zp, rtol=1e-10, lam_mult=_LAM_MULT, p=None):
    """The six designed integrals for ONE ρ column: every (z, z′) pair at
    that ρ, z ≥ 0 ≥ z′, R = hypot(ρ, z − z′) > 0 for each. `zp` is either a
    scalar shared by every z or an array paired with `zs` element-wise.
    Returns (len(zs), 6) complex, row i for (zs[i], zp[i]).

    A column is a ρ, not a (ρ, z′) (momwire#899): in `_core` z and z′ both
    enter only through e^{γ₋z′ − γ₊z}, so every path decision — the nodes,
    the weights, the derivative, the Bessel factor — is shared across BOTH,
    and a point is one exponential per node whichever z′ it carries. The
    only thing the members share beyond ρ is `s_min`, the column's smallest
    z − z′, which sets the extents (see `_column_rule`).

    Same domain contract and same refusals as `six_point`. `rtol` is
    accepted for signature parity and does not move the rule: the fixed
    rule's resolution is `p` and its extents are the e^{−60} dead-range
    constant, both rtol-free (see `_column_rule`). What says the rule is
    converged is therefore the p / p+1 pair, not a tolerance argument.

    A member's value depends on which column it was evaluated in, through
    `s_min` alone: measured 7.9e-16 worst between a ledger point read as a
    column of one and the same point read inside a 31-z column. So this
    route does not promise the same BITS for a triple served in two
    differently-grouped calls, only the same answer; the memo in
    `designed_tables` is what keeps one call's duplicates identical.
    """
    k_p = float(k2)
    k_m = k_medium(complex(eps_t), k_p)
    rho = float(rho)
    zs = np.atleast_1d(np.asarray(zs, dtype=float))
    zps = np.broadcast_to(np.asarray(zp, dtype=float), zs.shape)
    s = _refuse_bad_members(rho, zs, zps)

    far = _six_columns_sdp(k_p, k_m, rho, zs, zps)  # momwire#1595 D1b
    if far is not None:
        return far

    lam, w = _column_rule(rho, k_p, k_m, float(np.min(s)), lam_mult=lam_mult, p=p)
    F, g_p, g_m = _column_factors(lam, w, k_p, k_m)
    # Underflow to exact 0.0 is the answer, not a warning: a member whose s
    # is far above the column's s_min carries nodes past its own decay, and
    # the high-σ far pair underflows e^{−1330} on every node of the tail.
    # The exponent is built per DISTINCT z' (`_columns_apply`): g_m * z' is
    # one (K,) product shared by every z that carries that z', never an
    # (nz x K) product of its own — that product was the #899 study's +44 %
    # (`group_columns`). A column of one z' is the #895 path, the same bits.
    return _columns_apply(F, g_p, g_m, zs, zps, lam.size)


# --------------------------------------------------------------------------
# The point-observer key family (momwire#1223 U3a)
# --------------------------------------------------------------------------
#
# The point-matched crossing node (#1220 stage 2) tests the transmitted field
# at a POINT, so where the Galerkin trunk moves the gradient off the observer
# by parts it needs the gradient itself. Four surfaces, a family of their own
# by decision (#1223: the six shared keys, and every other lane's memo and
# sheets, do not widen):
#
#   gRhoV  ∂ρ V_T    J₀(λρ) → −λ J₁(λρ) = −λ²ρ·(J₁(λρ)/λρ)
#   gzV    ∂z V_T    −γ₊ Ṽ
#   gRhoW  ∂ρ W_T    J₀(λρ) → −λ J₁(λρ), on W̃
#   gzpV   ∂z′ V_T   +γ₋ Ṽ   (NOT `dzpV`, which is the mixed ∂z∂z′V)
#
# ∂ρ is the derivative in the ρ the kernel is EVALUATED at; a consumer that
# evaluates at ρ_eff = √(ρ² + a²) owes the chain factor ρ/ρ_eff itself. The
# ρ keys are an exact 0 at ρ = 0 (a coaxial pair, where ρ̂ is undefined): the
# J₁(x)/x spelling carries the ρ explicitly. Same contour, same head/mid/tail
# decisions and same refusals as `six_point`/`six_columns`; the J₁ rows take
# J₁ in the head and mid and H₁ in the Hankel halves of the tail.
POINT_KEYS = ("gRhoV", "gzV", "gRhoW", "gzpV")
POINT_KEY_RPOW = (2, 2, 2, 2)
N_POINT_KEYS = len(POINT_KEYS)


def _point_core(lam, z, zp, k_p, k_m):
    """The point family's spectral factors × (2 Ẽ λ), WITHOUT the Bessel
    factor, split by the Bessel order each one takes: (j0 rows (2, n): gzV,
    gzpV; j1 rows (2, n): the ρ-derivatives' Ṽ, W̃ times −λ, still owing
    λρ·(J₁(λρ)/λρ))."""
    lam = np.asarray(lam, dtype=np.complex128)
    g_p = _gamma(lam, k_p)
    g_m = _gamma(lam, k_m)
    e = 2.0 * np.exp(g_m * zp - g_p * z) * lam
    v = e / (k_m * k_m * g_p + k_p * k_p * g_m)
    w = (g_p - g_m) * v
    return np.stack([-g_p * v, g_m * v]), np.stack([-lam * v, -lam * w])


def _point_order(j0_rows, j1_rows):
    """Stack the two Bessel groups back into POINT_KEYS order."""
    return np.stack([j1_rows[0], j0_rows[0], j1_rows[1], j0_rows[1]])


def point_keys_point(eps_t, k2, rho, z, zp, rtol=1e-10, lam_mult=_LAM_MULT):
    """The four point-observer integrals at ONE (ρ, z, z′), z ≥ 0 ≥ z′,
    R > 0: `six_point`'s walk, the J₁ rows riding it. Returns (4,) complex
    in POINT_KEYS order."""
    from scipy.special import hankel1, hankel2

    k_p = float(k2)
    k_m = k_medium(complex(eps_t), k_p)
    rho, z, zp = float(rho), float(z), float(zp)
    if not (z >= 0.0 and zp <= 0.0):
        raise ValueError(f"need z >= 0 >= zp, got {(z, zp)!r}")
    s = z - zp
    if rho < 0.0 or s + rho <= 0.0:
        raise ValueError(f"need R > 0, got rho={rho!r}, s={s!r}")

    # `six_point`'s extents, verbatim.
    kk = max(k_p, abs(k_m))
    a_head = 1.1 * kk
    lam_top = lam_mult * kk
    if s > 0.0 and _FAR_PAIR_KILL / s < lam_top:
        lam_kill = _FAR_PAIR_KILL / s
        a_head = max(2.2 * k_p, min(a_head, lam_kill))
        lam_top = max(1.5 * a_head, lam_kill)

    def f_core(lam):
        j0r, j1r = _point_core(lam, z, zp, k_p, k_m)
        return _point_order(j0r, j1r)

    def f_bessel(lam):
        j0r, j1r = _point_core(lam, z, zp, k_p, k_m)
        b0, b1x = _bessel_j0_j1x(lam * rho)
        return _point_order(j0r * b0, j1r * (lam * rho) * b1x)

    head, _hp = _head(
        f_bessel,
        a_head,
        rho,
        (k_p, abs(k_m.real)),
        rtol,
        _ADAPT_DEPTH,
        _DETOUR,
        _GX,
        _GW,
    )
    mid = _adaptive_segment(f_bessel, a_head, lam_top, rtol, _ADAPT_DEPTH, _GX, _GW)

    scale = np.sqrt(2.0) / (s + rho)
    if rho == 0.0:
        # J₀(0) = 1 and the ρ rows are an exact 0 there (J₁(0) = 0).
        def one_zero(lam):
            n = np.shape(lam)
            one, zero = np.ones(n), np.zeros(n)
            return np.stack([zero, one, zero, one])

        tail = _ray_integral(f_core, one_zero, lam_top, _RAY, scale, rtol)
    else:

        def halves(kind):
            fn = hankel1 if kind == 1 else hankel2

            def factor(lam):
                h0 = 0.5 * fn(0, lam * rho)
                h1 = 0.5 * fn(1, lam * rho)
                return np.stack([h1, h0, h1, h0])

            return factor

        up = _ray_integral(f_core, halves(1), lam_top, _RAY, scale, rtol)
        dn = _ray_integral(f_core, halves(2), lam_top, np.conj(_RAY), scale, rtol)
        tail = up + dn
    return head + mid + tail


def _column_rule_j1(rho, k_p, k_m, s_min, lam_mult=_LAM_MULT, p=None):
    """`_column_rule`'s nodes with a SECOND weight vector for the J₁ rows:
    (λ, w₀, w₁), w₀ the J₀/H₀ weights `_column_rule` returns, w₁ the same
    path and derivative times λρ·(J₁/λρ) in the head and mid and ½H₁ in the
    Hankel halves. The nodes are `_column_rule`'s own, so a column of the
    point family and a column of the six share them exactly."""
    from scipy.special import hankel1, hankel2

    lam, w0 = _column_rule(rho, k_p, k_m, s_min, lam_mult=lam_mult, p=p)
    # Undo the J₀/H₀ factor node by node and apply the J₁/H₁ one: the
    # weights are path weight × derivative × Bessel, and only the last
    # changes. Recomputed rather than divided out, which would fail at a J₀
    # zero; the path weight and derivative are recovered from the rule's own
    # pieces, rebuilt below exactly as `_column_rule` builds them.
    p = _COLUMN_P if p is None else int(p)
    kk = max(k_p, abs(k_m))
    a_head = 1.1 * kk
    lam_top = lam_mult * kk
    if s_min > 0.0 and _FAR_PAIR_KILL / s_min < lam_top:
        lam_kill = _FAR_PAIR_KILL / s_min
        a_head = max(2.2 * k_p, min(a_head, lam_kill))
        lam_top = max(1.5 * a_head, lam_kill)
    if rho > 0.0 and rho * a_head >= _RAYS_FROM_HEAD:  # `_column_rule`'s D1
        lam_top = a_head
    H = min(0.35 * a_head, _DETOUR / max(rho, 1e-12))
    H = max(H, 1e-6 * a_head)
    edges = {0.0, a_head}
    for i in range(1, 7):
        edges.add(a_head * i / 7.0)
    for mk in (k_p, abs(k_m.real)):
        for w in (0.0, -0.15, 0.15, -0.4, 0.4):
            v = mk * (1.0 + w)
            if 0.0 < v < a_head:
                edges.add(v)
    t, wt = _fixed_gauss(_sub_seed(sorted(edges), rho), p)
    lam_h = t + 1j * H * np.sin(np.pi * t / a_head)
    dl_h = 1.0 + 1j * H * (np.pi / a_head) * np.cos(np.pi * t / a_head)
    _b0, b1x = _bessel_j0_j1x(lam_h * rho)
    w1_h = wt * dl_h * (lam_h * rho) * b1x
    if lam_top > a_head:
        t, wt = _fixed_gauss(_sub_seed([a_head, lam_top], rho), p)
        lam_m = t.astype(np.complex128)
        _b0, b1x = _bessel_j0_j1x(lam_m * rho)
        w1_m = wt * (lam_m * rho) * b1x
    else:
        lam_m = np.empty(0, np.complex128)
        w1_m = np.empty(0, np.complex128)
    scale = np.sqrt(2.0) / (s_min + rho)
    step = min(0.25 * scale, lam_top)
    t_edges = [0.0]
    while t_edges[-1] < _FAR_PAIR_KILL * scale:
        t_edges.append(t_edges[-1] + step)
        step *= 2.0
    tt, wtt = _fixed_gauss(t_edges, p, _COLUMN_GX, _COLUMN_GW)
    if rho == 0.0:
        lam_t = lam_top + tt * _RAY
        w1_t = np.zeros(tt.size, dtype=np.complex128)
    else:
        up = lam_top + tt * _RAY
        dn = lam_top + tt * np.conj(_RAY)
        lam_t = np.concatenate([up, dn])
        w1_t = np.concatenate(
            [
                wtt * _RAY * 0.5 * hankel1(1, up * rho),
                wtt * np.conj(_RAY) * 0.5 * hankel2(1, dn * rho),
            ]
        )
    w1 = np.concatenate([w1_h, w1_m, w1_t])
    # The rebuild must be `_column_rule`'s own path, node for node: a J₁
    # weight on a different node than its J₀ twin would be a silent error.
    if not np.array_equal(np.concatenate([lam_h, lam_m, lam_t]), lam):
        raise AssertionError("the J1 weights no longer follow _column_rule's nodes")
    return lam, w0, w1


def point_keys_columns(eps_t, k2, rho, zs, zp, rtol=1e-10, lam_mult=_LAM_MULT, p=None):
    """The four point-observer integrals for ONE ρ column, `six_columns`'
    contract and refusals. Returns (len(zs), 4) complex in POINT_KEYS order."""
    k_p = float(k2)
    k_m = k_medium(complex(eps_t), k_p)
    rho = float(rho)
    zs = np.atleast_1d(np.asarray(zs, dtype=float))
    zps = np.broadcast_to(np.asarray(zp, dtype=float), zs.shape)
    s = _refuse_bad_members(rho, zs, zps)
    far = _point_columns_sdp(k_p, k_m, rho, zs, zps)  # momwire#1653: D1b's route
    if far is not None:
        return far
    lam, w0, w1 = _column_rule_j1(
        rho, k_p, k_m, float(np.min(s)), lam_mult=lam_mult, p=p
    )
    g_p = _gamma(lam, k_p)
    g_m = _gamma(lam, k_m)
    v = 2.0 * lam / (k_m * k_m * g_p + k_p * k_p * g_m)
    wv = (g_p - g_m) * v
    F = np.stack([-lam * v * w1, -g_p * v * w0, -lam * wv * w1, g_m * v * w0])
    out = np.empty((zs.size, N_POINT_KEYS), dtype=np.complex128)
    step = max(1, _COLUMN_Z_CHUNK // lam.size)
    with np.errstate(under="ignore"):
        for zp_one in np.unique(zps):
            rows = np.flatnonzero(zps == zp_one)
            base = g_m * zp_one
            for i0 in range(0, rows.size, step):
                sel = rows[i0 : i0 + step]
                e = np.exp(base[None, :] - g_p[None, :] * zs[sel, None])
                out[sel] = e @ F.T
    return out


def point_radius_tables(eps_t, k2, rho, z, zp, wire_radius, p=None, plan=None):
    """The point family at every (ρ, z, z′) of an array, with the thin-wire
    offset folded in exactly as `radius_tables` folds it (ρ_eff = hypot(ρ, a),
    `radius_fold`). Returns {key: array shaped like `rho`} over POINT_KEYS.

    ∂ρ is in ρ_eff, so the observer gradient's horizontal part is
    (Δh/ρ_eff)·∂ρ at the pair's own ρ_eff: the chain factor ρ/ρ_eff and the
    unit vector Δh/ρ together, never a division by a ρ that can be 0.

    Dense and memo-free: every element of `rho` is evaluated, grouped only
    by its own ρ_eff into columns (one column per distinct ρ_eff, its
    members paired with their own z′), through the C++ column twin when
    built (momwire#1224), else `point_keys_columns`, which is its reference.

    `_crossing_fill.point_observer_block`'s default route (momwire#1224
    stage 3 unit 3) does not call this over its whole (observers × source
    nodes) grid: it dedups the grid's exact (ρ_eff, z, z′) triples itself,
    per observer-row chunk, and evaluates the merged unique list ONCE
    through `point_designed_rows` — the fold below, factored out as
    `_point_radius_tables_folded`, so a repeated triple is priced once.

    `plan` is the fill's `SheetPlan` (momwire#1224 option A; None: every
    element exact): an element on one of its planes or heights is
    interpolated from that sheet's point family, the rest evaluated as
    above among themselves. GATED, not bit-identical, exactly as the six
    keys' sheets are; `MOMWIRE_NEAR_INTERFACE_SHEET=0` is the exact route."""
    rho_eff = radius_fold(rho, wire_radius)
    return _point_radius_tables_folded(eps_t, k2, rho_eff, z, zp, p=p, plan=plan)


def _point_radius_tables_folded(eps_t, k2, rho_eff, z, zp, p=None, plan=None):
    """`point_radius_tables` after its fold — the SAME body, callable
    directly on an ALREADY-FOLDED ρ_eff. `point_designed_rows` is this
    fed the three columns of an (m, 3) row block (`designed_rows`'s shape);
    folding ρ_eff a second time there would be wrong (`radius_fold` is the
    one spelling of the fold).

    With a `plan` that serves some elements (`_sheet_take`, the six keys'
    rule to the letter: a function of each row alone), those come from the
    point sheets (`_serve_from_sheets`, family "point") and only the rest
    reach the column twin, grouped by ρ_eff among themselves -- the six
    keys' `_evaluate_with_sheets` split. An explicit `p` (a column-rule
    resolution the sheets were not built at) and a forced numpy route stay
    exact whatever the plan."""
    rho_eff = np.asarray(rho_eff, dtype=float)
    z = np.broadcast_to(np.asarray(z, dtype=float), rho_eff.shape)
    zp = np.broadcast_to(np.asarray(zp, dtype=float), rho_eff.shape)
    flat_r, flat_z, flat_zp = rho_eff.ravel(), z.ravel(), zp.ravel()
    take = None
    if plan is not None and p is None and _use_point_sheet():
        sub = np.ascontiguousarray(np.stack([flat_r, flat_z, flat_zp], axis=1))
        take = _sheet_take(sub, plan, cones=False)
    if take is None:
        out = _point_columns_exact(eps_t, k2, flat_r, flat_z, flat_zp, p)
        _SHEET_STATS["point_exact_rows"] += flat_r.size
    else:
        out = np.empty((flat_r.size, N_POINT_KEYS), dtype=np.complex128)
        rest = np.flatnonzero(~take[0])
        if rest.size:
            out[rest] = _point_columns_exact(
                eps_t, k2, flat_r[rest], flat_z[rest], flat_zp[rest], p
            )
        k_p = float(k2)
        k_m = k_medium(complex(eps_t), k_p)
        _n, n_height = _serve_from_sheets(
            k_p, k_m, sub, _LAM_MULT, take, plan, out, "point"
        )
        del sub
        _SHEET_STATS["point_sheet_rows"] += flat_r.size - rest.size
        _SHEET_STATS["point_exact_rows"] += rest.size
        _SHEET_STATS["point_height_rows"] += n_height
    return {key: out[:, i].reshape(rho_eff.shape) for i, key in enumerate(POINT_KEYS)}


def _point_columns_exact(eps_t, k2, flat_r, flat_z, flat_zp, p=None):
    """The point family at flat (ρ_eff, z, z′) arrays, (n, 4) in POINT_KEYS
    order: one column per distinct ρ_eff, its members paired with their own
    z′, through the C++ column twin when built, else `point_keys_columns`.
    `_point_radius_tables_folded`'s exact route, and the reference its
    sheets are gated against."""
    out = np.empty((flat_r.size, N_POINT_KEYS), dtype=np.complex128)
    uniq, inv = np.unique(flat_r, return_inverse=True)
    if _HAVE_POINT_COLUMNS_ACCEL and not _FORCE_NUMPY:
        # momwire#1224: every column in ONE call, the six twin's way -- the
        # parallel units live inside it.
        order = np.argsort(inv, kind="stable")
        sizes = np.bincount(inv, minlength=uniq.size)
        offsets = np.zeros(uniq.size + 1, dtype=np.intp)
        offsets[1:] = np.cumsum(sizes)
        zs = np.ascontiguousarray(flat_z[order])
        zps = np.ascontiguousarray(flat_zp[order])
        _refuse_bad_members(np.repeat(uniq, sizes), zs, zps)
        k_p = float(k2)
        k_m = k_medium(complex(eps_t), k_p)
        out[order] = _nipa.near_interface_point_columns(
            k_p,
            k_m,
            np.ascontiguousarray(uniq),
            offsets,
            zs,
            zps,
            float(_LAM_MULT),
            int(_COLUMN_P if p is None else p),
            float(_DETOUR),
            _table_threads(),
            _GX,
            _GW,
            **_point_sdp_kw(),
        )
    else:
        for i, r in enumerate(uniq):
            sel = np.flatnonzero(inv == i)
            out[sel] = point_keys_columns(eps_t, k2, r, flat_z[sel], flat_zp[sel], p=p)
    return out


def point_designed_rows(eps_t, k2, rows, p=None, plan=None):
    """`point_radius_tables` over rows that are ALREADY DISTINCT and ALREADY
    FOLDED (ρ_eff, z, z′), the point family's `designed_rows` twin
    (momwire#1224 stage 3 unit 3). No dedup beyond `_point_radius_tables_
    folded`'s own per-ρ_eff column grouping, and no fold: the caller
    (`_crossing_fill`'s chunked point route) dedups on the same folded ρ_eff
    `radius_tables` keys its memo on, and folding it again here would be
    wrong (`radius_fold`).

    Distinct rows are what makes this bit-identical to a whole-grid
    `point_radius_tables` call: a ρ_eff column's rule depends on its
    members through the smallest s = z − z′ alone (`_column_rule_j1`), and
    dropping a triple's duplicates never changes a column's set of distinct
    s, so never its minimum. Measured over a real solve's triples (the
    buried radial vertical, momwire#1224): the deduplicated evaluation,
    scattered back, equals the dense one bit for bit in every call.
    Returns {key: (m,) array} over POINT_KEYS, row i for `rows[i]`.

    `plan`: the fill's `SheetPlan`, as `point_radius_tables` takes it
    (momwire#1224 option A) -- rows on its planes and heights come from the
    point sheets, the rest exact among themselves."""
    rows = np.asarray(rows, dtype=float)
    return _point_radius_tables_folded(
        eps_t, k2, rows[:, 0], rows[:, 1], rows[:, 2], p=p, plan=plan
    )


# The array memo's hash: the three coordinates' IEEE bit patterns folded into
# one uint64 (odd multipliers, xor, a final xor-shift so the high bits reach
# the low ones). It only ORDERS the store; equality is always decided on the
# full row, so a collision costs a comparison and never a wrong value.
_HASH_M = (
    np.uint64(0x9E3779B97F4A7C15),
    np.uint64(0xC2B2AE3D27D4EB4F),
    np.uint64(0x165667B19E3779F9),
)

# `TripleMemo`'s merge policy (momwire#1168 U1). Each insert is sorted on its
# own and appended as a pending run; stored rows are re-sorted only when the
# pending rows exceed max(_MEMO_MERGE_MIN_ROWS, main / _MEMO_MERGE_FRACTION)
# (merge into main), or the pending runs exceed _MEMO_MAX_PENDING_RUNS (the
# runs compacted into one). The fraction makes main grow geometrically between
# merges, so a fill re-sorts main O(log n) times; the run cap bounds the
# searchsorted passes a lookup makes. Counted on bspline hub_deck(16) x8
# (419 inserts, 107k rows): 1 merge + 25 compactions, 0.82 M rows re-sorted.
# The #1168 audit's prototype re-sorted its pending store on EVERY insert —
# 417 re-sorts, 12.4 M rows — and ran bspline slower than the dict did.
_MEMO_MERGE_MIN_ROWS = 1 << 16
_MEMO_MERGE_FRACTION = 4
_MEMO_MAX_PENDING_RUNS = 16


def _row_hash(keys):
    """uint64 hash of normalised (n, 3) float rows (see `_HASH_M`)."""
    b = keys.view(np.uint64)
    h = b[:, 0] * _HASH_M[0]
    h ^= b[:, 1]
    h *= _HASH_M[1]
    h ^= b[:, 2]
    h *= _HASH_M[2]
    h ^= h >> np.uint64(29)
    return h


class TripleMemo:
    """The caller-owned cross-call memo of `designed_tables` (momwire#688),
    held as arrays (momwire#1168 U1).

    The contract is the dict's it replaces, `_designed_tables_reference`:
    the key is the exact (ρ, z, z′) float triple, −0.0 and 0.0 are one key
    (rows are stored as `row + 0.0`), a NaN row never matches, a hit returns
    the very floats first evaluated, and a triple is evaluated only when the
    memo does not hold it. So it decides only HOW a row is found, never which
    rows are fresh nor their order — and `designed_tables` through it is
    bit-identical to the dict route.

    One difference, on the failure path only: a call that raises part-way
    inserts nothing (the dict left None sentinels that made every later ask
    of those keys raise). The refusals are per member, so the next ask of
    the same triple refuses again.

    Storage is a sorted main run plus sorted pending runs, each run the
    parallel arrays (hash, key, value, insertion sequence), sorted by hash;
    a lookup is one searchsorted per run and a full-row compare, walking
    forward over equal hashes. See `_MEMO_MERGE_MIN_ROWS` for the merge
    policy. `stats` counts the work (lookups, hits, collisions: hash-equal
    compares with a different key; merges and compactions: re-sorts of
    stored rows).

    Iterating gives the keys as float tuples in insertion order, which
    `designed_tables` makes first-appearance order — the dict's order.

    With the hash kernel (`_HASH_MEMO`, momwire#1224) the store is one
    `TripleTable` instead of the runs: the same keys under the same equality
    (`row + 0.0`, NaN never found), the first insertion of a key answering
    for it as the runs' walk does, and the values copied in and out. Only
    `lookups`, `hits` and `inserts` are counted there; the runs' merge and
    collision counts have no meaning for it.
    """

    def __init__(self):
        self._table = None
        if _HASH_MEMO and _FACTORIZE and _HAVE_FACTORIZE_ACCEL:
            self._table = _accel.acc.TripleTable(N_KEYS)
        self._main = self._empty_run()
        self._pending = []
        self._n_pending = 0
        self._seq = 0
        self.stats = dict.fromkeys(
            ("lookups", "hits", "collisions", "inserts", "merges", "compactions"),
            0,
        )
        # The fill's plane-sheet plan (`SheetPlan`, momwire#1173 Design E
        # phase 2): one memo is one fill, so the plan the fill decided before
        # its first evaluation rides here and every call through this memo
        # reads it. None: no plan, every row exact.
        self.sheet_plan = None

    @staticmethod
    def _empty_run():
        return (
            np.empty(0, dtype=np.uint64),
            np.empty((0, 3), dtype=float),
            np.empty((0, N_KEYS), dtype=np.complex128),
            np.empty(0, dtype=np.int64),
        )

    def __len__(self):
        if self._table is not None:
            return len(self._table)
        return self._main[0].size + self._n_pending

    def _runs(self):
        return (self._main, *self._pending)

    def lookup(self, rows):
        """(hit, block) for (n, 3) float rows: `block[i]` holds the stored
        value where `hit[i]`, and is uninitialised elsewhere."""
        n = rows.shape[0]
        if self._table is not None:
            self.stats["lookups"] += n
            hit, block = self._table.lookup(rows)
            self.stats["hits"] += int(np.count_nonzero(hit))
            return hit, block
        hit = np.zeros(n, dtype=bool)
        block = np.empty((n, N_KEYS), dtype=np.complex128)
        self.stats["lookups"] += n
        if n == 0 or len(self) == 0:
            return hit, block
        keys = rows + 0.0
        hq = _row_hash(keys)
        todo = np.arange(n)
        for h, k, v, _s in self._runs():
            if todo.size == 0:
                break
            if h.size == 0:
                continue
            found = self._find(h, k, hq[todo], keys[todo])
            ok = found >= 0
            block[todo[ok]] = v[found[ok]]
            hit[todo[ok]] = True
            # A key lives in exactly one run (only misses are inserted), so a
            # row found here is not looked for again.
            todo = todo[~ok]
        self.stats["hits"] += int(np.count_nonzero(hit))
        return hit, block

    def contains(self, rows):
        """Bool mask over (n, 3) float rows: which the memo holds -- `lookup`'s
        `hit` under the same key rule (`row + 0.0`, a NaN row never held),
        without its value block and without counting in `stats`."""
        n = rows.shape[0]
        if self._table is not None:
            return self._table.contains(rows)
        held = np.zeros(n, dtype=bool)
        if n == 0 or len(self) == 0:
            return held
        keys = rows + 0.0
        hq = _row_hash(keys)
        todo = np.arange(n)
        for h, k, _v, _s in self._runs():
            if todo.size == 0:
                break
            if h.size == 0:
                continue
            found = self._find(h, k, hq[todo], keys[todo])
            ok = found >= 0
            held[todo[ok]] = True
            todo = todo[~ok]
        return held

    @classmethod
    def key_set(cls, rows):
        """A memo holding the distinct (m, 3) `rows` as keys only, for
        `contains` (`designed_rows`' `keep`): its values are NaN and never
        read."""
        rows = np.asarray(rows, dtype=float)
        out = cls()
        out.insert(rows, np.full((rows.shape[0], N_KEYS), np.nan, dtype=np.complex128))
        return out

    def _find(self, h, k, hq, q):
        """Index into one run of each query's key, −1 where absent."""
        found = np.full(hq.size, -1, dtype=np.intp)
        live = np.arange(hq.size)
        pos = np.searchsorted(h, hq, side="left")
        while live.size:
            p = pos[live]
            keep = p < h.size
            live, p = live[keep], p[keep]
            keep = h[p] == hq[live]
            live, p = live[keep], p[keep]
            eq = np.all(k[p] == q[live], axis=1)
            found[live[eq]] = p[eq]
            live = live[~eq]
            self.stats["collisions"] += live.size
            pos[live] += 1
        return found

    def insert(self, rows, vals):
        """Store (m, 3) rows the memo does not hold, with their (m, 6) values,
        in the order given."""
        m = rows.shape[0]
        if m == 0:
            return
        if self._table is not None:
            self._table.insert(rows, vals)
            self.stats["inserts"] += m
            return
        keys = rows + 0.0
        h = _row_hash(keys)
        o = np.argsort(h, kind="stable")
        seq = np.arange(self._seq, self._seq + m, dtype=np.int64)
        self._seq += m
        self._pending.append((h[o], keys[o], np.asarray(vals)[o], seq[o]))
        self._n_pending += m
        self.stats["inserts"] += m
        if self._n_pending > max(
            _MEMO_MERGE_MIN_ROWS, self._main[0].size // _MEMO_MERGE_FRACTION
        ):
            # A merge of ONE non-empty run is that run: it is sorted by hash,
            # and the stable sort of a sorted array is the identity. That is
            # the first big insert into a fresh memo (the main sandwich's one
            # table call, momwire#1168), where copying it set the fill's peak.
            live = [r for r in self._runs() if r[0].size]
            self._main = live[0] if len(live) == 1 else self._merged(live)
            del live
            self._pending = []
            self._n_pending = 0
            self.stats["merges"] += 1
        elif len(self._pending) > _MEMO_MAX_PENDING_RUNS:
            self._pending = [self._merged(self._pending)]
            self.stats["compactions"] += 1

    @staticmethod
    def _merged(runs):
        """One run from sorted runs. The stable sort is timsort on uint64,
        which merges the presorted runs rather than sorting from scratch."""
        o = np.argsort(np.concatenate([r[0] for r in runs]), kind="stable")
        return tuple(np.concatenate([r[f] for r in runs])[o] for f in range(4))

    def keys(self):
        """The stored keys as float tuples, in insertion order."""
        if self._table is not None:
            return [tuple(r) for r in self._table.keys().tolist()]
        runs = self._runs()
        seq = np.concatenate([r[3] for r in runs])
        k = np.concatenate([r[1] for r in runs])[np.argsort(seq)]
        return [tuple(r) for r in k.tolist()]

    def values(self):
        """The stored (6,) values, in insertion order."""
        if self._table is not None:
            return list(self._table.values())
        runs = self._runs()
        seq = np.concatenate([r[3] for r in runs])
        return list(np.concatenate([r[2] for r in runs])[np.argsort(seq)])

    def __iter__(self):
        return iter(self.keys())


class _SortedIds:
    """Exact-`==` lookup of floats among `values` (distinct under `!=`):
    `ids(q)` is the index into `values` of each query, -1 where absent.
    Sorted once; a query is one `searchsorted` and one compare, so -0.0
    finds 0.0 (they compare equal and sort together) and NaN finds
    nothing (it never compares equal) — `TripleMemo`'s key equality."""

    def __init__(self, values):
        values = np.asarray(values, dtype=float)
        self._order = np.argsort(values, kind="stable")
        self._sorted = values[self._order]

    def ids(self, q):
        q = np.asarray(q, dtype=float)
        out = np.full(q.shape, -1, dtype=np.intp)
        if self._sorted.size == 0:
            return out
        i = np.minimum(np.searchsorted(self._sorted, q), self._sorted.size - 1)
        ok = self._sorted[i] == q
        out[ok] = self._order[i[ok]]
        return out


class _SortedCodes:
    """`_SortedIds` for non-negative int64 codes."""

    def __init__(self, codes):
        codes = np.asarray(codes, dtype=np.int64)
        self._order = np.argsort(codes, kind="stable")
        self._sorted = codes[self._order]

    def ids(self, q):
        q = np.asarray(q, dtype=np.int64)
        out = np.full(q.shape, -1, dtype=np.intp)
        if self._sorted.size == 0:
            return out
        i = np.minimum(np.searchsorted(self._sorted, q), self._sorted.size - 1)
        ok = (self._sorted[i] == q) & (q >= 0)
        out[ok] = self._order[i[ok]]
        return out


# A `KeyIndex` answers its first few small lookups by indexing the QUERIES
# and passing every key through them (`_ids_reverse`), and builds the key
# table only when a lookup is at least 1/ratio of the keys or the calls run
# out: a crossing fill's few slow ends then never pay for it.
_KEY_REVERSE_RATIO = 16
_KEY_REVERSE_CALLS = 16
# `KeyIndex._index` before its first lookup builds it, and `ProductSet._codes`
# when lookups go through the groups (`ProductSet._group_lookup`).
_LAZY_CODES = object()
_BY_GROUP = object()


class KeyIndex:
    """Exact-`==` lookup of a product's line KEYS (ρ_eff, z_line): `ids(r, zl)`
    is the global key id of each query pair — its index into `key_r` /
    `key_zl` — and −1 where no key holds it. Two pairs are one key iff both
    floats compare equal (−0.0 with 0.0, NaN never), the classes
    `_crossing_fill._product_plan` numbers its keys by.

    Split out of `ProductSet.value_rows` (whose key step it is, unchanged) so
    the crossing fill's end loops can name a key without a per-group Python
    map (momwire#1224): the plan builds it once and hands it to the
    `ProductSet` it describes, so the two share the sorted arrays."""

    def __init__(self, key_r, key_zl):
        self.n_key = int(np.asarray(key_r).size)
        self._key_r = key_r
        if _FACTORIZE and _HAVE_FACTORIZE_ACCEL and self.n_key <= _FACTORIZE_MAX_ROWS:
            # The hash index (momwire#1224, `_accel_factorize.cpp`): the keys
            # are distinct pairs, so the stored row an exact-`==` query finds
            # IS its global key id, under the same equality as the searches
            # below (−0.0 with 0.0, NaN never). The ρ classes are then formed
            # when `take_r_classes` asks, by the same `np.unique`. Built on
            # the first `ids` (the crossing fill's tiles never ask, and the
            # table is ~40 B a key beside the plan's own arrays).
            self._index = _LAZY_CODES
            self._key_zl = key_zl
            self._r_classes = None
            self._reverse_left = _KEY_REVERSE_CALLS
            return
        self._index = None
        # Each key's two class numbers straight from the sorts (momwire#1224)
        # rather than searched back afterwards: `np.unique(..., return_
        # inverse=True)` sorts and merges `==` neighbours (−0.0 with 0.0;
        # −0.0 cannot occur in rho_eff >= a > 0 anyway), so a key's inverse is
        # the index a search of the unique array finds for it. Only the codes'
        # internal numbering could differ from the searched one, and `ids`
        # answers global key ids, which do not depend on it.
        # The ρ classes are handed once to `_crossing_fill._ProductTiles`,
        # which classes the keys by exact ρ the same way (`take_r_classes`);
        # not kept past that, they are two key-length arrays.
        r_u, r_inv = np.unique(key_r, return_inverse=True)
        zl_u, zl_inv = np.unique(key_zl, return_inverse=True)
        r_inv = np.asarray(r_inv).ravel()
        self._r_classes = (r_u, r_inv)
        self._r_ids = _SortedIds(r_u)
        self._zl_ids = _SortedIds(zl_u)
        key_code = r_inv.astype(np.int64) * zl_u.size + np.asarray(zl_inv).ravel()
        del zl_inv
        self._n_zl = zl_u.size
        self._key_ids = _SortedCodes(key_code)

    def _ids_reverse(self, r, zl):
        """`ids` for a few queries before the key table exists: the queries
        are indexed instead, and every key looked up among them -- one pass
        over the keys against a table the size of the queries. The same
        equality both ways (-0.0 with 0.0, NaN never), so the same ids."""
        rr, zz = r.ravel(), zl.ravel()
        q_index = _accel.acc.RowIndex([rr, zz])
        hit = q_index.find(
            [
                np.asarray(self._key_r, dtype=float),
                np.asarray(self._key_zl, dtype=float),
            ],
            cancel_flag=_cancel.ptr(),
        )
        k = np.flatnonzero(hit >= 0)
        # The keys are distinct pairs, so a query equals at most one key.
        key_of = np.full(rr.size, -1, dtype=np.intp)
        key_of[hit[k]] = k
        canon = q_index.find([rr, zz], cancel_flag=_cancel.ptr())
        out = np.full(rr.size, -1, dtype=np.intp)
        ok = canon >= 0
        out[ok] = key_of[canon[ok]]
        return out.reshape(r.shape)

    def drop_index(self):
        """Forget a key table built lazily (`ids`), returning to the state
        before it: the next lookup indexes its queries or builds the table
        again, the same ids either way (momwire#1335). The crossing fill's
        fused end loops make their lookups before the tiles run; at razor's
        inverted L x32 the table is ~0.37 GB that would otherwise stand
        through the whole tile pass. A table built eagerly (no hash kernel)
        is kept."""
        if (
            self._index is not None
            and self._index is not _LAZY_CODES
            and getattr(self, "_key_zl", None) is not None
        ):
            self._index = _LAZY_CODES

    def take_r_classes(self):
        """`np.unique(key_r, return_inverse=True)` (the inverse flat), from
        the construction the first time and formed again after that."""
        got, self._r_classes = self._r_classes, None
        if got is None:
            u, inv = np.unique(self._key_r, return_inverse=True)
            got = (u, np.asarray(inv).ravel())
        return got

    def ids(self, r, zl):
        if self._index is _LAZY_CODES:
            r_b, zl_b = np.broadcast_arrays(np.asarray(r, float), np.asarray(zl, float))
            if self._reverse_left > 0 and r_b.size * _KEY_REVERSE_RATIO <= self.n_key:
                self._reverse_left -= 1
                return self._ids_reverse(r_b, zl_b)
            self._index = _accel.acc.RowIndex(
                [
                    np.asarray(self._key_r, dtype=float),
                    np.asarray(self._key_zl, dtype=float),
                ]
            )
            # `key_zl` is kept (the plan and the product hold the same
            # array anyway): `drop_index` can return to the lazy state.
        if self._index is not None:
            r, zl = np.broadcast_arrays(np.asarray(r, float), np.asarray(zl, float))
            kj = self._index.find([r.ravel(), zl.ravel()], cancel_flag=_cancel.ptr())
            return kj.astype(np.intp, copy=False).reshape(r.shape)
        ri = self._r_ids.ids(r)
        li = self._zl_ids.ids(zl)
        ok = (ri >= 0) & (li >= 0)
        kj = np.full(ri.shape, -1, dtype=np.intp)
        kj[ok] = self._key_ids.ids(ri[ok].astype(np.int64) * self._n_zl + li[ok])
        return kj


class ProductSet:
    """The distinct triples of a crossing main sandwich held as FACTORS
    (momwire#1173 design B), built by `_crossing_fill._product_plan`.

    The grouped side's nodes fall into groups sharing one exact (x, y); within
    a group, ρ to every node of the other ("line") side is one line of
    values, so the group's triples are {its distinct z} × {the line's distinct
    (ρ_eff, z_line)} and the stored set is the union of those products over
    the groups. `slot` says which table slot the grouped z fills: "z" when
    the grouped side is the ABOVE axis (the triple is (ρ_eff, z_g, z_line)),
    "zp" when it is the below one ((ρ_eff, z_line, z_g)).

    Ids are exact-`==` classes (−0.0 with 0.0; no NaN reaches a product, the
    plan refuses non-finite nodes): `gz` holds one representative float per
    grouped-z id, `key_r` / `key_zl` one per key id. Group g stores
    `rowtab[g]`, a (|z of g|, |keys of g|) table of VALUE rows — the index
    into `vals` holding that triple's six values, with the evaluation's
    member order (`designed_rows_permuted`) already composed in — plus
    `zid[g]` / `kid[g]`, its local z and key ids as global ids; `row_vrow[i]`
    is the value row of evaluated row i (`pos`, or `arange`). A triple held
    by several groups is ONE row (the plan dedups on (z id, key id)), so
    every rowtab entry naming it names the same value row.

    `value_rows(rows)` answers the lookup: the value row of each (n, 3)
    (ρ_eff, z, z′) query, −1 where the set does not hold it.

    `kernels` (momwire#1173 design C) names the `KEYS` columns `vals` holds,
    in its column order; the rest were never stored. The crossing fill's
    tiled route keeps only V and W — the end loops' two tables — so a
    lookup's block carries NaN in the other four columns (`value_block`),
    which poisons any reader that was not supposed to exist rather than
    handing it a plausible zero. `row_vrow=None` is the identity (the value
    block is in row order). `complete` is False while a tiled evaluation is
    still filling `vals`; a lookup that HITS then refuses
    (`ProductMemo.lookup`).

    `vals=None` with `n_rows` (design C phase 2): the rows' values are not
    kept at all — the crossing fill's fused end loops read them inside the
    tiles, and every other reader of this product only ever misses it. The
    factors still answer `value_rows`, so a miss is decided exactly as with
    the values in hand, and a hit refuses rather than inventing one."""

    def __init__(
        self,
        slot,
        vals,
        row_vrow,
        gz,
        key_r,
        key_zl,
        rowtab,
        zid,
        kid,
        kernels=KEYS,
        n_rows=None,
        key_index=None,
        by_group=False,
    ):
        if slot not in ("z", "zp"):
            raise ValueError(f"slot must be 'z' or 'zp', got {slot!r}")
        kernels = tuple(kernels)
        if not set(kernels) <= set(KEYS):
            raise ValueError(f"unknown kernels {kernels!r}")
        if vals is not None and vals.shape[1] != len(kernels):
            raise ValueError(f"vals has {vals.shape[1]} columns for {kernels!r}")
        if vals is None and (n_rows is None or row_vrow is not None):
            raise ValueError("a product without values takes n_rows and no row_vrow")
        self.slot = slot
        self.vals = vals
        self.kernels = kernels
        self.row_vrow = row_vrow
        self.gz = gz
        self.key_r = key_r
        self.key_zl = key_zl
        self.rowtab = rowtab
        self.zid = zid
        self.kid = kid
        if vals is None:
            self.n_rows = int(n_rows)
        else:
            self.n_rows = int(vals.shape[0] if row_vrow is None else row_vrow.size)
        self.complete = True
        self.fast = None  # the crossing fill's end-loop index, if it built one
        self._gz_ids = _SortedIds(gz)
        # `key_index`: the plan's `KeyIndex` over these very keys, shared
        # rather than rebuilt.
        self.keys = KeyIndex(key_r, key_zl) if key_index is None else key_index
        n_key = key_r.size
        self._n_key = n_key
        if (
            len(rowtab) == 1
            and np.array_equal(zid[0], np.arange(gz.size))
            and np.array_equal(kid[0], np.arange(n_key))
        ):
            # One group whose local ids are the global ones (the plan numbers
            # both factors by first appearance over that one group): the row
            # table is indexed by the global ids directly.
            self._codes = None
        elif by_group:
            # Looked up through the groups holding each asked z id
            # (`_group_lookup`): the merged candidates' code table is
            # O(candidates), and the lookups that reach a product are a few
            # slow ends' rows.
            self._codes = _BY_GROUP
            self._zmap = None
        else:
            codes, vrow = [], []
            for tab, zi, kj in zip(rowtab, zid, kid):
                codes.append(
                    (zi[:, None].astype(np.int64) * n_key + kj[None, :]).ravel()
                )
                vrow.append(tab.ravel())
            codes, first = np.unique(np.concatenate(codes), return_index=True)
            self._codes = _SortedCodes(codes)
            self._code_vrow = np.concatenate(vrow)[first]

    def value_rows(self, rows):
        rows = np.asarray(rows, dtype=float)
        out = np.full(rows.shape[0], -1, dtype=np.intp)
        if rows.shape[0] == 0:
            return out
        gcol, lcol = (1, 2) if self.slot == "z" else (2, 1)
        zi = self._gz_ids.ids(rows[:, gcol])
        kj = self.keys.ids(rows[:, 0], rows[:, lcol])
        ok = (zi >= 0) & (kj >= 0)
        if self._codes is None:
            out[ok] = self.rowtab[0][zi[ok], kj[ok]]
            return out
        if self._codes is _BY_GROUP:
            idx = np.flatnonzero(ok)
            out[idx] = self._group_lookup(zi[idx], kj[idx])
            return out
        c = self._codes.ids(zi[ok].astype(np.int64) * self._n_key + kj[ok])
        hit = c >= 0
        idx = np.flatnonzero(ok)
        out[idx[hit]] = self._code_vrow[c[hit]]
        return out

    def _group_lookup(self, zi, kj):
        """The value row of each (z id, key id) pair, −1 where no group holds
        it: for each asked z id, the groups whose z factor holds it, and in
        each the asked keys among its own (`kid[g]`, searched). A pair two
        groups hold is ONE row (the plan merged them), so the first group
        found answers what the code table answered."""
        if self._zmap is None:
            zmap = {}
            for g, zg in enumerate(self.zid):
                for zl, z in enumerate(zg.tolist()):
                    zmap.setdefault(z, []).append((g, zl))
            self._zmap = zmap
        out = np.full(zi.size, -1, dtype=np.intp)
        if zi.size == 0:
            return out
        o = np.argsort(zi, kind="stable")
        zs = zi[o]
        cuts = np.flatnonzero(zs[1:] != zs[:-1]) + 1
        # A group's local key of global key k by a stamp per key (the group
        # last marked, and the local id there): no per-group sort.
        # Marking a group writes all its keys, so re-marking whenever the
        # group changes keeps every stamp == g a key of g, with its local id.
        stamp = np.full(self._n_key, -1, dtype=np.int64)
        local = np.zeros(self._n_key, dtype=np.int64)
        marked = -1
        for sel in np.split(o, cuts):
            for g, zl in self._zmap.get(int(zi[sel[0]]), ()):
                todo = sel[out[sel] < 0]
                if todo.size == 0:
                    break
                if marked != g:
                    kg = self.kid[g]
                    stamp[kg] = g
                    local[kg] = np.arange(kg.size)
                    marked = g
                q = kj[todo]
                hit = stamp[q] == g
                out[todo[hit]] = self.rowtab[g][zl, local[q[hit]]]
        return out

    def values_of(self, vrows, key):
        """Kernel `key`'s values of value rows `vrows` (the stored floats)."""
        if self.vals is None:
            raise RuntimeError("this product's values were not kept")
        return self.vals[vrows, self.kernels.index(key)]

    def row_keys(self):
        """The stored triples as float tuples in ROW order (the order they
        were evaluated in), each as the array memo would key it
        (`row + 0.0`), for `ProductMemo.keys`. Test-sized; O(rows)."""
        n = self.n_rows
        z_of, k_of = np.full(n, -1, np.intp), np.full(n, -1, np.intp)
        for tab, zi, kj in zip(self.rowtab, self.zid, self.kid):
            z_of[tab] = np.broadcast_to(zi[:, None], tab.shape)
            k_of[tab] = np.broadcast_to(kj[None, :], tab.shape)
        vrow = self.value_rows_in_order()
        z_i, k_j = z_of[vrow], k_of[vrow]
        g = self.gz[z_i] + 0.0
        r, zl = self.key_r[k_j] + 0.0, self.key_zl[k_j] + 0.0
        cols = (r, g, zl) if self.slot == "z" else (r, zl, g)
        return [tuple(t) for t in np.stack(cols, axis=1).tolist()]

    def value_rows_in_order(self):
        """`row_vrow`, with the identity spelled out."""
        if self.row_vrow is None:
            return np.arange(self.n_rows, dtype=np.intp)
        return self.row_vrow

    def value_block(self, vrows):
        """The (n, 6) `KEYS`-ordered values of value rows `vrows`: the
        stored columns copied (the very floats), the others NaN."""
        vrows = np.asarray(vrows)
        if self.vals is None:
            raise RuntimeError("this product's values were not kept")
        if self.kernels == KEYS:
            return self.vals[vrows]
        out = np.full((vrows.size, len(KEYS)), np.nan + 1j * np.nan)
        for j, key in enumerate(self.kernels):
            out[:, KEYS.index(key)] = self.vals[vrows, j]
        return out


class ProductMemo(TripleMemo):
    """A `TripleMemo` whose bulk is a `ProductSet` (momwire#1173 design B).

    The crossing main sandwich's rows go into the product set, held as
    factors plus the value block; every row inserted afterwards (the end
    loops' fresh rows) goes into the inherited array memo. The two are
    disjoint — only a lookup's MISSES are inserted, and a lookup asks the
    product — so `lookup` decides hit / fresh and returns values exactly as
    one `TripleMemo` holding their union would: a key is held iff one of
    them holds it, and a hit returns the very floats evaluated for it. The
    contract `designed_tables` relies on (which rows are fresh, in which
    order, with which stored values) is therefore the array memo's.

    Without a product it IS a `TripleMemo`: every method defers to it."""

    def __init__(self):
        super().__init__()
        self.product = None
        # Set by a caller that has PROVED every row it is about to look up
        # misses the product (the crossing fill's fused slow-end prepass,
        # momwire#1335): the product is then not asked, which answers the
        # same misses without a pass over its keys.
        self.misses_proven = False

    def set_product(self, product):
        if self.product is not None or TripleMemo.__len__(self):
            raise ValueError("a product goes into an empty ProductMemo, once")
        self.product = product
        self.stats["inserts"] += product.n_rows

    def __len__(self):
        n = TripleMemo.__len__(self)
        return n if self.product is None else n + self.product.n_rows

    def lookup(self, rows):
        if self.product is None:
            return super().lookup(rows)
        # The array memo first (it counts the lookups and its own hits), then
        # the product for what it missed; a key is in at most one of them.
        if TripleMemo.__len__(self):
            hit, block = super().lookup(rows)
        else:
            hit = np.zeros(rows.shape[0], dtype=bool)
            block = np.empty((rows.shape[0], N_KEYS), dtype=np.complex128)
            self.stats["lookups"] += rows.shape[0]
        todo = np.flatnonzero(~hit)
        if todo.size and not self.misses_proven:
            v = self.product.value_rows(rows[todo] + 0.0)
            ok = v >= 0
            # A product still being evaluated, or one whose values were not
            # kept (design C phase 2), answers only its MISSES: those are
            # decided by the factors alone, so they are what the finished
            # product would answer. A hit would need a value not in hand.
            if ok.any() and not self.product.complete:
                raise RuntimeError(
                    "the product is still being evaluated; nothing reads it yet"
                )
            if ok.any():
                block[todo[ok]] = self.product.value_block(v[ok])
                hit[todo[ok]] = True
                self.stats["hits"] += int(np.count_nonzero(ok))
        return hit, block

    def keys(self):
        own = super().keys()
        return own if self.product is None else self.product.row_keys() + own

    def values(self):
        own = super().values()
        if self.product is None:
            return own
        p = self.product
        return list(p.value_block(p.value_rows_in_order())) + own


def designed_tables(
    eps_t,
    k2,
    rho,
    z,
    zp,
    rtol=1e-10,
    lam_mult=_LAM_MULT,
    memo=None,
    group_labels=None,
    keep=None,
):
    """Broadcast wrapper over the designed evaluation. Accepts z′ = 0 and
    z = 0 exactly (no clamp); refuses only R = 0. Returns dict over `KEYS`.

    Duplicate (ρ, z, z′) triples are evaluated ONCE per call (ε̃, k₂,
    rtol are fixed inside a call, so the triple determines the value):
    a symmetric deck's cross mesh repeats triples IEEE-exactly — the
    4-radial fan's is exactly 4.00× duplicated (probe40's census,
    momwire#680 U1) — and a cache hit returns the very same floats, so
    the memo is bit-identical to the unmemoized loop by construction.
    Keys are exact float tuples: no rounding, no tolerance, nothing to
    convention-gate.

    `memo` (momwire#688): an optional CALLER-OWNED `TripleMemo` extends the
    dedup across calls — the crossing fill's admissibility split makes many
    designed calls per fill (near batch, far-block samples), and a
    symmetric deck repeats triples ACROSS those calls exactly as it does
    within one. The caller must hold (ε̃, k₂, rtol) fixed for the memo's
    lifetime — the key is the triple alone, exactly as within a call. A
    dict is refused: it is `_designed_tables_reference`'s memo, kept as the
    in-process reference for the array one (momwire#1168 U1), and a dict
    passed here would otherwise be the silent slow route.

    The memo layer stays HERE whichever route serves: the dedup happens
    first, and only the unique triples reach one of the four machines
    (`_evaluate_fresh`). The dispatch, in order:

      column route (default), twin built  : `near_interface_six_columns`,
                                            the whole grouping in ONE call;
      column route, twin off              : the `six_columns` loop, under
                                            the #898 BLAS pin;
      point route, twin built             : `near_interface_six_batch`;
      point route, twin off               : the `six_point` loop.

    The numpy `six_point` walk is the reference for all of them; each twin
    is gated against ITS OWN numpy walk at 1e-12 RELATIVE and the column
    route against the reference's own 1e-10, never bit.

    On the column route the unique triples are grouped by `group_columns`
    (exact ρ) and each group evaluated once, which is where the 11–15× comes from: a real crossing
    set puts every point in a column of ≥ 32 mast heights. The grouping was
    by (ρ, z′) until momwire#899; see `group_columns` for why it is not ρ
    alone. The dedup, the fresh set's order and the scatter below are the
    same on every route — only the arithmetic that fills the fresh rows
    differs.

    The dedup is one `np.unique` over the asked triples (momwire#899): the
    asked set is ~3× the unique set on a crossing fill, and the two Python
    passes over it that stood here were 10–15 % of the column route. The
    cross-call lookup is `TripleMemo`'s array search (momwire#1168 U1): the
    dict it replaced cost a tuple build and two hash probes per unique row,
    ~57 % of this function's time on razor hub_deck(16) x8.

    `group_labels` (momwire#1168 U4): an integer per asked point, broadcast
    with `rho`, that lets ONE call stand in for a sequence of calls sharing
    `memo` — label i marking the points call i would have asked, labels
    ascending in the asked order. The column routes then group fresh rows by
    (label, exact ρ) instead of exact ρ, and a unique row takes the label of
    its FIRST appearance. That reproduces the sequence exactly:

      * hit or fresh — a row first asked by call i is, in the sequence, a hit
        iff the memo held it before the sequence (the calls before i never
        asked it); in the batch it is looked up against that same memo;
      * the column — a fresh row is evaluated by call i, the first to ask it,
        in call i's column of its ρ; every later call hits the memo. Call i's
        fresh set is exactly the batch's fresh rows labelled i, in the same
        first-appearance order, so each column has the same members in the
        same order and picks the same rule;
      * the store — the memo receives the same rows with the same values in
        the same order (first-appearance order runs through call 0's fresh
        rows, then call 1's, ...).

    Without the labels, fresh rows of two calls that share a ρ merge into one
    column, whose smaller s_min widens the rule for the other's members: the
    #1168 audit's naive batching moved 12 of 1.96 M Z entries (4.7e-20 of
    max|Z|) that way. The point routes evaluate each row on its own and
    ignore the labels. Without `memo` the sequence dedups nothing across its
    calls, which one call cannot reproduce, so labels need a memo.

    `keep` (a `TripleMemo.key_set`, momwire#1860 B2) is `designed_rows`':
    of the fresh rows only those it holds are inserted into `memo`. The
    lookup comes first, so the answer is the same bits; only what a LATER
    call through `memo` can hit changes, and the caller vouches that every
    row such a call asks is in `keep`.
    """
    _check_memo(memo)
    rho_b, z_b, zp_b = np.broadcast_arrays(
        np.asarray(rho, float), np.asarray(z, float), np.asarray(zp, float)
    )
    rows, inverse = _unique_rows(rho_b, z_b, zp_b)
    labels = None
    if group_labels is not None and rows.shape[0]:
        if memo is None:
            raise ValueError("group_labels stand for calls sharing a memo; pass one")
        lab = np.broadcast_to(np.asarray(group_labels), rho_b.shape).ravel()
        if not np.issubdtype(lab.dtype, np.integer):
            raise TypeError(f"group_labels must be integers, got {lab.dtype}")
        # `_unique_rows` numbers rows in first-appearance order, so a row's
        # first appearance is exactly where the running max of the inverse
        # steps up (as in `_crossing_fill._chunked_tables`).
        prev = np.maximum.accumulate(np.concatenate(([-1], inverse[:-1])))
        labels = lab[np.flatnonzero(inverse > prev)]
    block = _designed_block(eps_t, k2, rows, rtol, lam_mult, memo, labels, keep)
    if rows.shape[0]:
        # The scatter a kernel at a time: the same copies as
        # `ascontiguousarray(block[inverse].T)`, without its (n, 6) gather
        # alive beside the (6, n) answer (momwire#1168).
        out = np.empty((N_KEYS, inverse.size), dtype=np.complex128)
        for i in range(N_KEYS):
            np.take(block[:, i], inverse, out=out[i])
        out = out.reshape((N_KEYS,) + rho_b.shape)
    else:
        out = np.empty((N_KEYS,) + rho_b.shape, dtype=np.complex128)
    return dict(zip(KEYS, out))


def _check_memo(memo):
    if memo is not None and not isinstance(memo, TripleMemo):
        raise TypeError(
            f"designed_tables takes a TripleMemo, got {type(memo).__name__}; "
            "a dict memo is _designed_tables_reference's"
        )


def _designed_block(
    eps_t, k2, rows, rtol, lam_mult, memo, labels, keep=None, keep_mask=None
):
    """`designed_tables` between its dedup and its scatter: the (m, 6) values
    of `rows` (distinct triples, first-appearance order), memo hits copied
    from the memo, the rest evaluated by `_evaluate_fresh` and inserted --
    only those `keep` holds when a `keep` is given, or those `keep_mask`
    marks (one bool per row of `rows`; `designed_rows`)."""
    if memo is None:
        # Every row is fresh and in order, so the block IS the evaluation's
        # answer: the copy `block[arange] = vals` into a second (m, 6) array
        # moved the same floats to the same places (momwire#1173 design B).
        if rows.shape[0] == 0:
            return np.empty((0, N_KEYS), dtype=np.complex128)
        return _evaluate_fresh(eps_t, k2, rows, rtol, lam_mult, labels=labels)
    hit, block = memo.lookup(rows)
    fresh_pos = np.flatnonzero(~hit)  # ascending: first-appearance order
    if fresh_pos.size:
        sub = rows[fresh_pos]
        vals = _evaluate_fresh(
            eps_t,
            k2,
            sub,
            rtol,
            lam_mult,
            labels=None if labels is None else labels[fresh_pos],
            plan=memo.sheet_plan,
        )
        block[fresh_pos] = vals
        if keep_mask is not None:
            ins = np.asarray(keep_mask, dtype=bool)[fresh_pos]
            sub, vals = sub[ins], vals[ins]
        elif keep is not None:
            # An empty key set holds nothing: no lookup to ask it.
            ins = keep.contains(sub) if len(keep) else np.zeros(sub.shape[0], bool)
            sub, vals = sub[ins], vals[ins]
        memo.insert(sub, vals)
        del sub, vals  # copied into `block` (and the memo); not needed below
    return block


def designed_rows(
    eps_t,
    k2,
    rows,
    rtol=1e-10,
    lam_mult=_LAM_MULT,
    memo=None,
    keep=None,
    keep_mask=None,
):
    """`designed_tables` over rows that are ALREADY DISTINCT, as the (m, 6)
    block in `KEYS` column order — row i for `rows[i]` — with no dedup and no
    scatter (momwire#1173).

    The same bits as `designed_tables(rows[:, 0], rows[:, 1], rows[:, 2])`,
    column j being that call's `KEYS[j]` table. Its dedup is the identity on
    such rows: `_unique_rows` makes each row its own group (distinct under
    `!=`, which is how `_unique_rows` produced them — NaN rows included, as
    NaN != NaN), numbered in first-appearance order, i.e. in the given order,
    and it hands back the very floats it was given. So the call sees the same
    fresh triples in the same order and grouping and fills `memo` the same
    way; its scatter is then a permutation by `arange`, a copy. What is saved
    is that copy — a (6, m) complex array beside the (m, 6) block — and the
    sort arrays of a dedup that finds nothing.

    The caller vouches for distinctness (`_crossing_fill._chunked_tables`
    passes `_unique_rows`' own output); rows that repeat would be evaluated
    once each and inserted twice, which the memo does not refuse.

    `keep` (a `TripleMemo.key_set`, momwire#1267): of the fresh rows, only
    those it holds are inserted into `memo`. Which rows are fresh, how they
    are grouped and what they evaluate to are unchanged -- the lookup comes
    first -- so the block is the same bits; what changes is only what a
    LATER call through `memo` can hit. A caller passes it when it knows
    every triple any later call on `memo` will ask (`_crossing_fill.
    _chunked_point_tables`: the ends loop's), so those later calls see the
    same hits, and the memo does not retain ~136 B per row it will never
    serve.

    `keep_mask` (momwire#1224 perf item 5): `keep.contains(rows)` already
    asked, one bool per row -- the same rows inserted, without the lookup.
    A caller that needed the answer before evaluating (`_crossing_fill`'s
    tile schedule, which pins the key rows to its first tile) passes it
    instead of `keep`."""
    _check_memo(memo)
    rows = np.asarray(rows, dtype=float)
    return _designed_block(eps_t, k2, rows, rtol, lam_mult, memo, None, keep, keep_mask)


def column_batches(rho, max_rows):
    """Cut the rows of a distinct-row list into batches of WHOLE exact-ρ
    columns (momwire#1267): a list of ascending index arrays that partition
    `range(rho.size)`, each at most `max_rows` long plus the rest of the
    one column that crosses its bound (a column longer than `max_rows` is a
    batch of its own).

    Why whole columns: the column routes (`_column_twin`, `_point_columns_
    exact`) evaluate a call's rows grouped by exact ρ, and a member's value
    depends on its column's membership (its smallest s = z − z′ picks the
    rule, `six_columns`; the #1168 audit's naive batching moved 12 of 1.96 M
    Z entries that way). A batch that holds every row of each ρ it touches
    hands each column the same members as one call over all the rows; its
    indices ascend, so the members keep their relative order and the
    columns their first-seen order (`_column_blocks`). The equivalence
    classes are `np.unique`'s on `rho`, the same function both twins group
    with. A sheet row's value is a function of the row alone
    (`_evaluate_fresh`), so the cut cannot move those either."""
    rho = np.asarray(rho, dtype=float)
    m = rho.size
    if m == 0:
        return []
    _u, inv, counts = np.unique(rho, return_inverse=True, return_counts=True)
    order = np.argsort(np.asarray(inv).ravel(), kind="stable")
    del inv
    starts = np.zeros(counts.size + 1, dtype=np.intp)
    np.cumsum(counts, out=starts[1:])
    # Each cut is the first column start at or past a multiple of max_rows.
    targets = np.arange(max(1, int(max_rows)), m, max(1, int(max_rows)))
    cuts = np.unique(np.concatenate(([0, m], starts[np.searchsorted(starts, targets)])))
    return [np.sort(order[a:b]) for a, b in zip(cuts[:-1], cuts[1:])]


def designed_rows_permuted(
    eps_t, k2, rows, rtol=1e-10, lam_mult=_LAM_MULT, sheet_plan=None
):
    """`designed_rows(..., memo=None)` without its final reorder: `(vals,
    pos)` with row i's six values at `vals[pos[i]]`, or `pos` None when
    `vals` is already in row order (momwire#1173 design B).

    The column twin answers in its COLUMN-MEMBER order, and `_evaluate_fresh`
    then copies that (m, 6) block into row order — a second complex array as
    large as the first, live beside it, at the table evaluation's peak. A
    caller that reads the block through an index anyway (the crossing fill's
    product tables and `ProductMemo`) composes `pos` into that index instead:
    `vals[pos[i]]` is the element `out[i]` was copied from, so every value
    read is the same float and nothing is recomputed. The other three routes
    answer in row order and return `pos` None.

    `sheet_plan` is the fill's `SheetPlan` (the caller holds the fill's memo
    and passes its plan, since this entry takes no memo)."""
    rows = np.asarray(rows, dtype=float)
    if rows.shape[0] == 0:
        return np.empty((0, N_KEYS), dtype=np.complex128), None
    return _evaluate_fresh(
        eps_t, k2, rows, rtol, lam_mult, permuted=True, plan=sheet_plan
    )


def _evaluate_fresh(
    eps_t, k2, sub, rtol, lam_mult, labels=None, permuted=False, plan=None
):
    """The six values of each (m, 3) row of `sub` (distinct triples, in
    first-appearance order), as (m, 6), row i for sub[i] — through the route
    `designed_tables` documents. Each branch hands its machine the same
    arguments in the same order as `_designed_tables_reference` does, which
    is what keeps the two routes' bits equal: on the column route a member's
    value depends on its column's membership (`six_columns`), so the fresh
    set and its grouping are the contract, not the values alone.

    `labels` (one integer per row of `sub`) split the column routes' groups by
    (label, exact ρ); see `designed_tables`' `group_labels`. The point routes
    evaluate each row alone and read no labels.

    `permuted=True` returns `(vals, pos)` instead (`designed_rows_permuted`):
    the column twin's block in member order with `pos` its row -> member map,
    or the row-ordered block and None on every other route.

    `plan` is the fill's `SheetPlan` (None: every row exact). A row on one
    of its planes is interpolated from that plane's sheet whatever call it
    arrives in, so how a fill cuts its rows into calls cannot move it.
    """
    _cancel.poll()
    if _use_column_route() and _use_column_accel():
        k_p = float(k2)
        k_m = k_medium(complex(eps_t), k_p)
        take = _sheet_take(sub, plan)
        if take is not None:
            return _evaluate_with_sheets(
                k_p, k_m, sub, lam_mult, labels, permuted, take, plan
            )
        _SHEET_STATS["exact_rows"] += sub.shape[0]
        return _column_twin(
            k_p, k_m, sub, lam_mult, labels, permuted, _plan_cache(plan)
        )
    if permuted:
        return _evaluate_fresh(eps_t, k2, sub, rtol, lam_mult, labels=labels), None
    if _use_column_route():
        triples = [tuple(r) for r in sub.tolist()]
        got = {}
        with _blas_physical_cores():
            for members in group_columns(triples, labels).values():
                vals = six_columns(
                    eps_t,
                    k2,
                    members[0][0],
                    [m[1] for m in members],
                    [m[2] for m in members],
                    rtol=rtol,
                    lam_mult=lam_mult,
                )
                got.update(zip(members, vals))
        return np.stack([got[t] for t in triples])
    if _use_near_interface_accel():
        k_p = float(k2)
        k_m = k_medium(complex(eps_t), k_p)
        return np.asarray(
            _nia.near_interface_six_batch(
                k_p,
                k_m,
                np.ascontiguousarray(sub[:, 0]),
                np.ascontiguousarray(sub[:, 1]),
                np.ascontiguousarray(sub[:, 2]),
                float(rtol),
                float(lam_mult),
                _ADAPT_DEPTH,
                _DETOUR,
                _GX,
                _GW,
            )
        )
    return np.stack(
        [
            six_point(eps_t, k2, r, zz, zzp, rtol=rtol, lam_mult=lam_mult)
            for r, zz, zzp in sub.tolist()
        ]
    )


# The column twin's head + mid cache (`mw899::ColumnCache` in
# _near_interface_accel.cpp): a column's head and mid nodes and factors
# depend on its rho and extents alone, and a crossing fill asks for the same
# rho in call after call for a few fresh members each time. Held per FILL (on
# its SheetPlan), bounded at this many MiB, oldest entries dropped first; a
# miss costs what the twin cost before. 0 turns it off. Every member reads
# the same floats either way (tests/test_near_interface_column_cache.py).
# 16 MiB: on the bs2 inverted-L x16 fill that serves 61 % of columns (32 MiB
# 62 %, unbounded 69 %), and at x32 a 32 MiB budget raised peak RSS 85 MB
# for no time the paired runs could see.
_COLUMN_CACHE_MB = float(os.environ.get("MOMWIRE_COLUMN_CACHE_MB") or "16")


def _new_column_cache():
    """A fresh fill-scoped column cache, or None (no twin, or switched off)."""
    if _COLUMN_CACHE_MB <= 0 or _nia is None:
        return None
    cls = getattr(_nia, "ColumnCache", None)
    if cls is None:
        return None
    return cls(int(_COLUMN_CACHE_MB * 2**20))


def _plan_cache(plan):
    return getattr(plan, "column_cache", None) if plan is not None else None


def _column_twin(
    k_p, k_m, sub, lam_mult, labels=None, permuted=False, column_cache=None
):
    """The column twin over every row of `sub`: `_evaluate_fresh`'s exact
    path, unchanged by the plane sheets (it is their bit-identical
    reference). Same arguments, return shape and `permuted` contract as
    `_evaluate_fresh`."""
    # The twin's parallel unit is the COLUMN, so the whole grouping goes
    # in ONE call: a call per column would hand OpenMP one column at a
    # time and give back exactly the scaling the numpy route lacks. The
    # concatenation keeps each group contiguous and `offsets` says where
    # each starts.
    #
    # No BLAS pin here — the twin has no gemm to pin. It gets the
    # PHYSICAL core count instead, which is #898's finding applied to its
    # own arithmetic: libmvec exp/sincos saturates a core's FPU, so the
    # hyperthread siblings contend rather than add (this kernel measured
    # 40 ms at 4 threads and 46 ms at 8 on a 4c/8t box). The count is
    # passed IN rather than guessed there: the policy, and `psutil`, live
    # on this side.
    rho_c, sizes, member_order = _column_blocks(sub, labels)
    offsets = np.zeros(sizes.size + 1, dtype=np.intp)
    offsets[1:] = np.cumsum(sizes)
    zs = np.ascontiguousarray(sub[member_order, 1])
    zps = np.ascontiguousarray(sub[member_order, 2])
    # Refused HERE, in the walk's words with the offending member's
    # numbers: the twin refuses the same set (before it builds a single
    # column), but from C++ it cannot spell the values.
    _refuse_bad_members(np.repeat(rho_c, sizes), zs, zps)
    vals = _twin_columns(
        k_p, k_m, rho_c, offsets, zs, zps, lam_mult, cache=column_cache
    )
    if permuted:
        pos = np.empty(member_order.size, dtype=np.intp)
        pos[member_order] = np.arange(member_order.size)
        return vals, pos
    out = np.empty((sub.shape[0], N_KEYS), dtype=np.complex128)
    out[member_order] = vals
    return out


# --- Sheets (momwire#1173 Design E) ---------------------------------------
#
# A buried deck whose above side is not one vertical line (an inverted-L's top
# wire, a leaning mast) asks one row per (above node, buried node) pair, and
# nearly all of them share ONE (z', and often z) but carry their own rho: the
# column route then pays a whole column setup (Bessel and Hankel functions at
# ~900 lambda-nodes, 68 us of wall at 4 threads) for a single member. On
# invl_deck(16) x8 that is 1.43 M columns and 91 % of the fill's wall.
#
# At one source depth z' = -d the six kernels are analytic in (rho, z) over
# the whole above half-plane: the only nearby singular point is (0, z'), at
# least d away. So a PLANE is tabulated once and every row on it is
# interpolated. A HEIGHT sheet is the mirror (phase 2): one observer height
# z = h over (rho, z' <= 0), for a horizontal wire over conductors that spread
# in depth (the Beverage's run over its rods). Either way the table is in
# (rho, s), s = z - z' >= d the vertical separation, singular only at (0, 0),
# and every node has z >= 0 >= z', so the nodes are evaluated by the column
# twin itself. There is no new kernel and no continuation.
#
# The table is a tensor grid of cells (phase 2; phase 1's was polar, in ln R
# and theta, with every node its own column). Each axis is laid in DYADIC
# strips from the singular point -- rho: [0, d/2], [d/2, d], [d, 2d], ...;
# s: [d, 2d], [2d, 4d], ... -- so every cell is at least as far from (0, 0) as
# it is wide in either direction, which bounds its Chebyshev convergence below
# as the polar panels did (the first rho strip is split because [0, d] at
# s = d alone read 6.7e-8). A strip is split into equal cells no wider than
# `_SHEET_WAVES` of the wavelength alive there (`_sheet_wavelength`; on a
# height sheet's s axis, which runs through the soil, always the soil's), with
# `_SHEET_P` x `_SHEET_P` Chebyshev nodes a cell. The layout is a function of
# (k_p, k_m, d) alone, so a sheet grown for a longer reach keeps every node.
#
# What the grid buys is the column: a rho node's setup is shared by every s
# node of its dyadic s strip (one column, of fixed membership whenever it is
# built, so a node's value never depends on how the sheet grew). A column of
# one costs ~94 us a node at 4 threads, of twelve ~12 us, of 48 ~5 us (laptop,
# eps 30 / 28 MHz). The stored values are f * R (U, V, W) and f * R^2 (the
# derivatives); `near_interface_grid_sheet` interpolates them barycentrically
# and divides the power back out.
#
# This is GATED, not bit-identical: a sheet row's value is the table's, not
# the twin's at that point. `_SHEET = False` (or MOMWIRE_NEAR_INTERFACE_SHEET=0)
# is the exact route to the bit, and the reference the gates compare against.
_SHEET = os.environ.get("MOMWIRE_NEAR_INTERFACE_SHEET", "1") != "0"
_HAVE_PLANE_SHEET_ACCEL = _nia is not None and bool(
    getattr(_nia, "grid_sheet_width_1221", False)
)
# Chebyshev nodes per cell in each direction. Sheet against twin at random
# rows, max error relative to the kernel's 1/R^pw envelope, p = 12 (laptop,
# the phase-2 prototype; the polar table's in brackets):
#
#   soil A, 7.1 MHz, d = 0.15 m, R <= 14 m   1.8e-9, 11.5 k nodes, 0.10 s  (1.4e-9, 4.6 k, 0.39 s)
#   eps 30, sigma .03, 28 MHz, d = 5 cm      1.8e-9, 97 k nodes, 0.66 s   (5.6e-10, 48 k, 5.3 s)
#   eps 5, sigma .001, 28 MHz, d = 5 cm      2.4e-9, 28 k nodes, 0.22 s   (1.1e-7, 11 k, 1.0 s)
#   Beverage height, 1.83 MHz, h = 2.5 m     5.4e-10, 2.4 k nodes          (2.4e-8, 2.9 k)
#
# More nodes than the polar table, each far cheaper: the builds are 4-8x faster.
_SHEET_P = 12
# No cell is wider than this many wavelengths. At 1.0 the grid read 1.6e-8 /
# 5.5e-9 / 2.4e-9 / 1.4e-6 on the four rows above (the Beverage's 160-320 m
# strip one air wavelength wide); 0.7 matches the polar panels' effective
# width (they split on R ln 2, 1.39x the strip's).
_SHEET_WAVES = 0.7
# The soil's wavelength sets a cell's width only while its wave is alive:
# e^{-Im(k_m) R} below e^{-_SHEET_DEAD} of its size at the strip's inner edge
# leaves the air's.
_SHEET_DEAD = 18.0
# Which sheets a FILL tabulates: the ones whose rows pay for the table. The
# exact route pays a column setup per distinct rho (~68 us of wall at 4
# threads) plus ~1.9 us per member (Design E's cost lines: invl_deck(16) x8,
# 1.44 M columns in 98 s; hub x4, 3,851 columns and 224,840 members in
# 0.68 s); a sheet pays its nodes once and ~0.2 us per interpolated row. So a
# sheet qualifies when
#
#     distinct credited rho + rows * _SHEET_ROW_WORTH >= nodes * weight,
#
# nodes being what a sheet covering the rows would hold (`_sheet_nodes_to`),
# and a rho CREDITED only when taking the sheet saves its column (`_plane_
# pays`: a radial's, not a rod's, whose every depth asks the same rho; never
# on a height sheet, whose mast-like other heights share its columns). The
# credit is what keeps the Beverage's rod depths exact: credited like the
# radials, 58 of them took 165 k nodes at nseg 84 and the warm solve ran
# 2.5 -> 4.7 s.
#
# The weight is a node's cost against a column setup's. Phase 1's polar nodes
# were each a column of one (weight 1); a strip-grid node shares its setup
# with its dyadic s strip, ~12 us against ~94 (laptop), and 0.15 is where it
# measured (laptop, razor2p, sheets against off): hub_deck(16) x2 1.48 ->
# 1.39 s and x4 2.65 -> 1.98 s (both take the radials' plane now; phase 1
# declined them), the Beverage at nseg 21 takes its height sheet (warm 1.92 ->
# 0.21 s) as at 84 (11.9 -> 1.37 s).
#
# It is decided ONCE PER FILL (`SheetPlan`, momwire#1173 Design E phase 2), on
# the distinct rows the fill knows before it evaluates any (the main sandwich's
# node grid, or the split route's direct batch), and then every call of that
# fill reads the same plan. Phase 1 decided per `_evaluate_fresh` call, so two
# cuts of the same rows (tiles, chunks, the dict reference) could take a plane
# differently and Z moved at ~1e-11 with the tile size. A sheet row's value is
# a function of the row alone (fixed nodes, `PlaneSheet`), and the rows left
# exact are the same set in every cut, so with the decision per fill the cut
# no longer shows. It is never decided on what is cached, so Z does not depend
# on what the process solved before. `_SHEET_BUILD_WEIGHT = 0` takes every
# plane past the pre-filter (the tests' handle).
_SHEET_ROW_WORTH = 1.0 / 40.0
_SHEET_BUILD_WEIGHT = 0.15
# A HEIGHT sheet's weight (the mirror form, `PlaneSheet(height=True)`), its own
# so the tests' handle on the planes does not turn every mast node into a
# sheet.
_SHEET_HEIGHT_WEIGHT = 0.15
# momwire#1956, the opt-in feature `crossing_sheet_retune` (`_features`, reach
# 1, python): the two build weights retuned for the crossing decks, where a
# sheet's nodes cost far less than 0.15 of a column setup once its strips
# are cached. The shipped sheets and twin, a different split between them.
# Inside a fill that asked for it (`crossing_sheet_retune_scope`) the census
# reads these in place of the two above; outside, the shipped weights, bit
# for bit. Both are constants: the plan is still never decided on what is
# cached.
# 0.01 for both is where it measured (momwire#1956: Skylake, the two
# executables' C++ twin, the scoping decks, T1 and T4, median of 3, the
# Sommerfeld store off ("cold") and primed ("warm")): 0.03 still declines
# fat_hub's radial plane (warm 64 -> 40 ms at 0.01, nec5-razor2p T4) and
# nec5-bs2's d3_hub plane; 0.005 takes the EFHW rod's depths as planes
# and its cold solve goes 211 -> 338 ms; a height weight lowered alone takes
# heights the radials' plane would have served (hub32 cold 223 -> 269 ms).
_SHEET_RETUNE_BUILD_WEIGHT = 0.01
_SHEET_RETUNE_HEIGHT_WEIGHT = 0.01
# momwire#1860 L2 (the opt-in `height_sheet_recal`): a height row's worth when
# its fixed-side (x, y) group holds no other height -- a horizontal wire's
# node, as the EFHW's 1 cm counterpoise is -- in place of `_SHEET_ROW_WORTH`.
# Rows of a group that spans heights (a mast: the coaxial column of a rod
# under a vertical) keep `_SHEET_ROW_WORTH`, so a mast's heights are not
# split off the column they share (and the factored route, L1, serves).
#
# Measured (Rocketlake, T=1, efhw_hi at 3.62 MHz, nec5-razor2p): the
# counterpoise's 23,712 rows at z = 0.01 cost 106 ms exact (4.5 us a row,
# setups included) and its sheet's 14,256 nodes 117 ms to build (8.2 us a
# node), so one row is worth ~0.55 node: 0.082 in this rule's units against
# the 1/40 above. A single fill alone breaks even there; a crossing solve
# plans the same heights in both of its fills (the point-observer block and
# the main sandwich), which read ONE cached sheet, so 1/10 takes a height
# whose rows the solve asks about twice. A deck that asked a height in one
# fill only, at a rows-to-nodes ratio between 1.5 and 1.8, would pay up to
# ~20 % of those rows' exact cost; that is what the timing gates watch.
_SHEET_HEIGHT_LONE_WORTH = 1.0 / 10.0
# momwire#1860 L2: heights within this many ulp of each other are one height
# in the census and one sheet (`SheetPlan.lo` / `.hi`). nec5-bs2's
# knots put the EFHW's 0.01 m counterpoise at 0.009999999999999998, 0.01
# and 0.010000000000000002, which split one sheet's rows three ways (and,
# forced, built three tables and ran slower).
_SHEET_HEIGHT_SNAP_ULPS = 4
# A pre-filter only, so a small plane never pays for the census: no plane
# sheet is smaller than three cells, 432 nodes.
_SHEET_MIN_ROWS = 512
# The distance guard. A sheet is never used for a plane shallower (or a height
# lower) than this: its rows' distance from the interface-singular point
# (rho, z, z') -> 0 is at least d, and the table's s axis starts at s = d.
# Nothing in the layout degrades as d shrinks (the strips are dyadic), but the
# plane z' = 0 is the corner itself, and below this distance a sheet is left
# to the twin, which is designed for the corner.
_SHEET_MIN_DEPTH = 1e-3
# Sheets kept, most recent last. A sheet is a few hundred kB. Across fills
# only: a fill's own sheets are also held by its plan (`SheetPlan.sheets`)
# for as long as the plan lives, so this bound never evicts a sheet the fill
# is still serving from (momwire#2252).
_SHEET_CACHE_MAX = 32
_SHEET_CACHE = collections.OrderedDict()
_SHEET_LOCK = threading.Lock()
# Route proof: rows each path served, planes interpolated (per call), sheets
# built and their nodes; and from the fills' plans (`sheet_plan`), the census
# rows of planes left exact ONLY because of the depth guard and of planes the
# cost rule left exact (`_SHEET_ROW_WORTH`), the fills planned and the planes
# they took. Reset by assignment (`dict.fromkeys(_SHEET_STATS, 0)`) or key by
# key.
_SHEET_STATS = dict.fromkeys(
    (
        "sheet_rows",
        "exact_rows",
        "sheet_planes",
        "sheets_built",
        "nodes_built",
        "guarded_rows",
        "declined_rows",
        "fills_planned",
        "planes_planned",
        "heights_planned",
        "height_rows",
        # The point family's (momwire#1224 option A): `point_designed_rows`
        # rows a sheet served and rows the point column twin evaluated, the
        # height rows among the former, and the point sheets built and their
        # nodes. Kept apart from the six keys' counters above, so a gate on
        # either family cannot be satisfied by the other.
        "point_sheet_rows",
        "point_exact_rows",
        "point_height_rows",
        "point_sheets_built",
        "point_nodes_built",
        # The cone sheets' (momwire#1595 option A): rows they served, cones
        # the fills planned, rows the cost rule (or the fan bound) left
        # exact, and the surfaces built and their nodes.
        "cone_rows",
        "cones_planned",
        "cone_declined_rows",
        "cone_sheets_built",
        "cone_nodes_built",
        # momwire#2234: the fills whose plan was an earlier fill's of the same
        # inputs (`sheet_plan_shared`), not planned again. They still count
        # in `fills_planned` and the planning counters above.
        "plans_shared",
    ),
    0,
)


def _use_sheet():
    """Plane sheets serve when switched on and the C++ entry is built (the
    column twin, which evaluates their nodes, is already known to be)."""
    return _SHEET and _HAVE_PLANE_SHEET_ACCEL


def _use_point_sheet():
    """The point family's sheets (momwire#1224 option A) serve under the same
    switch and interpolator as the six keys', when the point column twin --
    which evaluates their nodes -- is built and not forced off. Read at CALL
    time, like every switch here."""
    return _use_sheet() and _HAVE_POINT_COLUMNS_ACCEL and not _FORCE_NUMPY


def _cheb(p):
    """Chebyshev first-kind nodes, ascending, and their barycentric weights."""
    k = np.arange(p)
    x = -np.cos((2 * k + 1) * np.pi / (2 * p))
    w = (-1.0) ** k * np.sin((2 * k + 1) * np.pi / (2 * p))
    return np.ascontiguousarray(x), np.ascontiguousarray(w)


class SheetPlan:
    """Which rows one crossing FILL serves from sheets (momwire#1173 Design E
    phase 2): `planes`, the sorted z' < 0 values taken as plane sheets, and
    `heights`, the sorted z > 0 values taken as height sheets (the mirror
    form) for the rows no plane takes, each reaching z' >= -`depths[i]`.
    Decided once, before the fill
    evaluates anything (`sheet_plan`), and carried on the fill's memo
    (`TripleMemo.sheet_plan`), so every call of the fill -- tiles, chunks,
    end spans, ACA samples -- serves the same rows from a sheet."""

    __slots__ = (
        "planes",
        "heights",
        "depths",
        "cones",
        "fold",
        "column_cache",
        "sheets",
        "lo",
        "hi",
    )

    def __init__(self, planes=(), heights=(), cones=(), fold=0.0, windows=None):
        """`heights`: (h, depth) pairs. `cones`: the sloped-wire sheets
        (momwire#1595 option A), each `(zf, beta_lo, beta_hi, d, heights,
        p_fan)` (`_cone_census`, heights a sorted array, p_fan the fan
        correction's nodes a cell, 0 on a fan of one slope), kept in the
        census's order; `fold` is the wire radius their rows' rho was folded with
        (`radius_fold`). `windows` (momwire#1860 L2, `height_sheet_recal`):
        per height h, the (lo, hi) span of the heights snapped to it; a row
        is on h's sheet when lo <= z <= hi. None, the default, is z == h."""
        self.planes = np.asarray(sorted(float(v) for v in planes), dtype=float)
        hd = sorted((float(h), float(dd)) for h, dd in heights)
        self.heights = np.asarray([h for h, _dd in hd], dtype=float)
        self.depths = np.asarray([dd for _h, dd in hd], dtype=float)
        self.lo = self.hi = None
        if windows is not None:
            self.lo = np.asarray([windows[h][0] for h, _dd in hd], dtype=float)
            self.hi = np.asarray([windows[h][1] for h, _dd in hd], dtype=float)
        self.cones = tuple(
            (
                float(zf),
                float(blo),
                float(bhi),
                float(d),
                np.asarray(zs, dtype=float),
                int(p_fan),
            )
            for zf, blo, bhi, d, zs, p_fan in cones
        )
        self.fold = float(fold)
        # The fill's column-rule cache (`_new_column_cache`). It rides here
        # because the plan is the one object every call of a fill carries;
        # it decides when a column's head + mid are computed, never what
        # they are, so it changes no row's value and no plan question.
        self.column_cache = _new_column_cache()
        # The sheets this plan's fill has served from, by `_plane_sheet` /
        # `_cone_sheet` key (momwire#2252). A plan of 17 planes and 26
        # heights (32 exact radials) outgrew `_SHEET_CACHE_MAX`, and the
        # LRU, cycled plane by plane each call, rebuilt 1,118 sheets where
        # 43 serve: +27 % of the fill. Held here, a sheet lives as long as
        # the fill. It changes no value: a node depends on its key and
        # position alone, never on when or how far its sheet was grown.
        self.sheets = {}

    def __bool__(self):
        return bool(self.planes.size or self.heights.size or self.cones)

    def for_another_fill(self):
        """This plan for another fill of the same inputs (`sheet_plan_shared`):
        the same sheets, its own copies of the arrays and an empty column
        cache, as `sheet_plan` would have returned it."""
        out = SheetPlan.__new__(SheetPlan)
        for name in ("planes", "heights", "depths", "lo", "hi"):
            v = getattr(self, name)
            setattr(out, name, None if v is None else v.copy())
        out.cones = tuple((*c[:4], c[4].copy(), c[5]) for c in self.cones)
        out.fold = self.fold
        out.column_cache = _new_column_cache()
        # The same sheets: shared, so the other fill finds them built.
        out.sheets = self.sheets
        return out

    def __repr__(self):
        return (
            f"SheetPlan(planes={self.planes.tolist()}, "
            f"heights={list(zip(self.heights.tolist(), self.depths.tolist()))}, "
            f"cones={[(c[0], c[1], c[2], c[3], c[4].size, c[5]) for c in self.cones]})"
        )


def _on_window(z, plan, k):
    """The rows z on height k's snapped window (momwire#1860 L2)."""
    at = z >= plan.lo[k]
    at &= z <= plan.hi[k]
    return at


def _snap_heights(z):
    """`z` with every run of values within `_SHEET_HEIGHT_SNAP_ULPS` ulp of
    its neighbour mapped to one value -- the run's most frequent, the least
    on a tie -- and the runs as (rep, lo, hi) arrays, ascending (momwire#1860
    L2). A function of the multiset of values alone."""
    z = np.asarray(z, dtype=float) + 0.0
    vals, inv, cnt = np.unique(z, return_inverse=True, return_counts=True)
    if vals.size == 0:
        return z, vals, vals, vals
    tol = _SHEET_HEIGHT_SNAP_ULPS * np.spacing(np.abs(vals[1:]))
    new = np.concatenate([[True], np.diff(vals) > tol])
    run = np.cumsum(new) - 1
    starts = np.flatnonzero(new)
    ends = np.append(starts[1:], vals.size) - 1
    # Per run its most frequent value, the least on a tie: the first of
    # each run in (run, -count, value) order.
    order = np.lexsort((np.arange(vals.size), -cnt, run))
    first = np.concatenate([[True], run[order][1:] != run[order][:-1]])
    rep = vals[order[first]]
    return rep[run][np.asarray(inv).ravel()], rep, vals[starts], vals[ends]


def _sheet_take(sub, plan, cones=True):
    """`(take, on_plane, cone)` for `sub` under `plan`, or None when it serves
    no row: `take` the rows a sheet serves, `on_plane` those on one of its
    planes, `cone` each row's cone sheet (an index into `plan.cones`, -1 for
    none; None when no row is on one), and the rest of `take` are on one of
    its heights. A plane row is on a plane with z >= 0; a cone row is on no
    plane (`_cone_take`); a height row is at a height with -depth <= z' <= 0
    (its sheet's reach) and on no plane or cone. All need a finite rho >= 0.
    A function of each row alone. `cones=False` reads the plan's planes and
    heights only (the point family, which has no cone sheets)."""
    if plan is None or not plan or not _use_sheet() or sub.shape[0] == 0:
        return None
    # Boolean masks only, built in place: a tile call carries ~1 M rows, and
    # full-length index or float temporaries here sat at the fill's peak.
    rho, z, zp = sub[:, 0], sub[:, 1], sub[:, 2]
    ok = rho >= 0.0
    ok &= np.isfinite(rho)
    ok &= np.isfinite(z)
    ok &= np.isfinite(zp)
    on_plane = np.isin(zp, plan.planes)
    on_plane &= z >= 0.0
    on_plane &= ok
    take = on_plane
    cone = None
    if cones and plan.cones and _use_cone():
        cone = _cone_take(sub, plan, ok & ~on_plane)
        if (cone >= 0).any():
            take = on_plane | (cone >= 0)
        else:
            cone = None
    if plan.heights.size:
        take = take.copy() if take is on_plane else take
        for k, (h, dep) in enumerate(zip(plan.heights.tolist(), plan.depths.tolist())):
            at = z == h if plan.lo is None else _on_window(z, plan, k)
            if not at.any():
                continue
            at &= ok
            at &= zp <= 0.0
            at &= zp >= -dep
            at[on_plane] = False
            if cone is not None:
                at[cone >= 0] = False
            take |= at
    return (take, on_plane, cone) if take.any() else None


def _plane_pays(k_p, k_m, d, parts, depth=None, lone_worth=None):
    """The cost rule for one sheet at distance d from its singular point, on
    its census `parts`, each an (R, Zg, S, credit) quadruple: R the (G, H)
    folded rho between G (x, y) groups on the side that varies in depth and H
    groups on the fixed side, Zg the G groups' distinct varying coordinates (a
    list of arrays), S their largest vertical separation (z - z' at its
    extreme), and `credit` the H groups whose columns the sheet saves.

    The fill's rows on the sheet are the pairs (R[g, h], z) for z in Zg[g].
    Every row saves its member cost; a column setup is saved only for a rho
    no other depth asks. The exact route's columns are per rho across every
    z', so a plane saves the setup of a rho whose fixed-side group holds only
    that depth (a radial) and not of one whose group spans depths (a rod: its
    every depth asks the same rho) -- nor does a height sheet save any, for
    the same reason on the other side (a mast). So the rule is

        distinct credited rho + distinct rows * _SHEET_ROW_WORTH
            >= nodes * weight,

    weight `_SHEET_BUILD_WEIGHT` (plane) or `_SHEET_HEIGHT_WEIGHT` (height,
    `depth` its reach). Bounds decide first and the exact counts are taken
    only between them, so the decision is always the exact rule's: an upper
    bound (every credited group pair its own column and every row distinct)
    that still fails declines, and a lower bound (the distinct credited rho
    of a prefix) that already pays takes.

    `lone_worth` (a height sheet under momwire#1860 L2's `height_sheet_recal`):
    `credit` then marks the fixed groups that hold no other height, whose
    distinct rows are worth `lone_worth` each, the rest `_SHEET_ROW_WORTH`;
    no column setup is counted (the worth is measured with setups in)."""
    _cancel.poll()
    rho_max = max(float(r.max()) for r, _zg, _sg, _c in parts)
    s_max = max(float(sg.max()) for _r, _zg, sg, _c in parts)
    nodes = _sheet_nodes_to(k_p, k_m, d, rho_max, s_max, depth)
    w_plane, w_height = _sheet_weights()
    need = nodes * (w_plane if depth is None else w_height)
    w = _SHEET_ROW_WORTH
    if lone_worth is not None:
        # The upper bound first, as below: every row distinct.
        ub = 0.0
        for r, zg, _s, c in parts:
            n_z = sum(z.size for z in zg)
            n_c = int(np.count_nonzero(c))
            ub += n_z * (n_c * lone_worth + (r.shape[1] - n_c) * w)
        if ub < need:
            return False
        n_all = _distinct_pairs(parts)
        if all(c.all() for _r, _zg, _s, c in parts):
            n_lone = n_all
        else:
            lone = [(r[:, c], zg, s, c[c]) for r, zg, s, c in parts if c.any()]
            n_lone = _distinct_pairs(lone) if lone else 0
        return n_lone * lone_worth + (n_all - n_lone) * w >= need
    n_rows_ub = sum(r.shape[1] * sum(z.size for z in zg) for r, zg, _s, _c in parts)
    credited = [r if c.all() else r[:, c] for r, _zg, _s, c in parts]
    n_rho_ub = sum(r.size for r in credited)
    if n_rho_ub + n_rows_ub * w < need:
        return False
    # A prefix of the credited rho: its distinct count bounds both counts
    # below (every credited rho is some row's).
    cap = int(max(4096, 4 * need))
    pre, got = [np.empty(0)], 0
    for r in credited:
        take = r.ravel()[: cap - got]
        pre.append(take)
        got += take.size
        if got >= cap:
            break
    lb = np.unique(np.concatenate(pre)).size
    if lb * (1.0 + w) >= need:
        return True
    n_rho = np.unique(
        np.concatenate([np.empty(0)] + [r.ravel() for r in credited])
    ).size
    return n_rho + _distinct_pairs(parts) * w >= need


# `_distinct_pairs` expands every group into its (z, rho) pairs and counts the
# distinct ones by sorting; past this many pairs it walks the groups instead
# (`_distinct_pairs_loop`), whose memory is the rows rather than their product.
_DISTINCT_PAIRS_FLAT_MAX = 20_000_000

# ... and it expands them a z WINDOW at a time, about this many pairs per
# window (momwire#1940 U1). Two pairs whose z differ are distinct, so the
# count is the sum of the windows' counts, and no window needs another's
# pairs. The whole expansion held at once was the buried razor2p fill's
# high-water mark at hub x16 (one census +143 MB) and +518 MB at the
# 48-radial screen x11. A window ends only where z changes, so one z held by
# more pairs than this is a window of its own: the bound is the larger of
# this and the most pairs any one z holds.
_DISTINCT_PAIRS_WINDOW = 1 << 19


def _distinct_pairs(parts):
    """The number of distinct (rho, z) pairs of a sheet census (`_plane_pays`).

    momwire#1688: one sort over every group's (z, rho) pairs instead of a
    Python walk with one `np.unique` per shared height -- on a 4-radial
    buried screen at 500 segs/wl, 106 censuses of 5 920 groups each took 1.9 s
    of a 5.3 s solve. Same count, since a pair is distinct exactly when
    `_distinct_pairs_loop` counts it: equality is float `!=` on both
    columns (so -0.0 is 0.0, as there).

    momwire#1940 U1: the pairs are expanded and sorted one z window at a time
    (`_DISTINCT_PAIRS_WINDOW`), never all at once. An integer count, so the
    same count whatever the windows."""
    total = 0
    for r, zg, _s, _c in parts:
        total += sum(len(z) for z in zg) * (r.shape[1] if r.ndim == 2 else 1)
    if total > _DISTINCT_PAIRS_FLAT_MAX:
        return _distinct_pairs_loop(parts)
    if total == 0:
        return 0
    # One entry per (part, group, z): the pairs it holds are that z against
    # its group's row of rho. Entries are few (the census's distinct
    # (group, z)); it is their product with the rows that is large.
    rows_of, ez, ep, eg = [], [], [], []
    for p, (r, zg, _s, _c) in enumerate(parts):
        _cancel.poll()
        lens = np.fromiter((len(z) for z in zg), dtype=np.int64, count=len(zg))
        if not lens.any():
            rows_of.append(None)
            continue
        rows_of.append(np.asarray(r, dtype=float).reshape(len(zg), -1))
        ez.append(np.concatenate([np.asarray(v, dtype=float) for v in zg]) + 0.0)
        eg.append(np.repeat(np.arange(len(zg)), lens))
        ep.append(np.full(ez[-1].size, p))
    if not ez:
        return 0
    z = np.concatenate(ez)
    order = np.argsort(z, kind="stable")
    z = z[order]
    ep = np.concatenate(ep)[order]
    eg = np.concatenate(eg)[order]
    k_of = np.array(
        [0 if rows is None else rows.shape[1] for rows in rows_of], dtype=np.int64
    )
    cum = np.cumsum(k_of[ep])
    n, lo = 0, 0
    while lo < z.size:
        _cancel.poll()
        # Entries [lo, hi): about a window's pairs, then on to the end of
        # the last z's run, so no z is split between two windows.
        done = int(cum[lo - 1]) if lo else 0
        hi = max(
            lo + 1, int(np.searchsorted(cum, done + _DISTINCT_PAIRS_WINDOW, "right"))
        )
        hi = int(np.searchsorted(z, z[hi - 1], "right"))
        n += _distinct_pairs_window(z[lo:hi], ep[lo:hi], eg[lo:hi], rows_of)
        lo = hi
    return n


def _distinct_pairs_window(z, ep, eg, rows_of):
    """The distinct (z, rho) pairs of the entries (z, part ep, group eg): every
    entry's z against its group's row, expanded and counted in one sort."""
    zcol, rcol = [], []
    for p in np.unique(ep).tolist():
        on = ep == p
        rows = rows_of[p]
        zcol.append(np.repeat(z[on], rows.shape[1]))
        rcol.append(rows[eg[on]].reshape(-1) + 0.0)
    zc = np.concatenate(zcol)
    rc = np.concatenate(rcol)
    del zcol, rcol
    if not zc.size:
        return 0  # every entry's row is empty (no columns)
    order = np.lexsort((rc, zc))
    zc, rc = zc[order], rc[order]
    del order
    return int(1 + np.count_nonzero((zc[1:] != zc[:-1]) | (rc[1:] != rc[:-1])))


def _distinct_pairs_loop(parts):
    """`_distinct_pairs` by walking the groups: by z, the size of the union
    of the distinct rho of the groups holding that z. A z held by one group
    (a mast's heights) costs its group's count; only a z shared by several
    groups (a horizontal wire's) pays a union, once per distinct set of
    groups."""
    rows_of, count_of, by_z = [], [], collections.defaultdict(list)
    for r, zg, _s, _c in parts:
        rs = np.sort(r, axis=1)
        cnt = 1 + np.count_nonzero(rs[:, 1:] != rs[:, :-1], axis=1)
        for g, zs in enumerate(zg):
            _cancel.poll()
            gid = len(rows_of)
            rows_of.append(rs[g])
            count_of.append(int(cnt[g]))
            for zv in zs.tolist():
                by_z[zv + 0.0].append(gid)
    n, union = 0, {}
    for gids in by_z.values():
        if len(gids) == 1:
            n += count_of[gids[0]]
            continue
        key = tuple(gids)
        if key not in union:
            _cancel.poll()
            union[key] = np.unique(np.concatenate([rows_of[g] for g in gids])).size
        n += union[key]
    return n


def _height_reach(deep):
    """A height sheet's depth reach for rows down to z' = -deep: the next
    power of two (1/64 m at least), so fills whose rows reach about as deep
    share one sheet, and the reach is a function of the census alone."""
    return float(2.0 ** np.ceil(np.log2(max(deep, 2.0**-6))))


def _xy_groups(x, y):
    """The distinct exact (x, y) of a node set and each node's group."""
    xy = np.stack([x + 0.0, y + 0.0], axis=1)
    u, inv = np.unique(xy, axis=0, return_inverse=True)
    return u, np.asarray(inv).ravel()


def _grouped(nodes, coord):
    """`nodes` by exact (x, y): the groups' (x, y), per group the distinct
    values of column `coord` (2 = z), and each group's least and greatest."""
    gxy, ginv = _xy_groups(nodes[:, 0], nodes[:, 1])
    col = nodes[:, coord] + 0.0
    order = np.lexsort((col, ginv))
    g, c = ginv[order], col[order]
    first = np.ones(g.size, dtype=bool)
    first[1:] = (g[1:] != g[:-1]) | (c[1:] != c[:-1])
    g, c = g[first], c[first]
    cuts = np.searchsorted(g, np.arange(gxy.shape[0] + 1))
    vals = np.split(c, cuts[1:-1])
    lo = c[cuts[:-1]]
    hi = c[cuts[1:] - 1]
    return gxy, vals, lo, hi


def sheet_plan(eps_t, k2, specs, wire_radius):
    """The fill's `SheetPlan` over the node pairs of `specs`: each an (above
    nodes, below nodes) pair of (n, 3) arrays with z RELATIVE TO THE
    INTERFACE, whose every (above, below) pair is a row the fill will ask as
    (radius_fold(rho), z, z'). The census is by exact (x, y) group on each
    side, so a vertical mast over a screen costs its groups, not its pairs.

    Planes first: a depth z' = v < 0 is a candidate when its rows (counted
    before dedup) reach `_SHEET_MIN_ROWS`; one shallower than
    `_SHEET_MIN_DEPTH` is left exact (guarded), and one whose rows do not pay
    for its table (`_plane_pays`) is declined. Then cones (`_cone_census`),
    over the below nodes no plane took: the sloped straight wires seen from
    an above group on their axis. Then heights, over the rows no
    plane took: a height z = h > 0 is a candidate on the same count, guarded
    below `_SHEET_MIN_DEPTH`, and taken on the same rule -- the Beverage's
    wire, one height over rods whose every node is its own depth, is the
    case (its rod depths each carry too few rows to pay). Returns an empty
    plan when the sheets are off, so the fill runs the exact route and the
    census is not paid.

    Inside `sheet_plan_shared`, a fill whose inputs are an earlier fill's to
    the bit takes that fill's plan (`SheetPlan.for_another_fill`) and adds
    the counters its planning moved, instead of planning again."""
    if not (_use_sheet() and _use_column_route() and _use_column_accel()):
        return SheetPlan()
    share = _PLAN_SHARE.get()
    if share is None:
        return _sheet_plan_made(eps_t, k2, specs, wire_radius)
    specs = list(specs)
    key = _sheet_plan_key(eps_t, k2, specs, wire_radius)
    got = share.get(key)
    if got is not None:
        plan, moved = got
        for k, v in moved.items():
            _SHEET_STATS[k] += v
        _SHEET_STATS["plans_shared"] += 1
        return plan.for_another_fill()
    before = dict(_SHEET_STATS)
    plan = _sheet_plan_made(eps_t, k2, specs, wire_radius)
    share[key] = (
        plan,
        {k: v - before[k] for k, v in _SHEET_STATS.items() if v != before[k]},
    )
    return plan


# momwire#2234: a scope in which `sheet_plan` plans each distinct input once.
# The two-radius crossing (`cross_complete_blocks_two_radius`) fills its above
# and below blocks over the same axes, and at one radius over the same node
# pairs: the census ran twice on the same bits (2 x 46 s at 16 sloped
# radials). None outside a scope: every call plans.
_PLAN_SHARE: contextvars.ContextVar[dict | None] = contextvars.ContextVar(
    "momwire_sheet_plan_share", default=None
)


@contextlib.contextmanager
def sheet_plan_shared():
    """Run the body with `sheet_plan` sharing one plan between the fills of
    the same inputs. The scope's plans are dropped on exit, so a module
    switch flipped between two scopes is always seen."""
    token = _PLAN_SHARE.set({})
    try:
        yield
    finally:
        _PLAN_SHARE.reset(token)


def _sheet_plan_key(eps_t, k2, specs, wire_radius):
    """Everything `sheet_plan` reads besides module state, as exact bits: a
    different radius, wavenumber or node (-0.0 against 0.0 included) is a
    different key, never a near match."""
    parts = [
        np.array([complex(eps_t)]).tobytes(),
        np.array([float(k2), float(wire_radius)]).tobytes(),
        bytes([bool(_HEIGHT_SHEET_RECAL.get())]),
    ]
    for above, below in specs:
        for nodes in (above, below):
            nodes = np.ascontiguousarray(nodes, dtype=float)
            parts.append(np.array(nodes.shape, dtype=np.int64).tobytes())
            parts.append(nodes.tobytes())
    return b"".join(parts)


# momwire#2289 stage 2: the census in C++ (`_sheet_plan_cxx`, the bs2
# executables' `ni_eval::sheet_plan`, which they hold to this one). TEST-ONLY
# to set False: the census below, the reference the C++ plan is held to bit
# for bit (tests/test_sheet_plan_cxx_2289.py).
_PLAN_CXX = True
_SHEET_PLAN_DESIGNED = getattr(_accel.acc, "sheet_plan_designed", None)


def _sheet_plan_made(eps_t, k2, specs, wire_radius):
    """`sheet_plan`'s plan, made."""
    k_p = float(k2)
    k_m = k_medium(complex(eps_t), k_p)
    a = float(wire_radius)
    plan = _sheet_plan_cxx(k_p, k_m, specs, a)
    if plan is not None:
        return plan
    sides = []
    for above, below in specs:
        above = np.asarray(above, dtype=float)
        below = np.asarray(below, dtype=float)
        pa = above[np.isfinite(above).all(axis=1) & (above[:, 2] >= 0.0)]
        pb = below[np.isfinite(below).all(axis=1) & (below[:, 2] <= 0.0)]
        if pa.shape[0] and pb.shape[0]:
            sides.append((pa, pb))
    planes = _census(sides, False, k_p, k_m, a)
    cones = _cone_census(sides, k_p, k_m, a, planes)
    windows = None
    if _HEIGHT_SHEET_RECAL.get():
        # momwire#1860 L2: the height census on snapped heights, at the
        # horizontal wires' measured row worth.
        snapped, rep, lo, hi = _snap_heights(
            np.concatenate([np.empty(0)] + [pa[:, 2] for pa, _pb in sides])
        )
        h_sides, off = [], 0
        for pa, pb in sides:
            pa = pa.copy()
            pa[:, 2] = snapped[off : off + pa.shape[0]]
            off += pa.shape[0]
            h_sides.append((pa, pb))
        heights = _census(h_sides, True, k_p, k_m, a, skip=planes, recal=True)
        at = np.searchsorted(rep, [h for h, _dep in heights])
        windows = {
            h: (float(lo[i]), float(hi[i]))
            for (h, _dep), i in zip(heights, at.tolist())
        }
    else:
        heights = _census(sides, True, k_p, k_m, a, skip=planes)
    _SHEET_STATS["fills_planned"] += 1
    _SHEET_STATS["planes_planned"] += len(planes)
    _SHEET_STATS["heights_planned"] += len(heights)
    _SHEET_STATS["cones_planned"] += len(cones)
    return SheetPlan(planes, heights, cones, a, windows=windows)


def _sheet_plan_cxx(k_p, k_m, specs, a):
    """`_sheet_plan_made`'s plan from the C++ census (momwire#2289 stage 2),
    the same planes, heights, depths, windows and cones to the bit and the
    same `_SHEET_STATS` counts; or None where it does not serve: switched off,
    no extension, a census constant off its shipped value
    (`_twin_constants_shipped`) or the cone trace on, which the C++ census
    does not follow."""
    if not _PLAN_CXX or _SHEET_PLAN_DESIGNED is None or not _twin_constants_shipped():
        return None
    pairs = []
    for above, below in specs:
        pairs.append(
            (
                np.ascontiguousarray(above, dtype=float).reshape(-1, 3),
                np.ascontiguousarray(below, dtype=float).reshape(-1, 3),
            )
        )
    planes, heights, depths, lo, hi, cones, fold, stats = _SHEET_PLAN_DESIGNED(
        pairs,
        float(k_p),
        complex(k_m),
        float(a),
        (bool(_HEIGHT_SHEET_RECAL.get()), bool(_CROSSING_SHEET_RETUNE.get())),
        _cancel.ptr(),
    )
    windows = None
    if lo is not None:
        windows = {
            float(h): (float(x), float(y))
            for h, x, y in zip(heights.tolist(), lo.tolist(), hi.tolist(), strict=True)
        }
    _SHEET_STATS["fills_planned"] += 1
    _SHEET_STATS["planes_planned"] += len(planes)
    _SHEET_STATS["heights_planned"] += len(heights)
    _SHEET_STATS["cones_planned"] += len(cones)
    for k in ("guarded_rows", "declined_rows", "cone_declined_rows"):
        _SHEET_STATS[k] += int(stats[k])
    return SheetPlan(
        planes.tolist(),
        list(zip(heights.tolist(), depths.tolist(), strict=True)),
        cones,
        fold,
        windows=windows,
    )


# The census measures distances in chunks of at most this many (node, group)
# pairs, so its temporaries stay a few MB whatever the deck (a full-size
# difference pair beside the rho matrix was ~45 MB at lean x8).
_CENSUS_CHUNK = 1 << 18


def _rho_matrix(gxy, hxy, a):
    """The folded rho between every group of `gxy` and of `hxy`, (G, H), built
    in row chunks into one array."""
    out = np.empty((gxy.shape[0], hxy.shape[0]))
    step = max(1, _CENSUS_CHUNK // max(1, hxy.shape[0]))
    for g0 in range(0, gxy.shape[0], step):
        g1 = min(gxy.shape[0], g0 + step)
        blk = out[g0:g1]
        np.subtract(gxy[g0:g1, 0][:, None], hxy[:, 0][None, :], out=blk)
        dy = gxy[g0:g1, 1][:, None] - hxy[:, 1][None, :]
        np.hypot(blk, dy, out=blk)
        np.hypot(blk, a, out=blk)  # radius_fold, in place
    return out


def _census(sides, height, k_p, k_m, a, skip=(), recal=False):
    """The sheets one kind of census takes: planes (`height` False; the
    above side varies, a depth's below nodes are fixed) or heights (the below
    side varies, less the depths in `skip`; a height's above nodes are
    fixed). Returns the taken values (planes) or (h, depth reach) pairs.

    Two passes, so a fill with many candidates pays for few. The cheap pass
    bounds each candidate from counts alone: its rows and distinct rho at
    most (every row distinct, every group pair its own column), and its
    reach at least (the farthest horizontal pair, and the largest vertical
    separation, each attained by some row), which fixes the fewest cells a
    sheet reaching it holds. A candidate whose best case cannot pay
    for that is declined there -- a Beverage's rod depths, each its own depth
    with two nodes, are hundreds of such. The survivors take the full census
    (`_plane_pays`), one at a time, so only one candidate's rho matrices are
    ever held.

    `recal` (heights only, momwire#1860 L2): a fixed node whose (x, y) holds
    no other height is LONE, as a plane's is, and its rows are worth
    `_SHEET_HEIGHT_LONE_WORTH` (`_plane_pays`' `lone_worth`)."""
    per, cand = [], {}
    for pa, pb in sides:
        _cancel.poll()
        if height:
            vary, fixed = pb[~np.isin(pb[:, 2], skip)], pa
            sel = fixed[:, 2] > 0.0
        else:
            vary, fixed = pa, pb
            sel = fixed[:, 2] < 0.0
        if vary.shape[0] == 0 or not sel.any():
            continue
        fx = fixed[sel]
        vals, inv, cnt = np.unique(fx[:, 2], return_inverse=True, return_counts=True)
        inv = np.asarray(inv).ravel()
        # A fixed-side node earns its columns' setups only on a plane, and
        # only when its (x, y) holds no other depth (`_plane_pays`).
        big = cnt * vary.shape[0] >= _SHEET_MIN_ROWS
        if recal and not big.any():
            continue
        if height and recal:
            # momwire#1860 L2: lone as below, its (group, height) pairs
            # counted as one int key each (no row-wise unique).
            # Exact (x, y) as one complex key: numpy orders complex values
            # by real then imaginary part, so equal keys are equal pairs.
            xy, finv = np.unique(
                (fx[:, 0] + 0.0) + 1j * (fx[:, 1] + 0.0), return_inverse=True
            )
            finv = np.asarray(finv).ravel().astype(np.int64)
            key = np.unique(finv * vals.size + inv)
            per_group = np.bincount(key // vals.size, minlength=xy.size)
            lone = (per_group == 1)[finv]
        elif height:
            lone = np.zeros(fx.shape[0], dtype=bool)
        else:
            _fxy, finv = _xy_groups(fx[:, 0], fx[:, 1])
            pairs = np.unique(np.stack([finv, inv], axis=1), axis=0)
            lone = (np.bincount(pairs[:, 0], minlength=_fxy.shape[0]) == 1)[finv]
        n_lone = np.bincount(inv, weights=lone, minlength=vals.size)
        if not big.any():
            continue
        gxy, zg, glo, ghi = _grouped(vary, 2)
        zlo, zhi = float(glo.min()), float(ghi.max())
        keep = np.flatnonzero(big[inv])
        far = np.zeros(vals.size)
        step = max(1, _CENSUS_CHUNK // gxy.shape[0])
        for c0 in range(0, keep.size, step):
            _cancel.poll()
            j = keep[c0 : c0 + step]
            dj = np.hypot(
                fx[j, 0][:, None] - gxy[:, 0][None, :],
                fx[j, 1][:, None] - gxy[:, 1][None, :],
            ).max(axis=1)
            np.maximum.at(far, inv[j], dj)
        for i in np.flatnonzero(big).tolist():
            v = float(vals[i])
            sep = v - zlo if height else zhi - v
            got = cand.setdefault(v, [0, 0, 0.0, 0.0])
            got[0] += int(cnt[i]) * vary.shape[0]
            got[1] += int(n_lone[i]) * (vary.shape[0] if recal else gxy.shape[0])
            got[2] = max(got[2], float(far[i]))
            got[3] = max(got[3], sep)
        per.append((gxy, zg, glo, ghi, fx, vals, inv, big, lone))
    w = _SHEET_ROW_WORTH
    w_plane, w_height = _sheet_weights()
    weight = w_height if height else w_plane
    per_cell = _SHEET_P * _SHEET_P
    taken = []
    for v in sorted(cand):
        _cancel.poll()
        n_rows, n_rho, rho_lb, s_lb = cand[v]
        if abs(v) < _SHEET_MIN_DEPTH:
            _SHEET_STATS["guarded_rows"] += n_rows
            continue
        d = abs(v)
        # The fewest cells: one per dyadic strip each axis must reach (rho
        # has two below d; a height sheet's s axis may stop at one).
        n_r = 2 + max(0.0, np.ceil(np.log2(max(rho_lb, d) / d)))
        n_s = max(1.0, np.ceil(np.log2(max(s_lb, d) / d)))
        if recal:
            # n_rho: the lone fixed nodes' rows (`_census` above).
            best = (n_rows - n_rho) * w + n_rho * _SHEET_HEIGHT_LONE_WORTH
        else:
            best = n_rows * w + (0 if height else n_rho)
        if best < n_r * (1 if height else n_s) * per_cell * weight or (
            not height and best < _sheet_nodes_to(k_p, k_m, d, rho_lb, s_lb) * weight
        ):
            # The second test is the layout's own count at the least reach.
            _SHEET_STATS["declined_rows"] += n_rows
            continue
        fixed = []
        for gxy, zg, glo, ghi, fx, vals, inv, big, lone in per:
            i = int(np.searchsorted(vals, v))
            if i >= vals.size or vals[i] != v or not big[i]:
                continue
            on = inv == i
            hxy, hinv = _xy_groups(fx[on, 0], fx[on, 1])
            credit = np.ones(hxy.shape[0], dtype=bool)
            np.logical_and.at(credit, hinv, lone[on])
            fixed.append((gxy, zg, glo, ghi, hxy, credit))
        if not height and _prefix_pays(k_p, k_m, d, fixed, rho_lb, s_lb, a):
            taken.append(v)
            continue
        parts, deep = [], 0.0
        for gxy, zg, glo, ghi, hxy, credit in fixed:
            if height:
                sep = v - glo
                deep = max(deep, -float(glo.min()))
            else:
                sep = ghi - v
            parts.append((_rho_matrix(gxy, hxy, a), zg, sep, credit))
        depth = _height_reach(deep) if height else None
        lone_worth = _SHEET_HEIGHT_LONE_WORTH if recal else None
        if not _plane_pays(k_p, k_m, d, parts, depth, lone_worth):
            _SHEET_STATS["declined_rows"] += n_rows
            continue
        taken.append((v, depth) if height else v)
    return taken


def _prefix_pays(k_p, k_m, d, fixed, rho_far, s_max, a):
    """A plane's cheap TAKE, before any whole rho matrix is built: the exact
    reach is already known (the farthest pair, folded, and the largest
    separation), and the distinct credited rho of a prefix of the matrix
    bound both of the rule's counts below, as in `_plane_pays`. True only when
    that already pays; otherwise the full census decides."""
    nodes = _sheet_nodes_to(k_p, k_m, d, float(np.hypot(rho_far, a)), s_max)
    need = nodes * _sheet_weights()[0]
    cap = int(max(4096, 4 * need))
    pre, got = [np.empty(0)], 0
    for gxy, _zg, _glo, _ghi, hxy, credit in fixed:
        h = hxy[credit]
        if not h.shape[0]:
            continue
        rows = min(gxy.shape[0], -(-(cap - got) // h.shape[0]))
        blk = _rho_matrix(gxy[:rows], h, a).ravel()
        pre.append(blk)
        got += blk.size
        if got >= cap:
            break
    return np.unique(np.concatenate(pre)).size * (1.0 + _SHEET_ROW_WORTH) >= need


def _sheet_planes(sub, k_p, k_m):
    """The plan `sheet_plan` would make for explicit rows `sub` (each row a
    pair of its own), as ([(z', farthest R)], take mask) or ([], None): the
    unit handle on the rule and the guard."""
    rho, z, zp = sub[:, 0], sub[:, 1], sub[:, 2]
    ok = (z >= 0.0) & (rho >= 0.0) & np.isfinite(z) & np.isfinite(rho) & (zp < 0.0)
    vals, cnt = np.unique(zp[ok], return_counts=True)
    planes = []
    for v, n in zip(vals.tolist(), cnt.tolist()):
        if n < _SHEET_MIN_ROWS:
            continue
        if v > -_SHEET_MIN_DEPTH:
            _SHEET_STATS["guarded_rows"] += n
            continue
        on = ok & (zp == v)
        # One census part per distinct z, its rho a (1, H) row, so the
        # census's pairs are exactly the rows.
        zs, inv = np.unique(z[on], return_inverse=True)
        inv = np.asarray(inv).ravel()
        rr = rho[on]
        parts = [
            (
                rr[inv == g][None, :],
                [zs[g : g + 1]],
                np.array([zs[g] - v]),
                np.ones(int(np.count_nonzero(inv == g)), dtype=bool),
            )
            for g in range(zs.size)
        ]
        if not _plane_pays(k_p, k_m, -v, parts):
            _SHEET_STATS["declined_rows"] += n
            continue
        planes.append(v)
    if not planes:
        return [], None
    plan = SheetPlan(planes)
    take = _sheet_take(np.ascontiguousarray(sub, dtype=float), plan)[0]
    out = []
    for v in plan.planes.tolist():
        m = take & (zp == v)
        out.append((v, float(np.hypot(rho[m], z[m] - v).max())))
    return out, take


def _sheet_strip(k_p, k_m, d, i, axis, depth=None):
    """Dyadic strip i of a sheet's `axis` ("rho" or "s") at distance d from
    its singular point: `(lo, hi, n)`, split into n equal cells, or None past
    a height sheet's s reach (d + `depth`). A function of its arguments alone,
    which is what fixes every node.

    rho: [0, d/2], [d/2, d], then [d 2^k, d 2^(k+1)]; the wavelength is the
    one alive at R >= max(lo, d). s: [d 2^k, d 2^(k+1)], clipped at d + depth
    on a height sheet, whose s axis runs through the soil near the interface,
    where its wave never dies, so it takes the soil's wavelength."""
    if axis == "rho":
        if i == 0:
            lo, hi = 0.0, 0.5 * d
        elif i == 1:
            lo, hi = 0.5 * d, d
        else:
            lo, hi = d * 2.0 ** (i - 2), d * 2.0 ** (i - 1)
        wl = _sheet_wavelength(k_p, k_m, max(lo, d))
    else:
        lo, hi = d * 2.0**i, d * 2.0 ** (i + 1)
        if depth is None:
            wl = _sheet_wavelength(k_p, k_m, lo)
        else:
            if lo >= d + depth:
                return None
            hi = min(hi, d + depth)
            wl = 2.0 * np.pi / abs(k_m)
    return lo, hi, max(1, int(np.ceil((hi - lo) / (_SHEET_WAVES * wl))))


def _sheet_axis(k_p, k_m, d, axis, reach, depth=None):
    """The strips of `axis` a sheet holds once it reaches `reach`."""
    out, i = [], 0
    while True:
        st = _sheet_strip(k_p, k_m, d, i, axis, depth)
        if st is None:
            return out
        out.append(st)
        if st[1] >= reach:
            return out
        i += 1


def _sheet_nodes_to(k_p, k_m, d, rho_max, s_max, depth=None):
    """The nodes a sheet at distance d (reaching `depth`, a height sheet)
    holds once it covers rho <= `rho_max` and s <= `s_max`."""
    n_r = sum(n for _lo, _hi, n in _sheet_axis(k_p, k_m, d, "rho", rho_max))
    n_s = sum(n for _lo, _hi, n in _sheet_axis(k_p, k_m, d, "s", s_max, depth))
    return n_r * n_s * _SHEET_P * _SHEET_P


def _sheet_wavelength(k_p, k_m, r_lo):
    """The shortest wavelength alive at R >= r_lo: the soil's while its wave
    has not decayed by `_SHEET_DEAD` e-folds, else the air's."""
    k = k_p
    if abs(k_m.imag) * r_lo < _SHEET_DEAD:
        k = max(k, abs(k_m))
    return 2.0 * np.pi / k


# The kernel families a sheet can tabulate (momwire#1224 option A): per
# family its width, its per-key R powers, the column twin that evaluates its
# nodes (by the extension's attribute name: both twins take the same
# arguments, `near_interface_six_columns`'s contract) and the `_SHEET_STATS`
# prefix its builds are counted under. The layout, the Chebyshev nodes and the
# interpolator are the family's to share: `near_interface_grid_sheet` takes
# any width, so a family is a row of this table and nothing else.
_SHEET_FAMILIES = {
    "six": (N_KEYS, KEY_RPOW, "_nia", "near_interface_six_columns", ""),
    "point": (
        N_POINT_KEYS,
        POINT_KEY_RPOW,
        "_nipa",
        "near_interface_point_columns",
        "point_",
    ),
}


class PlaneSheet:
    """The six kernels on one plane z' = zp < 0, tabulated over the above
    half-plane (rho, s = z - z' >= d) as far as asked (grown on demand by
    whole dyadic strips, `_sheet_strip`).

    `family="point"` tabulates the point-observer family instead (the four
    `POINT_KEYS`, momwire#1224 option A): the same strips, cells and nodes,
    each node evaluated by the point column twin
    (`near_interface_point_columns`) in the same column as its six-key
    sibling, stored times R^`POINT_KEY_RPOW` and interpolated by the same
    C++ entry at width four.

    With `height=True` it is the mirror sheet (Design E phase 2): ONE
    observer height z = zp > 0 over (rho, z' <= 0), reaching z' >= -`depth`.
    `zp` names the FIXED coordinate either way, and d = |zp|.

    Strip edges are FIXED, and each node is evaluated in the column of its
    rho and its dyadic s strip, whose members are always that strip's s
    nodes: growing a sheet appends cells and never moves or re-evaluates one.
    A row's value therefore does not depend on how far the sheet had been
    grown, or by whom."""

    def __init__(self, k_p, k_m, zp, lam_mult, height=False, depth=None, family="six"):
        if family not in _SHEET_FAMILIES:
            raise ValueError(f"no sheet family {family!r}")
        self.family = family
        (self.width, self.rpow, self._twin_mod, self._twin_name, self._stat) = (
            _SHEET_FAMILIES[family]
        )
        self._rpow_arr = np.asarray(self.rpow, dtype=np.int64)
        self.height = bool(height)
        if self.height and not (depth is not None and depth > 0.0):
            raise ValueError(f"a height sheet needs a depth reach > 0, got {depth!r}")
        if self.height and not zp > 0.0:
            raise ValueError(f"a height sheet needs z > 0, got {zp!r}")
        if not self.height and not zp < 0.0:
            raise ValueError(f"a plane sheet needs z' < 0, got {zp!r}")
        self.depth = float(depth) if self.height else None
        self.k_p, self.k_m, self.zp, self.d = (
            float(k_p),
            complex(k_m),
            float(zp),
            abs(float(zp)),
        )
        self.lam_mult = float(lam_mult)
        self.x, self.bw = _cheb(_SHEET_P)
        # Per axis: its dyadic strips, and its cells as (lo, hi, strip).
        self.strips = {"rho": [], "s": []}
        self.cells = {"rho": [], "s": []}
        self._off = {}  # (rho cell, s cell) -> first node
        self._vals = []
        self.n_nodes = 0
        self._flat = None

    def _grow(self, axis, reach):
        """Append `axis`'s strips up to `reach`; returns the new strips'
        indices."""
        have = self.strips[axis]
        want = _sheet_axis(self.k_p, self.k_m, self.d, axis, reach, self.depth)
        new = list(range(len(have), len(want)))
        for i in new:
            lo, hi, n = want[i]
            have.append(want[i])
            for q in range(n):
                a = lo + (hi - lo) * q / n
                b = hi if q == n - 1 else lo + (hi - lo) * (q + 1) / n
                self.cells[axis].append((a, b, i))
        return new

    def _nodes(self, axis, strip):
        """The cells of one strip of `axis` and their Chebyshev nodes."""
        ids = [c for c, (_a, _b, i) in enumerate(self.cells[axis]) if i == strip]
        pts = [
            0.5 * (a + b) + 0.5 * (b - a) * self.x
            for a, b, _i in (self.cells[axis][c] for c in ids)
        ]
        return ids, np.concatenate(pts)

    def cover(self, rho_max, s_max):
        """Grow the table by whole strips until it covers rho <= `rho_max`
        and s <= `s_max`, evaluating only the new cells."""
        # `_grow` appends to the strips and cells at once and the node values
        # land at the end, so an abort between them (momwire#1342) would leave
        # cells with no nodes in a sheet that outlives the solve in
        # `_SHEET_CACHE`: the next `cover` finds nothing new to evaluate. Put
        # the layout back to what has values.
        have = {a: (len(self.strips[a]), len(self.cells[a])) for a in self.strips}
        try:
            self._cover(rho_max, s_max)
        except BaseException:
            for a, (n_strips, n_cells) in have.items():
                del self.strips[a][n_strips:]
                del self.cells[a][n_cells:]
            raise

    def _cover(self, rho_max, s_max):
        new_r = self._grow("rho", rho_max)
        new_s = self._grow("s", s_max)
        n_r, n_s = len(self.strips["rho"]), len(self.strips["s"])
        pairs = [
            (i, j) for i in range(n_r) for j in range(n_s) if i in new_r or j in new_s
        ]
        if not pairs:
            return
        p = _SHEET_P
        rho_c, sizes, svals, place = [], [], [], []
        s_nodes = {j: self._nodes("s", j) for j in {j for _i, j in pairs}}
        r_nodes = {i: self._nodes("rho", i) for i in {i for i, _j in pairs}}
        for i, j in pairs:
            _cancel.poll()
            r_ids, rn = r_nodes[i]
            s_ids, sn = s_nodes[j]
            for k, r in enumerate(rn.tolist()):
                rho_c.append(r)
                sizes.append(sn.size)
                svals.append(sn)
                place.append((r_ids[k // p], k % p, s_ids))
        rho_c = np.asarray(rho_c)
        sizes = np.asarray(sizes, dtype=np.intp)
        offsets = np.zeros(sizes.size + 1, dtype=np.intp)
        offsets[1:] = np.cumsum(sizes)
        s_all = np.concatenate(svals)
        if self.height:
            z = np.full(s_all.size, self.zp)
            zq = np.minimum(self.zp - s_all, 0.0)
        else:
            z = np.maximum(self.zp + s_all, 0.0)
            zq = np.full(s_all.size, self.zp)
        twin = getattr(globals()[self._twin_mod], self._twin_name)
        vals = np.asarray(
            twin(
                self.k_p,
                self.k_m,
                rho_c,
                offsets,
                np.ascontiguousarray(z),
                np.ascontiguousarray(zq),
                self.lam_mult,
                int(_COLUMN_P),
                float(_DETOUR),
                _table_threads(),
                _GX,
                _GW,
            )
        )
        Rn = np.hypot(np.repeat(rho_c, sizes), z - zq)
        # Each column times its own R^pw (the family's `KEY_RPOW` /
        # `POINT_KEY_RPOW`), spelled as a product of R's so pw = 2 is
        # `Rn * Rn`, the fixed-width spelling's floats.
        for pw in sorted(set(self.rpow)):
            cols = [j for j, q in enumerate(self.rpow) if q == pw]
            f = np.ones_like(Rn)
            if pw:
                f = Rn
                for _ in range(pw - 1):
                    f = f * Rn
            vals[:, cols] *= f[:, None]
        # Scatter the columns into (rho cell, s cell) blocks laid out
        # [rho node][s node][kernel], appended after the existing nodes.
        blocks = {}
        for c, (a, k, s_ids) in enumerate(place):
            col = vals[offsets[c] : offsets[c + 1]].reshape(len(s_ids), p, self.width)
            for q, b in enumerate(s_ids):
                blk = blocks.get((a, b))
                if blk is None:
                    blk = blocks[(a, b)] = np.empty(
                        (p, p, self.width), dtype=np.complex128
                    )
                blk[k] = col[q]
        off = self.n_nodes
        for key in sorted(blocks):
            self._off[key] = off
            self._vals.append(blocks[key].reshape(p * p, self.width))
            off += p * p
        _SHEET_STATS[self._stat + "nodes_built"] += off - self.n_nodes
        self.n_nodes = off
        self._flat = None

    def arrays(self):
        if self._flat is None:
            n_r, n_s = len(self.cells["rho"]), len(self.cells["s"])
            cell_off = np.empty((n_r, n_s), dtype=np.int64)
            for (a, b), o in self._off.items():
                cell_off[a, b] = o
            self._flat = (
                np.asarray(
                    [c[0] for c in self.cells["rho"]] + [self.cells["rho"][-1][1]],
                    dtype=float,
                ),
                np.asarray(
                    [c[0] for c in self.cells["s"]] + [self.cells["s"][-1][1]],
                    dtype=float,
                ),
                cell_off,
                np.ascontiguousarray(np.concatenate(self._vals)),
            )
        return self._flat

    def interpolate(self, sub, idx, out):
        """out[idx] = the family's kernels at rows sub[idx], all on this
        sheet (`out` is (m, width))."""
        rho_edges, s_edges, cell_off, vals = self.arrays()
        _nia.near_interface_grid_sheet(
            sub,
            idx,
            self.zp,
            self.height,
            rho_edges,
            s_edges,
            cell_off,
            self.x,
            self.bw,
            vals,
            out,
            _table_threads(),
            self._rpow_arr,
        )


def _plane_sheet(
    k_p,
    k_m,
    zp,
    lam_mult,
    rho_max,
    s_max,
    height=False,
    depth=None,
    family="six",
    held=None,
):
    """The cached sheet of plane `zp` (or of height `zp` reaching `depth`,
    `height`), of kernel `family`, grown to cover rho <= `rho_max` and
    s <= `s_max`.

    Keyed on everything a node's value depends on. Sheets are shared across
    calls and solves; that cannot move a bit, because a node's value depends
    only on its key and its fixed position (`PlaneSheet`), never on when or
    how far the sheet was grown. `held` (a plan's `SheetPlan.sheets`) keeps
    every sheet it is given past `_SHEET_CACHE_MAX` (`_held_sheet`)."""
    key = (
        "grid",
        family,
        bool(height),
        None if depth is None else float(depth),
        float(k_p),
        complex(k_m),
        float(zp),
        float(lam_mult),
        int(_COLUMN_P),
        float(_DETOUR),
        _SHEET_P,
        _SHEET_WAVES,
        _SHEET_DEAD,
    )
    with _SHEET_LOCK:
        sheet = _held_sheet(
            key,
            held,
            lambda: PlaneSheet(
                k_p, k_m, zp, lam_mult, height=height, depth=depth, family=family
            ),
            None,
        )
        sheet.cover(rho_max, s_max)
        return sheet


def _held_sheet(key, held, make, stat):
    """The sheet of `key`: the plan's own when `held` (its `SheetPlan.sheets`)
    has it, else the process cache's, else `make()` (counted under `stat`, or
    the sheet's own `_stat` + "sheets_built"). The process cache keeps the
    `_SHEET_CACHE_MAX` most recent; `held` keeps every sheet its fill asked
    for, so a plan with more sheets than the bound never rebuilds one
    (momwire#2252). Called under `_SHEET_LOCK`."""
    sheet = None if held is None else held.get(key)
    if sheet is None:
        sheet = _SHEET_CACHE.pop(key, None)
        if sheet is None:
            sheet = make()
            _SHEET_STATS[stat or sheet._stat + "sheets_built"] += 1
        if held is not None:
            held[key] = sheet
    else:
        _SHEET_CACHE.pop(key, None)
    _SHEET_CACHE[key] = sheet
    while len(_SHEET_CACHE) > _SHEET_CACHE_MAX:
        _SHEET_CACHE.popitem(last=False)
    return sheet


# --- Cone sheets: the sheets along a SLOPED wire (momwire#1595 option A) ---
#
# A plane sheet needs one z' and a height sheet one z. A buried radial that
# slopes (Dan's Slant: from the feed at the interface down to -5 cm at 5 m)
# has neither: every node is its own depth and its own rho, so before this
# every crossing row of such a deck went to the column twin, a column setup
# per distinct rho, one per radial node.
#
# Seen from an observer on the wire's own axis (a vertical over its radials),
# a sloped straight wire is a CONE: every one of its nodes sits at
# z' = zf + beta * u, u its horizontal distance from the axis. So its rows lie
# on the surface z' = zf + beta * u(rho), u = sqrt(rho^2 - a^2) (the fold
# undone, `radius_fold`) -- a function of the row alone, whichever wire or
# observer produced it, and every radial of a screen sloping alike shares it.
#
# The observer's heights are a FIXED set the fill knows before it evaluates
# anything (the above group's nodes), so the cone is tabulated along u at
# each of those heights exactly, as a height sheet is at its one z: a row is
# on the cone when its z is one of the plan's heights and its slope is the
# cone's. Along u the kernels are analytic away from the corner u = z = 0
# (where the observer's axis meets the apex), and the u axis is the plane's
# rho layout ([0, d/2], [d/2, d], [d, 2d], ...; cells no wider than
# `_SHEET_WAVES` of the live wavelength, `_SHEET_P` Chebyshev nodes a cell),
# the strips next to the corner split in two (`_CONE_SPLIT_U`). A column is
# one u node with every plan height as its members, so growing the sheet
# appends columns and never changes one: a node's value is a function of
# the plan's cone alone. Rows with u < d and z < d (the corner) stay exact.
# Stored as f * R^pw, R = hypot(u, z + d), and read by
# `near_interface_cone_line`.
#
# A deck's radials are not bitwise alike (coordinates printed to a few
# decimals make each slope its own to ~1e-7), so one cone carries a FAN: the
# census clusters slopes within `_CONE_FAN_REL`, and each row is read
# linearly in slope between the fan's two edges, beta_lo and beta_hi, at its
# own slope (zp - zf) / u:
#
#     K = K_lo + t (K_hi - K_lo),   t = (slope - beta_lo) / (beta_hi - beta_lo).
#
# K_lo is the full table. The correction is ~1e-9 to 1e-6 of K (a slope
# spread of 1e-7 to 1e-5 at |k_m| u of a few), so it needs little relative
# accuracy: it is read from a COARSE pair of surfaces, beta_lo and beta_hi on
# the same cells with the fan's own `p_fan` nodes a cell (`_CONE_FAN_PS`),
# whose interpolation errors cancel in the difference to that order. The linear step's own error is bounded by
# ((|k_m| u + 3) dbeta)^2 / 8 relative (the far field's k_m^2 and the near
# field's pw (pw + 1) / R^2 <= 6 / u^2, times (u dbeta)^2), and a fan wider
# than `_CONE_FAN_ERR` by that bound is not taken. A fan of one slope is one
# surface.
#
# GATED, not bit-identical, like the plane sheets: `_CONE = False` (or
# MOMWIRE_NEAR_INTERFACE_CONE=0) is the exact route for every cone row.
_CONE = os.environ.get("MOMWIRE_NEAR_INTERFACE_CONE", "1") != "0"
_HAVE_CONE_ACCEL = _nia is not None and bool(getattr(_nia, "cone_line_1595", False))
# Slopes |dz'/du| below this are a horizontal wire's: a plane's rows, or none.
_CONE_BETA_MIN = 1e-6
# A fan: slopes within this fraction of its least one share a cone (a
# deck's 4-decimal endpoints spread a 5 m radial's slope ~1e-5); the fan's
# bound, not this window, decides whether it is taken.
_CONE_FAN_REL = 1e-4
# The fan's linear step may cost at most this much (relative, its bound).
_CONE_FAN_ERR = 1e-12
# Chebyshev nodes a u cell on the full surface.
_CONE_P = 12
# The fan correction's coarse pair: the least of these node counts whose
# error, a fraction `_CONE_FAN_E[p]` of the step's own size
# S = (|k_m| u + 3) dbeta, is within `_CONE_FAN_TOL`. The fractions are
# twice what the step read against the twin (16 radials, 6 / 5 / 4-decimal
# endpoints: 0.058 S at p = 2, 0.0090 S at 3, 1.2e-3 S at 4, below the
# table's own 4.7e-10 floor from 6), the larger p extrapolated at the same
# rate.
_CONE_FAN_PS = (2, 3, 4, 6, 8, 12)
_CONE_FAN_E = (0.12, 0.018, 2.5e-3, 1e-4, 4e-6, 0.0)
_CONE_FAN_TOL = 2e-10
# A row is on a fan when its slope is inside it to this fraction of its
# least; a candidate apex above the interface by at most this fraction of
# its node's distances is the interface's own.
_CONE_MARGIN = 1e-9
# The corner's size: d >= this many fold radii and >= twice the apex depth,
# a power of two (so fills about alike share a sheet); the census takes the
# power of two from there up to `_CONE_D_STEPS` doublings (and at most a
# quarter of the fan's reach) that its cost rule likes best -- each doubling
# drops a near-corner strip's columns and leaves the corner's few rows exact.
_CONE_FOLD_D = 8.0
_CONE_D_STEPS = 8
# u strips (past the first two) ending at or below this many d take two
# cells at least: a cell as wide as its distance to the corner reads ~5e-8.
_CONE_SPLIT_U = 4.0
# The cost rule's prices, in column setups: a member, and the interpolation
# of a served row as a fraction of a member. The column twin at cone-like
# columns (rho 0.05-5 m, z' = -0.01 rho, members over 0-5 m), one thread,
# Haswell: a setup 135 us, a member 6.4 us (1/21); the plane sheets' 1/40
# (`_SHEET_ROW_WORTH`, Design E's 4-thread lines) undervalues a member
# here. The interpolation measured ~0.04 of a member over a fan's three
# surfaces; 0.1 is charged.
_CONE_ROW_WORTH = 1.0 / 20.0
_CONE_ROW_INTERP = 0.1
# The census's own record (a list, or None: off): one dict per fan it costed,
# what it counted and what it charged. The tests' and the PR's handle on the
# rule.
_CONE_TRACE = None


def _use_cone():
    return _CONE and _HAVE_CONE_ACCEL


def _pow2_at_least(x):
    """The least power of two >= x > 0, by exact doubling and halving (no
    log, so both twins agree to the bit)."""
    v = 1.0
    while v < x:
        v *= 2.0
    while v * 0.5 >= x:
        v *= 0.5
    return v


def _cone_d(zf, a):
    """A cone's corner size d (`_CONE_FOLD_D`)."""
    return _pow2_at_least(max(_CONE_FOLD_D * a, 2.0 * abs(zf)))


def _cone_u_strip(k_p, k_m, d, i):
    """A cone's u strip i: the plane's rho strip, split near the corner."""
    lo, hi, n = _sheet_strip(k_p, k_m, d, i, "rho")
    if i >= 2 and hi <= _CONE_SPLIT_U * d:
        n = max(n, 2)
    return lo, hi, n


def _cone_columns(k_p, k_m, d, u_reach):
    """The u nodes (columns) one surface of a cone holds once it reaches
    `u_reach`, and how many of them are the corner's (u < d)."""
    cols = corner = 0
    i = 0
    while True:
        _lo, hi, n = _cone_u_strip(k_p, k_m, d, i)
        cols += n * _CONE_P
        if i < 2:
            corner += n * _CONE_P
        if hi >= u_reach:
            return cols, corner
        i += 1


class ConeSheet:
    """The six kernels on one cone surface z' = zf + beta * u (u the
    unfolded horizontal distance, rho = hypot(u, a)), along u at the fixed
    heights `zs` (sorted, distinct, >= 0), as far in u as asked (grown on
    demand by whole u strips). See the block comment above."""

    def __init__(self, k_p, k_m, d, zf, beta, a, zs, p=None):
        self.k_p, self.k_m = float(k_p), complex(k_m)
        self.d, self.zf, self.beta, self.a = float(d), float(zf), float(beta), float(a)
        self.zs = np.ascontiguousarray(zs, dtype=float)
        self.far = self.zs >= self.d  # the corner columns' members
        self.p = _CONE_P if p is None else int(p)
        self.x, self.bw = _cheb(self.p)
        self.u_strips, self.u_cells = [], []
        self._vals = []
        self.n_nodes = 0
        self._flat = None

    def cover(self, u_max):
        have = (len(self.u_strips), len(self.u_cells))
        try:
            self._cover(u_max)
        except BaseException:
            del self.u_strips[have[0] :]
            del self.u_cells[have[1] :]
            raise

    def _cover(self, u_max):
        new = []
        while not self.u_strips or self.u_strips[-1][1] < u_max:
            i = len(self.u_strips)
            lo, hi, n = _cone_u_strip(self.k_p, self.k_m, self.d, i)
            self.u_strips.append((lo, hi, n))
            for q in range(n):
                a_ = lo + (hi - lo) * q / n
                b_ = hi if q == n - 1 else lo + (hi - lo) * (q + 1) / n
                new.append(len(self.u_cells))
                self.u_cells.append((a_, b_, i))
        if not new:
            return
        p, n_z = self.p, self.zs.size
        u_c, corner = [], []
        for c in new:
            a_, b_, i = self.u_cells[c]
            u_c += (0.5 * (a_ + b_) + 0.5 * (b_ - a_) * self.x).tolist()
            corner += [i < 2] * p
        u_c = np.asarray(u_c)
        corner = np.asarray(corner, dtype=bool)
        rho_c = np.hypot(u_c, self.a)
        zq_c = self.zf + self.beta * u_c
        zq_c = np.where(zq_c < 0.0, zq_c, 0.0)
        sizes = np.where(corner, int(np.count_nonzero(self.far)), n_z).astype(np.intp)
        offsets = np.zeros(sizes.size + 1, dtype=np.intp)
        offsets[1:] = np.cumsum(sizes)
        zfar = self.zs[self.far]
        z = np.concatenate([zfar if cn else self.zs for cn in corner.tolist()])
        zq = np.repeat(zq_c, sizes)
        _cancel.poll()
        vals = np.asarray(
            _nia.near_interface_six_columns(
                self.k_p,
                self.k_m,
                rho_c,
                offsets,
                np.ascontiguousarray(z),
                np.ascontiguousarray(zq),
                _LAM_MULT,
                int(_COLUMN_P),
                float(_DETOUR),
                _table_threads(),
                _GX,
                _GW,
                cancel_flag=_cancel.ptr(),
                **_columns_lanes_kw(),
            )
        )
        # f * R^pw, R = hypot(u, z + d) (the interpolator's R), spelled as
        # `PlaneSheet._cover` spells it.
        Rn = np.hypot(np.repeat(u_c, sizes), z + self.d)
        for pw in sorted(set(KEY_RPOW)):
            cols = [j for j, q in enumerate(KEY_RPOW) if q == pw]
            f = Rn
            for _ in range(pw - 1):
                f = f * Rn
            vals[:, cols] *= f[:, None]
        # [node][height][key], the corner columns' near heights zero (never
        # read: `_cone_take` leaves those rows exact).
        blk = np.zeros((u_c.size, n_z, N_KEYS), dtype=np.complex128)
        for col in range(u_c.size):
            v = vals[offsets[col] : offsets[col + 1]]
            if corner[col]:
                blk[col, self.far] = v
            else:
                blk[col] = v
        self._vals.append(blk.reshape(u_c.size * n_z, N_KEYS))
        _SHEET_STATS["cone_nodes_built"] += int(offsets[-1])
        self.n_nodes += u_c.size
        self._flat = None

    def arrays(self):
        if self._flat is None:
            u_edges = [c[0] for c in self.u_cells] + [self.u_cells[-1][1]]
            self._flat = (
                np.asarray(u_edges, dtype=float),
                np.arange(len(self.u_cells), dtype=np.int64) * self.p,
                np.ascontiguousarray(np.concatenate(self._vals)),
            )
        return self._flat

    def interpolate(self, u, zi, out):
        """out = the kernels at rows (u, height index zi)."""
        u_edges, cell_off, vals = self.arrays()
        _nia.near_interface_cone_line(
            np.ascontiguousarray(u, dtype=float),
            np.ascontiguousarray(zi, dtype=np.int64),
            self.zs,
            self.d,
            u_edges,
            cell_off,
            self.x,
            self.bw,
            vals,
            out,
            _table_threads(),
            np.asarray(KEY_RPOW, dtype=np.int64),
        )


def _cone_sheet(k_p, k_m, d, zf, beta, a, zs, u_max, p=None, held=None):
    """The cached cone sheet of surface (zf, beta) folded at `a` at heights
    `zs`, `p` nodes a u cell (default `_CONE_P`), grown to `u_max`; keyed on
    everything a node's value depends on (`_plane_sheet`, `held` as there)."""
    p = _CONE_P if p is None else int(p)
    key = (
        "cone",
        p,
        float(k_p),
        complex(k_m),
        float(d),
        float(zf),
        float(beta),
        float(a),
        np.asarray(zs, dtype=float).tobytes(),
        int(_COLUMN_P),
        float(_DETOUR),
        _SHEET_P,
        _SHEET_WAVES,
        _SHEET_DEAD,
        _CONE_SPLIT_U,
    )
    with _SHEET_LOCK:
        sheet = _held_sheet(
            key,
            held,
            lambda: ConeSheet(k_p, k_m, d, zf, beta, a, zs, p),
            "cone_sheets_built",
        )
        sheet.cover(u_max)
        return sheet


def _cone_u(rho, a):
    """u = sqrt(rho^2 - a^2), the fold undone, as both twins spell it."""
    return np.sqrt((rho - a) * (rho + a))


def _cone_take(sub, plan, free):
    """Each row's cone (an index into `plan.cones`, -1 for none): the first
    cone holding it, among the rows `free` (finite, rho >= 0, on no plane).
    A row is on a cone when z' < 0, rho > a, its z is one of the cone's
    heights, it is outside the corner (not u < d and z < d), and its slope
    (z' - zf) / u is inside [beta_lo, beta_hi] to `_CONE_MARGIN` of beta_lo.
    A function of the row and the plan alone."""
    a = plan.fold
    rho, z, zp = sub[:, 0], sub[:, 1], sub[:, 2]
    out = np.full(sub.shape[0], -1, dtype=np.int64)
    base = free & (z >= 0.0) & (zp < 0.0) & (rho > a)
    if not base.any():
        return out
    idx = np.flatnonzero(base)
    u = _cone_u(rho[idx], a)
    zi, zpi = z[idx], zp[idx]
    left = np.ones(idx.size, dtype=bool)
    for k, (zf, blo, bhi, d, zs, _p_fan) in enumerate(plan.cones):
        m = left & (u > 0.0) & np.isin(zi, zs) & ~((u < d) & (zi < d))
        if not m.any():
            continue
        sl = np.zeros(idx.size)
        np.divide(zpi - zf, u, out=sl, where=m)
        mg = _CONE_MARGIN * abs(blo)
        m &= (sl >= blo - mg) & (sl <= bhi + mg)
        out[idx[m]] = k
        left &= ~m
    return out


def _serve_from_cones(k_p, k_m, sub, cone, plan, out):
    """out[r] for every row r with a cone (`_cone_take`): the fan's full
    surface at beta_lo, plus the row's linear step in slope read from the
    coarse pair (see the block comment), or the one surface of a fan of one
    slope. Returns the cones used."""
    a = plan.fold
    used = 0
    for k, (zf, blo, bhi, d, zs, p_fan) in enumerate(plan.cones):
        idx = np.flatnonzero(cone == k)
        if not idx.size:
            continue
        used += 1
        u = _cone_u(sub[idx, 0], a)
        zi = np.searchsorted(zs, sub[idx, 1]).astype(np.int64)
        u_max = float(u.max())
        lo = np.empty((idx.size, N_KEYS), dtype=np.complex128)
        held = plan.sheets
        _cone_sheet(k_p, k_m, d, zf, blo, a, zs, u_max, held=held).interpolate(
            u, zi, lo
        )
        if bhi != blo:
            q = p_fan
            clo = np.empty((idx.size, N_KEYS), dtype=np.complex128)
            chi = np.empty((idx.size, N_KEYS), dtype=np.complex128)
            _cone_sheet(k_p, k_m, d, zf, blo, a, zs, u_max, q, held).interpolate(
                u, zi, clo
            )
            _cone_sheet(k_p, k_m, d, zf, bhi, a, zs, u_max, q, held).interpolate(
                u, zi, chi
            )
            t = ((sub[idx, 2] - zf) / u - blo) / (bhi - blo)
            tc = t[:, None]
            lo.real = lo.real + tc * (chi.real - clo.real)
            lo.imag = lo.imag + tc * (chi.imag - clo.imag)
        out[idx] = lo
        _SHEET_STATS["cone_rows"] += idx.size
    return used


def _cone_candidates(gxy, below):
    """The (beta, zf) a side's consecutive below nodes name, seen from each
    above group: a straight wire's neighbours give its slope and apex depth.
    Only falling slopes (beta <= -`_CONE_BETA_MIN`) whose apex is at or below
    the interface (an apex up to `_CONE_MARGIN` of the nodes' distances
    above it is the interface's); zf is clamped to <= 0.

    Every group of a chunk at once (`_CENSUS_CHUNK` (group, node) pairs):
    each value is the same elementwise operations on the same operands as
    one group at a time, so the same bits, in group order."""
    w = below[:, 2]
    out = []
    step = max(1, _CENSUS_CHUNK // below.shape[0])
    for g0 in range(0, gxy.shape[0], step):
        _cancel.poll()
        g = gxy[g0 : g0 + step]
        u = np.hypot(below[:, 0] - g[:, 0][:, None], below[:, 1] - g[:, 1][:, None])
        du = u[:, 1:] - u[:, :-1]
        ok = du != 0.0
        if not ok.any():
            continue
        u0 = u[:, :-1][ok]
        w0 = np.broadcast_to(w[:-1], du.shape)[ok]
        beta = (np.broadcast_to(w[1:], du.shape)[ok] - w0) / du[ok]
        c = w0 - beta * u0
        keep = (beta <= -_CONE_BETA_MIN) & (c <= _CONE_MARGIN * (u0 + np.abs(w0)))
        if keep.any():
            ck = c[keep]
            out.append(np.stack([beta[keep], np.where(ck < 0.0, ck, 0.0)], axis=1))
    return out


def _cone_fans(cand, a):
    """Cluster the candidates into fan SEEDS: sorted by (beta, zf), a run of
    slopes within `_CONE_FAN_REL` of its least, and within it a run of apex
    depths within `_CONE_FAN_REL` of the corner size (`_cone_d`) of its
    least. Each seed is (zf, beta_min, beta_max, candidates), an apex inside
    that tolerance of the interface snapped to it. The seed names the
    surface family; `_cone_census` sets the fan's edges from the slopes of
    the rows it holds, so a wire whose apex reads a little off (a pair's
    rounding) widens the fan instead of seeding a sheet of its own."""
    C = np.concatenate(cand)
    C = C[np.lexsort((C[:, 1], C[:, 0]))]
    beta, zf = C[:, 0], C[:, 1]
    fans, i, n = [], 0, beta.size
    while i < n:
        j = int(
            np.searchsorted(beta, beta[i] + _CONE_FAN_REL * abs(beta[i]), side="right")
        )
        j = max(j, i + 1)
        o = np.lexsort((beta[i:j], zf[i:j])) + i
        zs = zf[o]
        k = 0
        while k < o.size:
            z0 = float(zs[k])
            tol = _CONE_FAN_REL * _cone_d(z0, a)
            e = max(k + 1, int(np.searchsorted(zs, z0 + tol, side="right")))
            b = beta[o[k:e]]
            fans.append(
                (0.0 if abs(z0) <= tol else z0, float(b.min()), float(b.max()), e - k)
            )
            k = e
        i = j
    return fans


def _cone_distinct_rows(hits, a):
    """The distinct (folded rho, z) rows of a fan's hits over every side (a
    pair two sides both ask is one fresh row), as (u, z) arrays, u from rho
    as `_cone_take` takes it."""
    rows = []
    for rh, zs, _rl, _ul in hits:
        rows.append(np.repeat(rh, zs.size) + 1j * np.tile(zs, rh.size))
    allr = np.unique(np.concatenate(rows))
    return _cone_u(allr.real, a), allr.imag


def _cone_window(bmin, bmax):
    """A fan seed's slope window: its slopes widened by `_CONE_FAN_REL` of
    the least."""
    return bmin - _CONE_FAN_REL * abs(bmin), bmax + _CONE_FAN_REL * abs(bmin)


# momwire#2234: the census finds a fan's (group, node) pairs through an index
# (`_ConeIndex`) instead of one group at a time (`_ConeLoop`, the reference it
# is gated against to the bit, tests/test_cone_census_2234.py). A fan's rows
# are the pairs whose slope (z' - zf) / u is in its window; the loop paid
# fans x groups numpy calls over every below node, ~46 s at 16 sloped radials
# (850 fan seeds, 28 k groups, 1.7 M pairs) for no cone taken.
_CONE_INDEX = True
# The index's u bins an octave: a bin's u_max / u_min < 1 + 1/32, so over a
# bin zf / u moves by under 1/32 of its largest value and a bin's query in
# z' / u is the fan's window widened by that much: a superset, which the
# loop's own test then cuts.
_CONE_INDEX_BINS = 64
# Every query window is widened by this fraction of the magnitudes in it
# (|w_lo| + |w_hi| + 2 |zf| / u_min). A slope computed as (z' - zf) / u and a
# key computed as z' / u each carry a few ulp of those magnitudes, so a pair
# the loop holds is never outside its query; 1e-9 is ~1e7 ulp of margin.
_CONE_INDEX_SLACK = 1e-9


class _ConeLoop:
    """A fan's holdings one above group at a time: the census as momwire#1595
    wrote it, kept as the reference `_ConeIndex` answers to the bit."""

    def __init__(self, per, a, _windows):
        self.per, self.a = per, a
        # `_cone_take` gives a row to the FIRST cone holding it, so a later
        # fan holds only what no taken fan holds (two seeds' windows can
        # overlap).
        self.claimed = [
            np.zeros((gxy.shape[0], below.shape[0]), dtype=bool)
            for gxy, _zs, below, _l in per
        ]

    def hold(self, zf, wlo, whi):
        """None when the fan holds no pair; else (handle, blo, bhi, u_reach,
        heights, (u, z) of its distinct rows, rho and u of its lone nodes)."""
        a = self.a
        hits, u_reach, held = [], 0.0, []
        blo, bhi = np.inf, -np.inf
        for si, (gxy, zs_g, below, lone) in enumerate(self.per):
            for g in range(gxy.shape[0]):
                _cancel.poll()
                rho_b = np.hypot(
                    np.hypot(below[:, 0] - gxy[g, 0], below[:, 1] - gxy[g, 1]), a
                )
                on = rho_b > a
                u = _cone_u(rho_b, a)
                on &= u > 0.0
                sl = np.zeros(u.size)
                np.divide(below[:, 2] - zf, u, out=sl, where=on)
                on &= (sl >= wlo) & (sl <= whi)
                on &= ~self.claimed[si][g]
                zs = zs_g[g]
                if not on.any() or not zs.size:
                    continue
                held.append((si, g, on))
                blo = min(blo, float(sl[on].min()))
                bhi = max(bhi, float(sl[on].max()))
                # Distinct rows: a node listed twice (a knot two segments
                # share) asks one row per height, not two.
                hits.append((np.unique(rho_b[on]), zs, rho_b[on & lone], u[on & lone]))
                u_reach = max(u_reach, float(u[on].max()))
        if not hits:
            return None
        zset = np.unique(np.concatenate([zs for _rh, zs, _rl, _ul in hits]) + 0.0)
        ru, rz = _cone_distinct_rows(hits, a)
        rl = np.concatenate([np.empty(0)] + [rl for _rh, _zs, rl, _ul in hits])
        ul = np.concatenate([np.empty(0)] + [ul for _rh, _zs, _rl, ul in hits])
        return held, blo, bhi, u_reach, zset, ru, rz, rl, ul

    def claim(self, held):
        for si, g, on in held:
            self.claimed[si][g] |= on


class _ConeIndex:
    """`_ConeLoop`'s holdings from an index over every (side, group, node)
    pair the loop could hold (rho > a, u > 0, a group with heights): the pairs
    sorted by (u bin, z' / u). A fan's slope (z' - zf) / u is in [w_lo, w_hi]
    exactly when z' / u is in [w_lo + zf / u, w_hi + zf / u], which over a
    bin's [u_lo, u_hi) lies in one range per bin; the pairs in those ranges
    (`_CONE_INDEX_SLACK` wide of them) are a superset of the fan's, and the
    loop's own operations on them -- the same rho, u and slope, to the bit --
    cut it to the fan's. Every quantity `_cone_census` costs is then a min,
    max, count or distinct set over those pairs, so order-free: the loop's.

    Pairs no fan's window can reach (the windows' and apexes' extremes,
    widened the same way) are not indexed. The index holds a pair as its
    sorted key, its code (side, group, node) and a claim flag, 13 bytes,
    built in two passes over `_CENSUS_CHUNK`-pair chunks (count, then fill),
    so no per-chunk list is held: the peak is the sort's, ~35 bytes a pair,
    measured 46 MB at 16 sloped radials (1.3 M pairs indexed) and 105 MB at
    32 (3.1 M). The C++ twin holds 24 bytes a pair."""

    # Bin b holds u in [(1/2 + j / 2B) 2^e, (1/2 + (j + 1) / 2B) 2^e) for
    # b = (e + _E0) B + j, B = _CONE_INDEX_BINS: frexp's exponent from -1073
    # (the least subnormal) to 1024, so b >= 0.
    _E0 = 1074

    def __init__(self, per, a, windows):
        self.a = a
        zfs = [zf for zf, _wlo, _whi in windows]
        self._reach = (
            min(zfs),
            max(zfs),
            min(wlo for _zf, wlo, _whi in windows),
            max(whi for _zf, _wlo, whi in windows),
        )
        gx, gy, bx, by, bz, lone, zs_n, zs_v, layout = ([] for _ in range(9))
        ng = nb = base = 0
        for gxy, zs_g, below, lone_s in per:
            nz = np.array([zs.size for zs in zs_g], dtype=np.int64)
            gx.append(gxy[:, 0])
            gy.append(gxy[:, 1])
            zs_n.append(nz)
            zs_v += zs_g
            bx.append(below[:, 0])
            by.append(below[:, 1])
            bz.append(below[:, 2])
            lone.append(lone_s)
            layout.append((base, ng, nb, below.shape[0]))
            base += gxy.shape[0] * below.shape[0]
            ng += gxy.shape[0]
            nb += below.shape[0]
        self.gx, self.gy = np.concatenate(gx), np.concatenate(gy)
        self.bx, self.by = np.concatenate(bx), np.concatenate(by)
        self.bz, self.lone = np.concatenate(bz), np.concatenate(lone)
        self.zs_n = np.concatenate(zs_n)
        self.zs_at = np.concatenate([[0], np.cumsum(self.zs_n)])
        self.zs_v = np.concatenate([np.empty(0)] + zs_v)
        self.base, self.g_at, self.n_at, self.n_b = (
            np.array(v, dtype=np.int64) for v in zip(*layout, strict=True)
        )
        code_t = np.int32 if base < 2**31 else np.int64
        nbin = (self._E0 + 1025) * _CONE_INDEX_BINS
        # Pass 1: how many pairs, their keys' extremes, which bins.
        n, k_min, k_max = 0, np.inf, -np.inf
        used = np.zeros(nbin, dtype=bool)
        for _code, key, b in self._pairs(per):
            n += key.size
            if key.size:
                k_min, k_max = (
                    min(k_min, float(key.min())),
                    max(k_max, float(key.max())),
                )
                used[b] = True
        self.n = n
        if not n:
            return
        bins = np.flatnonzero(used)
        e, j = np.divmod(bins, _CONE_INDEX_BINS)
        e -= self._E0
        self.u_lo = np.ldexp(0.5 + j / (2.0 * _CONE_INDEX_BINS), e)
        self.u_hi = np.ldexp(0.5 + (j + 1) / (2.0 * _CONE_INDEX_BINS), e)
        rank = np.cumsum(used) - 1
        del used
        # One sorted key over every bin: bin i's keys shifted to start at
        # i * span. Rounding is monotone, so a key inside a query range maps
        # inside the range mapped the same way; bins never overlap (span is
        # twice the keys' spread, plus one).
        self.k_min, self.k_max = k_min, k_max
        self.span = 2.0 * (k_max - k_min) + 1.0
        # Pass 2: the same pairs, written in place.
        self.comb = np.empty(n)
        self.code = np.empty(n, dtype=code_t)
        at = 0
        for code, key, b in self._pairs(per):
            m = key.size
            np.multiply(rank[b], self.span, out=self.comb[at : at + m])
            self.comb[at : at + m] += key - k_min
            self.code[at : at + m] = code
            at += m
        order = np.argsort(self.comb)
        self.comb = self.comb[order]
        self.code = self.code[order]
        del order
        self.claimed = np.zeros(n, dtype=bool)

    def _pairs(self, per):
        """Per chunk: the codes, keys z' / u and bins of the pairs indexed."""
        a = self.a
        z_lo, z_hi, w_lo, w_hi = self._reach
        z_abs = max(abs(z_lo), abs(z_hi))
        for base, n_b, (gxy, zs_g, below, _l) in zip(
            self.base, self.n_b, per, strict=True
        ):
            _cancel.poll()
            has = np.array([zs.size > 0 for zs in zs_g])
            step = max(1, _CENSUS_CHUNK // below.shape[0])
            for g0 in range(0, gxy.shape[0], step):
                g = gxy[g0 : g0 + step]
                rho = np.hypot(
                    np.hypot(
                        below[:, 0] - g[:, 0][:, None], below[:, 1] - g[:, 1][:, None]
                    ),
                    a,
                )
                u = _cone_u(rho, a)
                m = (rho > a) & (u > 0.0) & has[g0 : g0 + step][:, None]
                with np.errstate(divide="ignore", invalid="ignore"):
                    key = below[:, 2] / u
                    s = _CONE_INDEX_SLACK * (abs(w_lo) + abs(w_hi) + 2.0 * z_abs / u)
                    m &= (key - z_lo / u >= w_lo - s) & (key - z_hi / u <= w_hi + s)
                flat = np.flatnonzero(m)
                u = u.ravel()[flat]
                mant, ex = np.frexp(u)
                b = (ex.astype(np.int64) + self._E0) * _CONE_INDEX_BINS + np.floor(
                    (mant - 0.5) * (2 * _CONE_INDEX_BINS)
                ).astype(np.int64)
                yield base + g0 * int(n_b) + flat, key.ravel()[flat], b

    def hold(self, zf, wlo, whi):
        """`_ConeLoop.hold`, the handle the pairs it holds."""
        if not self.n:
            return None
        a = self.a
        t1, t2 = zf / self.u_lo, zf / self.u_hi
        s = _CONE_INDEX_SLACK * (abs(wlo) + abs(whi) + 2.0 * np.abs(t1))
        lo = np.maximum(wlo + np.minimum(t1, t2) - s, self.k_min) - self.k_min
        hi = np.minimum(whi + np.maximum(t1, t2) + s, self.k_max) - self.k_min
        ok = np.flatnonzero(lo <= hi)
        if not ok.size:
            return None
        base = ok * self.span
        i0 = np.searchsorted(self.comb, base + lo[ok], side="left")
        cnt = np.searchsorted(self.comb, base + hi[ok], side="right") - i0
        tot = int(cnt.sum())
        if not tot:
            return None
        idx = np.repeat(i0 - (np.cumsum(cnt) - cnt), cnt) + np.arange(tot)
        idx = idx[~self.claimed[idx]]
        code = self.code[idx].astype(np.int64)
        side = np.searchsorted(self.base, code, side="right") - 1
        g, q = np.divmod(code - self.base[side], self.n_b[side])
        g += self.g_at[side]
        q += self.n_at[side]
        # `_ConeLoop`'s operations, pair by pair.
        rho = np.hypot(np.hypot(self.bx[q] - self.gx[g], self.by[q] - self.gy[g]), a)
        u = _cone_u(rho, a)
        sl = (self.bz[q] - zf) / u
        on = (sl >= wlo) & (sl <= whi)
        if not on.any():
            return None
        idx, g, q, rho, u, sl = idx[on], g[on], q[on], rho[on], u[on], sl[on]
        zset = np.unique(
            np.concatenate(
                [
                    self.zs_v[self.zs_at[i] : self.zs_at[i + 1]]
                    for i in np.unique(g).tolist()
                ]
            )
            + 0.0
        )
        nz = self.zs_n[g]
        zi = np.repeat(self.zs_at[g] - (np.cumsum(nz) - nz), nz) + np.arange(
            int(nz.sum())
        )
        rows = np.unique(np.repeat(rho, nz) + 1j * self.zs_v[zi])
        lone = self.lone[q]
        return (
            idx,
            float(sl.min()),
            float(sl.max()),
            float(u.max()),
            zset,
            _cone_u(rows.real, a),
            rows.imag,
            rho[lone],
            u[lone],
        )

    def claim(self, idx):
        self.claimed[idx] = True


def _cone_sides(sides, planes):
    """Per side with two below nodes or more on no plane in `planes`: (above
    groups' (x, y), per group its heights >= 0, those below nodes, each
    node's lone flag -- its (x, y) holds no other depth), and the fan
    candidates every side names (`_cone_candidates`)."""
    planes = np.asarray(planes, dtype=float)
    per, cand = [], []
    for pa, pb in sides:
        below = pb[pb[:, 2] < 0.0]
        if planes.size:
            below = below[~np.isin(below[:, 2], planes)]
        if below.shape[0] < 2:
            continue
        gxy, zg, _glo, _ghi = _grouped(pa, 2)
        bxy, binv = _xy_groups(below[:, 0], below[:, 1])
        _zv, zinv = np.unique(below[:, 2] + 0.0, return_inverse=True)
        pairs = np.unique(np.stack([binv, np.asarray(zinv).ravel()], axis=1), axis=0)
        lone = (np.bincount(pairs[:, 0], minlength=bxy.shape[0]) == 1)[binv]
        per.append((gxy, [zs[zs >= 0.0] for zs in zg], below, lone))
        cand += _cone_candidates(gxy, below)
    return per, cand


def _cone_census(sides, k_p, k_m, a, planes):
    """The cone sheets a fill takes (momwire#1595 option A): each
    (zf, beta_lo, beta_hi, d, heights, p_fan), in fan order.

    The candidates come from the below nodes on no taken plane, seen from
    each exact-(x, y) above group (`_cone_candidates`), clustered into fans
    (`_cone_fans`; a fan named by one pair alone is noise, a corner between
    two wires). A fan's rows are then counted the way `_cone_take` will take
    them: every (above group, distinct folded rho of a below node) pair
    whose slope is in the fan, times the group's heights, less the
    corner's (`_ConeIndex`; `_ConeLoop` the reference). The cost rule charges the
    sheet as the exact route is charged -- a column setup each, a member
    `_CONE_ROW_WORTH` -- plus `_CONE_ROW_INTERP` of a member per row
    served, against the setups the rows save (distinct folded rho of the
    lone below nodes outside the corner: no other depth asks their column)
    and their members:

        net = credited rho + rows * w
              - surfaces * (columns + members * w) - rows * w * _CONE_ROW_INTERP,

    taken at the corner size d (`_CONE_D_STEPS`) with the greatest net, the
    least d on a tie, when that net is >= 0. A fan whose linear step's bound
    exceeds `_CONE_FAN_ERR` is declined whatever it would save."""
    if not _use_cone():
        return []
    per, cand = _cone_sides(sides, planes)
    if not cand:
        return []
    fans = [
        (zf, *_cone_window(bmin, bmax))
        for zf, bmin, bmax, n_cand in _cone_fans(cand, a)
        if n_cand >= 2
    ]
    if not fans:
        return []
    pairs = (_ConeIndex if _CONE_INDEX else _ConeLoop)(per, a, fans)
    w = _CONE_ROW_WORTH
    taken = []
    for zf, wlo, whi in fans:
        _cancel.poll()
        got = pairs.hold(zf, wlo, whi)
        if got is None:
            continue
        held, blo, bhi, u_reach, zset, ru, rz, rl, ul = got
        # The fan's step size S, its linear step's bound, and the coarse
        # pair's nodes: the least p whose error fraction of S is in tolerance.
        fan_f = (abs(k_m) * u_reach + 3.0) * (bhi - blo)
        fan_err = fan_f * fan_f / 8.0
        p_fan = 0
        if bhi != blo:
            p_fan = next(
                (
                    q
                    for q, e in zip(_CONE_FAN_PS, _CONE_FAN_E, strict=True)
                    if e * fan_f <= _CONE_FAN_TOL
                ),
                _CONE_FAN_PS[-1],
            )
        # The full surface, and a fan's coarse pair at p_fan / `_CONE_P`.
        surfaces = 1.0 if bhi == blo else 1.0 + 2.0 * p_fan / _CONE_P
        best = None
        d = _cone_d(zf, a)
        for _step in range(_CONE_D_STEPS + 1):
            n_rows = ru.size - int(np.count_nonzero((ru < d) & (rz < d)))
            n_credit = np.unique(rl[ul >= d]).size
            cols, corner = _cone_columns(k_p, k_m, d, u_reach)
            members = (cols - corner) * zset.size + corner * int(
                np.count_nonzero(zset >= d)
            )
            cost = surfaces * (cols + members * w) + n_rows * w * _CONE_ROW_INTERP
            net = n_credit + n_rows * w - cost
            if best is None or net > best[0]:
                best = (net, d, n_rows, n_credit, cols, members, cost)
            d *= 2.0
            if d > 0.25 * u_reach:
                break
        net, d, n_rows, n_credit, cols, members, cost = best
        if _CONE_TRACE is not None:
            _CONE_TRACE.append(
                dict(
                    zf=zf,
                    blo=blo,
                    bhi=bhi,
                    d=d,
                    n_z=zset.size,
                    u_reach=u_reach,
                    rows=n_rows,
                    credit=n_credit,
                    cols=cols,
                    members=members,
                    surfaces=surfaces,
                    p_fan=p_fan,
                    cost=cost,
                    gain=n_credit + n_rows * w,
                    fan_err=fan_err,
                )
            )
        if n_rows < _SHEET_MIN_ROWS or net < 0.0 or fan_err > _CONE_FAN_ERR:
            _SHEET_STATS["cone_declined_rows"] += n_rows
            continue
        pairs.claim(held)
        taken.append((zf, blo, bhi, d, zset, p_fan))
    return taken


def _evaluate_with_sheets(k_p, k_m, sub, lam_mult, labels, permuted, take, plan):
    """`_evaluate_fresh` on the column route when the fill's plan serves some
    rows (`take` = `_sheet_take`'s (take, on_plane, cone)): those
    interpolated from their planes', cones' and heights' sheets, the rest through the column twin
    exactly as `_column_twin` would take them alone (their labels, their
    first-appearance order). Each sheet is grown to this call's farthest row
    on it, which moves no node (`PlaneSheet`)."""
    m = sub.shape[0]
    sub = np.ascontiguousarray(sub, dtype=float)
    out = np.empty((m, N_KEYS), dtype=np.complex128)
    rest = np.flatnonzero(~take[0])
    if rest.size:
        lab = None if labels is None else np.asarray(labels)[rest]
        out[rest] = _column_twin(
            k_p, k_m, sub[rest], lam_mult, lab, column_cache=_plan_cache(plan)
        )
    n_sheets, n_height = _serve_from_sheets(
        k_p, k_m, sub, lam_mult, take, plan, out, "six"
    )
    _SHEET_STATS["height_rows"] += n_height
    _SHEET_STATS["sheet_rows"] += m - rest.size
    _SHEET_STATS["exact_rows"] += rest.size
    _SHEET_STATS["sheet_planes"] += n_sheets
    if permuted:
        return out, None
    return out


def _serve_from_sheets(k_p, k_m, sub, lam_mult, take, plan, out, family):
    """out[r] = the `family` kernels of every row r of `sub` that `take`
    (`_sheet_take`'s (take, on_plane, cone)) gives a sheet, interpolated from
    its plane's, cone's or height's sheet; the other rows of `out` are not touched. Each
    sheet is grown to this call's farthest row on it, which moves no node
    (`PlaneSheet`). Returns (sheets used, height rows served). Shared by the
    six keys' `_evaluate_with_sheets` and the point family's
    `_point_radius_tables_folded` (momwire#1224 option A), so the two
    families read one plan the same way."""
    take, on_plane, cone = take
    n_sheets = n_height = 0
    # One sheet at a time, by the plan's values: a mask and its rows' index,
    # and the reach as masked reductions (on a plane z' is the fixed value, so
    # s = z - z' peaks where z does; on a height, where z' is least).
    for height, values, col in ((False, plan.planes, 2), (True, plan.heights, 1)):
        for k, v in enumerate(values.tolist()):
            if height and plan.lo is not None:
                sel = _on_window(sub[:, col], plan, k)
            else:
                sel = sub[:, col] == v
            if height:
                sel &= take
                sel[on_plane] = False
                if cone is not None:
                    sel[cone >= 0] = False
            else:
                sel &= on_plane
            if not sel.any():
                continue
            idx = np.flatnonzero(sel)
            rho_max = float(np.max(sub[:, 0], where=sel, initial=-np.inf))
            depth = None
            if height:
                depth = float(plan.depths[k])
                s_max = v - float(np.min(sub[:, 2], where=sel, initial=np.inf))
            else:
                s_max = float(np.max(sub[:, 1], where=sel, initial=-np.inf)) - v
            sheet = _plane_sheet(
                k_p,
                k_m,
                v,
                lam_mult,
                rho_max,
                s_max,
                height,
                depth,
                family,
                plan.sheets,
            )
            if height and plan.lo is not None and plan.lo[k] != plan.hi[k]:
                # momwire#1860 L2: a snapped window's rows are read AT its
                # height (the interpolator asks z == h of a height row).
                part = sub[idx]
                part[:, 1] = v
                vals = np.empty((idx.size, out.shape[1]), dtype=out.dtype)
                sheet.interpolate(part, np.arange(idx.size), vals)
                out[idx] = vals
            else:
                sheet.interpolate(sub, idx, out)
            n_sheets += 1
            if height:
                n_height += idx.size
            del sel, idx
    if cone is not None and family == "six":
        n_sheets += _serve_from_cones(k_p, k_m, sub, cone, plan, out)
    return n_sheets, n_height


def _designed_tables_reference(
    eps_t, k2, rho, z, zp, rtol=1e-10, lam_mult=_LAM_MULT, memo=None, plan=None
):
    """`designed_tables` with the dict memo it had before momwire#1168 U1,
    kept as the in-process reference the array memo (`TripleMemo`) is gated
    bit-identical against. `memo` is a dict keyed on the exact float triple;
    a filled entry is a (6,) complex array and the unfilled sentinel is None,
    left behind by a call that raised part-way (a later ask of that key then
    raises in the restack below). No production caller reaches it.

    `plan` is the fill's `SheetPlan` (the array route reads it off its
    `TripleMemo`; a dict carries none): its rows are interpolated from their
    sheets and the rest take the twin exactly as below.
    """
    rho_b, z_b, zp_b = np.broadcast_arrays(
        np.asarray(rho, float), np.asarray(z, float), np.asarray(zp, float)
    )
    if memo is None:
        memo = {}
    rows, inverse = _unique_rows(rho_b, z_b, zp_b)
    keys = [tuple(r) for r in rows.tolist()]
    # `block` is the (n_unique, 6) the scatter needs. Filling it AS the values
    # are produced is momwire#904 lever 2: the fill branches already hold every
    # fresh row, so re-reading them out of the memo one key at a time to
    # restack them was pure round trip. Cached rows still come from the dict —
    # they are the only ones this call did not compute.
    block = np.empty((len(keys), N_KEYS), dtype=np.complex128)
    unique, fresh_idx, n_filled = [], [], 0
    for i, key in enumerate(keys):
        cached = memo.get(key)
        if cached is None:
            if key not in memo:
                unique.append(key)
                fresh_idx.append(i)
            memo[key] = None  # first-appearance order, filled below
        else:
            block[i] = cached
            n_filled += 1
    if _use_column_route() and unique:
        # First-appearance order is already fixed above, so the grouping is
        # free to reorder: it decides only which rule serves a triple, never
        # which key the memo holds or in what order it was seen.
        fresh_pos = np.asarray(fresh_idx, dtype=np.intp)
        if _use_column_accel():
            # The twin's parallel unit is the COLUMN, so the whole grouping
            # goes in ONE call: a call per column would hand OpenMP one
            # column at a time and give back exactly the scaling the numpy
            # route lacks. The concatenation keeps each group contiguous and
            # `offsets` says where each starts, so the scatter below reads
            # the members in the order they were handed over.
            #
            # No BLAS pin here — the twin has no gemm to pin. It gets the
            # PHYSICAL core count instead, which is #898's finding applied
            # to its own arithmetic: libmvec exp/sincos saturates a core's
            # FPU, so the hyperthread siblings contend rather than add (this
            # kernel measured 40 ms at 4 threads and 46 ms at 8 on a 4c/8t
            # box). The count is passed IN rather than guessed there: the
            # policy, and `psutil`, live on this side.
            k_p = float(k2)
            k_m = k_medium(complex(eps_t), k_p)
            # momwire#904 lever 1: the rows are already a float array on this
            # side, so the twin is handed slices of it. What stood here turned
            # the unique rows into key tuples, grouped the tuples, and then
            # turned the tuples back into a float array — a round trip through
            # Python objects for data that never stopped being an array.
            sub = rows[fresh_pos]
            take = _sheet_take(sub, plan)
            if take is not None:
                # The plan's rows from their sheets, the rest through the twin
                # grouped as below (`_evaluate_with_sheets`), in row order.
                vals = _evaluate_with_sheets(
                    k_p, k_m, sub, lam_mult, None, False, take, plan
                )
                placed = fresh_pos
            else:
                rho_c, sizes, member_order = _column_blocks(sub)
                offsets = np.zeros(sizes.size + 1, dtype=np.intp)
                offsets[1:] = np.cumsum(sizes)
                zs = np.ascontiguousarray(sub[member_order, 1])
                zps = np.ascontiguousarray(sub[member_order, 2])
                # Refused HERE, in the walk's words with the offending member's
                # numbers: the twin refuses the same set (before it builds a
                # single column), but from C++ it cannot spell the values.
                _refuse_bad_members(np.repeat(rho_c, sizes), zs, zps)
                vals = _twin_columns(k_p, k_m, rho_c, offsets, zs, zps, lam_mult)
                placed = fresh_pos[member_order]
            block[placed] = vals
            n_filled += placed.size
            for j, row in zip(placed, vals):
                memo[keys[j]] = row
        else:
            groups = group_columns(unique)
            with _blas_physical_cores():
                for members in groups.values():
                    r = members[0][0]
                    zs = [m[1] for m in members]
                    zps = [m[2] for m in members]
                    vals = six_columns(
                        eps_t, k2, r, zs, zps, rtol=rtol, lam_mult=lam_mult
                    )
                    for key, row in zip(members, vals):
                        memo[key] = row
    elif _use_near_interface_accel() and unique:
        k_p = float(k2)
        k_m = k_medium(complex(eps_t), k_p)
        tri = np.asarray(unique, dtype=float).reshape(-1, 3)
        vals = _nia.near_interface_six_batch(
            k_p,
            k_m,
            np.ascontiguousarray(tri[:, 0]),
            np.ascontiguousarray(tri[:, 1]),
            np.ascontiguousarray(tri[:, 2]),
            float(rtol),
            float(lam_mult),
            _ADAPT_DEPTH,
            _DETOUR,
            _GX,
            _GW,
        )
        for key, row in zip(unique, vals):
            memo[key] = row
    else:
        for key in unique:
            memo[key] = six_point(
                eps_t,
                k2,
                key[0],
                key[1],
                key[2],
                rtol=rtol,
                lam_mult=lam_mult,
            )
    if keys:
        if n_filled != len(keys):
            # A route that does not fill `block` as it goes (the numpy column
            # loop, the point batch, the `six_point` walk), or a memo carrying
            # a None sentinel from a call that raised part-way. Restack from
            # the memo, which is what stood here before momwire#904 — and on
            # the sentinel it raises exactly as it did then rather than
            # scattering an uninitialised row.
            block = np.stack([memo[key] for key in keys])  # (n_unique, 6)
        out = np.ascontiguousarray(block[inverse].T).reshape((N_KEYS,) + rho_b.shape)
    else:
        out = np.empty((N_KEYS,) + rho_b.shape, dtype=np.complex128)
    return dict(zip(KEYS, out))


def group_columns(keys, labels=None):
    """Group unique (rho, z, z') triples into the columns `designed_tables`
    evaluates: exact rho. Returns {rho: [triples]}, first-seen order inside
    a group. The ONE grouping production uses; a replay (probe4) calls this
    too, so it can never mirror a grouping that exists at no commit.

    Why rho alone, measured on the real BLE asked sets (the #899 study,
    clock-free: setups, and node-evaluations sum(n_members * K) with K from
    `_column_rule` itself):

        BLE N = 4, 7628 triples     columns   singletons   sum n*K
          by (rho, z')                 138          68     7.02e6
          by rho                        84          40     7.54e6
          by (rho, s within x2)        412          48     6.59e6

    A column's K is set by s_min (tail extents, kill cap), so merging widens
    the rule for some members: +7.5 % node-evaluations here against 54 fewer
    setups of ~1.5 ms each. Banding by s to avoid the widening is a loss —
    a single (rho, z') column already spans ~16 factor-two bands of s, so
    the band splits far more than it merges. The +26 % that grouping by rho
    first measured (Skylake, E3 block) was NOT the widened rule: it was the
    per-member z' making the exponent's argument a second full (nz x K)
    complex product, which the same study's E2 block isolated at +44 % on
    the unchanged grouping. `six_columns` now evaluates the exponent per
    distinct z' inside a column, so that product is gone.

    With `labels` (one per key) the groups are (label, rho), keyed so; see
    `designed_tables`' `group_labels`.
    """
    columns = {}
    if labels is None:
        for key in keys:
            columns.setdefault(key[0], []).append(key)
        return columns
    for key, lab in zip(keys, np.asarray(labels).tolist()):
        columns.setdefault((lab, key[0]), []).append(key)
    return columns


def _unique_rows(rho_b, z_b, zp_b):
    """The distinct (ρ, z, z′) rows of a broadcast ask as a float (n, 3)
    ARRAY in first-appearance order, plus the flat index of each asked point
    into it. `_unique_triples` is this plus the tuple build.

    A lexsort over the three columns, not `np.unique(axis=0)`. Same rows and
    same inverse — `axis=0` sorts a structured VOID view of the rows, and on
    the real BLE asked sets that machinery is most of the dedup: measured
    48.5 ms against 7.5 ms here over the N = 16 solve's 74,756 asked rows,
    with rows and inverse array-equal on every call (momwire#904).

    The two agree on the awkward values as well, which is why the swap is
    safe: −0.0 and 0.0 fold together in both (and so as dict keys), and NaN
    rows stay distinct in both, because `!=` is true of every NaN pair here
    exactly as the void compare makes it.
    """
    tri = np.ascontiguousarray(
        np.stack([rho_b.ravel(), z_b.ravel(), zp_b.ravel()], axis=1)
    )
    return _unique_tri(tri)


def _unique_tri(tri):
    """`_unique_rows` of rows the caller already holds as an (n, 3) float
    array, WITHOUT the stacked copy: the rows returned are gathered from
    `tri` itself. The crossing fill's chunked main sandwich merges its chunks'
    rows into one such array (`_crossing_fill._chunked_tables`), where the
    stack was a second copy of the largest array alive at razor's peak
    (momwire#1173: 172 MB at hub_deck(16) x16).

    The group boundaries are compared one sorted COLUMN at a time rather than
    on the sorted (n, 3) copy — a new group starts where any column differs
    from its predecessor, which is the same boolean as `np.any(... axis=1)`
    over the rows, so nothing but the transient's size changes (one column
    instead of three).

    The hash kernel answers first when it serves (`_factorize`, momwire#1224):
    the same classes numbered the same way, so the same rows and inverse,
    without the sort (0.24 s of sin's inverted-L x8 crossing fill)."""
    n = tri.shape[0]
    if n == 0:
        return np.empty((0, 3), dtype=float), np.empty(0, dtype=np.intp)
    got = _factorize((tri[:, 0], tri[:, 1], tri[:, 2]))
    if got is not None:
        first, inverse = got
        return tri[first], inverse
    idx = np.lexsort((tri[:, 2], tri[:, 1], tri[:, 0]))
    new_group = np.empty(n, dtype=bool)
    new_group[0] = True
    step = new_group[1:]
    step[:] = False
    for c in range(3):
        col = tri[idx, c]
        step |= col[1:] != col[:-1]
        del col
    gid = np.cumsum(new_group) - 1
    first = idx[new_group]  # one representative per group, sorted order
    del new_group
    rank, first_sorted = _first_appearance(first, n)
    inverse = np.empty(n, dtype=np.intp)
    inverse[idx] = rank[gid]
    return tri[first_sorted], inverse


def _first_appearance(first, n):
    """`(rank, first_sorted)` of DISTINCT indices `first` into a length-`n`
    array: `rank[j]` is how many of them are smaller than `first[j]` -- group
    j's number in first-appearance order -- and `first_sorted` is them
    ascending. The answer of `order = argsort(first)`, `rank[order] = arange`,
    `first[order]`, as a mask and a running count (momwire#1224): the indices
    are distinct and bounded by `n`, so the mask's nonzeros ARE them in order
    and its prefix count below each is its rank; no sort."""
    mask = np.zeros(n, dtype=bool)
    mask[first] = True
    count = np.cumsum(mask, dtype=np.intp)
    count -= 1
    rank = count[first]
    del count
    return rank, np.flatnonzero(mask)


def _unique_triples(rho_b, z_b, zp_b):
    """The distinct (ρ, z, z′) triples of a broadcast ask, as Python-float
    tuples in FIRST-APPEARANCE order, plus the (flat) index of each asked
    point into that list. The memo's key contract (float triple, first seen
    first) is unchanged, and −0.0 and 0.0 fold together here exactly as they
    do as dict keys.

    Kept at this exact signature because it IS the #899 contract gate's
    subject; `designed_tables` calls `_unique_rows` directly so it can group
    and scatter on the array without the tuple round trip."""
    rows, inverse = _unique_rows(rho_b, z_b, zp_b)
    if rows.shape[0] == 0:
        return [], inverse
    return [tuple(r) for r in rows.tolist()], inverse


def _column_blocks(sub, labels=None):
    """`group_columns`' partition of `sub` (an (m, 3) float array), as index
    arithmetic: the distinct ρ in first-appearance order, each group's size,
    and the member order within the concatenation.

    Exactly `group_columns`' ordering — groups in first-seen ρ order, members
    in first-seen order inside a group — so the twin is handed the same
    columns in the same order it was handed before, and the rule each column
    picks is unchanged. Returns (rho_c, sizes, member_order).

    With `labels` (one integer per row) the groups are (label, ρ) in
    first-seen order — ρ's own equivalence classes (np.unique's) refined by
    the label, so a label's columns are the ones a call carrying that label's
    rows alone would get (`designed_tables`' `group_labels`)."""
    rho = np.ascontiguousarray(sub[:, 0])
    uniq, first, inv = np.unique(rho, return_index=True, return_inverse=True)
    inv = np.asarray(inv).ravel()
    if labels is not None:
        _lab, lab_id = np.unique(np.asarray(labels), return_inverse=True)
        pair = np.asarray(lab_id).ravel().astype(np.int64) * uniq.size + inv
        _pairs, first, inv = np.unique(pair, return_index=True, return_inverse=True)
        uniq = rho[first]
        inv = np.asarray(inv).ravel()
    order = np.argsort(first, kind="stable")
    rank = np.empty_like(order)
    rank[order] = np.arange(order.size)
    gid = rank[inv]
    member_order = np.argsort(gid, kind="stable")  # stable: keeps first-seen
    sizes = np.bincount(gid, minlength=order.size).astype(np.intp)
    return uniq[order], sizes, member_order


def radius_tables(
    eps_t,
    k2,
    rho,
    z,
    zp,
    wire_radius,
    rtol=1e-10,
    memo=None,
    group_labels=None,
    keep=None,
):
    """`designed_tables` with the thin-wire offset folded in:
    ρ_eff = hypot(ρ, a) — the same-edge moments' R = √(Δz² + a²)
    convention extended to the cross family (the derivation's radius
    rule: every cross-family evaluation whose pair distance can reach
    the a-scale carries the offset; at R ≫ a it is invisible). `memo`
    keys on the FOLDED ρ_eff (see `designed_tables`), and so does `keep`."""
    rho_eff = radius_fold(rho, wire_radius)
    return designed_tables(
        eps_t,
        k2,
        rho_eff,
        z,
        zp,
        rtol=rtol,
        memo=memo,
        group_labels=group_labels,
        keep=keep,
    )


def radius_fold(rho, wire_radius):
    """`radius_tables`' ρ → ρ_eff = hypot(ρ, a), the one spelling of it: a
    caller that dedups the folded triples itself (the crossing fill's chunked
    main sandwich) must fold them exactly as the memo keys them."""
    return np.hypot(np.asarray(rho, float), float(wire_radius))


# momwire#2289: the constants the sheets and their census read, as shipped.
# The C++ twins (`_crossing_fill._aca_far_cxx`, `_sheet_plan_cxx`) carry
# their own copies, so a run that has moved one of these (a test, a study)
# takes the Python routes, which read them.
def _twin_constants():
    g = globals()
    return {
        k: g[k]
        for k in sorted(g)
        if k.startswith(("_SHEET_", "_CONE", "_CENSUS_", "_DISTINCT_PAIRS_"))
        and isinstance(g[k], (bool, int, float, tuple))
    }


_TWIN_CONSTANTS = _twin_constants()


def _twin_constants_shipped():
    """Every constant `_twin_constants` reads at its shipped value, and no
    cone trace asked for (`_CONE_TRACE`, which only the Python census
    writes)."""
    return _CONE_TRACE is None and _twin_constants() == _TWIN_CONSTANTS
