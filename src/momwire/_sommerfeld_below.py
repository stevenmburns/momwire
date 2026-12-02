"""The below/below Sommerfeld remainder: source and observer both IN the
ground (momwire#553 unit 2, the #524 phase-1 regime-2 arc).

`_sommerfeld` implements the ±=+ family — source and observer both ABOVE a
lossy half-space — as the NEC-2 theory manual writes it. This module is its
±=− twin: both points below the interface, in the lossy medium, where the
total field is

    E_total = E_direct(k_m) + A_m·E_image(k_m) + E_remainder,
    A_m = (k_p² − k_m²)/(k_p² + k_m²),

with k_p the free-space wavenumber (real) and k_m = k_p√ε̃ the in-medium one
(Im k_m ≤ 0, so e^{−jk_m R} decays under e^{+jωt}). The remainder is the
same four-surface family the reflected wave is carried by — I_ρ^V, I_z^V,
I_ρ^H, I_φ^H over (R₁, θ) — and it is combined into a field by the SAME
eqs 143–147 dyad algebra. Three things differ, and all three are measured
rather than assumed (momwire#524 phase 0, `scratch/524-phase0/` in the
antennaknobs tree):

**The kernel pair is the swapped `_d12`.** `_d12(λ, k_p, k_m)` — the ±=+
call with its arguments exchanged — IS the below/below D₁/D₂ pair, to 0.0
relative difference over every SPEC soil × frequency and the whole contour
domain. The two regimes are one generalized kernel in a SHARED medium s and
an OTHER medium o; ±=+ reads (s, o) = (p, m) and ±=− reads (m, p). That much
IS a swap, and the below→above family — genuinely a different integral
family through different contours — is not.

**The decay medium's k is complex.** This is why nothing here threads a mode
through `_six_integrals`. Every landmark of the fig-13/fig-14 contours is
built on a REAL decay-medium wavenumber: `k2 = float(k2)`, `kmax`, `kcap`,
each fig-14 waypoint, the steepest-descent tail directions, the `k1_dead`
test. Under the swap the roles invert and not one of them carries over
unaudited, so the below family gets its own contour — the open-literature
recipe (Mosig & Michalski 2021) the #524 phase-0 prototype verified benign
at every SPEC soil and far past them (seawater class): zero tail failures,
worst self-convergence 4.4e-9. The ±=+ path keeps its bytes.

**One z-derivative changes sign.** h = |z + z′| = |z| + |z′| for two points
below, so z + z′ < 0 and ∂/∂z e^{−γ_m|z+z′|} = +γ_m·e, where the ±=+ case
has −γ₂·e. Exactly one of the six integrands (∂²V/∂ρ∂z, the one carrying a
single z-derivative) flips, and with it I_ρ^V and — through
R_z^H = −cosφ·R_ρ^V, which survives the swap — the z row of the dyad. The
R₁ → 0 limits carry the same flip through the static coefficients, which is
the classic hiding spot for a sign error, so `_limits_r1_zero_shared` is
written once for both regimes and GATED at ±=+ against `_limits_r1_zero`.

Health, not hope
----------------
The prototype's contour is only benign because three specific traps are
guarded, all three pre-measured in phase 0 and all three re-guarded here:
ε̃ → 1 makes the D-pair vanish identically and a purely relative tail test
can never go quiet on ulp noise (short-circuit); a Bessel-zero panel lattice
can hand back a zero-length panel that reads as convergence (the +1e-9
nudge); and one Gauss rule must never leap many e-foldings of e^{−λh} (the
1.5/h panel cap). `Health` counts what actually happened so a caller can
tell a converged answer from a lucky one.

C++ twins (momwire#568 unit 2)
------------------------------
Everything in this module is numpy and stays that way — the numpy spellings
are the REFERENCES, and the gates against their C++ twins are tolerances,
never bytes. What has a twin, behind the single `below_fills_568` capability
flag (`_use_below_accel`):

    _six_integrals_below        below_six_integrals_batch
    iv_surfaces_direct_below    its per-point loop, through the same batch —
                                THIS is where the OpenMP region lives
    remainder_field_proj_below  remainder_field_proj_batch_below

`divide_out_below` and the R₁ → 0 limits stay numpy: closed forms costing
less than the call that would dispatch them. So does everything that is a
CONTRACT rather than arithmetic — the ε̃ = 1 short circuit, the (ρ, h) domain
raise, the `Health` bookkeeping and `SommerfeldGridBelow.eval`'s three
refusals — so each of those messages and counters has exactly one home.

Measured on an i7-8550U: one contour node 7–14× the numpy one, a whole
`iv_surfaces_direct_below` batch ~18× with OpenMP across nodes on top of that,
and the slow below/below ladder 392.9 s → 23.0 s at unchanged memory.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field

import numpy as np

from . import _cancel, _somm_disk_cache, _times
from ._quadrature import leggauss
from ._accel import acc as _acc
from ._sommerfeld import (
    _GRID_CACHE,
    _GRID_CACHE_MAX,
    _MU0,
    _SOMM_TH_SPLIT_DEG,
    _SURF_KEYS,
    _bessel_j0_j1x,
    _d12,
    _evict_fifo,
    _somm_r1_bucket_wl,
    SommerfeldGrid,
    check_read,
    lazy_check,
    lazy_grids,
)

# Head-contour Gauss rule and adaptive depth (the phase-0 prototype's fine
# machine; its coarse twin — the self-convergence estimator — is below).
_GAUSS_N = 24
_ADAPT_DEPTH = 16
_GAUSS_N_COARSE = 16
_ADAPT_DEPTH_COARSE = 12

# Detour-height numerator: H = min(0.35a, _DETOUR/ρ) caps the J₀ growth
# e^{|Im λ|ρ} along the head detour at e^2 = 7.39 everywhere.
_DETOUR = 2.0
_DETOUR_COARSE = 1.2

# Tail panel budget. Phase 0 measured 986 panels worst-case over the whole
# SPEC matrix at 12,000; this is the same order of headroom without letting
# a pathological cell run for minutes.
#
# RAISED 4000 -> 8000 by momwire#935, and this — not the lattice — was the
# whole substance of extending the grazing band. The count grows as
#
#     panels ~ 6.4 / tan(theta)
#
# (R1-independent: the panel lattice is pi/rho and the tail must reach ~C/h),
# so a node costs roughly
#
# and the floor is placed by the SAME rule as before — the last rung that
# converges on every SPEC soil, not the last one that converges on a
# convenient deck. Worst over soils A/B/C x 7/21 MHz x R1/lam_m in
# {0, 0.02, 0.05, 0.2, 1, 2} (`scratch/935-study/probe_cap_ladder_at_8000.py`):
#
#     theta    law ~6.4/tan   worst measured        verdict
#     0.100      3670          3868 / 8000  48.4 %  the OLD floor
#     0.060      6110          6369 / 8000  79.6 %  converges
#     0.050      7330          7610 / 8000  95.1 %  the NEW floor
#     0.040      9170          capped               REFUSED, 30 of 36 points
#     0.023     15940          capped               REFUSED, as before
#
# So 0.05 deg is where the budget lands, and 0.04 is out of reach at 8000 the
# way 0.09 was at 4000. The headroom at the floor is 4.9 %, slightly better
# than the 3.3 % the old floor ran on.
#
# The old budget could not EVALUATE below the old floor at all, which is why
# #935's study had to lift it to measure anything down there — attempting a
# reference at 0.0575 deg refuses by name, quoting this constant.
#
# RAISED 8000 -> 24000 by antennaknobs plan U9 (route 2), by the same rule.
# The floor moved to 0.016667 deg; the worst there over the SPEC matrix plus
# soil A at 3.5 MHz (the cebik LPDA's medium) is 22,239 panels, and the budget
# is that worst x 1.05, rounded up to the next thousand. Measured at a 48,000
# screen budget (`scratch/u9-multi-crossing/s_panels.json`), every row
# converged:
#
#     theta      law ~6.4/tan   worst measured          verdict
#     0.0400        9167          9462                   converges
#     0.0250       14668         14971                   converges
#     0.0200       18335         18614                   converges
#     0.016667     22002         22239 / 24000  92.7 %   the NEW floor
#     0.0125       29335         29446                   past this budget
#
# A larger budget cannot move a node that converges under the old one
# (`_tail_below` stops on convergence), so every node at or above 0.05 deg
# keeps its value.
_MAX_TAIL_PANELS = 24000

# The below/below tail's extrapolation (momwire#1441): Mosig–Michalski
# weighted averages, run as Sidi's W-algorithm on the tail's partial sums at
# the J₀ zero lattice ξ_n = (n − ¼)π/ρ, with the analytic remainder estimate
#
#     S − S_n ≈ ω_n Σ_i c_i ξ_n^{−i},   ω_n = (−1)^n ξ_n^{p} e^{−ξ_n h},
#
# p the large-λ power of each integrand's amplitude (`_WA_POW`: D₂ ~ λ^{−3},
# D₁ ~ λ^{−1}, |J₀|, |J₁| ~ (λρ)^{−½}, J₁/x one power lower). The W-algorithm
# eliminates the c_i exactly, so a grazing node — whose tail used to walk to
# λ ≈ ln(1/rtol)/h, ~6.4/tan θ panels, 7,000 at 0.05° — stops in ~20 panels.
#
# What it changes and what it does not. The quiet test runs first on every
# panel, unchanged, so a node whose tail goes quiet by itself (every steep
# node: the 1.5/h decay cap makes its panels shorter than the lattice) stops
# exactly as before, bit for bit. WA stops a walk only when two successive
# estimates in a row agree to rtol × the same scale the quiet test uses, and
# never before `_WA_MIN_SUMS` lattice sums. The Wynn fallback at the panel
# budget is untouched. Measured against an mpmath reference
# (scratch/wa-tail/): see the PR.
#
# `_TAIL_WA` is the A/B switch (tests flip it; nothing else should). It and
# the constants below are part of every table key (`_tail_rule`), so a table
# filled under one rule is never served under the other.
_TAIL_WA = True
_WA_ORDER = 10
_WA_MIN_SUMS = 4
_WA_AGREE = 2
_WA_POW = (-0.5, -0.5, -0.5, -1.5, -2.5, -0.5)


def _tail_rule():
    """The tail rule as a cache-key component, read at call time."""
    if not _TAIL_WA:
        return ("tail", "wynn")
    return ("tail", "wa-1441", _WA_ORDER, _WA_MIN_SUMS, _WA_AGREE, _WA_POW)


def _wa_pow():
    """The below/below integrands' remainder powers, or None when WA is off."""
    return _WA_POW if _TAIL_WA else None


# Cap on the R₁ a below/below grid will tabulate, in IN-MEDIUM wavelengths
# λ_m = 2π/|k_m|. See `SommerfeldGridBelow` for why this is a product-regime
# number and not the ±=+ family's 15λ.
#
# What the cap MEANS is how far the tabulation is gated accurate; nothing
# physical stops at it. It was 2 λ_m until momwire#838 part 2, because the
# far annulus [2, 4) λ_m read 2.4e-3 on the old Δθ = 2.5° lattice, 12x the
# rest of the domain. Part 2 measured that as the θ axis alone and densified
# it (the `_SOMM_BELOW_R_BREAK_LAMBDA_M` comment below: 3.6e-5 worst against
# the 2e-4 bar), which is what 4 buys.
#
# PAST the cap the fill SERVES the remainder as zero (momwire#1053); it used
# to refuse the deck by name. What licenses the zero is measured against a
# different denominator from the one that motivated the refusal, and both
# stand: against direct + image the remainder GROWS with range (12x, 168x at
# working range, #553 U2), and at 4 λ_m it is still 0.46-3.57x the direct
# term alone. What it is small against is the self-scale field that sets
# every row of Z:
#
#   field  |E_rem(4 λ_m)| / |E_tot(Δ)| ≤ 1.36e-4 over the SPEC and LPDA
#          cases and antennaknobs' served soil presets at the HF band ends
#          (very poor, fresh and salt water at 1.8 MHz; salt water at
#          28 MHz), falling ~1/R on colinear and vertical pairs and faster
#          side by side. ONE exception: nearly lossless fresh water at 28 MHz
#          reads 7.2e-4 broadside (φ = 90°), decaying only as R^-1.14.
#   Z      zeroing every pair past 4 λ_m on a screen 4.76 λ_m across moves Z
#          by 3.1e-5 Ω against the table's own 0.074 Ω ladder step at soil A
#          and 3.5 MHz (2.1e-4 of the step, constant under refinement). On
#          the same deck rescaled to fresh water at 28 MHz it moves Z by
#          1.0e-3 Ω against 0.198 Ω: 5.0e-3 of the step, the thinnest margin
#          measured, and a 16-radial fan there reads 1.6e-3.
#
# A radial fan's pairs past the cap are near-colinear (its radials must be
# more than ~114° apart to reach it), which is why the broadside exception
# does not reach Z in a fan. A deck of parallel buried wires more than 4 λ_m
# apart side by side, at a low-loss soil, is the geometry that would carry it,
# and that geometry is not measured.
#
# A POINT query past the cap still refuses (`SommerfeldGridBelow.eval`,
# `remainder_field_below`): a lone observer has no self term for the
# remainder to be small against. The grazing floor reads the pairs inside the
# cap only (momwire#1187): a pair served as zero reads no surface, so its
# angle cannot reach Z, and the fill queries the grid with the capped pairs
# alone (`remainder_field_proj_below`).
_SOMM_BELOW_R1_CAP_LAMBDA_M = 4.0


def below_r1_cap(k_m):
    """The R₁ (metres) past which the below/below remainder is served as
    zero: `_SOMM_BELOW_R1_CAP_LAMBDA_M` in-medium wavelengths, with the same
    arithmetic `SommerfeldGridBelow` sets `r1_cap` by, so a plan asking this
    and a grid built at the same k_m agree on the number."""
    lam_m = 2.0 * np.pi / abs(k_m)
    return _SOMM_BELOW_R1_CAP_LAMBDA_M * lam_m


# The inner/far break, in λ_m. Everything below it is the lattice the grid
# had before momwire#838 part 2, byte for byte; the far annulus above it is
# new, more finely resolved in θ, and filled LAZILY per θ band.
#
# The 2 λ_m cap above was NOT a radial-resolution limit, which is what the
# follow-up note had been carried as. Measured one axis at a time over
# R₁ ∈ [2, 4) λ_m (`scratch/probe838_r1_cap.py`):
#
#   R₁ axis, θ on a node      dr = 0.05 λ_m already reads 1.6e-5 / 4.9e-6 /
#                             1.3e-5 (A/7, B/7, C/21). NOT the lever.
#   θ axis, steep band        Δθ = 2.5° reads 1.5e-3 / 8.3e-4 / 2.0e-3 —
#                             the 2.4e-3 cliff the old cap comment banked.
#   θ axis, grazing band      Δθ = 1.0° also misses, on C/21 (5.9e-4).
#
# So θ is the whole of it, and the old comment already knew: it names
# Δθ 2.5° → 1.25° as the fix and rejects it on COST, not effectiveness.
# ("θ density is not the lever" is part 1's SUB-1° FLOOR finding, where
# `_MAX_TAIL_PANELS` binds — a different question.)
#
# Far-zone lattice, and what it buys against the 2e-4 bar the inner domain
# is gated at (worst over A/7, B/7, C/21):
#
#   steep  60° / 72 cells = 0.83333°    3.6e-5    5.5x
#   graze  29° / 72 cells = 0.40278°    3.6e-5    5.5x
#   band  0.9° /  4 cells = 0.225°      2.7e-5    7.4x   (unchanged)
#
# Δθ is spelled as a CELL COUNT, not a decimal, because part 1's rule is
# that it must divide its band exactly — and neither 0.833 nor 0.4 does
# (60/0.833 = 72.03, 29/0.4 = 72.5). A count cannot get that wrong.
#
# COST, per deck class (soil A at 7 MHz; construction itself is 0.62 s and
# is unchanged by part 2, because none of this is filled at construction):
#
#   nothing past 2 λ_m, nothing under 1°   +0.00 s   pays NOTHING
#   grazing, inner zones only (part 1)     +0.80 s
#   far zone, steep θ only                 +0.34 s
#   far zone AND grazing (BLE's 135 ft)    +0.86 s
#
# That first row is the point of deferring per θ BAND rather than per zone:
# the far annulus is ~4× the panels of the whole rest of the grid and ~68 %
# of that is its own sub-1° band, so a deck that reaches far but not low
# skips the expensive part entirely.
_SOMM_BELOW_R1_NEAR_CAP_LAMBDA_M = 2.0
_SOMM_BELOW_FAR_STEEP_CELLS = 72
_SOMM_BELOW_FAR_GRAZE_CELLS = 72

# Regions the constructor leaves EMPTY, filled on first use. Both are
# expensive and most decks never reach them: the sub-1 deg band in each R₁
# zone (0, 3, 6) and the whole far annulus (6, 7, 8). Panels go as
# 6.4/tan θ, so the far zone's own band alone is ~68 % of its panels from
# ~5 % of its nodes — which is why the far zone is deferred per θ BAND and
# not as a block. Nothing under 2 λ_m with nothing under 1° pays anything.
# Region indices are (R1 zone) x (theta band), theta FASTEST. momwire#935
# took the band count from three to four, which moved every index that is not
# in zone 0 band 0 — `_regions[4]` meant "near zone, sub-1 deg band" before it
# and "near zone, LOW band" after -- and momwire#1064 took it to five, which
# moved them all again. Names rather than arithmetic at the call
# sites, so that a stale index is a NameError rather than a silently different
# region: that renumbering is invisible to every assertion that only checks a
# `filled` flag, which is most of them.
_N_BANDS = 5
_BAND_FLOOR, _BAND_LO, _BAND_MID, _BAND_GRAZE, _BAND_STEEP = 0, 1, 2, 3, 4
_ZONE_INNER, _ZONE_NEAR, _ZONE_FAR = 0, 1, 2


def region_index(zone, band):
    """(zone, band) -> flat region index. The one place the stride lives."""
    return zone * _N_BANDS + band


# Deferred: all THREE grazing bands in every zone, plus the whole far annulus.
# The bands are deferred SEPARATELY rather than as one set — a low-band
# node costs about twice a mid-band one (`_MAX_TAIL_PANELS`: 7610 panels
# against 3868 at the two floors), so a deck reaching 0.5 deg must not pay
# for 0.05 deg; and a floor-band node up to three times a low-band one
# (22,239 panels at 0.016667 deg), so a deck reaching 0.06 deg must not pay
# for 0.02 deg (momwire#1064).
# `_ensure_for` is what keeps that promise; `test_g935_*` measures it.
_DEFERRED_REGIONS = frozenset(
    [
        region_index(z, b)
        for z in (_ZONE_INNER, _ZONE_NEAR)
        for b in (_BAND_FLOOR, _BAND_LO, _BAND_MID)
    ]
    + [region_index(_ZONE_FAR, b) for b in range(_N_BANDS)]
)

# Rows added past each end of a region's R₁ axis so that every IN-DOMAIN
# query gets a centred 4x4 Lagrange stencil instead of the clamped
# end-interval one. `SommerfeldGrid.eval` clips the stencil origin into
# range, which turns a query in the last cell into the [2, 3] leg of the
# cubic; measured on this family that is worth ~40x at the outer edge
# (1.7e-5 against 4.6e-7 for the same point two cells further in). Two rows
# per end is ~2 % of the node count and removes the edge as a special case.
_SOMM_BELOW_PAD_ROWS = 2

# The measured lattice (momwire#553 U2). Every number here came off a dense
# per-point probe against `iv_surfaces_direct_below`, relative to each probe
# point's own scale — the pooled metric hides near-field cells, because the
# surfaces span ~4 decades once the lateral wave takes over.
#
# theta is the whole story. At dr = 0.05 λ_m the steep band [30°, 90°] reads
# 2.4e-1 / 5.2e-1 / 1.1e-1 (soils A/B/C at 7 MHz) with Δθ = 10°, 2.2e-2 /
# 4.7e-2 / 6.7e-3 with 5°, and 2.7e-3 / 4.2e-3 / 6.4e-4 with 2.5° — where the
# ±=+ family's own bar is ~2e-3. Radial spacing barely moves it: 0.1, 0.05
# and 0.025 λ_m all read 2.2e-1 … 2.5e-1 in that band at Δθ = 10°. Once θ is
# resolved the radial term does start to show — the grazing band at Δθ = 1°
# reads 1.4e-3 at dr = 0.1 λ_m against 4.7e-4 at 0.05 — so 0.05 λ_m it is.
_SOMM_BELOW_DR_LAMBDA_M = 0.05
_SOMM_BELOW_DR_NEAR_LAMBDA_M = 0.01
_SOMM_BELOW_R_BREAK_LAMBDA_M = 0.2
_SOMM_BELOW_DTH_GRAZE_DEG = 1.0
_SOMM_BELOW_DTH_STEEP_DEG = 2.5

# The lattice SPACING, as (dr, dth, band) multipliers on the constants above
# (the buried-table study after momwire#1471). `dr` scales both radial steps,
# `dth` the grazing and steep angle steps (and divides the far annulus's cell
# counts), `band` the 0.1-1 deg band's step; the sub-0.1 deg floor bands keep
# theirs. Every constant above is a PER-POINT calibration against a 2e-4 bar,
# and that bar is what a point reader needs.
#
# The matrix fill is not a point reader: every Z entry integrates the table
# over a segment pair, and Z measures far less sensitive than a point. Over
# a Dan-like 16-radial deck, the `dan_end1` fixtures and Ward's
# above-and-below deck, (2, 8, 1) moved the feed Z by at most 2.5e-5
# relative while per-point error reached ~1e-2 -- against a mesh-doubling
# step of 1e-3 or more and a razor2p/bspline spread of ~1e-2 on the same
# decks -- and cut the table from 5,954 to 754 nodes (Dan-like) and 7,462 to
# 644 (Ward). The band's step is the one axis Z reads: doubling it costs
# 1.4e-4 on 25 mm-deep radials, so it stays.
#
# So there are two spacings, chosen by the CALLER: the matrix fills pass
# `_SOMM_BELOW_SPACING_FILL`; anything that reads the table at a point keeps
# `_SOMM_BELOW_SPACING_POINT` (today's lattice, and the default of both
# `SommerfeldGridBelow` and `get_grid_below`). The spacing is part of every
# cache key that holds one of these grids -- in process, on disk and for the
# sweep anchors -- so the two never serve each other.
_SOMM_BELOW_SPACING_POINT = (1.0, 1.0, 1.0)
_SOMM_BELOW_SPACING_FILL = (2.0, 8.0, 1.0)


def _scaled_dth(base_deg, scale, width_deg):
    """The angle step for a band `width_deg` wide: the calibrated `base_deg`
    itself at scale 1, else the step of the whole number of cells nearest
    `base_deg * scale`, so the band's nodes still end on its edge (the
    divide-exactly rule the far annulus spells as a cell count)."""
    if scale == 1.0:
        return base_deg
    return width_deg / max(1, round(width_deg / (base_deg * scale)))


def _far_cells(cells, scale):
    """The far annulus's cell count at angle-step `scale` (at least 2)."""
    if scale == 1.0:
        return cells
    return max(2, round(cells / scale))


def _spacing(spacing):
    """A spacing as the float triple every key and grid carries; None is the
    point spacing."""
    v = _SOMM_BELOW_SPACING_POINT if spacing is None else spacing
    return tuple(float(x) for x in v)


# The grazing floor, in degrees, below which the grid REFUSES.
#
# θ = 0 is h = 0: the tail loses its e^{−γ_m h} decay entirely and what is
# left is a conditionally convergent integral this contour does not evaluate,
# so there is no honest θ = 0 node to fill. Nor would one help. Measured
# drift of the four surfaces at fixed R₁, against their value at θ = 5°:
#
#   R₁ = 0.2 λ_m   θ 2° → 0.05°   0.07 → 0.17 of scale
#   R₁ = 1.0 λ_m   θ 2° → 0.05°   0.16 → 0.44
#   R₁ = 3.5 λ_m   θ 2° → 0.05°   1.11 → 3.26
#
# — growth roughly linear in log θ, i.e. the lateral wave's logarithm, and
# the cost of chasing it is ~6.4/tan θ tail panels per node (R₁-independent:
# the panel lattice is π/ρ and the tail must reach ~C/h; measured at 0.1°,
# 3542 / 3574 / 3618 panels at R₁/λ_m = 0.2 / 1.0 / 2.0).
#
# An earlier reading of this block said "no uniform lattice resolves that"
# and offered a log-spaced band or an asymptotic lateral-wave branch as the
# follow-up. **That is true of a single GLOBAL Δθ and false of a banded
# one** (momwire#838). This grid is already banded — a grazing band and a
# steep band, split at `_SOMM_TH_SPLIT_DEG` — so the answer was a third
# band, uniform like the other two, over [0.1°, 1°]. momwire#935 then did it
# once more, for the same reason and by the same argument, over [0.05°, 0.1°]
# — see `_SOMM_BELOW_DTH_BAND_LO_DEG`. Read "third band" below as the FIRST of
# the two grazing bands, not as the last one.
#
# Measured (`scratch/probe838_grazing_band.py`): 4-point Lagrange along each
# candidate's own coordinate, scored against `iv_surfaces_direct_below` at a
# COMMON set of 17 off-node queries, worst over soils A/B/C × R₁/λ_m ∈
# {0.2, 1, 2} × the four surfaces. Scoring each lattice at its own cell
# midpoints instead compares different points and flatters the log band.
#
#   nodes   uniform Δθ    worst rel   |   log (geometric)   worst rel
#     4       0.300°       3.1e-07    |                      8.8e-04
#     5       0.225°       9.9e-08    |                      3.6e-04
#     7       0.150°       1.9e-08    |                      1.0e-04
#    10       0.100°       3.9e-09    |                      2.2e-05
#
# Uniform wins by three to four orders at equal node count AND fewer panels
# (log spacing puts its extra nodes at the small-θ end, which is where a
# node is most expensive). At the band's own 4.7e-4 bar the log lattice is
# the one that fails at four nodes.
# Δθ must DIVIDE the band exactly. (1.0 − 0.1)/Δθ non-integral makes the
# last node overshoot `th_band_hi` (0.25 gives nodes 0.1 … 1.1), the two
# bands then share no node, and every old-domain cell at θ = 1° moves —
# measured 1.2e-07 before this was caught. 0.225 = 0.9/4 is the five-node
# rung of the table above.
_SOMM_BELOW_DTH_BAND_DEG = 0.225
_SOMM_BELOW_TH_BAND_HI_DEG = 1.0

# momwire#935: a FOURTH band, [0.05, 0.1] deg, added the same way the third
# was — uniform, separate, meeting its neighbour at a shared node.
#
# Uniform again rather than log, and that is measured rather than assumed. The
# table beside `_SOMM_BELOW_DTH_BAND_DEG` found uniform beating a geometric
# lattice by three to four orders over [0.1, 1]; re-scored over THIS range on
# the same common-query method (`scratch/935-study/`), against the same 4.7e-4
# bar, worst over soils A/B/C x R1/lam_m in {0.2, 1, 2} x the four surfaces:
#
#   nodes   uniform      log
#     4     6.834e-10    8.231e-07
#     8     5.494e-10    2.212e-08
#    16     5.526e-10    1.017e-09
#
# Four nodes give six orders of headroom and sixteen buy nothing, so
# interpolation is not the limiting term anywhere in this band — the tail
# budget is (see `_MAX_TAIL_PANELS`).
#
# Why a fourth BAND and not a wider third one: the new nodes have to CONTAIN
# the old ones, or every old-domain cell between 0.1 and 1 deg moves. A single
# band over [0.05, 1] needs a dtheta dividing both 0.95 and 0.90, which forces
# 0.05 — whose nodes are 0.05, 0.10, 0.15, ... while the shipped band's are
# 0.1, 0.325, 0.55, 0.775, 1.0. They do not nest. The same argument that made
# the third band separate (#838) makes this one separate.
#
# 0.05/3 divides [0.05, 0.1] exactly, which `test_the_low_band_divides_the_
# interval_exactly` asserts — the seam is the whole hazard here as it was there.
#
# antennaknobs plan U9 (route 2) first extended this band DOWN, two cells at
# the same dtheta, to reach a 0.016667 deg floor. Real-grid interpolation over
# those cells, at cell midpoints and thirds, worst over soils A/B/C x 7/21 MHz,
# soil A at 3.5 MHz, R1/lam_m in {0.2, 1, 1.9, 3, 3.9} and the four surfaces,
# read 3.9e-9 against the 4.7e-4 bar (`scratch/u9-multi-crossing/
# s_interp_L2.json`). Halving dtheta read 5.0e-9, and a 0.011 deg floor at
# 0.05/9 read 5.1e-9: that is the comparison's own level, not the lattice's.
#
# momwire#1064 put this band back to [0.05, 0.1] and moved those cells into a
# FIFTH band of their own. The band fills as one region per R1 zone, so every
# deck reaching under 0.1 deg had started paying for the two nodes under
# 0.05 deg (2.3-2.9x its cold solve). See `_SOMM_BELOW_TH_BAND_FLOOR_HI_DEG`.
_SOMM_BELOW_DTH_BAND_LO_DEG = 0.05 / 3.0
_SOMM_BELOW_TH_BAND_LO_HI_DEG = 0.1

# momwire#1064: the FLOOR band, the fifth, routed over [floor, 0.05) deg.
#
# Its lattice is U9's own cells: th0 at the floor, the low band's dtheta, and
# FOUR nodes -- 0.016667, 0.033333, 0.05, 0.066667 deg -- one node PAST its
# 0.05 deg routing edge. That is forced: a 4-point Lagrange stencil needs four
# nodes and [floor, 0.05] holds three. A lattice longer than its band is
# allowed, because nothing reads an edge from a lattice: `_interp` and
# `proj_one_below` route on the edges passed to them and interpolate on each
# region's own th0 and dtheta. Every query routed here lands with j0 = 0, so
# it reads the same four nodes, with the same weights, that U9's single band
# gave it.
#
# The top two nodes are the LOW band's first two, and each is filled once:
# `_fill_region` evaluates the low band first, in the same call as the floor
# band's own two columns when neither is filled, and copies those two columns. So a
# deck under 0.05 deg pays U9's six columns, and a deck in [0.05, 0.1] pays
# 0.55.0's four. The low band OWNS the shared columns, which keeps its values
# the same bits whichever band a deck reaches first; the copy at 0.066667 deg
# is the low band's value at its own spelling of that node, one ulp (in
# degrees) from `th0 + 3*dtheta` here.
_SOMM_BELOW_TH_BAND_FLOOR_HI_DEG = 0.05
_SOMM_BELOW_BAND_FLOOR_NODES = 4
# (floor-band theta index, low-band theta index) for each shared node.
_SOMM_BELOW_BAND_FLOOR_SHARED = ((2, 0), (3, 1))

# The grazing floor, in degrees, below which the grid REFUSES.
#
# θ = 0 is h = 0: the tail loses its e^{−γ_m h} decay entirely and what is
# left is a conditionally convergent integral this contour does not evaluate,
# so there is no honest θ = 0 node to fill.
#
# What sets the floor is NOT convergence — it is `_MAX_TAIL_PANELS`, and the
# cap is reached silently (the contour stops there, bumps
# `Health.nonconvergent`, and returns the truncated value anyway; filed as
# momwire#841).
#
# Worst tail panels over the SPEC soils A/B/C × 7/21 MHz × R₁/λ_m ∈
# {0, 0.02, 0.05, 0.2, 1, 2} — the sweep matters, a single deck understates
# this badly (soil A at 7 MHz alone reads 3542 at 0.1°, i.e. 90 %, where the
# true worst is 96.7 % on soil C at 21 MHz):
#
#   0.15°   2603 / 4000   65.1 %   all converged
#   0.12°   3237 / 4000   80.9 %   all converged
#   0.10°   3868 / 4000   96.7 %   all converged      <- the floor
#   0.09°   4000 / 4000  100.0 %   25 points CAPPED
#
# **0.1° is the last rung that converges on every SPEC soil**, so that is
# where the floor goes and no lower. It serves every geometry momwire#838
# asks for — BLE 1937's 45 ft tip is 0.64° and its 135 ft tip 0.21°.
#
# The margin is thin (3.3 %) and the failure past it is silent, so
# `test_every_band_node_converges_under_the_panel_cap` asserts both the
# convergence and the headroom on every band node. Below the floor, measured
# against the same point with the cap lifted to 40000, the truncation is
# benign for a while and then is not: 3.8e-09 at 0.08°, 2.6e-06 at 0.05°, and
# 9.3e-04 at 0.023° — the NEC-5 Validation Manual screen's angle, explicitly
# NOT served, and the first rung where the cap costs more than this band's own
# interpolation bar.
#
# **That ladder is a property of (θ, cap), not of θ.** It was measured at the
# 4000 budget, and momwire#935 doubled the budget, so it no longer describes
# what happens today — re-measured at 8000
# (`scratch/935-study/probe_truncation_below_new_floor.py`), the same points
# read 0.0 at 0.08° and 0.0 at 0.05° (they now CONVERGE, so there is nothing
# to extrapolate), then 2.6e-09 at 0.04°, 1.8e-06 at 0.025° and 4.2e-06 at
# 0.023°. A bigger budget both moves the floor down and makes the fallback
# past it more accurate, because the extrapolation starts from a better
# partial sum.
#
# So the floor moved 0.1° → 0.05° because the budget bought CONVERGENCE there,
# not because a truncation error was judged tolerable: at the new floor there
# is no truncation at all. What had to move was `_MAX_TAIL_PANELS`, not the
# lattice — see there. 0.023° stays refused, and would want ~16000 panels.
#
# antennaknobs plan U9 (route 2) moved it again, to 0.05 − 2·(0.05/3) =
# 0.016667°, by the same rule: the lowest candidate node that converges on
# every SPEC soil, and on soil A at 3.5 MHz, under the budget (22,239 of 24,000
# panels). It is spelled from the low band's dθ, so that the floor band's
# nodes (momwire#1064) land on the low band's. What asked for it is a deck
# with several crossing nodes:
# their rises' pairs sit at θ = atan(2·h_node/d), which is 0.0239° on the cebik
# LPDA's eight nodes. 0.0125° stays refused.
_SOMM_BELOW_TH_MIN_DEG = 0.05 - 2.0 * _SOMM_BELOW_DTH_BAND_LO_DEG

_GX, _GW = (np.array(a) for a in leggauss(_GAUSS_N))
_GXC, _GWC = (np.array(a) for a in leggauss(_GAUSS_N_COARSE))


# ---------------------------------------------------------------------------
# The C++ twins (momwire#568 unit 2)
# ---------------------------------------------------------------------------
#
# Everything below this line in the module is numpy, unchanged, and stays the
# REFERENCE. `_accelerators` carries a twin of the contour driver (the six
# integrals at a batch of (ρ, h), OpenMP across nodes on U1's shared engine)
# and a twin of the point projection; where a twin exists it is preferred and
# the numpy body is the fallback, following the `_bspline_kernels` pattern.
#
# ITS OWN capability flag, deliberately NOT `contour_engine_568`: a .so built
# at U1 exports the engine's test entry points but none of these symbols, and
# a shared flag would have it claim a contract it cannot serve.
_HAVE_BELOW_FILLS_ACCEL = (
    _acc is not None
    and bool(getattr(_acc, "below_fills_568", False))
    # momwire#1441: the batch takes the weighted-averages tail rule. A binary
    # built before it would fill a table with the OLD tail under the new
    # key, so it is not used at all (the numpy engine serves instead).
    and bool(getattr(_acc, "below_tail_wa_1441", False))
)

# momwire#1290: the AVX2 build runs the replay kernel's blocked stages four
# pairs to a vector, the same floats as its scalar blocked loop
# (tests/test_below_lanes_1290.py). False passes `lanes=False`, the
# reference; tests flip it, nothing else should. The flag's PRESENCE says the
# binding takes `lanes`; its value, whether this build has the lanes.
_HAVE_BELOW_LANES = _acc is not None and hasattr(_acc, "below_lanes_1290")
_BELOW_LANES = True

# momwire#1441 step 3: the six integrals' contour integrand runs four nodes at
# a time, the same floats as its scalar walk (tests/test_somm_lanes_1441.py).
# False passes `lanes=False`, the reference; tests flip it, nothing else should.
_SIX_LANES = True

# The tests' handle on the dispatch — the parity gates have to drive BOTH
# machines inside one process, and a cross-process env var cannot do that.
# `MOMWIRE_BELOW_FORCE_NUMPY` is the same switch for a whole run (a timing
# comparison, a bisect); `monkeypatch.setattr(below, "_FORCE_NUMPY", True)` is
# the same switch for one test. `_use_below_accel` reads both at CALL time, so
# neither is baked in at import.
_FORCE_NUMPY = bool(os.environ.get("MOMWIRE_BELOW_FORCE_NUMPY"))


def _use_below_accel():
    """True when the below/below fills should ride the C++ contour engine."""
    return _HAVE_BELOW_FILLS_ACCEL and not _FORCE_NUMPY


def _wa_accel_kw():
    """The tail rule for `below_six_integrals_batch`. An empty array is the
    plain walk; a build without the keyword predates #1441 and is refused
    rather than silently serving the old rule (`_HAVE_BELOW_TAIL_WA`)."""
    pw = _wa_pow()
    return {
        "wa_pow": np.zeros(0) if pw is None else np.asarray(pw, dtype=float),
        "wa_order": _WA_ORDER,
        "wa_min_sums": _WA_MIN_SUMS,
        "wa_agree": _WA_AGREE,
    }


def _six_below_accel(k_p, k_m, rho, h, rtol, selfconv):
    """`below_six_integrals_batch` with this module's machines filled in.

    Both rules, both depths and both detours are arguments rather than
    constants on the C++ side, so the fine machine and the coarse
    self-convergence twin are the same call — exactly as `_run_contour` takes
    them here. The rtol pair is computed HERE, not there: `min(rtol, 1e-11)`
    and its ×100 coarse partner are `_six_integrals_below`'s own spelling and
    belong next to it.
    """
    rtol_fine = min(rtol, 1e-11)
    return _acc.below_six_integrals_batch(
        float(k_p),
        complex(k_m),
        np.ascontiguousarray(rho, dtype=float),
        np.ascontiguousarray(h, dtype=float),
        rtol_fine,
        _ADAPT_DEPTH,
        _DETOUR,
        _GX,
        _GW,
        bool(selfconv),
        rtol_fine * 100.0,
        _ADAPT_DEPTH_COARSE,
        _DETOUR_COARSE,
        _GXC,
        _GWC,
        _MAX_TAIL_PANELS,
        cancel_flag=_cancel.ptr(),
        **_wa_accel_kw(),
        **(
            {}
            if _SIX_LANES or not hasattr(_acc, "below_six_lanes_1441")
            else {"lanes": False}
        ),
    )


# ---------------------------------------------------------------------------
# Quadrature health
# ---------------------------------------------------------------------------


@dataclass
class Health:
    """What the contour actually did, tallied across calls.

    A below/below answer is only as good as its tail: `nonconvergent` > 0
    means a panel budget ran out rather than the integrand going quiet, and
    `worst_selfconv` is the fine-vs-coarse relative spread wherever a caller
    asked for one. Phase 0's whole gate suite reported 0 / 0 / 4.4e-9 on
    these contours; anything else is news.
    """

    evaluations: int = 0
    nonconvergent: int = 0
    accelerated: int = 0
    max_tail_panels: int = 0
    max_head_panels: int = 0
    worst_selfconv: float = 0.0
    worst_selfconv_at: tuple | None = None
    zero_kernel: int = 0
    _rows: list = field(default_factory=list, repr=False)

    def note(self, where, panels, head_panels, converged, accelerated):
        self.evaluations += 1
        if not converged:
            self.nonconvergent += 1
        if accelerated:
            self.accelerated += 1
        self.max_tail_panels = max(self.max_tail_panels, panels)
        self.max_head_panels = max(self.max_head_panels, head_panels)

    def note_selfconv(self, where, rel):
        if rel > self.worst_selfconv:
            self.worst_selfconv = rel
            self.worst_selfconv_at = where

    def as_dict(self):
        return {
            "evaluations": self.evaluations,
            "nonconvergent": self.nonconvergent,
            "accelerated": self.accelerated,
            "max_tail_panels": self.max_tail_panels,
            "max_head_panels": self.max_head_panels,
            "worst_selfconv": self.worst_selfconv,
            "worst_selfconv_at": self.worst_selfconv_at,
            "zero_kernel": self.zero_kernel,
        }


# ---------------------------------------------------------------------------
# Medium
# ---------------------------------------------------------------------------


def k_medium(eps_t, k2):
    """k_m = k₂√ε̃ on the Im ≤ 0 branch — the derivation of `_six_integrals`
    :356-359 verbatim, so the two regimes cannot drift apart on which root
    of ε̃ they mean."""
    k2 = float(k2)
    km = k2 * np.sqrt(complex(eps_t))
    if km.imag > 0:
        km = np.conj(km)
    return complex(km)


def lambda_medium(eps_t, k2):
    """λ_m = 2π/|k_m|, the in-medium wavelength `k_medium` propagates at.

    Equivalently λ_m = λ₀/|n|, with the refractive-index magnitude
    |n| = |√ε̃| = [ε_r² + 3.23e8·(σ/f_MHz)²]^(1/4) — ε̃ = ε_r − jσ/(ωε₀),
    f_MHz = f/1e6, the constant folding in ω = 2π·f_MHz·1e6 and ε₀. This
    docstring is the ONE place that spelling lives; `k_medium` derives |n|
    on its Im ≤ 0 branch and this is just its reciprocal-wavelength
    reading, so nothing here re-derives ε̃ or re-picks a branch.

    Why it matters, verbatim from #553 U1's G-U1-7 (`_bspline_kernels.py`):
    GL quadrature cost is set by |k|·h, not by the medium as such — but a
    deck meshed against λ₀ instead of λ_m runs its buried segments at
    |k_m|h = |n|·|k₀|h, |n|× the panel phase the mesher meant to deliver.
    That is a MESHING defect, not a quadrature one — `k_medium`/`_bspline_
    kernels` never widen n_qp for it, and `segments_per_quarter_wavelength`
    below is where the honesty about it lives instead.
    """
    return 2.0 * np.pi / abs(k_medium(eps_t, k2))


def segments_per_quarter_wavelength(seg_lengths, eps_t, k2):
    """How many segments of each given length would tile a quarter
    in-medium wavelength — `auto_mesh`'s own "N per quarter-wave" density
    (antennaknobs `builder.py`), read against λ_m instead of λ₀.

    Advisory, and ONLY advisory: this never raises. NEC-5 itself serves
    under-meshed buried decks — the seam rule forbids refusing what the
    host serves — so under-meshing is not this module's call to block; a
    caller (U5's serve path, the app's `auto_mesh`, a test) reads the
    number back and decides what to do with it, and the arc's envelope
    discipline (tolerances vs ladder limits) is where coarse-mesh honesty
    actually lives. `seg_lengths` is an array-like of segment lengths in
    metres; the return is the same shape, dimensionless, and NaN/inf on a
    zero-length input rather than a raise.

    A wire meshed at N segments per quarter FREE-SPACE wavelength
    (h = λ₀/(4N)) reads here as N/|n| segments per quarter λ_m — under-
    resolved by exactly the refractive index the free-space mesher never
    knew about. At ε̃ → 1, |n| = 1 and this is the free-space reading
    exactly (`_sommerfeld_below`'s ε̃ → 1 short circuit, `test_gu2_6_eps_
    one_is_exactly_zero`, applies here too: no soil, no correction).
    """
    seg_lengths = np.asarray(seg_lengths, dtype=float)
    lam_m = lambda_medium(eps_t, k2)
    with np.errstate(divide="ignore", invalid="ignore"):
        return 0.25 * lam_m / seg_lengths


def _c1_moment(omega, mu):
    """C₁ = −jωμ/4π for a unit current moment Iℓ = 1.

    `_sommerfeld._c1` is this divided by k₂² — the eq-123 spelling, which
    folds the ±=+ family's k₂² into the normalization. The below family's
    prefactors carry k_p²/k_m² rather than a bare k₂², so it is clearer to
    name the moment constant itself and write the ratio out.
    """
    return -1j * float(omega) * float(mu) / (4.0 * np.pi)


# ---------------------------------------------------------------------------
# The integrand stack
# ---------------------------------------------------------------------------


def _integrand_six_below(lam, rho, h, k_p, k_m):
    """The six λ-integrands of the below/below remainder, stacked (6, n) in
    `_integrand_six`'s own order so the two families' surface assemblies
    read the same:

      0: ∂²V/∂ρ²      [D₂ e^{−γ_m h} λ³ (J₁/x − J₀)]
      1: ∂²V/∂z²      [D₂ γ_m² e^{−γ_m h} J₀ λ]
      2: ∂²V/∂ρ∂z     [−D₂ γ_m e^{−γ_m h} J₁ λ²]      ← the ±=− sign
      3: (1/ρ)∂V/∂ρ   [−D₂ e^{−γ_m h} (J₁/x) λ³]
      4: V            [D₂ e^{−γ_m h} J₀ λ]
      5: U            [D₁ e^{−γ_m h} J₀ λ]

    (D₁, D₂, γ_m) = `_d12(λ, k_p, k_m)` — the SWAPPED call. `_d12(λ, k1, k2)`
    builds its kernels around γ₂ = γ(k2) as the decay γ and k1 as the other
    medium, so passing (k_p, k_m) puts the ground in the decay slot: exactly
    the below/below pair, measured at 0.0 relative difference against the
    phase-0 prototype's independent generalized form.

    Index 2 is the whole of the ±=− sign story. h = |z + z′| and z + z′ < 0
    below, so ∂/∂z e^{−γ_m|z+z′|} = +γ_m·e where the ±=+ case gets −γ₂·e;
    with ∂J₀/∂ρ = −λJ₁ the product lands at −D₂γ_m J₁λ², the negative of
    `_integrand_six`'s index 2. The Bessel form only — there is no Hankel
    twin here, because there is no fig-14 contour here.
    """
    lam = np.asarray(lam, dtype=np.complex128)
    d1, d2, g_m = _d12(lam, k_p, k_m)
    e = np.exp(-g_m * h)
    x = lam * rho
    b0, b1x = _bessel_j0_j1x(x)
    l2 = lam * lam
    l3 = l2 * lam
    common = d2 * e
    return np.stack(
        [
            common * (b1x - b0) * l3,
            common * g_m * g_m * b0 * lam,
            -common * g_m * (b1x * x) * l2,
            -common * b1x * l3,
            common * b0 * lam,
            d1 * e * b0 * lam,
        ]
    )


# ---------------------------------------------------------------------------
# The contour: first-quadrant half-sine head + Bessel-zero tail
# ---------------------------------------------------------------------------


def _gauss_segment(f, z0, z1, gx, gw):
    mid = 0.5 * (z0 + z1)
    half = 0.5 * (z1 - z0)
    return f(mid + half * gx) @ (gw * half)


def _adaptive_segment(f, z0, z1, rtol, depth, gx, gw, whole=None, ref=0.0):
    """Recursive bisection Gauss on z0→z1, vector-valued.

    `ref` floors the relative test: on a high-loss ground the remainder can
    sit decades below a neighbouring section's magnitude, and a purely
    local relative target then chases noise. Passing the head's own scale
    in as `ref` ties the target to the answer's scale instead.
    """
    if whole is None:
        whole = _gauss_segment(f, z0, z1, gx, gw)
    mid = 0.5 * (z0 + z1)
    left = _gauss_segment(f, z0, mid, gx, gw)
    right = _gauss_segment(f, mid, z1, gx, gw)
    better = left + right
    err = float(np.max(np.abs(better - whole)))
    scale = max(float(np.max(np.abs(better))), ref)
    if depth <= 0 or err <= rtol * max(scale, 1e-300):
        return better
    return _adaptive_segment(
        f, z0, mid, rtol, depth - 1, gx, gw, left, ref
    ) + _adaptive_segment(f, mid, z1, rtol, depth - 1, gx, gw, right, ref)


def _wynn_epsilon(seq):
    """Wynn's epsilon over a sequence of complex vectors; the best even
    column, elementwise. Only reachable when the tail has NOT gone quiet
    inside its panel budget — phase 0 never needed it on a SPEC geometry
    (every one has |z| + |z′| ≥ 0.12 m, so e^{−λh} decays honestly), and it
    is kept for the h → 0 limit, where it is the difference between an
    answer and a truncation.
    """
    s = np.asarray(seq)
    n = s.shape[0]
    if n < 5:
        return s[-1]
    prev = np.zeros_like(s)
    cur = s.copy()
    best = s[-1].copy()
    with np.errstate(divide="ignore", invalid="ignore"):
        for k in range(1, n):
            d = cur[1:] - cur[:-1]
            d = np.where(np.abs(d) < 1e-300, 1e-300, d)
            nxt = prev[:-1] + 1.0 / d
            prev, cur = cur[:-1], nxt
            if k % 2 == 0 and cur.shape[0] >= 1:
                cand = cur[-1]
                if np.all(np.isfinite(cand)):
                    best = cand
            if cur.shape[0] <= 1:
                break
    return best


def _head(f, a, rho, marks, rtol, depth, detour, gx, gw):
    """∫ over [0, a] deformed into the FIRST quadrant.

    λ(t) = t + jH·sin(πt/a) with a = 1.1·max(k_p, |k_m|), past BOTH branch
    points. e^{+jωt} puts both cuts running downward from +k_p / +k_m, so
    an upward detour crosses neither and encloses no Zenneck pole — there
    is no pole extraction anywhere in this module, and phase 0 measured why
    it is not needed (neither Sommerfeld denominator comes within 1.05 /
    0.063 of zero anywhere on the path, at any SPEC soil).

    H shrinks as ρ grows because J₀(λρ) grows like e^{|Im λ|ρ} off the real
    axis; the cap holds that growth at e². Sub-interval ends are seeded at
    sevenths of [0, a] and around each branch point's real part, so the
    adaptive bisection starts with the fast structure already bracketed.
    """
    H = min(0.35 * a, detour / max(rho, 1e-12))
    H = max(H, 1e-6 * a)

    def ft(t):
        t = np.asarray(t, dtype=float)
        lam = t + 1j * H * np.sin(np.pi * t / a)
        dl = 1.0 + 1j * H * (np.pi / a) * np.cos(np.pi * t / a)
        return f(lam) * dl

    edges = {0.0, a}
    for i in range(1, 7):
        edges.add(a * i / 7.0)
    for mk in marks:
        for w in (0.0, -0.15, 0.15, -0.4, 0.4):
            v = mk * (1.0 + w)
            if 0.0 < v < a:
                edges.add(v)
    e = sorted(edges)
    total = None
    for i in range(len(e) - 1):
        part = _adaptive_segment(ft, e[i], e[i + 1], rtol, depth, gx, gw)
        total = part if total is None else total + part
    return total, len(e) - 1


def _wa_estimate(xs, sums, odd, wa_pow, h):
    """Sidi's W-algorithm over the lattice sums `sums` (k, NC) at ξ = `xs`,
    remainder estimate ω_n = (−1)^n ξ_n^p e^{−ξ_n h} per component; None when
    the window spans too many e-folds for ω to be represented.

    ω is normalised to the window's first point — a constant factor in ω
    cancels from M/N — so e^{−ξh} cannot underflow on a far lattice point.
    The divided differences run in t = 1/ξ, the variable the c_i are a
    series in.
    """
    xi = np.asarray(xs, dtype=float)
    span = (xi[-1] - xi[0]) * h
    if span > 600.0:
        return None
    sign = np.where(np.asarray(odd), -1.0, 1.0)
    om = (
        sign[:, None]
        * (xi / xi[0])[:, None] ** np.asarray(wa_pow, dtype=float)[None, :]
        * np.exp(-(xi - xi[0]) * h)[:, None]
    )
    t = 1.0 / xi
    m = np.asarray(sums) / om
    nn = 1.0 / om
    k = len(xi)
    for j in range(1, k):
        dt = (t[j:] - t[: k - j])[:, None]
        m = (m[1:] - m[:-1]) / dt
        nn = (nn[1:] - nn[:-1]) / dt
    est = m[0] / nn[0]
    if not np.all(np.isfinite(est)):
        return None
    return est


def _tail_below(
    f, a, rho, h, ref, rtol, gx, gw, max_panels=_MAX_TAIL_PANELS, wa_pow=None
):
    """∫ from a to ∞ along the real axis, panelled at the J₀(λρ) zeros.

    Three guards, each one a measured phase-0 trap:

    * **Zero-length panels.** `floor((z − off)/lat) + 1` can round a z that
      sits exactly on the lattice back onto itself, and two consecutive
      zero-length panels contribute exactly 0.0 — which the quiet counter
      reads as convergence. The measured symptom was a tail truncating at
      λ ≈ 1.4 where the answer needed λ ≈ 40, reported as CONVERGED. The
      `+1e-9` inside the floor is the fix.
    * **e-folding cap.** A single Gauss rule spanning 14 e-foldings of
      e^{−λh} was wrong by 8e-4; panels are capped at 1.5/h as well as at
      the zero spacing.
    * **Noise-vs-noise.** `contrib_max == 0.0` is tested explicitly, and
      the relative test is floored by `ref` (the head's scale), so a
      remainder sitting decades below the divided-out factor still
      terminates on an absolute bar rather than chasing its own ulps.

    `wa_pow` (momwire#1441) turns on the weighted-averages stop: one
    remainder power per component (`_WA_POW`), None for the plain walk —
    which is what the transmitted family, sharing this function, gets.
    """
    dl_decay = (1.5 / h) if h > 0 else np.inf
    if not np.isfinite(dl_decay):
        dl_decay = max(1.0, 10.0 * a)
    lat = (np.pi / rho) if rho > 0 else np.inf
    off = (-0.25 * np.pi / rho) if rho > 0 else 0.0

    def next_zero(zz):
        if not np.isfinite(lat):
            return np.inf
        n = math.floor((zz - off) / lat + 1e-9) + 1
        return off + n * lat

    z = a
    sums = []
    acc = None
    parts = 0
    quiet = 0
    converged = False
    ref_scale = float(np.max(np.abs(ref))) if ref is not None else 0.0
    use_wa = wa_pow is not None and np.isfinite(lat)
    wa_x, wa_s, wa_odd = [], [], []
    wa_prev = None
    agree = 0
    while parts < max_panels:
        zl = next_zero(z)
        znext = min(zl, z + dl_decay)
        contrib = _adaptive_segment(f, z, znext, rtol, 6, gx, gw, ref=ref_scale)
        acc = contrib if acc is None else acc + contrib
        sums.append(acc.copy())
        z = znext
        parts += 1
        cmax = float(np.max(np.abs(contrib)))
        smax = max(float(np.max(np.abs(acc))), ref_scale, 1e-300)
        if cmax == 0.0 or cmax < rtol * smax:
            quiet += 1
            if quiet >= 2:
                converged = True
                break
        else:
            quiet = 0
        if use_wa and znext == zl:
            # A lattice-aligned sum: the walk landed on J₀'s n-th zero.
            wa_x.append(z)
            wa_s.append(acc.copy())
            wa_odd.append(round((z - off) / lat) % 2 == 1)
            if len(wa_x) > _WA_ORDER + 1:
                del wa_x[0], wa_s[0], wa_odd[0]
            est = None
            if len(wa_x) >= 3:
                est = _wa_estimate(wa_x, wa_s, wa_odd, wa_pow, h)
            if est is not None and wa_prev is not None and len(wa_x) >= _WA_MIN_SUMS:
                if float(np.max(np.abs(est - wa_prev))) < rtol * smax:
                    agree += 1
                    if agree >= _WA_AGREE:
                        acc = est
                        converged = True
                        break
                else:
                    agree = 0
            elif est is None:
                agree = 0
            wa_prev = est
    accel = False
    if not converged and len(sums) >= 8:
        acc = _wynn_epsilon(np.array(sums[-min(len(sums), 41) :]))
        accel = True
    return acc, parts, converged, accel


def _run_contour(
    f,
    k_p,
    k_m,
    rho,
    h,
    rtol,
    depth,
    detour,
    gx,
    gw,
    max_panels=_MAX_TAIL_PANELS,
    wa_pow=None,
):
    """Head + tail for ONE contour. `h` is the TAIL'S DECAY LENGTH, not a
    coordinate: the below/below integrand decays as e^{−γ_m h} with
    h = |z| + |z′|, and `_sommerfeld_transmitted` reuses this machinery with
    h = |z′| + z because e^{−γ_m|z′|−γ_p z} → e^{−λ(|z′|+z)} at large λ just
    as surely. `max_panels` is the transmitted family's other handle: its
    grazing rows need a bigger budget than any below/below geometry does,
    and the default keeps this family's numbers bit-for-bit unchanged.
    `wa_pow` is `_tail_below`'s; the below/below callers pass `_wa_pow()`.
    """
    a = 1.1 * max(abs(k_p), abs(k_m))
    marks = (k_p, abs(k_m.real))
    head, hp = _head(f, a, rho, marks, rtol, depth, detour, gx, gw)
    tail, tp, conv, accel = _tail_below(
        f, a, rho, h, head, rtol, gx, gw, max_panels=max_panels, wa_pow=wa_pow
    )
    return head + tail, hp, tp, conv, accel


def _refuse_if_capped(conv, panels, rho, h, where=None):
    """Refuse, by name, a contour that exhausted `_MAX_TAIL_PANELS`.

    momwire#841. `_tail_below` stops at the panel budget, and when it does it
    falls back to Wynn's epsilon and returns an EXTRAPOLATED value rather
    than a raw truncation — which is why the degradation is graceful
    (measured against the same point with the cap lifted to 40000: 3.8e-09 at
    theta = 0.08 deg, 2.6e-06 at 0.05, 9.3e-04 at 0.023). Graceful is exactly
    what made it dangerous: there is no theta at which the answer visibly
    breaks, and `Health.nonconvergent` was the only signal, read by nobody.

    Raised HERE and not in `_tail_below`, for two reasons. The C++ and numpy
    dispatches both come back through this point carrying `conv`, so one copy
    of the prose serves both — the same bargain `SommerfeldGridBelow.eval`
    makes for the domain refusals. And `_sommerfeld_transmitted` reuses
    `_tail_below`/`_run_contour` with a larger budget and DEPENDS on the Wynn
    fallback for its grazing rows; raising down there would break a family
    this issue is not about.

    Nothing the below family serves reaches here: the grazing floor is
    `_SOMM_BELOW_TH_MIN_DEG`, and at that floor the worst node over the SPEC
    soils uses 22,239 of 24,000 panels (antennaknobs plan U9; 3868 of 4000 at
    momwire#838's floor). This fires for a query
    BELOW the floor, or for a soil whose panel demand is worse than any
    measured — which is the case that used to return a confident number.

    Under the weighted-averages tail (momwire#1441, `_TAIL_WA`) a below/below
    node converges in tens of panels at any angle, down to h = 0, so this is
    a safety net under the WA stop rather than a limit anything reaches; the
    floor and the cap stay, unchanged, because they are what the plain walk
    (and the grid bands built around it) were measured against.
    """
    if conv:
        return
    r1 = math.hypot(rho, h)
    th_deg = math.degrees(math.atan2(h, rho))
    raise ValueError(
        f"the below/below contour exhausted its tail budget at theta = "
        f"{th_deg:.4g} deg, R1 = {r1:.6g} (rho = {rho:.6g}, h = {h:.6g}): "
        f"{panels} panels, the whole of _MAX_TAIL_PANELS = {_MAX_TAIL_PANELS}. "
        f"The panel count grows as ~6.4/tan(theta), so this is a grazing "
        f"limit: the tabulated floor is {_SOMM_BELOW_TH_MIN_DEG} deg, where "
        f"the worst SPEC soil uses ~93 % of the budget. Past the cap the "
        f"contour falls back to a Wynn extrapolation whose error grows with "
        f"the distance under the floor (momwire#935 measured ~3e-9 to ~2e-6 "
        f"an octave under its own floor), so there "
        f"is no honest value to return — raise the pair's depth sum relative "
        f"to its horizontal separation, or refuse the geometry"
        + (f" [at {where!r}]" if where is not None else "")
    )


def _six_integrals_below(
    eps_t, k2, rho, h, rtol=1e-11, health=None, selfconv=False, where=None
):
    """The six below/below λ-integrals at one (ρ, h); returns (6,) complex.

    `h = |z| + |z′|` (both points below), ρ the horizontal separation.
    `selfconv` re-runs the whole contour on a coarser machine (Gauss-16,
    rtol ×100, a shallower detour) and records the componentwise relative
    spread in `health` — the estimate phase 0 reports as an upper bound
    roughly five decades above the realized error, never as the error.
    """
    eps_t = complex(eps_t)
    rho = float(rho)
    h = float(h)
    if rho < 0 or h < 0 or (rho == 0.0 and h == 0.0):
        raise ValueError(f"need rho, h >= 0 and R1 > 0, got {(rho, h)!r}")
    if eps_t == 1.0:
        # ε̃ = 1: k_m = k_p, D₁ = D₂ = 0 identically. The two subtracted
        # static terms are grouped differently and leave ulp noise, on
        # which a relative tail test is noise-vs-noise and never goes
        # quiet — phase 0 measured 1164 s instead of 0.4 s for the same
        # (correct) answer. Short-circuit, exactly as `_six_integrals`
        # does at its own :351.
        if health is not None:
            health.zero_kernel += 1
        return np.zeros(6, dtype=np.complex128)

    k_p = float(k2)
    k_m = k_medium(eps_t, k_p)

    if _use_below_accel():
        vals, tp, hp, conv, accel, sconv = _six_below_accel(
            k_p, k_m, np.array([rho]), np.array([h]), rtol, selfconv
        )
        if health is not None:
            health.note(where, int(tp[0]), int(hp[0]), bool(conv[0]), bool(accel[0]))
            if selfconv:
                health.note_selfconv(
                    where if where is not None else (rho, h), float(sconv[0])
                )
        _refuse_if_capped(bool(conv[0]), int(tp[0]), rho, h, where)
        return vals[0]

    def f(lam):
        return _integrand_six_below(lam, rho, h, k_p, k_m)

    fine, hp, tp, conv, accel = _run_contour(
        f,
        k_p,
        k_m,
        rho,
        h,
        min(rtol, 1e-11),
        _ADAPT_DEPTH,
        _DETOUR,
        _GX,
        _GW,
        wa_pow=_wa_pow(),
    )
    if health is not None:
        health.note(where, tp, hp, conv, accel)
    _refuse_if_capped(bool(conv), int(tp), rho, h, where)
    if selfconv:
        coarse, _, _, _, _ = _run_contour(
            f,
            k_p,
            k_m,
            rho,
            h,
            min(rtol, 1e-11) * 100.0,
            _ADAPT_DEPTH_COARSE,
            _DETOUR_COARSE,
            _GXC,
            _GWC,
            wa_pow=_wa_pow(),
        )
        scale = np.maximum(np.abs(fine), 1e-300)
        rel = float(np.max(np.abs(fine - coarse) / scale))
        if health is not None:
            health.note_selfconv(where if where is not None else (rho, h), rel)
    return fine


def _six_integrals_below_many(
    eps_t, k2, rho, h, rtol=1e-11, health=None, selfconv=False, where=None
):
    """`_six_integrals_below` over parallel (ρ, h) arrays; returns (n, 6).

    The grid fill's hot loop, and the only place in this module where the
    parallelism is worth taking: one node's contour is completely independent
    of every other, and a fill is thousands of them. With the accelerator it
    is one C++ call — OpenMP across nodes, the GIL released, U1's engine
    (allocation-free, no mutable static) on each thread. Without it, it is
    EXACTLY the per-point Python loop it replaces, calling the same
    `_six_integrals_below`, in the same order.

    Everything that is not quadrature stays on this side: the ε̃ = 1 short
    circuit (exact zeros, one `zero_kernel` bump per node, as the per-point
    spelling gives), the (ρ, h) domain raise with its own words, and the
    `Health` bookkeeping, which is applied in node order so `worst_selfconv_at`
    lands on the same node either way.
    """
    eps_t = complex(eps_t)
    rho = np.ascontiguousarray(rho, dtype=float).ravel()
    h = np.ascontiguousarray(h, dtype=float).ravel()
    n = rho.size
    if where is None:
        where = [None] * n

    if not _use_below_accel():
        out = np.empty((n, 6), dtype=np.complex128)
        for i in range(n):
            _cancel.poll()  # the C++ batch polls per node; so does this loop
            out[i] = _six_integrals_below(
                eps_t,
                k2,
                rho[i],
                h[i],
                rtol,
                health=health,
                selfconv=selfconv,
                where=where[i],
            )
        return out

    for i in range(n):
        r, hh = float(rho[i]), float(h[i])
        if r < 0 or hh < 0 or (r == 0.0 and hh == 0.0):
            raise ValueError(f"need rho, h >= 0 and R1 > 0, got {(r, hh)!r}")
    if eps_t == 1.0:
        if health is not None:
            health.zero_kernel += n
        return np.zeros((n, 6), dtype=np.complex128)

    k_p = float(k2)
    k_m = k_medium(eps_t, k_p)
    vals, tp, hp, conv, accel, sconv = _six_below_accel(
        k_p, k_m, rho, h, rtol, selfconv
    )
    if health is not None:
        for i in range(n):
            health.note(where[i], int(tp[i]), int(hp[i]), bool(conv[i]), bool(accel[i]))
            if selfconv:
                w = where[i] if where[i] is not None else (float(rho[i]), float(h[i]))
                health.note_selfconv(w, float(sconv[i]))
    for i in range(n):
        _refuse_if_capped(
            bool(conv[i]),
            int(tp[i]),
            float(rho[i]),
            float(h[i]),
            None if where is None else where[i],
        )
    return vals


# ---------------------------------------------------------------------------
# The R₁ → 0 limits
# ---------------------------------------------------------------------------


def _limits_r1_zero_shared(k_s, k_o, sign_rz, theta, omega, mu):
    """The analytic R₁ → 0 surface limits for EITHER regime, written once.

    Both families' limits come from the same place: the λ → ∞ static tails
    of the kernels, γ_s → λ − k_s²/2λ, which give

        D₁ → c₂/λ,        c₂ = (k_o² − k_s²)/(k_o² + k_s²)
        D₂ → c₃/λ³,       c₃ = k_s²(k_o² − k_s²)/(k_o² + k_s²)²

    and three elementary Hankel integrals (∫e^{−λh}J₀ dλ = 1/R₁,
    ∫e^{−λh}J₁ dλ = (1 − h/R₁)/ρ, ∫e^{−λh}J₁/λ dλ = (R₁ − h)/ρ). `sign_rz`
    is the ∂/∂z sign of the regime — +1 above (h = z + z′ > 0), −1 below
    (h = |z + z′|, z + z′ < 0) — and it multiplies exactly the one surface
    that carries a single z-derivative.

    Reading (s, o) = (k₂, k₁) with `sign_rz = +1` reproduces
    `_sommerfeld._limits_r1_zero` — eqs 169–172 — and that is a GATE, not a
    remark: the below regime's groupings differ from the shipped ones only
    by which medium is which, which is precisely where a sign error would
    hide unnoticed.
    """
    theta = np.asarray(theta, dtype=float)
    ks2 = k_s * k_s
    ko2 = k_o * k_o
    cm = _c1_moment(omega, mu)
    c2 = (ko2 - ks2) / (ko2 + ks2)
    c3 = ks2 * (ko2 - ks2) / (ko2 + ks2) ** 2
    ratio = ko2 / ks2  # the (5a)/(5b) prefactor k_o²/k_s²
    s = np.sin(theta)
    co = np.cos(theta)
    # (1 − sinθ)/cosθ and (1 − sinθ)/cos²θ, θ → π/2 limits 0 and 1/2.
    near = np.abs(co) < 1e-8
    co_safe = np.where(near, 1.0, co)
    q1 = np.where(near, 0.0, (1.0 - s) / co_safe)
    q2 = np.where(near, 0.5, (1.0 - s) / (co_safe * co_safe))
    return {
        "IrhoV": sign_rz * cm * ratio * c3 * q1,
        "IzV": np.full_like(q1, cm * ratio * c3, dtype=np.complex128),
        "IrhoH": cm * (c2 - c3 + c3 * q2),
        "IphiH": -cm * (c2 - c3 * q2),
    }


def _limits_r1_zero_below(eps_t, k2, theta, omega, mu):
    """The below/below R₁ → 0 limits: `_limits_r1_zero_shared` at
    (s, o) = (k_m, k_p) with the ±=− z-derivative sign."""
    k_p = float(k2)
    k_m = k_medium(eps_t, k_p)
    return _limits_r1_zero_shared(k_m, k_p, -1.0, theta, omega, mu)


# ---------------------------------------------------------------------------
# The four surfaces
# ---------------------------------------------------------------------------


def divide_out_below(k_p, k_m, rho, hh):
    """g = e^{−j(k_p ρ + k_m h)}/R₁ — the factor the below surfaces are the
    amplitude of, so `surface × g` is the field. R₁ = √(ρ² + h²).

    MEASURED choice (momwire#553 U2), and NOT the obvious one. Three
    candidates were scored by per-point relative interpolation error
    against direct evaluation on the shipped lattice, across the SPEC
    soils:

    * `g_m = e^{−jk_m R₁}/R₁` — what the direct and image terms carry;
    * `g_p = e^{−jk_p R₁}/R₁` — the ±=+ family's free-space factor;
    * this one, the two-leg blend.

    g_m and g_p are indistinguishable (they differ by under 5 % on the
    median and not at all on the worst): a factor that depends on R₁ alone
    is smooth along the lattice's radial axis either way, so neither buys
    anything. The blend is a different animal because it depends on θ, and
    θ is where this family's interpolation error actually lives. Measured
    worst, grazing band [1°, 30°] at dr = 0.05 λ_m:

        Δθ = 5°   g_m 2.09e-1 (soil A) / 2.83e-1 (B)
                  blend 1.06e-2 / 2.68e-3          — 20x / 105x
        Δθ = 1°   g_m 4.74e-4 / 6.08e-4
                  blend 3.37e-5 / 4.44e-5          — 14x / 14x

    and steep band [30°, 90°], 3x to 3.5x at every Δθ tried.

    The physics is why: below the interface the near remainder is the
    image wave, travelling R₁ in the medium at k_m, while the far
    remainder is the LATERAL wave, which travels the horizontal leg ρ in
    the AIR at the real k_p and only the vertical legs h in the lossy
    medium. Neither pure factor can be right at both ends. This one
    degenerates to g_m at θ = 90° (ρ = 0) and to g_p at θ = 0, and it
    tracks the true carrier in between — which is exactly the θ-dependence
    the lattice was otherwise being asked to interpolate.

    Both consumers must pair with THIS factor. `remainder_field_proj_below`
    and `remainder_field_below` take k_p and k_m for that reason, and
    handing either the wrong g is a silent decade rather than an error —
    hence the gate that drives both spellings off one grid.
    """
    rho = np.asarray(rho, dtype=float)
    hh = np.asarray(hh, dtype=float)
    r1 = np.sqrt(rho * rho + hh * hh)
    return np.exp(-1j * (k_p * rho + k_m * hh)) / r1


def iv_surfaces_direct_below(
    eps_t,
    k2,
    R1,
    theta,
    rtol=1e-9,
    omega=None,
    mu=_MU0,
    health=None,
    selfconv=False,
):
    """Direct (no-grid) evaluation of the four below/below surfaces at
    (R₁, θ). Returns a dict of complex arrays shaped like R₁.

    `k2` is the FREE-SPACE wavenumber (real), as everywhere in this tree;
    k_m is derived inside. R₁ = √(ρ² + h²) with h = |z| + |z′| and
    θ = atan2(h, ρ) ∈ [0, π/2]; ω defaults to k₂·c.

    The surfaces are the (5a)–(5d) components of the remainder divided by
    `divide_out_below`, i.e. the below twin of `iv_surfaces_direct`'s
    `phase = R₁e^{jk₂R₁}` normalization. Writing P = 1/g = R₁·e^{j(k_pρ +
    k_m h)} for that reciprocal:

        I_ρ^V = C₁·(k_p²/k_m²)·P·∂²V/∂ρ∂z
        I_z^V = C₁·(k_p²/k_m²)·P·(∂²V/∂z² + k_m²V)
        I_ρ^H = C₁·P·(∂²V/∂ρ² + U)
        I_φ^H = −C₁·P·((1/ρ)∂V/∂ρ + U)

    with C₁ = −jωμ/4π. The prefactor pattern is the SAME generalized one
    the ±=+ assembly uses (a k_o²/k_s² on the V-source rows, none on the H
    rows); only (s, o) exchange. Verified against the phase-0 prototype's
    independent generalized evaluator, which in turn reproduces momwire's
    own four surfaces at ±=+ to 1.4e-10.

    O(ms) per point. This is the grid's fill function and the tests'
    oracle hook, never a per-pair call.
    """
    k_p = float(k2)
    if omega is None:
        from ._sommerfeld import _C_LIGHT

        omega = k_p * _C_LIGHT
    eps_t = complex(eps_t)
    k_m = k_medium(eps_t, k_p)

    R1 = np.asarray(R1, dtype=float)
    theta = np.asarray(theta, dtype=float)
    R1b, thb = np.broadcast_arrays(R1, theta)
    out_shape = R1b.shape
    R1f = R1b.ravel()
    thf = thb.ravel()

    out = {kk: np.zeros(R1f.shape, dtype=np.complex128) for kk in _SURF_KEYS}

    zero = R1f == 0.0
    if np.any(zero):
        lim = _limits_r1_zero_below(eps_t, k_p, thf[zero], omega, mu)
        for kk in _SURF_KEYS:
            out[kk][zero] = lim[kk]

    nz = np.nonzero(~zero)[0]
    if nz.size:
        SWEEP_STATS["direct_nodes"] += int(nz.size)
        r1 = R1f[nz]
        rho = np.maximum(r1 * np.cos(thf[nz]), 0.0)
        h = np.maximum(r1 * np.sin(thf[nz]), 0.0)
        # The R₁ > 0 rows, and ONLY those: the R₁ = 0 row above is the
        # analytic `_limits_r1_zero_below` closed form, which is cheaper than
        # the call that would dispatch it.
        thnz = thf[nz]
        six = _six_integrals_below_many(
            eps_t,
            k_p,
            rho,
            h,
            rtol,
            health=health,
            selfconv=selfconv,
            where=[(float(r1[i]), float(thnz[i])) for i in range(nz.size)],
        )
        v_rr, v_zz, v_rz, v_r1, v, u = six.T
        cm = _c1_moment(omega, mu)
        km2 = k_m * k_m
        kp2 = k_p * k_p
        ratio = kp2 / km2
        phase = 1.0 / divide_out_below(k_p, k_m, rho, h)
        out["IrhoV"][nz] = cm * phase * ratio * v_rz
        out["IzV"][nz] = cm * phase * ratio * (v_zz + km2 * v)
        out["IrhoH"][nz] = cm * phase * (v_rr + u)
        out["IphiH"][nz] = -cm * phase * (v_r1 + u)

    return {kk: out[kk].reshape(out_shape) for kk in _SURF_KEYS}


# ---------------------------------------------------------------------------
# The grid
# ---------------------------------------------------------------------------


def _seed_rows(seed, ridx, r_start, dr, n_r, th0_deg, dth_deg, n_th):
    """The rows of region `ridx` a seed grid already holds on THIS lattice, as
    a (surface, row, theta) array, or None when it holds none: no seed, the
    region unfilled there, or a lattice that is not this one's first rows
    (the far annulus of a seed smaller than 2 lam_m starts somewhere else)."""
    if seed is None:
        return None
    reg = seed._regions[ridx]
    if not reg["filled"] or reg["n_th"] != n_th:
        return None
    same = (
        abs(reg["r0"] - r_start) <= 1e-9 * dr
        and abs(reg["dr"] - dr) <= 1e-12 * dr
        and abs(reg["th0"] - math.radians(th0_deg)) <= 1e-15
        and abs(reg["dth"] - math.radians(dth_deg)) <= 1e-15
    )
    if not same:
        return None
    return reg["vals"][:, : min(reg["n_r"], n_r), :]


class SommerfeldGridBelow(SommerfeldGrid):
    """The below/below tabulation: `SommerfeldGrid`'s lattice, re-keyed.

    Three decisions separate this from its ±=+ parent, and each one is a
    MEASUREMENT with a number behind it (momwire#553 U2):

    **The length unit is λ_m = 2π/|k_m|, not λ_p = 2π/k₂.** Below the
    interface every wave in the problem propagates in the ground: the
    direct and image terms oscillate at k_m and the remainder's saddle
    sits there too. Keying the lattice to λ_p under-resolves the surfaces
    by exactly |k_m|/k₂ — a factor of 8.9 on the SPEC's worst soil — and
    the measured interpolation error says so. λ_p enters only through the
    lateral wave, whose beat length 2π/|k_m − k₂| is capped against as in
    the parent (and measured NOT to bind once the lattice is λ_m-keyed).

    **`r1_max` is capped at a few λ_m and past it this grid REFUSES.** The
    parent's 15λ cap rests on the remainder being a negligible ~1/R₁ tail
    past ~3–4λ, so freezing the surface amplitude at the cap is an accurate
    stand-in (`SommerfeldGrid.eval` clamps r1 silently, matching the C++
    `proj_one`). Below the interface that argument is simply FALSE:
    phase 0 measured |E_remainder|/|E_direct| RISING with range, to 2.3× at
    ρ = 10 m in soil A. A frozen amplitude there would be a fabrication, so
    `eval` raises by name instead of clamping. The cap is sized for the
    product regime this unit serves — buried radials and ground screens,
    a few λ_m across.

    **No boundary-layer keying and no `_r0_fill`.** The parent's finest
    scale is 1/|k₁| = 1/|k_m|, a layer far thinner than λ_p (2e-3 λ on sea
    water) that the R₁ = 0 node would otherwise poison. Below, the shared
    medium IS the ground, so that same 1/|k_m| is λ_m/2π ≈ 0.16 λ_m — the
    first cell resolves it ~16 times over. There is nothing to key down to
    and nothing to poison; measured continuity across the first cells says
    the same.

    No normalized-master reuse either: `scaled_to` refuses. The parent's
    frequency-axis reuse rests on S = ω·μ·G(ε̃; R₁/λ, θ) with a
    λ-proportional lattice, and neither the scaling law nor the lattice
    proportionality was re-measured for the below family in this unit.
    """

    regime = "below"
    # False in `SommerfeldGridBelowBlended` (momwire#1471), whose constructor
    # builds this lattice and fills every region from its anchors instead.
    _eager = True

    def __init__(
        self,
        eps_t,
        k2,
        r1_max,
        rtol=1e-9,
        omega=None,
        mu=_MU0,
        health=None,
        seed=None,
        spacing=None,
        lazy=False,
    ):
        if lazy and seed is not None:
            raise ValueError("a lazy below grid takes no seed")
        self.eps_t = complex(eps_t)
        self.spacing = _spacing(spacing)
        s_dr, s_th, s_band = self.spacing
        self.k2 = float(k2)
        from ._sommerfeld import _C_LIGHT

        self.omega = self.k2 * _C_LIGHT if omega is None else float(omega)
        self.mu = float(mu)
        self.k_m = k_medium(self.eps_t, self.k2)
        lam_m = 2.0 * np.pi / abs(self.k_m)
        self.lam_m = lam_m
        cap = _SOMM_BELOW_R1_CAP_LAMBDA_M * lam_m
        self.r1_max = min(max(float(r1_max), 0.35 * lam_m), cap)
        self.r1_cap = cap

        # The lateral-wave beat, capped against exactly as the parent does.
        beat = 2.0 * np.pi / max(abs(self.k_m - self.k2), 1e-30)

        self.r_break = _SOMM_BELOW_R_BREAK_LAMBDA_M * lam_m
        # Three R₁ zones since momwire#838 part 2: inner, near, and the far
        # annulus [r_near, r1_max]. `r_near` is the old cap, so everything
        # under it is the lattice this grid always had.
        self.r_near = min(_SOMM_BELOW_R1_NEAR_CAP_LAMBDA_M * lam_m, self.r1_max)
        self.th_min = math.radians(_SOMM_BELOW_TH_MIN_DEG)
        split = _SOMM_TH_SPLIT_DEG
        dr_in = _SOMM_BELOW_DR_NEAR_LAMBDA_M * s_dr * lam_m
        dr_out = min(_SOMM_BELOW_DR_LAMBDA_M * s_dr * lam_m, beat / 6.0)
        self.beat_binds = beat / 6.0 < _SOMM_BELOW_DR_LAMBDA_M * s_dr * lam_m
        th0 = _SOMM_BELOW_TH_MIN_DEG
        band_hi = _SOMM_BELOW_TH_BAND_HI_DEG
        band_lo_hi = _SOMM_BELOW_TH_BAND_LO_HI_DEG
        dthb = _scaled_dth(_SOMM_BELOW_DTH_BAND_DEG, s_band, band_hi - band_lo_hi)
        band_floor_hi = _SOMM_BELOW_TH_BAND_FLOOR_HI_DEG
        dthb_lo = _SOMM_BELOW_DTH_BAND_LO_DEG
        # The floor band's lattice runs one node past its routing edge (see
        # `_SOMM_BELOW_TH_BAND_FLOOR_HI_DEG`), so it is spelled by node count.
        floor_top = th0 + dthb_lo * (_SOMM_BELOW_BAND_FLOOR_NODES - 1)
        dthg = _scaled_dth(_SOMM_BELOW_DTH_GRAZE_DEG, s_th, split - band_hi)
        dths = _scaled_dth(_SOMM_BELOW_DTH_STEEP_DEG, s_th, 90.0 - split)
        self.th_band_hi = math.radians(band_hi)
        self.th_band_lo_hi = math.radians(band_lo_hi)
        self.th_band_floor_hi = math.radians(band_floor_hi)
        self._th_split = math.radians(split)
        # FIVE θ bands per R₁ zone since momwire#1064 (four since #935, three
        # since #838, two before it). The paragraph below is #838's argument for why a new
        # band is a new REGION rather than a finer Δθ over an existing one;
        # #935 re-ran it unchanged one band lower. The sub-1°
        # band is a SEPARATE region rather than a finer `dthg` over the whole
        # grazing band, and that is forced rather than chosen: refining the
        # existing band's Δθ moves its node set (0.1 + k·0.25 never lands on
        # 2°), so every interpolated cell in the old domain would move. A
        # separate region leaves the old two byte for byte and meets them at
        # a shared node — the same seam the grid already has at `split`.
        #
        # Far-annulus Δθ, from cell counts so it divides its band exactly.
        dthg_far = (split - band_hi) / _far_cells(_SOMM_BELOW_FAR_GRAZE_CELLS, s_th)
        dths_far = (90.0 - split) / _far_cells(_SOMM_BELOW_FAR_STEEP_CELLS, s_th)
        # Region order is (R₁ zone) × (θ band), θ fastest — `region_index`
        # owns the stride: 0-4 inner, 5-9 near, 10-14 far. `_interp` here and
        # `proj_one_below` in `_accel_mw568.cpp` are two copies of this one
        # layout, which is why the C++ side takes BOTH band edges explicitly
        # rather than inferring a band count from `len(reg_vals)`. #935 added
        # the second edge as its own argument for that reason: a kernel that
        # guessed "four bands, so the edges must be ..." would be a third
        # copy of the layout, and the one that drifts.
        layout = [
            (0.0, self.r_break, dr_in, th0, floor_top, dthb_lo),
            (0.0, self.r_break, dr_in, band_floor_hi, band_lo_hi, dthb_lo),
            (0.0, self.r_break, dr_in, band_lo_hi, band_hi, dthb),
            (0.0, self.r_break, dr_in, band_hi, split, dthg),
            (0.0, self.r_break, dr_in, split, 90.0, dths),
            (self.r_break, self.r_near, dr_out, th0, floor_top, dthb_lo),
            (self.r_break, self.r_near, dr_out, band_floor_hi, band_lo_hi, dthb_lo),
            (self.r_break, self.r_near, dr_out, band_lo_hi, band_hi, dthb),
            (self.r_break, self.r_near, dr_out, band_hi, split, dthg),
            (self.r_break, self.r_near, dr_out, split, 90.0, dths),
            (self.r_near, self.r1_max, dr_out, th0, floor_top, dthb_lo),
            (self.r_near, self.r1_max, dr_out, band_floor_hi, band_lo_hi, dthb_lo),
            (self.r_near, self.r1_max, dr_out, band_lo_hi, band_hi, dthb),
            (self.r_near, self.r1_max, dr_out, band_hi, split, dthg_far),
            (self.r_near, self.r1_max, dr_out, split, 90.0, dths_far),
        ]

        # The band regions (0 and 3) are filled LAZILY. They are ~320 nodes at
        # ~48 ms each — 4.2x the whole rest of the grid — and a deck with
        # nothing under 1 deg never reads them. Filling them eagerly made an
        # existing below-grid test go 0.50 s -> 16.2 s in the xdist lane,
        # where OpenMP is pinned to one thread per worker. Cost now falls
        # only on the decks momwire#838 is for.
        self._band_idx = tuple(
            region_index(z, _BAND_MID) for z in (_ZONE_INNER, _ZONE_NEAR, _ZONE_FAR)
        )
        self._band_lo_idx = tuple(
            region_index(z, _BAND_LO) for z in (_ZONE_INNER, _ZONE_NEAR, _ZONE_FAR)
        )
        self._band_floor_idx = tuple(
            region_index(z, _BAND_FLOOR) for z in (_ZONE_INNER, _ZONE_NEAR, _ZONE_FAR)
        )
        self._regions = []
        pad = _SOMM_BELOW_PAD_ROWS
        for ridx, (r0, r1, dr, th0, th1, dth) in enumerate(layout):
            # Pad the R₁ axis past both ends (see `_SOMM_BELOW_PAD_ROWS`): a
            # query anywhere in [r0, r1] then has two lattice rows on each
            # side and gets the CENTRED leg of the cubic. The low end only
            # pads where there is room — R₁ < 0 is not a geometry.
            pad_lo = pad if r0 > 0.0 else 0
            # A coarse radial step can put a low pad row at or under R1 = 0,
            # which is not a geometry (the study's dr = 3x refused at
            # construction). Drop pad rows until the first is strictly
            # positive; a query in [r0, r1] still has a row below it.
            while pad_lo > 0 and r0 - pad_lo * dr <= 1e-9 * dr:
                pad_lo -= 1
            r_start = r0 - pad_lo * dr
            n_r = max(int(np.ceil((r1 - r0) / dr)) + 1 + pad_lo + pad, 4)
            n_th = int(round((th1 - th0) / dth)) + 1
            r_nodes = r_start + dr * np.arange(n_r)
            th_nodes = np.radians(th0 + dth * np.arange(n_th))
            # momwire#1471: a `seed` is a smaller grid at the same eps_t and
            # frequency. Its nodes coincide with this grid's, so the rows it
            # has are taken and only the rows past them are evaluated -- in
            # every region it has filled, deferred ones included.
            kept = _seed_rows(seed, ridx, r_start, dr, n_r, th0, dth, n_th)
            if lazy:
                # momwire#1512: in the table where the eager fill would fill it
                # now (`active`), no node filled (`have`); `filled` keeps its
                # meaning -- every node in -- for every reader that is not the
                # census path, which completes a region before reading it.
                self._regions.append(
                    {
                        "r0": r_start,
                        "dr": dr,
                        "n_r": n_r,
                        "th0": np.radians(th0),
                        "dth": np.radians(dth),
                        "n_th": n_th,
                        "vals": np.full(
                            (len(_SURF_KEYS), n_r, n_th), np.nan, dtype=np.complex128
                        ),
                        "filled": False,
                        "active": self._eager and ridx not in _DEFERRED_REGIONS,
                        "have": np.zeros((n_r, n_th), dtype=bool),
                        "r_nodes": r_nodes,
                        "th_nodes": th_nodes,
                    }
                )
                continue
            if kept is not None:
                _cancel.poll()
                surf = {
                    key: np.empty((n_r, n_th), dtype=np.complex128)
                    for key in _SURF_KEYS
                }
                n_kept = kept.shape[1]
                for s_i, key in enumerate(_SURF_KEYS):
                    surf[key][:n_kept] = kept[s_i]
                if n_kept < n_r:
                    rr, tt = np.meshgrid(r_nodes[n_kept:], th_nodes, indexing="ij")
                    more = iv_surfaces_direct_below(
                        self.eps_t,
                        self.k2,
                        rr,
                        tt,
                        rtol=rtol,
                        omega=self.omega,
                        mu=self.mu,
                        health=health,
                    )
                    for key in _SURF_KEYS:
                        surf[key][n_kept:] = more[key]
            elif ridx in _DEFERRED_REGIONS or not self._eager:
                surf = None  # deferred; see `_fill_region`
            else:
                _cancel.poll()
                rr, tt = np.meshgrid(r_nodes, th_nodes, indexing="ij")
                surf = iv_surfaces_direct_below(
                    self.eps_t,
                    self.k2,
                    rr,
                    tt,
                    rtol=rtol,
                    omega=self.omega,
                    mu=self.mu,
                    health=health,
                )
            self._regions.append(
                {
                    "r0": r_start,
                    "dr": dr,
                    "n_r": n_r,
                    "th0": np.radians(th0),
                    "dth": np.radians(dth),
                    "n_th": n_th,
                    # An unfilled band region carries a NaN table, not an
                    # absent one: the C++ kernel takes every region up front
                    # and would otherwise reject the shape. NaN rather than
                    # zeros on purpose — the conservative theta bound in
                    # `remainder_field_proj_below` means a query can never
                    # route here unfilled, and if that reasoning is ever
                    # wrong the answer must be visibly wrong rather than
                    # plausibly zero.
                    "vals": (
                        np.full(
                            (len(_SURF_KEYS), n_r, n_th), np.nan, dtype=np.complex128
                        )
                        if surf is None
                        else np.stack([surf[key] for key in _SURF_KEYS])
                    ),
                    "filled": surf is not None,
                    "r_nodes": r_nodes,
                    "th_nodes": th_nodes,
                }
            )
        self._rtol = rtol
        self._health = health

    def eval(self, R1, theta):
        """Interpolate the four below surfaces; REFUSES past `r1_max`.

        The parent clamps an over-range R₁ to `r1_max` because out there
        its remainder is a negligible tail. This family's remainder is no
        tail against the direct term — it grows relative to direct + image
        with range — so at a POINT a clamp would return a confident wrong
        number. The Z fill is a different question, answered in
        `remainder_field_proj_below`: pairs past the CAP are served as zero
        there, where the remainder is small against the self-scale terms that
        set Z (see `_SOMM_BELOW_R1_CAP_LAMBDA_M`). Nothing reaches this
        refusal from that path unless a grid was sized short of the cap, which
        is a bug to name, not a range to serve. θ is range-checked for the
        same reason as the point clamp: the parent's silent clip to [0, π/2]
        would absorb a wrong-side geometry into a plausible-looking answer
        instead of naming it.
        """
        R1 = np.asarray(R1, dtype=float)
        theta = np.asarray(theta, dtype=float)
        self._refuse_out_of_domain(R1, theta)
        return self._interp(
            np.minimum(R1, self.r1_max), np.clip(theta, self.th_min, 0.5 * np.pi)
        )

    def _refuse_out_of_domain(self, R1, theta):
        """`eval`'s domain refusals ALONE, reading no table and filling
        nothing (momwire#1173 Beverage cost map).

        `eval` interpolates too, and `_interp` materializes every deferred
        region its points reach. A caller that must raise exactly `eval`'s
        refusals for a query but may not fill that query's regions (the
        projection's all-pair extremes, whose past-cap pairs are served as
        zero) asks this instead. `eval` calls it first, so the two cannot
        disagree about which geometries are refused.
        """
        R1 = np.asarray(R1, dtype=float)
        theta = np.asarray(theta, dtype=float)
        if R1.size and float(np.min(R1)) < 0.0:
            raise ValueError("query R1 must be non-negative")
        if R1.size and float(np.max(R1)) > self.r1_max * (1.0 + 1e-9):
            raise ValueError(
                f"below/below grid tabulated to r1_max = {self.r1_max:.6g} "
                f"({self.r1_max / self.lam_m:.3g} in-medium wavelengths) but "
                f"was queried at R1 = {float(np.max(R1)):.6g}: past the "
                "tabulation the below/below remainder is NOT a negligible "
                "tail (it grows relative to the direct term with range), so "
                "there is no honest clamp — size the grid for the geometry "
                "or refuse the geometry"
            )
        if theta.size and float(np.max(theta)) > 0.5 * np.pi + 1e-12:
            raise ValueError(
                "below/below grid theta must lie in [th_min, pi/2]; a theta "
                "past pi/2 means the geometry is not two points below the "
                "interface"
            )
        if theta.size and float(np.min(theta)) < self.th_min * (1.0 - 1e-9):
            raise ValueError(
                "below/below grid tabulated from theta = "
                f"{math.degrees(self.th_min):.4g} deg but was queried at "
                f"{math.degrees(float(np.min(theta))):.4g} deg: below the "
                "grazing floor the surfaces carry the lateral wave's "
                "logarithmic structure (measured drift 1.1 to 3.3 of scale "
                "between 2 and 0.05 deg at R1 = 3.5 in-medium wavelengths), "
                "and theta = 0 has no node at all -- h = 0 leaves the tail "
                "without its exponential decay. Raise the pair's depth sum "
                "relative to its horizontal separation, or refuse the "
                "geometry"
            )

    def _fill_region(self, idx):
        """Materialize one deferred region, once. Idempotent.

        The values are exactly what an eager fill would have produced: the
        node sets were fixed in the constructor and only the evaluation
        moved. What is deferred and why is `_DEFERRED_REGIONS`.
        """
        reg = self._regions[idx]
        if reg["filled"]:
            return
        if "have" in reg:
            # A lazy grid (momwire#1512): the region's nodes not yet in --
            # and, for the floor band, its low band's, which the eager fill
            # fills with it -- the same values node by node.
            self._activate(idx)
            regs = [idx]
            if idx in self._band_floor_idx:
                regs.insert(0, region_index(idx // _N_BANDS, _BAND_LO))
            need = [None] * len(self._regions)
            for r in regs:
                need[r] = np.ones(
                    (self._regions[r]["n_r"], self._regions[r]["n_th"]), bool
                )
            self.fill_nodes(need)
            for r in regs:
                self._regions[r]["filled"] = True
            _somm_disk_cache.note_mutated(self)
            return
        _cancel.poll()
        th_nodes = reg["th_nodes"]
        shared, own, lo, joint = (), None, None, False
        if idx in self._band_floor_idx:
            # momwire#1064: the floor band's top nodes ARE the low band's first
            # ones. The low band owns them, so each node is evaluated once and
            # the low band's values are the same bits whichever band a deck
            # reaches first.
            lo_idx = region_index(idx // _N_BANDS, _BAND_LO)
            lo = self._regions[lo_idx]
            if not np.array_equal(lo["r_nodes"], reg["r_nodes"]):
                raise AssertionError("the floor and low bands must share an R1 axis")
            shared = _SOMM_BELOW_BAND_FLOOR_SHARED
            for f, j in shared:
                if abs(reg["th_nodes"][f] - lo["th_nodes"][j]) > 1e-15:
                    raise AssertionError(
                        f"floor-band node {f} is not low-band node {j}: "
                        f"{reg['th_nodes'][f]!r} vs {lo['th_nodes'][j]!r}"
                    )
            taken = {f for f, _ in shared}
            own = [j for j in range(reg["n_th"]) if j not in taken]
            th_nodes = reg["th_nodes"][own]
            # With the low band not filled yet, both bands' columns go in ONE
            # evaluation call (momwire#1064 G5, D6). As two calls, the floor
            # band's columns -- the most expensive nodes in the grid -- ran as
            # a batch of their own, and a deck reaching under 0.05 deg paid
            # about 9 % more wall time for the same nodes. A node's value does
            # not depend on its batch (batch and one-at-a-time evaluation agree
            # bit for bit), so the low band's values are unchanged by this.
            joint = not lo["filled"]
            if joint:
                th_nodes = np.concatenate([th_nodes, lo["th_nodes"]])
        rr, tt = np.meshgrid(reg["r_nodes"], th_nodes, indexing="ij")
        surf = iv_surfaces_direct_below(
            self.eps_t,
            self.k2,
            rr,
            tt,
            rtol=self._rtol,
            omega=self.omega,
            mu=self.mu,
            health=self._health,
        )
        vals = np.stack([surf[key] for key in _SURF_KEYS])
        if shared:
            n_own = len(own)
            if joint:
                lo["vals"] = np.ascontiguousarray(vals[:, :, n_own:])
                lo["filled"] = True
            full = np.empty(
                (len(_SURF_KEYS), reg["n_r"], reg["n_th"]), dtype=np.complex128
            )
            full[:, :, own] = vals[:, :, :n_own]
            for f, j in shared:
                full[:, :, f] = lo["vals"][:, :, j]
            vals = full
        reg["vals"] = vals
        reg["filled"] = True
        _somm_disk_cache.note_mutated(self)

    def _ensure_band(self):
        """The MID band — [0.1 deg, 1 deg] — in every R₁ zone.

        Kept as a named entry point because the momwire#838 part 1 gates mean
        exactly this set. It deliberately does NOT fill the low band that
        momwire#935 added below it: `_ensure_band_lo` is separate so that the
        expensive band stays unpaid for until a query asks for it.
        """
        for idx in self._band_idx:
            self._fill_region(idx)

    def _ensure_band_lo(self):
        """The LOW band — [0.05, 0.1 deg] — in every R₁ zone (#935)."""
        for idx in self._band_lo_idx:
            self._fill_region(idx)

    def _ensure_band_floor(self):
        """The FLOOR band — [floor, 0.05 deg] — in every R₁ zone (#1064). It
        fills the low band too: the two share their nodes at 0.05 and
        0.066667 deg, and the low band owns them (`_fill_region`)."""
        for idx in self._band_floor_idx:
            self._fill_region(idx)

    @property
    def _band_filled(self):
        return all(self._regions[i]["filled"] for i in self._band_idx)

    @property
    def _band_lo_filled(self):
        return all(self._regions[i]["filled"] for i in self._band_lo_idx)

    @property
    def _band_floor_filled(self):
        return all(self._regions[i]["filled"] for i in self._band_floor_idx)

    @_times.staged("ground")
    def _ensure_for(self, mx_r1, mn_th, mx_th, lazy=False):
        """Fill every region a batch bounded by these extremes could touch.

        The C++ kernel takes all fifteen tables up front and reports only the
        query set's extremes, so this is deliberately CONSERVATIVE: R₁ zones
        from the innermost up to the one holding `mx_r1`, crossed with every
        θ band the interval [mn_th, mx_th] meets. A deck that stays inside
        2 λ_m never materializes the far annulus; one with nothing under 1°
        never materializes any grazing band; and — momwire#935 — one that
        reaches under 1° but not under 0.1° materializes the mid band only.
        That last exclusion is the point of splitting them: a low-band node
        is about twice the tail cost of a mid-band one. momwire#1064 split
        the low band again at 0.05°, for the same reason one band lower.
        """
        zones = [_ZONE_INNER]
        if mx_r1 > self.r_break:
            zones.append(_ZONE_NEAR)
        if mx_r1 > self.r_near:
            zones.append(_ZONE_FAR)
        bands = []
        if mn_th < self.th_band_floor_hi:
            bands.append(_BAND_FLOOR)
        if mx_th >= self.th_band_floor_hi and mn_th < self.th_band_lo_hi:
            bands.append(_BAND_LO)
        if mx_th >= self.th_band_lo_hi and mn_th < self.th_band_hi:
            bands.append(_BAND_MID)
        if mx_th >= self.th_band_hi and mn_th <= self._th_split:
            bands.append(_BAND_GRAZE)
        if mx_th > self._th_split:
            bands.append(_BAND_STEEP)
        for z in zones:
            for b in bands:
                if lazy and "have" in self._regions[region_index(z, b)]:
                    # In the table only: the census names the nodes.
                    self._activate(region_index(z, b))
                else:
                    self._fill_region(region_index(z, b))

    # --- the lazy grid's regions and nodes (momwire#1512) ----------------

    def _in_table(self):
        """Which regions are in the table: filled whole, or (a lazy grid)
        named by `_ensure_for` with their nodes still to come."""
        return tuple(bool(r["filled"] or r.get("active")) for r in self._regions)

    def _activate(self, idx):
        """`_fill_region`'s table membership without its fill: the floor
        band brings its low band in, as `_fill_region` fills it first."""
        reg = self._regions[idx]
        if reg["filled"] or reg.get("active"):
            return
        if idx in self._band_floor_idx:
            self._activate(region_index(idx // _N_BANDS, _BAND_LO))
        reg["active"] = True

    @_times.staged("ground")
    def fill_nodes(self, need):
        """The nodes of `need` (a bool (n_r, n_th) mask per region, None for
        none) in the table's regions and not yet in, filled through one
        `iv_surfaces_direct_below` call (a node's value does not depend on its
        batch); the floor band's shared columns are the low band's nodes,
        filled there and copied, as `_fill_region` does. Nodes of regions not
        in the table stay NaN, as an eager table's whole region does. Returns
        how many nodes were filled."""
        at, rr, tt, copies = [], [], [], []
        queued = {}

        def queue(r, i, j):
            reg = self._regions[r]
            q = queued.setdefault(r, np.zeros(reg["have"].shape, bool))
            if reg["have"][i, j] or q[i, j]:
                return
            q[i, j] = True
            at.append((r, i, j))
            rr.append(reg["r_nodes"][i])
            tt.append(reg["th_nodes"][j])

        shared = dict(_SOMM_BELOW_BAND_FLOOR_SHARED)
        for r, (reg, nd) in enumerate(zip(self._regions, need, strict=True)):
            if (
                nd is None
                or "have" not in reg
                or not (reg["filled"] or reg.get("active"))
            ):
                continue
            floor = r in self._band_floor_idx
            lo_idx = region_index(r // _N_BANDS, _BAND_LO)
            for i, j in zip(
                *np.nonzero(np.asarray(nd, bool) & ~reg["have"]), strict=True
            ):
                j = int(j)
                if floor and j in shared:
                    queue(lo_idx, int(i), shared[j])
                    copies.append((r, int(i), j, lo_idx, shared[j]))
                else:
                    queue(r, int(i), j)
        if at:
            _cancel.poll()
            surf = iv_surfaces_direct_below(
                self.eps_t,
                self.k2,
                np.asarray(rr),
                np.asarray(tt),
                rtol=self._rtol,
                omega=self.omega,
                mu=self.mu,
                health=self._health,
            )
            for p, (r, i, j) in enumerate(at):
                reg = self._regions[r]
                for s_i, key in enumerate(_SURF_KEYS):
                    reg["vals"][s_i, i, j] = surf[key][p]
                reg["have"][i, j] = True
        for r, i, j, lo_idx, jl in copies:
            reg, lo = self._regions[r], self._regions[lo_idx]
            reg["vals"][:, i, j] = lo["vals"][:, i, jl]
            reg["have"][i, j] = True
        return len(at) + len(copies)

    def missing_in_table(self, need):
        """Whether any node of `need` in a region in the table is not in."""
        for reg, nd in zip(self._regions, need, strict=True):
            if (
                nd is None
                or "have" not in reg
                or not (reg["filled"] or reg.get("active"))
            ):
                continue
            if np.any(np.asarray(nd, bool) & ~reg["have"]):
                return True
        return False

    def take_nodes(self, other):
        """The nodes `other` (this grid as another process stored it) holds
        in regions this grid has in its table, copied in. Returns how many."""
        if other is None or len(other._regions) != len(self._regions):
            return 0
        n = 0
        for a, b in zip(self._regions, other._regions, strict=True):
            if a["vals"].shape != b["vals"].shape or "have" not in a:
                return n
            if not (a["filled"] or a.get("active")):
                continue
            hb = b.get("have")
            if hb is None:
                hb = np.full(a["have"].shape, bool(b["filled"]))
            m = hb & ~a["have"]
            if m.any():
                a["vals"][:, m] = b["vals"][:, m]
                a["have"] |= m
                n += int(m.sum())
        return n

    def merge_stored(self, other):
        """What `note_mutated` writes for this lazy grid: a copy with the
        stored grid's regions and nodes added (both runs' union)."""
        if other is None or "have" not in self._regions[0]:
            return self
        out = object.__new__(type(self))
        out.__dict__.update(self.__dict__)
        out._regions = [
            dict(r, vals=r["vals"].copy(), have=r["have"].copy()) for r in self._regions
        ]
        for a, b in zip(out._regions, other._regions, strict=True):
            if a["vals"].shape != b["vals"].shape:
                return self
            if b["filled"] or b.get("active"):
                a["active"] = a.get("active") or not a["filled"]
        out.take_nodes(other)
        for a in out._regions:
            if not a["filled"] and a.get("active") and a["have"].all():
                a["filled"] = True
        return out

    def _interp(self, R1, theta):
        """The parent's bicubic, over THIS family's five-θ-band layout.

        Not `super().eval`: the parent routes on one θ split and reads a
        six-region grid as the momwire#159 far zone, which this layout is
        not. Overriding here rather than generalizing the parent keeps the
        ±=+ family's routing byte for byte — measured, not assumed (the
        golden ±=+ anchors are unmoved by momwire#838).
        """
        r_b, th_b = np.broadcast_arrays(R1, theta)
        shape = r_b.shape
        r_f = np.minimum(r_b.ravel(), self.r1_max)
        th_f = th_b.ravel()

        # (R₁ zone) × (θ band), θ fastest — the layout the constructor built.
        # STRICT `<` at BOTH band edges, for one reason applied twice:
        # θ = th_band_hi belongs to the old grazing band and θ = th_band_lo_hi
        # to the mid band — the coarser side of each seam owns the shared
        # node. That is what makes the old domain bit-identical across a band
        # addition. The two bands' node at the seam is the same direct
        # evaluation, but `th0 + Δθ·n` need not reproduce it to the last bit,
        # and a query landing on the finer band's copy would differ in low
        # bits. #935's `test_the_old_domain_is_unmoved` covers the new seam
        # the same way #838's covered the first. momwire#1064's edge at
        # th_band_floor_hi follows the same rule: 0.05 deg is the LOW band's,
        # whose node values the floor band's lattice only copies.
        band = np.where(
            th_f < self.th_band_floor_hi,
            _BAND_FLOOR,
            np.where(
                th_f < self.th_band_lo_hi,
                _BAND_LO,
                np.where(
                    th_f < self.th_band_hi,
                    _BAND_MID,
                    np.where(th_f <= self._th_split, _BAND_GRAZE, _BAND_STEEP),
                ),
            ),
        )
        zone = np.where(
            r_f <= self.r_break,
            region_index(_ZONE_INNER, 0),
            np.where(
                r_f <= self.r_near,
                region_index(_ZONE_NEAR, 0),
                region_index(_ZONE_FAR, 0),
            ),
        )
        region_of = zone + band

        # Materialize whatever this query actually reaches (momwire#838).
        for idx in np.unique(region_of):
            if not self._regions[idx]["filled"]:
                self._fill_region(int(idx))

        out = np.empty((len(_SURF_KEYS), r_f.size), dtype=np.complex128)
        for idx, reg in enumerate(self._regions):
            sel = np.nonzero(region_of == idx)[0]
            if sel.size == 0:
                continue
            fr = (r_f[sel] - reg["r0"]) / reg["dr"]
            ft = (th_f[sel] - reg["th0"]) / reg["dth"]
            i0 = np.clip(np.floor(fr).astype(int) - 1, 0, reg["n_r"] - 4)
            j0 = np.clip(np.floor(ft).astype(int) - 1, 0, reg["n_th"] - 4)
            wr = self._lagrange4(fr - i0)
            wt = self._lagrange4(ft - j0)
            ii = i0[:, None] + np.arange(4)[None, :]
            jj = j0[:, None] + np.arange(4)[None, :]
            block = reg["vals"][:, ii[:, :, None], jj[:, None, :]]
            out[:, sel] = np.einsum("snij,ni,nj->sn", block, wr, wt)

        return {key: out[s].reshape(shape) for s, key in enumerate(_SURF_KEYS)}

    def scaled_to(self, k2, omega, mu):
        raise NotImplementedError(
            "the below/below grid has no normalized-master rescaling: the "
            "±=+ family's frequency reuse rests on S = omega*mu*G(eps_t; "
            "R1/lambda, theta) with a lambda-proportional lattice, and "
            "momwire#553 U2 measured neither for this family"
        )


def _lambda_m(eps_t, k2):
    """The lower medium's wavelength, as `get_grid_below` sizes its grid."""
    return 2.0 * np.pi / abs(k_medium(complex(eps_t), float(k2)))


def _r1_bucket_below_wl(r1_max, lam_m):
    """The grid radius bucket (wavelengths) `get_grid_below` builds for
    `r1_max`: the grid, and its cache key, read `r1_max` through this alone."""
    return _somm_r1_bucket_wl(min(float(r1_max) / lam_m, _SOMM_BELOW_R1_CAP_LAMBDA_M))


# The relative widening `r1_bracket_one_bucket` applies to a bracket's ends
# before comparing their buckets (momwire#1173 design B). `_somm_r1_bucket_wl`
# is a clean step function of its argument except within ~1e-12 relative of
# a bucket edge 1.25^n, where its log fuzz and its "bucket < r1" fixup act;
# widening by 1e-9 means any edge inside the bracket or within that zone of
# either end puts the two widened ends in different buckets.
_R1_BRACKET_WIDEN = 1e-9


def r1_bracket_one_bucket(lo, hi, eps_t, k2):
    """True when EVERY `r1_max` in [lo, hi] builds the same `get_grid_below`
    grid (the same bucket, so the same cache key and the same grid).

    The bucket is `_r1_bucket_below_wl(r)`, non-decreasing in r and constant
    between edges. Both ends widened by `_R1_BRACKET_WIDEN` and landing in one
    bucket B means no edge (nor its fuzz zone, ~1e-12 wide) lies in the
    widened bracket: any point of it is then strictly inside B's step, where
    the function is exactly B. The floor (0.1 wl) and the cap (4 λ_m) are
    constant regions, which the same comparison reads correctly."""
    lam_m = _lambda_m(eps_t, k2)
    cap = _SOMM_BELOW_R1_CAP_LAMBDA_M
    x_lo = min(float(lo) / lam_m, cap) * (1.0 - _R1_BRACKET_WIDEN)
    x_hi = min(float(hi) / lam_m, cap) * (1.0 + _R1_BRACKET_WIDEN)
    if not (np.isfinite(x_lo) and np.isfinite(x_hi)) or x_lo > x_hi:
        return False
    return _somm_r1_bucket_wl(x_lo) == _somm_r1_bucket_wl(x_hi)


# ---------------------------------------------------------------------------
# Sweep anchors (momwire#1471)
# ---------------------------------------------------------------------------
#
# `get_grid_below` keys and fills on the caller's exact eps_t, for the reason
# its docstring gives: the 1 % eps ladder with a LINEAR blend that serves the
# above/above family reads 4e-3 to 1.5e-2 here. A frequency sweep therefore
# paid one whole fill per point (Ward AE6TY's 67-segment deck: ~5 s of
# single-thread contour work per frequency against 0.3 s for everything
# else), and nothing was shared between points.
#
# What is shared is this. In the lattice's own coordinates (R1 in in-medium
# wavelengths, theta) the four surfaces divided by omega*mu depend on
# frequency ONLY through eps_t = eps_r - j*sigma/(omega*eps0): measured, the
# same eps_t tabulated at free-space wavelengths 15, 30 and 160 m agrees to
# 5e-10 of scale, the contour's own tolerance. A sweep is a one-dimensional
# walk in Im(eps_t), and along it every table node is a smooth function, so a
# HIGH-ORDER interpolation across a ladder of anchors reaches what the linear
# blend could not. Measured over the six regions Ward's deck reads (worst node,
# relative to max(|node|, 1e-3 of its surface's largest value) / relative to
# the surface's largest value), anchors on a geometric ladder in Im(eps_t),
# Lagrange in ln Im(eps_t) through the p+1 nearest rungs, target mid-ladder,
# at eps_t = 13 - 8.66j, the hardest of three soils tried:
#
#   step    linear          cubic           degree 5        degree 7
#    2 %    2.9e-2/9.4e-5   8.6e-6/2.8e-8   7.5e-9/4.6e-11  4.0e-10/2.6e-11
#    5 %    1.9e-1/3.8e-4   2.2e-4/1.1e-6   1.2e-6/6.6e-9   1.2e-8/1.1e-10
#   10 %    1.2e+0/2.3e-3   5.3e-3/1.8e-5   1.1e-4/4.0e-7   4.5e-6/2.3e-8
#
# (the first column is the #902-style blend, and is why the old docstring's
# verdict was right about it). The tables' own spatial interpolation error is
# 3.6e-5 of scale, so degree 7 on a 10 % ladder sits three decades under what
# the lattice already costs. Polynomial in ln Im(eps_t) beats polynomial in
# Im(eps_t) by 3x to 13x from degree 2 up, until both reach the contour's
# own noise (2 %, degree 7), and by 1.4x for the linear blend. The
# other two soils measured, 20 - 77j and 5 - 0.9j, read 2.3e-8 and 1.1e-9 of
# scale at 10 % / degree 7.
#
# What reaches the answer is smaller still: feed Z from blended tables against
# the exact fill, 9-12 MHz on Ward's deck and 13-15 MHz on Dan AC6LA's
# buried-radial vertical, reads 2.8e-12 and 5.1e-12 (a cubic on the same
# ladder 7.4e-9, the linear blend 1.6e-6).
#
# An anchor is an ordinary exact grid at the rung's eps_t and a fixed
# reference wavelength, so it is cached and persisted by the machinery the
# exact grids already use, and its lazy regions stay lazy. It GROWS when a
# larger table is asked for (`_ensure_anchors`), evaluating only its new rows.
_SOMM_BELOW_ANCHOR_STEP = math.log(1.1)
_SOMM_BELOW_ANCHOR_POINTS = 8

# When anchors are used. A blend needs `_SOMM_BELOW_ANCHOR_POINTS` anchor
# fills (about ten for a 9-12 MHz sweep, as the stencil walks) where an exact
# grid needs one, so a lone frequency must never pay for them and a sweep
# should. Which is which is not known in advance, so this is the rent-or-buy
# rule: fill exactly until the same soil and table size have been asked for
# at `_SOMM_BELOW_ANCHOR_TRIGGER` distinct frequencies within
# `_SOMM_BELOW_ANCHOR_WINDOW_STEPS` ladder steps (about 21 %) of each other,
# then build the anchors. Anchors already on disk (an earlier sweep) are used
# at once. At 8 no job is slower than about 2.2x what it would have cost
# knowing its length in advance (8 frequencies: 7 exact fills + ~10 anchor
# fills against 8), and every job of 7 or fewer nearby frequencies -- band
# edges and centre, a five-point SWR check -- is exactly what it was. The
# price is 7 exact fills at the head of a long sweep, which a crew of worker
# processes pays in parallel anyway. The count is shared through the disk
# cache (`_somm_disk_cache.note_seen`), so a crew counts as one sweep.
_SOMM_BELOW_ANCHOR_TRIGGER = 8
_SOMM_BELOW_ANCHOR_WINDOW_STEPS = 2.0

# The free-space wavelength anchors are tabulated at. Any value serves (the
# normalised table does not depend on it); one value makes every sweep on a
# soil share its anchors whatever its band.
_SOMM_BELOW_ANCHOR_LAMBDA0_M = 1.0

ENV_ANCHORS = "MOMWIRE_BELOW_ANCHORS"

_BLENDED_KEY = ("anchors-1471",)
_ANCHOR_CACHE: dict = {}
_ANCHOR_CACHE_MAX = 96
_SWEEP_SEEN: dict = {}
_SWEEP_SEEN_MAX = 256

# What was built, for tests and benchmarks (never for control). `direct_nodes`
# counts contour evaluations, the unit every cost here is made of.
SWEEP_STATS = {
    "exact_grids": 0,
    "anchor_fills": 0,
    "blended_grids": 0,
    "blended_regions": 0,
    "exact_regions_on_blended": 0,
    "direct_nodes": 0,
}


def anchor_mode():
    """`MOMWIRE_BELOW_ANCHORS`: "auto" (default; see
    `_SOMM_BELOW_ANCHOR_TRIGGER`), "off" (every grid is the exact fill, as
    before momwire#1471) or "on" (every lossy grid is blended from anchors).

    momwire#1535 turned the default off for a release and planned removing
    the anchors; that was reversed (2026-10-19): on a dense buried sweep
    (1000 points) the anchors still win time back, so "auto" is the default
    again and the removal is cancelled. "off" is the opt-out, and what a
    byte-identity gate across two processes pins (the seen list, shared
    through the disk cache, decides exact vs blended)."""
    v = os.environ.get(ENV_ANCHORS, "auto").strip().lower()
    if v in ("0", "off", "false", "no", "exact"):
        return "off"
    if v in ("1", "on", "true", "yes", "always"):
        return "on"
    return "auto"


def reset_sweep_state():
    """Forget the frequencies seen, the anchors held and the blended grids
    cached in this process (exact grids stay). The test suite calls this
    before every test, so whether a test's grid is exact or blended depends
    on that test alone and not on what ran before it in the same worker."""
    _SWEEP_SEEN.clear()
    _ANCHOR_CACHE.clear()
    for key in [k for k in _GRID_CACHE if k[-1:] == _BLENDED_KEY]:
        del _GRID_CACHE[key]


def _lagrange_weights(t, n):
    """Weights of the degree n-1 Lagrange interpolant through the integer
    nodes 0..n-1, at t. One-hot on a node."""
    w = np.ones(n)
    for a in range(n):
        for b in range(n):
            if a != b:
                w[a] *= (t - b) / (a - b)
    return w


def _anchor_k2():
    return 2.0 * np.pi / _SOMM_BELOW_ANCHOR_LAMBDA0_M


@dataclass
class _AnchorPlan:
    s: float  # -Im(eps_t) of the target
    eps_r: float
    rungs: tuple  # the anchors' eps_t
    weights: np.ndarray
    n0: int = 0  # the first rung's index on the global ladder
    spacing: tuple = _SOMM_BELOW_SPACING_POINT

    def key(self, j):
        """Anchor j's cache key. The slot an exact grid's key gives to its
        size says "anchor" instead: an anchor GROWS (`_ensure_anchors`), so
        its size is a property of the file and not of its name. The spacing
        and the tail rule close it: a fill anchor and a point anchor are
        different lattices, and a table integrated under the weighted-averages
        tail (momwire#1441) is different bytes from one under the old walk."""
        from ._sommerfeld import _C_LIGHT

        k2 = _anchor_k2()
        return (
            "below",
            self.rungs[j],
            k2,
            "anchor-1471",
            k2 * _C_LIGHT,
            _MU0,
            self.spacing,
            _tail_rule(),
        )

    @property
    def family(self):
        sp = ",".join(float(v).hex() for v in self.spacing)
        return f"below-sweep:{float(self.eps_r).hex()}:{sp}"


def _anchor_plan(eps_t, spacing=None):
    """The anchors and weights that reconstruct a grid at `eps_t`, or None
    where the scheme does not apply: a lossless or gain medium has no
    Im(eps_t) ladder to walk (and no frequency dependence in eps_t to need
    one), and those keep the exact fill."""
    eps_t = complex(eps_t)
    s = -eps_t.imag
    if not (np.isfinite(s) and s > 0.0 and np.isfinite(eps_t.real)):
        return None
    n = int(_SOMM_BELOW_ANCHOR_POINTS)
    x = math.log(s) / _SOMM_BELOW_ANCHOR_STEP
    n0 = math.floor(x) - (n // 2 - 1)
    w = _lagrange_weights(x - n0, n)
    rungs = tuple(
        complex(eps_t.real, -math.exp((n0 + j) * _SOMM_BELOW_ANCHOR_STEP))
        for j in range(n)
    )
    return _AnchorPlan(s, eps_t.real, rungs, w, n0, _spacing(spacing))


def _is_sweep(plan, r1_wl):
    """Note this frequency and say whether the soil has now been asked for at
    enough nearby ones, on a table of about this size, to be worth anchors.
    Shared across the processes that share the disk cache, so a crew of
    workers counts as one sweep. "About this size" is one 1.25 bucket either
    way: a sweep moves R1/lam_m slowly, and a different deck on the same soil
    is not this sweep."""
    mine = (float(plan.s), float(r1_wl))
    seen = _SWEEP_SEEN.setdefault(plan.family, [])
    if mine not in seen:
        seen.append(mine)
        del seen[:-_SWEEP_SEEN_MAX]
    both = set(seen) | set(_somm_disk_cache.note_seen(plan.family, mine))
    window = _SOMM_BELOW_ANCHOR_WINDOW_STEPS * _SOMM_BELOW_ANCHOR_STEP
    near = {
        s
        for s, r in both
        if s > 0.0
        and abs(math.log(s / plan.s)) <= window
        and 1.0 / 1.26 <= r / r1_wl <= 1.26
    }
    return len(near) >= _SOMM_BELOW_ANCHOR_TRIGGER


def _anchor_serves(grid, r1_wl, idx=None):
    return (
        grid is not None
        and grid.r1_max / grid.lam_m >= r1_wl * (1.0 - 1e-9)
        and (idx is None or grid._regions[idx]["filled"])
    )


def _adopt_regions(grid, other):
    """Take from `other` (the same anchor, as another process left it on
    disk) every region it has filled and `grid` has not, where the two
    lattices coincide. Returns the larger of the two, so enriched."""
    if grid is None or other is None:
        return grid if other is None else other
    if other.r1_max > grid.r1_max:
        grid, other = other, grid
    for mine, theirs in zip(grid._regions, other._regions):
        if mine["filled"] or not theirs["filled"]:
            continue
        if (
            theirs["n_r"] >= mine["n_r"]
            and theirs["n_th"] == mine["n_th"]
            and abs(theirs["r0"] - mine["r0"]) <= 1e-9 * mine["dr"]
            and abs(theirs["dr"] - mine["dr"]) <= 1e-12 * mine["dr"]
        ):
            mine["vals"] = np.ascontiguousarray(theirs["vals"][:, : mine["n_r"], :])
            mine["filled"] = True
    return grid


def _ensure_anchors(plan, r1_wl, idx=None):
    """The plan's anchor grids, each tabulated to at least `r1_wl` in-medium
    wavelengths and, with `idx`, with that region filled.

    An anchor is an ordinary exact grid at its rung's eps_t and the reference
    wavelength. It is filled once to the size first asked for and GROWN after
    that: a larger table's nodes coincide with a smaller one's, so growing
    evaluates the new rows only (`SommerfeldGridBelow(seed=...)`), and a sweep
    that moves R1/lam_m across a size bucket pays for the difference rather
    than for the anchors again.

    The anchors are walked starting at a per-process rung, wrapping around,
    and each one is read from disk just before it would be filled. A crew of
    workers that all need the same stencil therefore starts on different
    anchors, and each picks up whatever the others have stored meanwhile.
    Nothing waits on anything: two workers can still fill the same anchor
    (fills are deterministic and stores atomic, so that costs time only), and
    a worker killed mid-fill leaves nothing that stalls the others.
    """
    n = len(plan.rungs)
    out = [None] * n
    k2 = _anchor_k2()
    # The offset is on the GLOBAL ladder, not within this plan: workers at
    # different frequencies hold stencils shifted by a rung or two, and an
    # offset relative to the stencil would send them to the same rungs.
    start = (os.getpid() - plan.n0) % n
    for step in range(n):
        j = (start + step) % n
        key = plan.key(j)
        grid = _ANCHOR_CACHE.get(key)
        if not _anchor_serves(grid, r1_wl, idx):
            _cancel.poll()
            grid = _adopt_regions(grid, _somm_disk_cache.fetch(key))
            changed = False
            if not _anchor_serves(grid, r1_wl):
                SWEEP_STATS["anchor_fills"] += 1
                _times.count("built")
                eps_a = plan.rungs[j]
                grid = SommerfeldGridBelow(
                    eps_a,
                    k2,
                    r1_wl * _lambda_m(eps_a, k2),
                    omega=key[4],
                    mu=key[5],
                    seed=grid,
                    spacing=plan.spacing,
                )
                changed = True
            if idx is not None and not grid._regions[idx]["filled"]:
                grid._fill_region(idx)
                changed = True
            if changed:
                _somm_disk_cache.store(key, grid)
            if key not in _ANCHOR_CACHE:
                _evict_fifo(_ANCHOR_CACHE, _ANCHOR_CACHE_MAX)
            _ANCHOR_CACHE[key] = grid
        out[j] = grid
    return out


def _anchors_ready(plan, r1_wl):
    """True when every anchor of the plan is already this size, in this
    process or on disk (an earlier sweep), so a blend costs no fill now."""
    for j in range(len(plan.rungs)):
        key = plan.key(j)
        grid = _ANCHOR_CACHE.get(key)
        if not _anchor_serves(grid, r1_wl):
            grid = _adopt_regions(grid, _somm_disk_cache.fetch(key))
            if not _anchor_serves(grid, r1_wl):
                return False
            if key not in _ANCHOR_CACHE:
                _evict_fifo(_ANCHOR_CACHE, _ANCHOR_CACHE_MAX)
            _ANCHOR_CACHE[key] = grid
    return True


class SommerfeldGridBelowBlended(SommerfeldGridBelow):
    """A below/below grid at the caller's exact eps_t and frequency whose
    region values are interpolated across anchor grids in Im(eps_t)
    (momwire#1471) instead of evaluated on the contour.

    The lattice, the routing, the refusals and the laziness are the parent's:
    this class only changes where a region's numbers come from. The scaling
    is S = omega*mu*G(eps_t; R1/lam_m, theta) with the lattice proportional
    to lam_m, the law `scaled_to` says was never measured for this family; it
    is measured now (the section comment above), and it is what makes an
    anchor tabulated at one wavelength serve every frequency.

    A region whose lattice does not line up with the anchors' node for node
    is filled by the parent, exactly, at this grid's own eps_t. That is the
    far annulus of a grid smaller than 2 lam_m, which no query routes to, and
    any soil where the lateral-wave beat sets the radial spacing. Never
    persisted: the blend is a weighted sum and the anchors are what is kept.
    """

    _eager = False

    def __init__(self, eps_t, k2, r1_max, omega, mu, plan):
        self._plan = plan
        super().__init__(eps_t, k2, r1_max, omega=omega, mu=mu, spacing=plan.spacing)
        self._r1_wl = self.r1_max / self.lam_m
        for ridx in range(len(self._regions)):
            if ridx not in _DEFERRED_REGIONS:
                self._fill_region(ridx)

    def _rows_served(self, idx, anchors):
        """How many rows of region `idx` this grid and every anchor share node
        for node, or 0 when they do not line up or do not reach the region's
        outer edge with a centred stencil."""
        reg = self._regions[idx]
        r_hi = (self.r_break, self.r_near, self.r1_max)[idx // _N_BANDS]
        if r_hi <= reg["r0"] + 2.0 * reg["dr"]:
            return 0  # a zone this grid does not reach: no query routes here
        rows = reg["n_r"]
        tol = 1e-9 * reg["dr"] / self.lam_m
        for a in anchors:
            ar = a._regions[idx]
            same = (
                ar["n_th"] == reg["n_th"]
                and abs(ar["th0"] - reg["th0"]) <= 1e-15
                and abs(ar["dth"] - reg["dth"]) <= 1e-15
                and abs(ar["dr"] / a.lam_m - reg["dr"] / self.lam_m) <= tol
                and abs(ar["r0"] / a.lam_m - reg["r0"] / self.lam_m) <= tol
            )
            if not same:
                return 0
            rows = min(rows, ar["n_r"])
        # The outermost query lands at fr = (r_hi - r0)/dr and reads rows
        # floor(fr) - 1 .. floor(fr) + 2. `n_r` itself is a ceil of a float
        # quotient and comes out one row long on some lam_m, which is why the
        # row count is compared against what is read and not against `n_r`.
        need = max(int(math.floor((r_hi - reg["r0"]) / reg["dr"] + 1e-6)) + 3, 4)
        return rows if rows >= need else 0

    def _fill_region(self, idx):
        reg = self._regions[idx]
        if reg["filled"]:
            return
        _cancel.poll()
        anchors = _ensure_anchors(self._plan, self._r1_wl)
        rows = self._rows_served(idx, anchors)
        if not rows:
            SWEEP_STATS["exact_regions_on_blended"] += 1
            super()._fill_region(idx)
            return
        anchors = _ensure_anchors(self._plan, self._r1_wl, idx)
        # Accumulated elementwise in a fixed order, so a node two regions
        # share (the floor band's copies of the low band's columns) blends to
        # the same bits in both.
        acc = None
        for w, a in zip(self._plan.weights, anchors):
            term = (w / (a.omega * a.mu)) * a._regions[idx]["vals"][:, :rows, :]
            acc = term if acc is None else acc + term
        reg["vals"] = np.ascontiguousarray(acc * (self.omega * self.mu))
        reg["n_r"] = rows
        reg["r_nodes"] = reg["r_nodes"][:rows]
        reg["filled"] = True
        SWEEP_STATS["blended_regions"] += 1


@_times.staged("ground")
def get_grid_below(
    eps_t,
    k2,
    r1_max,
    omega,
    mu=_MU0,
    health=None,
    cancel_flag=0,
    spacing=None,
    lazy=False,
):
    """Cached `SommerfeldGridBelow`, sharing `_sommerfeld`'s grid cache.

    `cancel_flag` is the solve's raw flag address (`_Cancelable._cancel_flag`,
    0 = none), the convention `_sommerfeld.get_grid` takes. It is installed
    as the ambient token (`_cancel.scope_flag`) for the fill only, and the
    contour batch polls it per node (momwire#1348). An aborted fill raises
    out of `fill()` before anything is cached: not in `_GRID_CACHE`, and not
    on disk (`fetch_or_fill` writes only a returned grid, by atomic rename).
    The flag is never stored on the grid, which outlives the solve.

    The cache is EXTENDED, not forked: `_sommerfeld.get_grid`'s key gained
    a leading regime discriminator in the same change, so an above and a
    below grid at identical (ε̃, k₂, r1, ω, μ) are two entries in one dict
    instead of one entry serving whichever regime asked first. Forking the
    cache would have doubled the eviction bookkeeping and left two places
    to get the FIFO bound wrong.

    A lone frequency gets the physical grid, filled at the caller's exact
    eps_t, and that grid is what gets cached. A SWEEP is served from anchors
    (momwire#1471, the section above): once the same soil and table size
    have been asked for at `_SOMM_BELOW_ANCHOR_TRIGGER` nearby frequencies,
    the grid is a `SommerfeldGridBelowBlended`, the same lattice with values
    interpolated at high order across exact grids on a ladder in Im(eps_t).
    `MOMWIRE_BELOW_ANCHORS=off` keeps every grid exact; a caller passing
    `health` always watches an exact fill.

    **The ε̃ ladder does NOT apply below, and this is the third appearance
    of one inversion.** `_somm_eps_bucket` quantizes Im(ε̃) onto a 1 %
    geometric ladder so a frequency sweep collapses to a few fills. Its
    calibration is explicit that a relative Im perturbation δ moves the
    ±=+ surfaces by only ~(0.08–0.14)·δ of scale, i.e. ≲7e-4 at the 0.5 %
    worst offset — comfortably under that family's ~2e-3 interpolation bar.
    Every word of that rests on the ±=+ premise that the remainder is a
    small correction to direct + image.

    Below the interface it is not, and the arithmetic inverts with it. The
    surfaces carry e^{+j(k_p ρ + k_m h)} with k_m = k_p√ε̃, so a relative
    Im shift δ moves the phase by ~½·δ·|k_m|R₁, which at the 4 λ_m cap is
    ~½·δ·8π ≈ 13·δ — GROWING with R₁ instead of being damped by 0.1. At the
    ladder's 0.4 % worst offset that is a ~5e-2 phase error, and because
    the remainder carries the whole field out there (measured: 12×, 168×
    direct+image at working range) it lands on the composed answer at the
    same size. Measured at (B/7 MHz, R₁ = 1.31 λ_m, θ = 2.18°): grid built
    at the bucketed ε̃ = 20 − 77.34644j against direct at the caller's
    exact 20 − 77.03616j reads 5.98e-3 / 1.52e-2 / 4.13e-3 / 6.59e-3 per
    surface, against 1.5e-6 … 5.7e-5 when both sides share one ε̃.

    So the below family keys on the caller's exact ε̃, and a blended grid
    is INTERPOLATED to it rather than snapped to a rung: what failed above is
    the nearest-rung and linear readings of the ladder (momwire#1471 measured
    the linear one at 2.3e-3 of scale on a 10 % ladder and the degree-7 one
    at 2.3e-8), not the idea of sharing fills across ε̃. The above/above
    ladder in `_sommerfeld.get_grid` is untouched — its premise still holds
    there.

    `r1_max` is still bucketed up: the lattice spacing is fixed, so a grid
    tabulated further out has node positions that coincide exactly with the
    smaller one's and interpolates identically inside it.

    `lazy` (momwire#1512): an exact grid whose regions join the table without
    their nodes, which `remainder_field_proj_below` fills as its census names
    them. Only that reader asks for one; it is its own cache entry (memory
    and disk), so every other reader keeps a grid whose filled regions are
    whole. A sweep's blended grid is served as before.
    """
    k2 = float(k2)
    eps_t = complex(eps_t)
    lam_m = _lambda_m(eps_t, k2)
    r1b_wl = _r1_bucket_below_wl(r1_max, lam_m)
    spacing = _spacing(spacing)
    key = (
        "below",
        eps_t,
        k2,
        r1b_wl,
        float(omega),
        float(mu),
        spacing,
        _tail_rule(),
    )
    lazy = bool(lazy) and health is None and lazy_grids()
    exact_key = key + ("lazy",) if lazy else key
    grid = _GRID_CACHE.get(exact_key)
    if grid is None and health is None:
        grid = _GRID_CACHE.get(key + _BLENDED_KEY)
    if grid is None:
        _evict_fifo(_GRID_CACHE, _GRID_CACHE_MAX)

        def fill():
            SWEEP_STATS["exact_grids"] += 1
            _times.count("built")
            return SommerfeldGridBelow(
                eps_t,
                k2,
                r1b_wl * lam_m,
                omega=float(omega),
                mu=float(mu),
                health=health,
                spacing=spacing,
                lazy=lazy,
            )

        base_key, key = key, exact_key
        # The disk level (momwire#1224). A caller asking for `health` wants
        # the tally of a fill it watched, so it gets a fresh one. `track`:
        # the band regions fill lazily, and each one re-writes the file.
        with _cancel.scope_flag(cancel_flag):
            if health is not None:
                grid = fill()
            else:
                # momwire#1471: a sweep is served from anchors. An exact grid
                # already on disk is still the first choice, and a lone
                # frequency still takes the exact fill.
                mode = anchor_mode()
                plan = None if mode == "off" else _anchor_plan(eps_t, spacing)
                # The size the grid will have: the ctor's own clamp.
                r1_wl = min(max(r1b_wl, 0.35), _SOMM_BELOW_R1_CAP_LAMBDA_M)
                if plan is not None and mode == "auto":
                    sweep = _is_sweep(plan, r1_wl)
                    grid = _somm_disk_cache.fetch(key, track=True)
                    if grid is None and not (sweep or _anchors_ready(plan, r1_wl)):
                        plan = None
                if grid is None and plan is not None:
                    grid = SommerfeldGridBelowBlended(
                        eps_t, k2, r1b_wl * lam_m, float(omega), float(mu), plan
                    )
                    SWEEP_STATS["blended_grids"] += 1
                    _times.count("blended")
                    key = base_key + _BLENDED_KEY
                elif grid is None:
                    filled = SWEEP_STATS["exact_grids"]
                    grid = _somm_disk_cache.fetch_or_fill(key, fill, track=True)
                    if SWEEP_STATS["exact_grids"] == filled:
                        _times.count("disk")
        _GRID_CACHE[key] = grid
    return grid


# ---------------------------------------------------------------------------
# The point projection
# ---------------------------------------------------------------------------


def _zero_past_cap(out, obs, src, d_obs, d_src, r1_cap):
    """Zero `out`'s entries whose pair lies past `r1_cap`, in place.

    The C++ kernel does not hand back a per-pair R₁, so the mask is rebuilt
    here with the numpy body's own arithmetic (hypot, then the root), which
    keeps the two paths classifying every pair identically. Row chunks keep
    the temporaries a fraction of `out` rather than several copies of it.
    """
    step = max(1, (1 << 20) // max(1, src.shape[0]))
    for i0 in range(0, obs.shape[0], step):
        i1 = min(i0 + step, obs.shape[0])
        rho = np.hypot(
            obs[i0:i1, 0][:, None] - src[:, 0][None, :],
            obs[i0:i1, 1][:, None] - src[:, 1][None, :],
        )
        hh = d_obs[i0:i1, None] + d_src[None, :]
        out[i0:i1][np.sqrt(rho * rho + hh * hh) > r1_cap] = 0.0


# momwire#1187: how often the projection met a pair past the cap under the
# grazing floor and queried the grid with the capped pairs alone, per branch.
# Only a deck refused before #1187 reaches either; tests read these to prove
# which branch ran.
_PAST_CAP_FLOOR_ROUTES = {"cpp": 0, "numpy": 0}


# momwire#1173 (the Beverage cost map): how often the projection sized the
# lazy grid fill from the SERVED pairs (R1 <= cap) because some pair lay past
# the cap, per branch; "zero" counts blocks with no served pair at all, and
# "fallback" the C++ reads a last-bit disagreement sent to an unfilled region
# (sized again from the kernel's own extremes, as before). Tests read these to
# prove which branch ran.
_SERVED_FILL_ROUTES = {"cpp": 0, "numpy": 0, "zero": 0, "fallback": 0}


def _served_extremes(obs, src, d_obs, d_src, r1_cap):
    """`(max R1, min theta, max theta)` over the pairs with R1 <= `r1_cap`,
    or None when there is none. The pairs past the cap are served as exactly
    zero (`_zero_past_cap`, the same arithmetic and row chunks, so the two
    classify every pair identically), so these are the only extremes the
    grid has to be FILLED for. The interval is widened by a few ulps (theta
    clipped to [0, pi/2]) so a pair on a band or zone seam cannot be read
    against a region `_ensure_for` left unfilled on a last-bit disagreement
    between numpy's and the kernel's hypot."""
    lo, hi, r1_hi = np.inf, -np.inf, -np.inf
    step = max(1, (1 << 20) // max(1, src.shape[0]))
    for i0 in range(0, obs.shape[0], step):
        i1 = min(i0 + step, obs.shape[0])
        rho = np.hypot(
            obs[i0:i1, 0][:, None] - src[:, 0][None, :],
            obs[i0:i1, 1][:, None] - src[:, 1][None, :],
        )
        hh = d_obs[i0:i1, None] + d_src[None, :]
        r1 = np.sqrt(rho * rho + hh * hh)
        keep = r1 <= r1_cap
        if not np.any(keep):
            continue
        th = np.arctan2(hh[keep], rho[keep])
        lo = min(lo, float(np.min(th)))
        hi = max(hi, float(np.max(th)))
        r1_hi = max(r1_hi, float(np.max(r1[keep])))
    if lo > hi:
        return None
    return (
        r1_hi * (1.0 + 1e-12),
        max(lo * (1.0 - 1e-12), 0.0),
        min(hi * (1.0 + 1e-12), 0.5 * np.pi),
    )


def _capped_extremes(obs, src, d_obs, d_src, r1_cap):
    """`(min theta, max theta)` over the pairs with R₁ <= `r1_cap`, or None
    when there is none (momwire#1187): `_served_extremes`' angles, the
    kernel's `atan2(hh, rho)` over `_zero_past_cap`'s classification."""
    ext = _served_extremes(obs, src, d_obs, d_src, r1_cap)
    return None if ext is None else ext[1:]


def remainder_field_proj_below(
    obs,
    t_obs,
    src,
    t_src,
    ground_z,
    k_p,
    k_m,
    grid,
    cancel_flag=0,
    *,
    clamp_grazing=False,
):
    """`_remainder_field_proj_below` with the solve's `cancel_flag` ambient,
    so a band region this query fills lazily polls it (momwire#1348). A region
    aborted mid-fill stays unfilled: `_fill_region` marks it only after its
    values exist.

    `clamp_grazing` (momwire#2209 G1) reads a pair under the grazing floor at
    the floor's angle (its own R1 and divide-out) instead of refusing — the
    C++ kernel's read, which clamps theta into the table. Only a fill whose
    plan took the floor clamp passes it (`_below_interface.grazing_clamp_
    rule`); every other caller keeps the refusal."""
    with _cancel.scope_flag(cancel_flag):
        return _remainder_field_proj_below(
            obs, t_obs, src, t_src, ground_z, k_p, k_m, grid, clamp_grazing
        )


def _remainder_field_proj_below(
    obs, t_obs, src, t_src, ground_z, k_p, k_m, grid, clamp_grazing=False
):
    """Projected below/below remainder table t_m · F(r_m, r_n) · t_n.

    The eqs 143–147 azimuth combination, unchanged: the surfaces already
    carry the ±=− signs, so the dyad algebra is literally the ±=+ one
    (R_z^H = −cosφ·R_ρ^V survives the swap — measured, phase 0). What
    changes is what goes into it:

    * `hh = |z − z_g| + |z′ − z_g|`, the two DEPTHS added, where the ±=+
      spelling adds two heights and gets the same formula only because
      both are positive there. Written as depths so a wrong-side point
      cannot quietly produce a plausible h.
    * `g = e^{−j(k_p ρ + k_m h)}/R₁`, the two-leg blend of
      `divide_out_below` — the surface is the amplitude of THIS factor, and
      pairing it with any other g is a silent decade of error. Both
      wavenumbers are arguments for exactly that reason.

    Both endpoints must be below `ground_z` and this RAISES if they are
    not. `remainder_field_proj` would have clamped θ into range and
    returned a number; the near-interface case (a wire crossing the
    interface, contact) is momwire#524 phase 3, not something to absorb.

    PAST THE CAP (momwire#1053) a pair's entry is exactly ZERO. The grid is
    tabulated to `grid.r1_cap` and no further, every pair with R₁ beyond it
    is zeroed, and every other pair is the same number from the same
    arithmetic as before (an empty mask touches nothing). The key is the cap
    and NOT `grid.r1_max`: a grid sized short of the cap and then queried
    past its own tabulation is a sizing bug, and `SommerfeldGridBelow.eval`
    still names it. The grazing floor is asked of the pairs inside the cap
    only (momwire#1187): when a pair past the cap sits under the floor, the
    grid is queried with the capped pairs alone, so a zeroed pair neither
    refuses nor fills a band. What licenses the zero is measured and written at
    `_SOMM_BELOW_R1_CAP_LAMBDA_M`; it is a statement about Z, which is why
    `remainder_field_below` (a field at a point) does not share it.

    C++ TWIN (momwire#568 unit 2). This used to read "numpy only: the C++
    `remainder_field_proj_batch` takes a `double k` and cannot carry a complex
    wavenumber". It now has `remainder_field_proj_batch_below` beside it — a
    TWIN rather than a widening of the ±=+ kernel, because the two divide-outs
    are not the same expression: above/above divides out e^{−jkR₁}/R₁, a
    function of R₁ alone, and this family divides out the two-leg blend, which
    depends on θ. Widening in place would have put that choice inside the ±=+
    family's hottest inner loop for a family that does not need it; the ±=+
    path keeps its bytes instead.

    The twin serves only a real tabulation. A duck-typed `eval`-able (the
    tests' direct-surface stand-in) has no `_regions` to flatten and takes the
    numpy body, which is also what keeps the grid-vs-direct gates honest.
    """
    obs = np.asarray(obs, dtype=float)
    src = np.asarray(src, dtype=float)
    t_obs = np.asarray(t_obs, dtype=float)
    t_src = np.asarray(t_src, dtype=float)
    if getattr(grid, "regime", None) != "below":
        raise ValueError(
            "remainder_field_proj_below needs a SommerfeldGridBelow: the "
            "above/above grid tabulates a different surface family over a "
            "different divide-out"
        )
    d_obs = ground_z - obs[:, 2]
    d_src = ground_z - src[:, 2]
    if float(np.min(d_obs)) <= 0.0 or float(np.min(d_src)) <= 0.0:
        raise ValueError(
            "the below/below remainder needs BOTH endpoints strictly below "
            f"ground_z = {ground_z!r}: got min observer depth "
            f"{float(np.min(d_obs)):.6g}, min source depth "
            f"{float(np.min(d_src)):.6g} (a non-positive depth is a point on "
            "or above the interface — that geometry is momwire#524 phase 3)"
        )

    if _use_below_accel() and getattr(grid, "_regions", None) is not None:
        from ._sommerfeld import grid_cpp_args

        # All three grazing bands and the whole far annulus fill lazily
        # (momwire#838, #935, #1064), and C++ takes every region table up front, so an
        # unfilled region goes in as NaN. The ORDER below is what makes that
        # safe: this pass only has to produce the query's EXTREMES, which are
        # geometry and do not read a table; `grid.eval` then raises the domain
        # refusals off them, and only a deck that is both in-domain and
        # actually reaching gets the regions it touches filled and the kernel
        # re-run. A refused geometry fills nothing.
        filled_before = tuple(r["filled"] for r in grid._regions)
        # A lazy table (momwire#1512): `_ensure_for` puts regions in the table
        # without their nodes. The run reads first, as on an eager table, and
        # its extremes decide the regions exactly as there. A node not filled
        # reads NaN and NaN survives every operation of a read, so when no
        # region joined and every output that is kept (all of them, or with
        # the pairs past the cap zeroed, the rest) is finite, every node the
        # run read was in. Otherwise the census of this batch's reads names
        # the nodes, they are filled in the table's regions, and it runs again.
        lazy = (
            bool(grid._regions)
            and "have" in grid._regions[0]
            and hasattr(_acc, "remainder_field_proj_nodes_below")
        )
        if lazy:
            filled_before = grid._in_table()

        def _census_fill_run(past_cap):
            from ._sommerfeld import grid_cpp_args

            kept, past, *_ = _acc.remainder_field_proj_nodes_below(
                np.ascontiguousarray(obs),
                np.ascontiguousarray(src),
                float(ground_z),
                float(grid.r1_cap),
                float(grid.th_min),
                float(grid.th_band_floor_hi),
                float(grid.th_band_lo_hi),
                float(grid.th_band_hi),
                *grid_cpp_args(grid),
            )
            need = [
                np.asarray(k, bool)
                if past_cap
                else np.asarray(k, bool) | np.asarray(p, bool)
                for k, p in zip(kept, past, strict=True)
            ]
            if grid.missing_in_table(need):
                # Another process may have filled them since this one read
                # the file; then the rest are filled and the file re-written.
                grid.take_nodes(_somm_disk_cache.stored_copy(grid))
                if grid.fill_nodes(need):
                    _somm_disk_cache.note_mutated(grid)
            res = _run()
            if past_cap:
                _zero_past_cap(res[0], obs, src, d_obs, d_src, grid.r1_cap)
            return res

        def _run():
            kw = {} if _BELOW_LANES or not _HAVE_BELOW_LANES else {"lanes": False}
            return _acc.remainder_field_proj_batch_below(
                obs,
                t_obs,
                src,
                t_src,
                float(ground_z),
                float(k_p),
                complex(k_m),
                float(grid.th_min),
                float(grid.th_band_floor_hi),
                float(grid.th_band_lo_hi),
                float(grid.th_band_hi),
                *grid_cpp_args(grid),
                **kw,
            )

        out, mx_r1, mn_th, mx_th = _run()
        if mx_r1 > grid.r1_cap and mn_th < grid.th_min:
            # momwire#1187: the kernel's extremes read EVERY pair, and here a
            # pair under the floor may be one past the cap, whose served value
            # is zero whatever it interpolated (the kernel clamps theta into
            # the table, so its read is in bounds). Take the extremes over the
            # capped pairs instead; if one of THEM is under the floor,
            # `grid.eval` below still refuses it by name. Only a deck that was
            # refused before #1187 reaches this branch.
            _PAST_CAP_FLOOR_ROUTES["cpp"] += 1
            ext = _capped_extremes(obs, src, d_obs, d_src, grid.r1_cap)
            if ext is None:
                # Every pair is past the cap: the whole block is served as zero.
                return np.zeros_like(out)
            mn_th, mx_th = ext
        # The three domain refusals are NOT transcribed into C++. The kernel
        # reports the query's extremes and they go straight back through
        # `SommerfeldGridBelow.eval`, which raises in its own words — one copy
        # of that prose, and no way for the two paths to disagree about which
        # geometries are served. Two points; the interpolation it also does is
        # discarded and costs microseconds.
        if obs.shape[0] and src.shape[0]:
            # Clamped to the cap, not to r1_max: past the cap is served (as
            # zero, below), while a grid sized short of the cap still refuses.
            q_r1 = min(mx_r1, grid.r1_cap)
            if clamp_grazing:
                mn_th, mx_th = max(mn_th, grid.th_min), max(mx_th, grid.th_min)
            grid._refuse_out_of_domain(np.array([q_r1, q_r1]), np.array([mn_th, mx_th]))
            fill = kernel_fill = (q_r1, mn_th, mx_th)
            past_cap = mx_r1 > grid.r1_cap
            if past_cap:
                # momwire#1173: the refusals above read the same extremes as
                # before, but the lazy FILL is sized from the served pairs
                # alone. A pair past the cap is served as zero whatever it
                # interpolated, so its angle and its clamped R1 must not pay
                # for bands and zones no served pair reads: on the Beverage
                # (two rods 10.7 lambda_m apart) they filled the floor, low and
                # mid bands of all three zones, 36 s, for values discarded.
                _SERVED_FILL_ROUTES["cpp"] += 1
                fill = _served_extremes(obs, src, d_obs, d_src, grid.r1_cap)
                if fill is None:
                    _SERVED_FILL_ROUTES["zero"] += 1
                    return np.zeros_like(out)
                if clamp_grazing:
                    fill = (
                        fill[0],
                        max(fill[1], grid.th_min),
                        max(fill[2], grid.th_min),
                    )
            if lazy:
                grid._ensure_for(*fill, lazy=True)
                if past_cap:
                    _zero_past_cap(out, obs, src, d_obs, d_src, grid.r1_cap)
                # The check mode always takes the census's way, so that it is
                # the census whose completeness the finite check proves.
                if (
                    grid._in_table() != filled_before
                    or not np.all(np.isfinite(out))
                    or lazy_check()
                ):
                    out, mx_r1, mn_th, mx_th = _census_fill_run(past_cap)
                if past_cap and not np.all(np.isfinite(out)):
                    _SERVED_FILL_ROUTES["fallback"] += 1
                    grid._ensure_for(*kernel_fill, lazy=True)
                    out, mx_r1, mn_th, mx_th = _census_fill_run(past_cap)
                if lazy_check():
                    check_read(out, "the below remainder projection")
                return out
            grid._ensure_for(*fill)
            if tuple(r["filled"] for r in grid._regions) != filled_before:
                out, mx_r1, mn_th, mx_th = _run()
            if past_cap:
                # The kernel interpolated these at r1_max; the served value is 0.
                _zero_past_cap(out, obs, src, d_obs, d_src, grid.r1_cap)
                if not np.all(np.isfinite(out)):
                    # A served pair whose kernel R1 or theta sits a last bit
                    # across a seam from numpy's read a region the served
                    # extremes left unfilled (NaN). Size from the kernel's own
                    # extremes, as before momwire#1173, and read again.
                    _SERVED_FILL_ROUTES["fallback"] += 1
                    grid._ensure_for(*kernel_fill)
                    out, mx_r1, mn_th, mx_th = _run()
                    _zero_past_cap(out, obs, src, d_obs, d_src, grid.r1_cap)
        return out

    th_src = np.hypot(t_src[:, 0], t_src[:, 1])
    safe_t = th_src > 1e-12
    ux = np.where(safe_t, t_src[:, 0] / np.where(safe_t, th_src, 1.0), 1.0)
    uy = np.where(safe_t, t_src[:, 1] / np.where(safe_t, th_src, 1.0), 0.0)
    tz_src = t_src[:, 2]

    dx = obs[:, 0][:, None] - src[:, 0][None, :]
    dy = obs[:, 1][:, None] - src[:, 1][None, :]
    rho = np.hypot(dx, dy)
    hh = d_obs[:, None] + d_src[None, :]
    r1 = np.sqrt(rho * rho + hh * hh)
    th_floor = float(getattr(grid, "th_min", 0.0)) if clamp_grazing else -np.inf

    def theta_of(h, r):
        return np.maximum(np.arctan2(h, r), th_floor)

    # A duck-typed surface source has no cap: it serves every R1 itself.
    r1_cap = getattr(grid, "r1_cap", None)
    past = None
    if r1_cap is not None and r1.size and float(np.max(r1)) > r1_cap:
        past = r1 > r1_cap
        th_q = theta_of(hh, rho)
        if np.any(th_q[past] < grid.th_min):
            # momwire#1187: a pair past the cap under the grazing floor. Its
            # served value is zero, so it must neither refuse nor reach a band
            # no capped pair reaches: query it at a CAPPED pair's own point
            # (the first one), whose regions the query touches anyway. A
            # capped pair under the floor still refuses in `grid.eval`.
            _PAST_CAP_FLOOR_ROUTES["numpy"] += 1
            inside = np.flatnonzero(~past.ravel())
            if inside.size == 0:
                return np.zeros(r1.shape, dtype=np.complex128)
            j = int(inside[0])
            r1_q = np.where(past, r1.flat[j], r1)
            th_q = np.where(past, th_q.flat[j], th_q)
            surf = grid.eval(r1_q, th_q)
        elif getattr(grid, "_refuse_out_of_domain", None) is None:
            surf = grid.eval(np.minimum(r1, r1_cap), th_q)
        else:
            # momwire#1173: the same refusals as querying every pair at its
            # capped R1, but a pair past the cap is READ at a served pair's
            # own point, as #1187's branch above does: `_interp` fills every
            # region a query reaches, and a zeroed pair must not fill any.
            _SERVED_FILL_ROUTES["numpy"] += 1
            grid._refuse_out_of_domain(np.minimum(r1, r1_cap), th_q)
            inside = np.flatnonzero(~past.ravel())
            if inside.size == 0:
                _SERVED_FILL_ROUTES["zero"] += 1
                return np.zeros(r1.shape, dtype=np.complex128)
            j = int(inside[0])
            surf = grid.eval(
                np.where(past, r1.flat[j], r1), np.where(past, th_q.flat[j], th_q)
            )
    else:
        surf = grid.eval(r1, theta_of(hh, rho))
    g = divide_out_below(k_p, k_m, rho, hh)

    tiny = 1e-12 * grid.r1_max
    safe_r = rho > tiny
    inv_rho = np.where(safe_r, 1.0 / np.where(safe_r, rho, 1.0), 0.0)
    dhx = np.where(safe_r, dx * inv_rho, ux[None, :])
    dhy = np.where(safe_r, dy * inv_rho, uy[None, :])
    cphi = ux[None, :] * dhx + uy[None, :] * dhy
    sphi = ux[None, :] * dhy - uy[None, :] * dhx

    e_rho = g * (
        tz_src[None, :] * surf["IrhoV"] + th_src[None, :] * cphi * surf["IrhoH"]
    )
    e_phi = g * th_src[None, :] * sphi * surf["IphiH"]
    e_z = g * (tz_src[None, :] * surf["IzV"] - th_src[None, :] * cphi * surf["IrhoV"])
    out = (
        t_obs[:, 0][:, None] * (dhx * e_rho - dhy * e_phi)
        + t_obs[:, 1][:, None] * (dhy * e_rho + dhx * e_phi)
        + t_obs[:, 2][:, None] * e_z
    )
    if past is not None:
        out[past] = 0.0
    return out


def remainder_field_below(obs, src, src_moment, ground_z, k_p, k_m, grid):
    """The below/below remainder as a VECTOR at each observer point:
    (N_obs, 3) complex, summed over sources.

    `remainder_field_proj_below` kept as a vector, the way `_field_point`
    keeps `remainder_field_proj` as one — a complex current moment
    p = I·dl enters through the two bilinears p·d̂ and p×d̂|_z with no
    magnitude/direction split, because a complex horizontal moment has no
    direction to normalize.
    """
    obs = np.asarray(obs, dtype=float)
    src = np.asarray(src, dtype=float)
    p = np.asarray(src_moment, dtype=complex)
    if getattr(grid, "regime", None) != "below":
        raise ValueError(
            "remainder_field_below needs a SommerfeldGridBelow: the "
            "above/above grid tabulates a different surface family over a "
            "different divide-out"
        )
    d_obs = ground_z - obs[:, 2]
    d_src = ground_z - src[:, 2]
    if float(np.min(d_obs)) <= 0.0 or float(np.min(d_src)) <= 0.0:
        raise ValueError(
            "the below/below remainder needs BOTH endpoints strictly below "
            f"ground_z = {ground_z!r}: got min observer depth "
            f"{float(np.min(d_obs)):.6g}, min source depth "
            f"{float(np.min(d_src)):.6g} (a non-positive depth is a point on "
            "or above the interface — that geometry is momwire#524 phase 3)"
        )

    dx = obs[:, 0][:, None] - src[:, 0][None, :]
    dy = obs[:, 1][:, None] - src[:, 1][None, :]
    rho = np.hypot(dx, dy)
    hh = d_obs[:, None] + d_src[None, :]
    r1 = np.sqrt(rho * rho + hh * hh)
    surf = grid.eval(r1, np.arctan2(hh, rho))
    g = divide_out_below(k_p, k_m, rho, hh)

    tiny = 1e-12 * grid.r1_max
    safe_r = rho > tiny
    inv_rho = np.where(safe_r, 1.0 / np.where(safe_r, rho, 1.0), 0.0)
    dhx = np.where(safe_r, dx * inv_rho, 1.0)
    dhy = np.where(safe_r, dy * inv_rho, 0.0)

    cph = p[None, :, 0] * dhx + p[None, :, 1] * dhy
    sph = p[None, :, 0] * dhy - p[None, :, 1] * dhx

    e_rho = g * (p[None, :, 2] * surf["IrhoV"] + cph * surf["IrhoH"])
    e_phi = g * sph * surf["IphiH"]
    e_z = g * (p[None, :, 2] * surf["IzV"] - cph * surf["IrhoV"])

    out = np.empty((obs.shape[0], 3), dtype=complex)
    out[:, 0] = np.sum(dhx * e_rho - dhy * e_phi, axis=1)
    out[:, 1] = np.sum(dhy * e_rho + dhx * e_phi, axis=1)
    out[:, 2] = np.sum(e_z, axis=1)
    return out


def image_coefficient_below(eps_t):
    """A_m = (k_p² − k_m²)/(k_p² + k_m²) = (1 − ε̃)/(1 + ε̃).

    MEASURED, not derived: phase 0 scored all eight combinations of
    {image dyad literal/mirror} × {sign A_m} × {sign of the remainder}
    against the empymod oracle over 170 in-medium points and this one won
    by 420×, with every loser an O(1) failure. It is the negative of the
    ±=+ family's C₂ = (ε̃ − 1)/(ε̃ + 1), which is exactly the kind of
    coincidence a sign scan exists to keep honest.
    """
    eps_t = complex(eps_t)
    return (1.0 - eps_t) / (1.0 + eps_t)
