"""Sommerfeld-integral engine for the NEC-style Sommerfeld/Norton ground.

Implements the ground-remainder Sommerfeld integrals of the NEC-2 theory
manual (docs/nec2_theory_manual.pdf §IV.1–IV.2): the six λ-integrals of
eqs 148–153 with the D₁/D₂ kernels of eqs 154–155, evaluated on the
deformed contours of figs 13–14, and assembled into the four
interpolation surfaces I_ρ^V, I_z^V, I_ρ^H, I_φ^H of eqs 156–159 (with
the analytic R₁ → 0 limits of eqs 169–172). See
docs/sommerfeld-ground-plan.md Phase 1.

Clean-room note: implemented from the public-domain theory-manual
equations only; no GPL Sommerfeld code (nec2c, nec2++/PyNEC) was
consulted. Validation is data-level: the manual's figure extrema
(tests/oracle_sommerfeld_figs.py), closed-form identities, and
nec2c-captured golden impedances.

Conventions (matching momwire and `_ground_refl`):

  e^{+jωt} time dependence; ε̃ = εr − jσ/(ωε₀) with Im(ε̃) ≤ 0 for a
  passive ground; k₂ = free-space wavenumber (real); k₁ = k₂√ε̃ with
  Im(k₁) ≤ 0.

  γᵢ(λ) = (λ² − kᵢ²)^{1/2} with NEC's vertical branch cuts (fig 13:
  downward from +kᵢ, upward from −kᵢ), realized as
  γ = √(−j(λ−k))·√(j(λ+k)) with principal square roots. On the real
  axis this gives the radiation branch γ = +j√(k²−λ²) for |λ| < k, so
  e^{−γ(z+z′)} is the outgoing wave — pinned by the Sommerfeld-identity
  test (the same contours must reproduce e^{−jk₂R}/R exactly).

Geometry per pair: ρ = horizontal distance, h = z + z′ (both source and
observer above the interface, h ≥ 0), R₁ = √(ρ² + h²) = distance from
the image point, θ = atan2(h, ρ). The Bessel (J₀) form of the integrals
is used for ρ < 2h, the Hankel (H₀⁽²⁾) form otherwise (a widened version
of NEC's ρ < h/2 rule — see `_six_integrals`).

All distances are in the length unit implied by k₂ (SI meters when k₂
is rad/m). The C₁ = −jωμ₀/(4πk₂²) unit-dipole normalization of eq 123
is applied with ω = k₂c by default.
"""

import math
import os

import numpy as np

from . import _somm_disk_cache, _times
from ._accel import acc as _acc
from ._cancel import SolveAborted
from ._constants import C_LIGHT
from ._quadrature import leggauss

# Far-pair grid-extent cap, in wavelengths (issue #157). The interpolation
# grid's radius `r1_max` is sized to the geometry's largest image-point
# distance, and grid-fill cost grows ~quadratically in that radius (both the
# radial and, near grazing, the theta node counts scale with it). A wire
# parked hundreds of wavelengths away — the NEC TL-anchor idiom, or any
# genuinely large structure over real ground (rhombics, long-wire arrays) —
# would make construction do millions of oscillatory Sommerfeld integrals and
# effectively hang. Capping the radius bounds that cost: beyond the cap the
# smooth remainder g·surf is a negligible ~1/R1 tail (the space wave, carried
# by the separate reflection-coefficient/image term, dominates and decays no
# faster), so `proj_one`'s existing r1 -> r1_max clamp — g keeps the true
# distance, only the slowly-varying surface amplitude freezes at the cap — is
# an accurate, bounded stand-in for the true far interaction. The 15-lambda
# default is calibrated: the remainder is empirically negligible beyond
# ~3-4 lambda (a 6-lambda long wire, two dipoles 8 lambda apart, and a
# 171-lambda TL anchor over finite ground all give bit-identical impedance
# for every cap >= ~8 lambda vs a 25-lambda grid), so 15 lambda leaves ~4x
# margin and grids any real HF-over-ground structure exactly while bounding
# the pathological remote-wire fill to a few seconds. Overridable via the
# environment for validation/benchmarking.
#
# Addendum (momwire#1258): "negligible" and "accurate" held for the IMPEDANCE
# #157 calibrated on, and for the surfaces at steep angles, but not near
# grazing: along the horizon the reflected space wave cancels the direct one,
# the ground wave is what is left, and the frozen amplitude overstated it by a
# factor growing like R1 (56x at 1000 m in a near-field readout). Past the cap
# the surfaces are no longer frozen but continued by a matched large-R1
# asymptotic (`far_surfaces`, whose block comment has the derivation and the
# measurements). The cap itself, and what it bounds, are unchanged.
_SOMM_R1_CAP_LAMBDA = float(os.environ.get("MOMWIRE_SOMM_R1_CAP_LAMBDA") or "15.0")

# Radius where the grid switches from the near tabulation (NEC fig-12 spacings,
# extent-keyed theta) to a coarse far zone (issue #159). Empirically the fine
# structure of the four surfaces — the lateral-wave interference near grazing —
# lives at moderate R1 (~0.5-3 lambda) and decays beyond: dense scans at
# R1 = 5-10 lambda show a 2.5 deg theta / 0.2 lambda R1 lattice interpolates to
# <= 7e-4 of surface scale for every tested ground (incl. the lossless eps=16
# stress case), vs the <= 2e-3 near-zone bar. Keying the fine spacings to the
# full extent (the pre-#159 layout) made node count grow ~quadratically with
# geometry size for nothing: at the 15-lambda #157 cap the split cuts the fill
# ~7.6x with measured interpolation error identical to the near-keyed grid.
# 4 lambda matches where #157 measured the remainder itself becoming
# negligible, and grids with r1_max <= the split build bit-identically to the
# pre-#159 layout. Overridable for validation (raise it to force the old
# layout on any extent).
#
# Addendum (2026-08-01, issue #161): that "<= 7e-4 for every tested ground"
# reading stands as measured, but for the LOSSLESS eps=16 stress case it was
# measured against a direct evaluation that was itself wrong past R1 ~ 2.84
# lambda at grazing — the fig-14 waypoint had dropped below k1's branch point
# there, and the mis-branched contour returned a nearly flat surface, which a
# coarse lattice of course interpolates well. Against the corrected surface
# the same far lattice reads 2.2e-2 (R1 4-5), 5.7e-2 (5-7) and 9.3e-3 (7-10)
# of scale, all of it at theta < 5 deg; the grid was always this far from the
# truth there, only now it is visible. Lossy grounds are bit-identical before
# and after (10-1.26j: 1.3e-3/1.4e-3/1.5e-3; 3-1.2j: 1.9e-3) and still meet
# the 2e-3 bar, so no spacing is moved here — sizing the far lattice for a
# near-lossless ground at grazing is #159's call, not #161's.
_SOMM_R1_NEAR_LAMBDA = float(os.environ.get("MOMWIRE_SOMM_R1_NEAR_LAMBDA") or "4.0")

# Far-zone lattice (wavelengths / degrees) — see the calibration note above.
# Its theta steps are momwire#2525's (the block below).
_SOMM_DR_FAR_LAMBDA = 0.2

# The outer zones' theta steps, degrees (Steve 12-30, momwire#2525 option 1):
# zone 4 (R1 in [0.2 lambda, r_near], theta >= 30), zone 5 (past r_near,
# theta <= 30) and zone 6 (past r_near, theta >= 30), in `SommerfeldGrid`'s
# numbering. They were 10 / 2.5 / 10. Theta, not R1, limits these zones
# (halving zone 4's dR1 moved nothing), and the 4x4 Lagrange stencil's error
# falls about as dtheta^4. The #2525 gate's known current against its direct
# Sommerfeld integral (soil 13 / 0.005 at 28.57 MHz, through
# `_near_readout.near_field_at`), worst pointwise |d| / max|ref| per band,
# before -> after, and with all three steps at 1 / 0.625 / 1 deg:
#
#   rho 30 m,  h 1.5-2.75 lambda (zone 4)    1.3e-3 -> 1.9e-5   (7.8e-6)
#   rho 30 m,  h 2.75-4.75 lambda (zone 6)   5.6e-4 -> 2.9e-5   (2.9e-6)
#   rho 100 m, h 0.75-4.75 lambda (zone 5)   2.6e-4 -> 2.3e-5   (1.7e-5)
#
# (1.7e-5 is the reference's own floor in Hphi; zone 3, untouched, reads it
# too.) The same table serves the matrix fill, so Sommerfeld Z moves with it,
# each moved golden towards the finer lattice to its printed digit. Cost, one
# thread, an eager fill to 9.3 lambda: average soil at 28.57 MHz 3612 ->
# 5232 nodes, 0.40 -> 0.50 s (7.1 MHz 0.77 -> 0.87 s); sea water at 7.1 MHz
# 6.8 -> 7.0 s, where the steep near band's keyed rows dominate; tables
# 0.23 -> 0.33 MB and 0.52 -> 0.60 MB.
_SOMM_DTH_NEAR_STEEP_DEG = 2.5
_SOMM_DTH_FAR_DEG = 1.25
_SOMM_DTH_FAR_STEEP_DEG = 5.0

# Steep-band R1 node-count cap for the momwire#443 boundary-layer keying:
# its dr never goes below r_break/(cap - 1), so the eps~ -> infinity decks
# (layer ~ 1e-7 lambda) cannot explode the fill. 513 puts the floor at
# ~3.9e-4 lambda, which fully resolves every physical ground (sea water,
# the worst, needs 5e-4).
_SOMM_N0_CAP = 513

# The grazing/steep theta split, degrees, all zones (see the momwire#443
# layout comment in SommerfeldGrid.__init__ for why it sits at 30).
_SOMM_TH_SPLIT_DEG = 30.0

# The near grazing band follows the soil where its fixed lattice (0.01
# lambda, 10 deg) cannot follow the ground (momwire#2298), and nowhere else:
#
# * a layer thinner than one fixed row (1/|k1| < 0.01 lambda: sea water,
#   any eps~ -> infinity deck) takes the steep band's keyed dR1,
#   min(0.01 lambda, max(layer / 4, floor)). A wire a few cm over it reads
#   the grazing band inside the layer (two radials 2 cm up are at
#   theta ~ 0 from each other): surface radials over sea water at 7 MHz
#   were 1.6e-2 off in Zin, 6.7e-6 keyed. This band's dR1 is floored at
#   `_SOMM_GRAZE_DR_FLOOR_LAMBDA` (0.01 lambda / 16), coarser than the steep
#   band's N0_CAP floor, because every row here is paid for on a sea-water
#   fill: measured on those radials, no floor 4.5e-6 (513 rows, the sr32
#   cold ground fill ~19x today's), / 16 6.7e-6 (~1.6x fewer rows), / 8
#   6.0e-5, / 4 2.1e-4; dipoles at 0.01 lambda and the 28 MHz decks were
#   flat to / 8.
# * a ground whose wave is not damped across the band (Im(k1) r_break < 1:
#   a lossless or near-lossless high-eps ground) takes the same keyed dR1
#   and a dtheta of one radian of that wave's phase, 1 / (r_break Re(k1)),
#   never coarser than 10 deg. A lossless eps 80 dipole at 0.01 lambda was
#   8.8e-4 off, 5.9e-5 keyed; theta alone left surface radials at
#   1.5e-4, which is why both axes are keyed.
#
# Every other ground keeps the lattice before, bit for bit, including an
# average soil whose layer / 4 is a little under 0.01 lambda (13 / 0.005 at
# 7 MHz, 0.0093 lambda): keying it moved its decks by 1e-6 to 5e-6 against
# errors of 1e-5 to 1e-4, two better and one worse, so that error is the
# later read-driven step's to resolve. False is the lattice before
# everywhere.
_SOMM_NEAR_GRAZE_KEYED = True

# The near grazing band's keyed dR1 floor, wavelengths (the comment above).
# A lossless eps 80 ground (layer / 4 = 0.0045 lambda) is above it.
_SOMM_GRAZE_DR_FLOOR_LAMBDA = 0.01 / 16.0

# The grazing band's theta node-count cap, the theta twin of `_SOMM_N0_CAP`:
# 1 / (r_break Re(k1)) has no floor as eps~ -> infinity on a lossless
# ground, and the eps_r = 1e12 PEC-limit decks asked for 6e5 theta rows
# (a 28 GB fill). The cap is harmless there: the ground's field falls as
# 1 / sqrt(eps~) towards the PEC image, so what the rows would resolve
# carries almost none of the answer. 13 nodes is a 2.5 deg cell, which
# every lossless ground up to eps_r ~ 330 resolves at its own bound, four
# times water's 80 (which takes 7). Each node costs the PEC-limit decks
# fill time (test_282 with eps_r 1e6 and 1e12: 1.2 s before #2298, 2.7 s
# at 4 nodes, 6.5 s at 13, 14 s at 31), which is why it is not finer.
_SOMM_NTH0_CAP = 13

# The lattice's generation, carried in every disk key of the above masters
# (`_layout_key`, and the executable's store), so a table filled on another
# lattice is never read as this one: 1 was the layout before momwire#2298,
# 2 the soil-keyed grazing band, 3 momwire#2525's outer theta steps. Bump it
# with any layout change.
_SOMM_GRID_LAYOUT = 3

# Frequency-axis grid reuse (issue #159, phase 2). In wavelength coordinates
# the four surfaces obey S = omega * mu * G(eps_t; R1/lambda, theta): omega
# and mu enter iv_surfaces_direct only through the linear eq-123
# normalization C1, and the measured k2-scaling at omega = k2*c is exactly
# linear. Every lattice parameter (cap, beat keying, dth2, far spacings) is
# lambda-proportional too, so one normalized master fill serves any
# frequency via a coordinate scale plus one scalar multiply. The only true
# frequency dependence left is eps_t = eps_r - j*sigma/(omega*eps0), whose
# imaginary part drifts ~1/omega across a sweep — so Im(eps_t) is served from
# a geometric LADDER of rungs (momwire#159 phase 2), and since momwire#902 a
# query BETWEEN two rungs is the linear blend of the masters at both, filled
# on ONE shared lattice, rather than the nearest rung alone:
#
#   step 1 % , nearest rung (before #902)   worst offset 0.5 %   error 2.0e-3
#   step 20 %, blend of the bracketing pair  worst = midpoint     error 2.2e-3
#   step 10 %, blend                         "                    error 5.7e-4
#   step 5 %,  blend                         "                    error 1.5e-4
#   step 2 %,  blend (since momwire#2298)    "                    error 2.4e-5
#
# (max over every lattice node, per surface relative to its own scale, soil
# eps_r 20 / sigma 0.0303 at 14 MHz, r1 = 1 lambda — the #902 study; average
# soil at 7 MHz reads 3.1e-4 at 10 % and 1.35e-5 at 2 %.) The blend's error
# is second order in the rung spacing where the snap's is first order. #902
# took 10 %: 3.4x more accurate than the 1 % snap with a tenth of the rungs.
# momwire#2298 took 2 %, because the 10 % blend's node error reached Zin
# where the rest of the grid had been converged below it. Zin against the
# exact fill (step 0), 17 invented decks (radials, low dipoles, elevated
# radials, inverted L; soils 13/0.005, 5/0.001, sea; 7 and 28 MHz), both
# bases alike: 10 % reads 1.3e-7 to 6.4e-4 (a 0.01-lambda dipole over sea;
# 4.5e-5 to 5.3e-5 for low dipoles over average soil), 5 % 1.6e-8 to 7.8e-5, 2 % 2.9e-9
# to 2.9e-5. A sweep still pays a pair's two fills at its first point and
# then one fill per rung crossing, and that is what 2 % costs: a 31-point
# cold sweep over 7.0-7.3 MHz (4.2 %) on average soil fills 6 masters where
# 10 % filled 2 — 32 surface radials 13.6 -> 28.7 s wall, a 0.01-lambda
# dipole 0.41 -> 0.60 s (razor2p exe, Haswell, 8 threads, empty store); a
# warm store pays none of it. Re(eps_t) does not move with frequency and
# is ~8x more sensitive, so it is keyed exactly. Set the env override to 0
# to disable the ladder (exact fill per eps_t). Wide multi-octave sweeps
# still fill per rung pair — Im genuinely changes several-fold there; that is
# physics, not caching.
#
# The two masters of a pair share a lattice keyed at the pair's DEMANDING
# rung (the larger |Im|, i.e. the larger |k1|: the near-interface layer 1/|k1|
# and the lateral-wave beat 2 pi/|k1 - k2| both key the spacing DOWN as |k1|
# grows), so the blend is elementwise on identical node sets and no
# resampling error enters. A rung therefore has one master per pair it
# belongs to, keyed (rung, lattice rung): a sweep that straddles a rung pays
# four fills rather than three, once. That cost was preferred to resampling
# the neighbour's master, which would put a second interpolation under the
# blend.
_SOMM_EPS_IM_BUCKET = float(os.environ.get("MOMWIRE_SOMM_EPS_IM_BUCKET") or "0.02")

# The r1 bucket is taken with this much SLACK above the geometry's own r1/lambda
# (momwire#902): a sweep moves r1/lambda upward with frequency, and a geometry
# sitting just under a 1.25^n edge crossed it mid-band and refilled (Bydipole1
# at 14.307 MHz, one of the five stalls). A grid tabulated to the next bucket
# serves any smaller r1 with the same accuracy, so the only cost of the slack
# is the occasional one-bucket-larger fill (measured +10 % at 1 -> 1.25 lambda),
# and a sweep narrower than the slack never straddles an edge. Env override.
_SOMM_R1_SWEEP_SLACK = float(os.environ.get("MOMWIRE_SOMM_R1_SWEEP_SLACK") or "0.05")

# Reference scales the normalized masters are filled at (lambda_ref = 1).
_K2_REF = 2.0 * np.pi

_C_LIGHT = C_LIGHT  # momwire#456: one owner, in `momwire._constants`
_MU0 = 4e-7 * np.pi

# Gauss–Legendre rule shared by all contour sections.
_GAUSS_N = 24
_GX, _GW = (np.array(a) for a in leggauss(_GAUSS_N))

# Recursion cap for the adaptive sections (branch-point neighborhoods).
_ADAPT_DEPTH = 14


def max_image_distance(seg_l, seg_r, ground_z, chunk_rows=None):
    """Grid-sizing radius for a Sommerfeld build: the largest obs-to-image
    -point distance over every pair of segment ENDPOINTS (issue #331).

    Four call sites (`BSplineSolver._Z_sommerfeld_remainder`,
    `._Q_sommerfeld_remainder_enrich`, `HMatrixSolver._somm_nodes`,
    `SinusoidalGalerkinSolver._field_tensor_sommerfeld_remainder`) all sized
    their grid the same way: the obs-to-image distance is convex in the two
    segment parameters, so its max over all pairs is attained at endpoint
    pairs, and `ex = concat(seg_l, seg_r)` is the `2N` real+image endpoint
    set (image = the same points, reflected through `ground_z` inside the
    distance formula below). This is that one shared computation, INCLUDING
    the `* 1.001` grid-oversize fudge every site applied before handing the
    result to `_somm_grid` / `get_grid` — the return value is exactly what
    the deleted `r1_max = ...` line produced, no more.

    Row-chunks the endpoint axis instead of materializing the full
    `(2N, 2N)` distance matrix (a ~160-190 byte/pair transient that peaked
    ~4 GB at N=4,700 — issue #331). This is exact, not an approximation:
    max is order- and grouping-insensitive over non-NaN reals (these
    distances are sums of squares under a sqrt, so never NaN), so
    accumulating `r1 = max(r1, chunk.max())` over row bands is bit-identical
    to the single full-matrix `.max()` it replaces.

    `chunk_rows` bounds the transient at a few MB regardless of N: for `n`
    distinct endpoints, one row-chunk of `rows` rows allocates O(1) `(rows, n)`
    float64 arrays (dxe/dye/hze plus their squares, sum, and sqrt) at 8
    bytes each. The default `rows = max(1, 4_000_000 // (16 * n))` caps a
    single `(rows, n)` array at `rows * n * 8 <= 2 MB`, so the handful of
    such arrays alive at once stays a few MB total — far below the old
    `8 * (2N)**2` full-matrix transient. Pass an explicit value to force a
    particular chunking (e.g. to exercise a partial tail chunk in tests).
    """
    ex = np.concatenate([seg_l, seg_r])
    if ex.shape[0] == 0:
        return 0.0
    # Three exact reductions of the same max (each preserves the winning
    # value bit for bit, so the grid this sizes does not move):
    # * a joined wire's segments share endpoints, and a max over a set does
    #   not see repeats -- so the scan runs over the DISTINCT endpoints
    #   (about half of 2N on a meshed wire, a quarter of the pairs);
    # * the pair value is bit-symmetric (dx, dy only change sign before
    #   squaring; hz is one commutative add), so each row band scans only
    #   the columns from its own first row on -- every pair with j < i0 was
    #   met as (j, i) by an earlier band;
    # * sqrt is correctly rounded and monotone, so the max of the roots is
    #   the root of the max, taken once.
    ex = np.unique(ex, axis=0)
    n = ex.shape[0]
    x = ex[:, 0]
    y = ex[:, 1]
    z = ex[:, 2]
    if chunk_rows is None:
        chunk_rows = max(1, 4_000_000 // (16 * n))
    s2 = 0.0
    for i0 in range(0, n, chunk_rows):
        i1 = min(i0 + chunk_rows, n)
        dxe = x[i0:i1, None] - x[None, i0:]
        dye = y[i0:i1, None] - y[None, i0:]
        hze = (z[i0:i1, None] - ground_z) + (z[None, i0:] - ground_z)
        chunk_max = float((dxe * dxe + dye * dye + hze * hze).max())
        if chunk_max > s2:
            s2 = chunk_max
    return float(np.sqrt(s2)) * 1.001


def _gamma(lam, k):
    """(λ² − k²)^{1/2} with vertical cuts down from +k / up from −k."""
    return np.sqrt(-1j * (lam - k)) * np.sqrt(1j * (lam + k))


def _d12(lam, k1, k2):
    """NEC eqs 154–155 kernels (the 2s of eqs 141–142 are inside)."""
    g1 = _gamma(lam, k1)
    g2 = _gamma(lam, k2)
    k1s = k1 * k1
    k2s = k2 * k2
    # Over one denominator each (momwire#2309). The two-term spelling,
    # 2/(γ₁+γ₂) − 2k₂²/(γ₂(k₁²+k₂²)) and 2/(k₁²γ₂+k₂²γ₁) − 2/(γ₂(k₁²+k₂²)),
    # subtracts two ~1/λ terms whose difference is O(1/λ³), losing (λ/k)²
    # digits where the contour reaches λ ~ 1/R₁. γᵢ² = λ² − kᵢ² on any branch
    # gives γ₂ − γ₁ = (k₁² − k₂²)/(γ₁ + γ₂), and then nothing cancels.
    den1 = (g1 + g2) * (g2 * (k1s + k2s))
    num1 = k1s * g2 - k2s * g1
    d1 = (num1 + num1) / den1
    n2 = k2s * (k1s - k2s)
    d2 = (n2 + n2) / (den1 * (k1s * g2 + k2s * g1))
    return d1, d2, g2


_jv_bound = None


def _jv():
    """scipy.special.jv, bound on first use (momwire#1494). `_bessel_j0_j1x`
    runs ~16,000 times in a buried deck's Python-route solve, so it reads a
    module global instead of paying an import statement on every call. The name
    is lower case on purpose: `_somm_disk_cache.state_tag` hashes every UPPER
    case constant of this module, and a binding that moves with call history
    would move the cache key."""
    global _jv_bound
    if _jv_bound is None:
        from scipy.special import jv

        _jv_bound = jv
    return _jv_bound


def _bessel_j0_j1x(x):
    """(J₀(x), J₁(x)/x) with a series switch at small |x| (ρ → 0 safe)."""
    jv = _jv_bound or _jv()
    x = np.asarray(x, dtype=np.complex128)
    small = np.abs(x) < 1e-6
    xs = np.where(small, 1.0, x)
    j0 = np.where(small, 1.0 - 0.25 * x * x, jv(0, xs))
    j1x = np.where(small, 0.5 - x * x / 16.0, jv(1, xs) / xs)
    return j0, j1x


def _integrand_six(lam, rho, h, k1, k2, form):
    """The six λ-integrands of NEC eqs 148–153, stacked (6, n):

      0: ∂²V′₂₂/∂ρ²      [D₂ e^{−γ₂h} J₀″(λρ) λ³,  J₀″ = J₁/x − J₀]
      1: ∂²V′₂₂/∂z²      [D₂ γ₂² e^{−γ₂h} J₀ λ]
      2: ∂²V′₂₂/∂ρ∂z     [+D₂ γ₂ e^{−γ₂h} J₁ λ²,   J₀′ = −J₁]
      3: (1/ρ)∂V′₂₂/∂ρ   [−D₂ e^{−γ₂h} (J₁/x) λ³]
      4: V′₂₂            [D₂ e^{−γ₂h} J₀ λ]
      5: U′₂₂            [D₁ e^{−γ₂h} J₀ λ]

    `form` = "J" (Bessel, integrate 0→∞) or "H" (Hankel, ½H₀⁽²⁾ for J₀
    over the full fig-14 contour). Identity 0 + 3 + λ²·4 = 0 (Laplacian
    of J₀) holds pointwise and is unit-tested.
    """
    from scipy.special import hankel2

    lam = np.asarray(lam, dtype=np.complex128)
    d1, d2, g2 = _d12(lam, k1, k2)
    e = np.exp(-g2 * h)
    x = lam * rho
    if form == "J":
        b0, b1x = _bessel_j0_j1x(x)
    else:
        b0 = 0.5 * hankel2(0, x)
        b1x = 0.5 * hankel2(1, x) / x
    l2 = lam * lam
    l3 = l2 * lam
    common = d2 * e
    return np.stack(
        [
            common * (b1x - b0) * l3,
            common * g2 * g2 * b0 * lam,
            common * g2 * (b1x * x) * l2,
            -common * b1x * l3,
            common * b0 * lam,
            d1 * e * b0 * lam,
        ]
    )


def _gauss_segment(f, z0, z1):
    """∫ f over the straight segment z0→z1, f returning (6, n)."""
    mid = 0.5 * (z0 + z1)
    half = 0.5 * (z1 - z0)
    nodes = mid + half * _GX
    return f(nodes) @ (_GW * half)


def _adaptive_segment(f, z0, z1, rtol, depth=_ADAPT_DEPTH, whole=None):
    """Recursive bisection Gauss quadrature on z0→z1 (vector-valued).

    The tolerance is RELATIVE to the local segment magnitude: near the
    small-|λρ| part of the Hankel contour the integrand reaches ~1/(k₂ρ)²
    (canceled by neighboring sections down to the ~C₃/R₁ answer), so an
    absolute target is unreachable there while a relative one keeps the
    post-cancellation error at ~rtol·(peak/answer) — set rtol accordingly
    small (1e−11 leaves ~1e−7 after a 1e4 cancellation).
    """
    if whole is None:
        whole = _gauss_segment(f, z0, z1)
    mid = 0.5 * (z0 + z1)
    left = _gauss_segment(f, z0, mid)
    right = _gauss_segment(f, mid, z1)
    better = left + right
    err = np.max(np.abs(better - whole))
    scale = np.max(np.abs(better))
    if depth <= 0 or err <= rtol * max(scale, 1e-300):
        return better
    return _adaptive_segment(f, z0, mid, rtol, depth - 1, left) + _adaptive_segment(
        f, mid, z1, rtol, depth - 1, right
    )


def _tail(f, z0, direction, panel, rtol, ref_scale, panel0=None, max_panels=800):
    """Panel-by-panel tail ∫ from z0 toward `direction`·∞; stops when two
    consecutive panels are below rtol·scale.

    `panel` is the asymptotic panel length (0.2π/max(ρ,h) resolves the
    Bessel/exponential oscillation out there). At small R₁ that length is
    enormous compared to the k-scale structure near the tail's start, so
    the first panels ramp geometrically from `panel0` (≈ the k-scale) up
    to `panel` — a single Gauss rule leaping from |λ| ~ k to ~1/R₁ was
    the dominant Hankel-form error at R₁ ≲ 1e−3 wavelengths. Decay along
    NEC's tail directions is exponential (rate ≥ ~R₁ per unit |λ|
    relative to `panel`), so plain summation converges without Shanks
    acceleration."""
    total = 0.0
    quiet = 0
    z = z0
    step = panel if panel0 is None else min(panel0, panel)
    for _ in range(max_panels):
        z_next = z + step * direction
        contrib = _gauss_segment(f, z, z_next)
        total = total + contrib
        z = z_next
        step = min(2.0 * step, panel)
        scale = max(np.max(np.abs(total)), ref_scale)
        contrib_max = np.max(np.abs(contrib))
        # `== 0.0` matters: at eps_t = 1 the integrands are identically
        # zero and `0 < rtol * 0` would never trip the quiet counter,
        # burning all max_panels on an exactly-zero tail.
        if contrib_max == 0.0 or contrib_max < rtol * scale:
            quiet += 1
            if quiet >= 2:
                break
        else:
            quiet = 0
    return total


def _tail_pair(f, head, right, left, panel, rtol, max_panels=800):
    """The Hankel contour's head plus its two tails, `right` and `left` each a
    (start, direction, first step); returns head + ∫right − ∫left.

    The head peaks at ~1/(kρ²) while the answer is ~1/R₁, so the tails cancel
    a factor ~1/(kR₁) of it, and `_tail`'s stop at rtol × the head's peak
    leaves rtol/(kR₁) of the answer behind (momwire#2477: 3.7 digits at
    rtol 1e−6, R₁ = 1e−5 λ). Both tails therefore march together against
    their joint sum, which IS the answer once they have cancelled the head: a
    tail steps while either of its last two panels is over rtol × that sum.

    The scale is capped at `_tail`'s own max(head, tail): a tail never stops
    earlier than it would alone, and where nothing cancels it stops at the
    same panel."""
    ref = np.max(np.abs(head))
    z = [right[0], left[0]]
    direction = (right[1], left[1])
    step = [min(right[2], panel), min(left[2], panel)]
    tails = [0.0, 0.0]
    last = [(np.inf, np.inf), (np.inf, np.inf)]
    live = [True, True]
    total = head
    for _ in range(max_panels):
        for i in (0, 1):
            if live[i]:
                z_next = z[i] + step[i] * direction[i]
                contrib = _gauss_segment(f, z[i], z_next)
                tails[i] = tails[i] + contrib
                z[i] = z_next
                step[i] = min(2.0 * step[i], panel)
                last[i] = (last[i][1], np.max(np.abs(contrib)))
        total = head + tails[0] - tails[1]
        joint = np.max(np.abs(total))
        for i in (0, 1):
            scale = min(joint, max(np.max(np.abs(tails[i])), ref))
            worst = max(last[i])
            live[i] = worst != 0.0 and worst >= rtol * scale
        if not (live[0] or live[1]):
            break
    return total


def _tail_first_step(p0, z, k1, k2):
    """A Hankel tail's first step: `p0`, cut to the distance from its start
    `z` to the nearest singular point of the integrand, {k₁, k₂, 0}
    (momwire#2309). Waypoint d sits ~1.6 % of |k₁| from the k₁ branch point,
    and one 24-point rule 0.5·kmax long beside it was the Hankel form's 1/R₁
    error floor (integrands 0 and 3 carry H₁⁽²⁾(x)/x ~ 1/x²). The doubling
    ramp in `_tail_pair` takes it from there."""
    return min(p0, abs(z - k1), abs(z - k2), abs(z))


def _six_integrals(eps_t, k2, rho, h, rtol=1e-9, form=None):
    """Evaluate the six integrals at one (ρ, h) pair; returns (6,) complex.

    Contour selection: Bessel form (fig 13) for ρ < 2h — a widened
    version of the manual's ρ < h/2 rule, see the inline comment — and
    the Hankel form (fig 14) otherwise. `form` ("J"/"H") overrides the
    rule where both converge — the cross-form agreement test uses it.
    """
    eps_t = complex(eps_t)
    if eps_t == 1.0:
        # Free space: D1 = D2 = 0 identically. Short-circuit rather than
        # integrate ulp noise (whose relative convergence test never
        # trips — the tails would burn max_panels on ~1e-16 values).
        return np.zeros(6, dtype=np.complex128)
    k2 = float(k2)
    k1 = k2 * np.sqrt(eps_t)
    if k1.imag > 0:
        k1 = np.conj(k1)
    rho = float(rho)
    h = float(h)
    if rho < 0 or h < 0 or (rho == 0.0 and h == 0.0):
        raise ValueError(f"need rho, h >= 0 and R1 > 0, got {(rho, h)!r}")

    scale = max(rho, h)
    panel = 0.2 * np.pi / scale
    kmax = max(abs(k1), k2)
    # Contour landmarks never need to chase branch points the integrand
    # can't reach: e^{-gamma_2 h} / the Hankel tail kill everything beyond
    # ~50/scale, so for enormous |k1| (PEC-limit eps ~ 1e16) the k1-shaped
    # waypoints cap there. Any cut crossing past the cap sits between two
    # numerical zeros. No-op for physical grounds (|k1| <~ 10 k2).
    # The fig-13 end-of-adaptive landmark below takes this as-is (its
    # horizontal tail runs ABOVE both downward cuts and so cannot cross
    # one); the fig-14 waypoint d needs a branch-point-aware version of
    # the same cap — see the block before `d` is chosen (issue #161).
    kcap = 1.2 * k2 + 50.0 / scale
    kmax_eff = min(kmax, kcap)
    qtol = min(rtol, 1e-11)  # per-segment relative tolerance

    # The Bessel form has no λρ → 0 pole; its horizontal tail decays like
    # e^{−λh} with |J₀| bounded by e^{Im λ·ρ} ≤ e^{ρ/h}, so it converges
    # for any ρ ≲ h at ~48·ρ/h panels. Widen NEC's ρ < h/2 rule to
    # ρ < 2h to shrink the Hankel region (whose small-|λρ| cancellation
    # costs accuracy at very small R₁); both forms are unit-tested to
    # agree in the overlap band.
    use_bessel = rho < 2.0 * h if form is None else form == "J"
    if use_bessel:

        def f(lam):
            return _integrand_six(lam, rho, h, k1, k2, "J")

        # Fig 13: 0 → p(1+j) diagonal, then horizontal at Im λ = p. The
        # horizontal passes above the k₂/k₁ cuts (they run downward);
        # adaptive quadrature to past the branch points, then panel tail.
        p = min(1.0 / rho if rho > 0 else np.inf, 1.0 / h)
        brk = p * (1.0 + 1.0j)
        end_adapt = 1.3 * kmax_eff + 3.0 * p + 1.0j * p
        total = _adaptive_segment(f, 0.0 + 0.0j, brk, qtol)
        if end_adapt.real > brk.real:
            total = total + _adaptive_segment(f, brk, end_adapt, qtol)
            tail_start = end_adapt
        else:
            tail_start = brk
        total = total + _tail(
            f, tail_start, 1.0 + 0.0j, panel, rtol, np.max(np.abs(total))
        )
        return total

    def f(lam):
        return _integrand_six(lam, rho, h, k1, k2, "H")

    # Fig 14 contour. Tail slope matches the steepest-descent direction
    # λᵢ/λᵣ = ∓ρ/h; waypoints from the manual (p. 52–53).
    r1 = np.hypot(rho, h)
    dir_right = (h - 1.0j * rho) / r1
    dir_left = (-h - 1.0j * rho) / r1
    a = -0.4j * k2
    b = (0.6 + 0.2j) * k2
    c = (1.02 + 0.2j) * k2
    # Waypoint d, where the run turns into the descending tail. It has to
    # clear the k₁ branch point: γ₁'s cut runs straight DOWN from +k₁, so a
    # d left of k₁.real starts the tail on the far side of that cut and
    # γ₁ flips sign over the live part of the contour. The `kcap` cap above
    # is keyed to max(ρ, h) and at grazing that falls below k₁ — issue #161,
    # an isolated jump of ~1.2e−1 of scale (lossless εr=16, θ = 0.5°) at the
    # R₁ where kcap crosses k₁.real, and the capped side is the wrong one
    # (contours with d.real from 1.01·k₁ to 1.5·k₁ agree to ~1e−11).
    #
    # Capping short of k₁ is only safe once its neighborhood is numerically
    # dead. What the a→d run carries there is e^{−γ₂h}·H₀⁽²⁾(λρ) ~
    # e^{−(k₁ᵣh − k₁ᵢρ)}: along the real axis H₀⁽²⁾ merely oscillates, so
    # the decay is keyed to h alone, plus (for a lossy ground) the depth of
    # the branch point below the axis. Measured across εr = 16/100/1e4 and
    # 10−1.26j/81−9000j, that exponent tracks the capped contour's error to
    # within an O(1) prefactor: ≥ 50 puts it at the quadrature floor.
    #
    # The one case that stays capped while live is a PEC-limit ε (~1e16) at
    # h → 0: chasing a branch point out to |k₁| costs ~|k₁|ρ/2π oscillations
    # on c→d and the adaptive bisection bottoms out at 2^14 panels, so
    # |k₁| > 200·k₂ (|ε̃| > 4e4 — past any physical ground, sea water
    # included at |k₁| ≈ 95·k₂) keeps the old cap. There the whole ground
    # remainder is ~1/√ε of the image term, so the residual is invisible.
    k1_dead = k1.real * h - k1.imag * rho >= 50.0
    if k1_dead or abs(k1) > 200.0 * k2:
        cap_d = kcap
    else:
        cap_d = max(kcap, 1.01 * k1.real)
    if 1.01 * k1.real <= cap_d:
        d = 1.01 * k1.real + 0.99j * max(k1.imag, -cap_d)
    else:
        d = cap_d + 0.0j
    if d.real < 1.1 * k2:
        d = 1.1 * k2 + 1.0j * d.imag

    total = _adaptive_segment(f, a, b, qtol)
    total = total + _adaptive_segment(f, b, c, qtol)
    total = total + _adaptive_segment(f, c, d, qtol)
    p0 = 0.5 * kmax
    # The left tail runs −∞ → a on the contour; _tail_pair integrates outward
    # from a, so its contribution enters with a minus sign.
    return _tail_pair(
        f,
        total,
        (d, dir_right, _tail_first_step(p0, d, k1, k2)),
        (a, dir_left, _tail_first_step(p0, a, k1, k2)),
        panel,
        rtol,
    )


_FORM_CODE = {None: 0, "J": 1, "H": 2}

# momwire#1441 step 3: the C++ integrand runs four contour nodes at a time, the
# same floats as its scalar walk (tests/test_somm_lanes_1441.py). False passes
# `lanes=False`, the reference; tests flip it, nothing else should.
_SIX_LANES = True


def _six_integrals_batch(eps_t, k2, rho, h, rtol=1e-9, form=None, cancel_flag=0):
    """`_six_integrals` over parallel (ρ, h) arrays; returns (n, 6) complex.

    Routes through the C++ accelerator (`somm_six_integrals_batch`,
    OpenMP across nodes) when it is loaded and falls back to the Python
    per-node loop otherwise — same contours, same 24-point Gauss rule,
    cross-checked in tests/test_sommerfeld_accel.py.

    `cancel_flag` is a raw int32 address in the C++ kernels' convention
    (0 = no cancellation; see `CancelToken.ptr`): the kernel polls it per
    node and raises `SolveAborted`, and the Python fallback loop polls
    the same address so cancellation behaves identically on both paths.
    """
    rho = np.ascontiguousarray(rho, dtype=float).ravel()
    h = np.ascontiguousarray(h, dtype=float).ravel()
    eps_t = complex(eps_t)
    if eps_t == 1.0:
        return np.zeros((rho.size, 6), dtype=np.complex128)
    if _acc is not None and hasattr(_acc, "somm_six_integrals_batch"):
        kw = (
            {}
            if _SIX_LANES or not hasattr(_acc, "somm_six_lanes_1441")
            else {"lanes": False}
        )
        return _acc.somm_six_integrals_batch(
            eps_t,
            float(k2),
            rho,
            h,
            float(rtol),
            _FORM_CODE[form],
            int(cancel_flag),
            **kw,
        )
    flag = None
    if cancel_flag:
        import ctypes

        flag = ctypes.cast(int(cancel_flag), ctypes.POINTER(ctypes.c_int32))
    out = np.empty((rho.size, 6), dtype=np.complex128)
    for i in range(rho.size):
        if flag is not None and flag.contents.value:
            raise SolveAborted()
        out[i] = _six_integrals(eps_t, k2, rho[i], h[i], rtol, form)
    return out


def _c1(k2, omega, mu):
    """NEC eq 123 normalization for a unit current moment Iℓ = 1."""
    return -1j * omega * mu / (4.0 * np.pi * k2 * k2)


def _limits_r1_zero(eps_t, k2, theta, omega, mu):
    """Analytic R₁ → 0 surface limits, NEC eqs 169–172."""
    eps_t = complex(eps_t)
    theta = np.asarray(theta, dtype=float)
    k1s = k2 * k2 * eps_t
    k2s = k2 * k2
    c1 = _c1(k2, omega, mu)
    c2 = (k1s - k2s) / (k1s + k2s)
    c3 = k2s * (k1s - k2s) / (k1s + k2s) ** 2
    s = np.sin(theta)
    co = np.cos(theta)
    # (1 − sinθ)/cosθ and (1 − sinθ)/cos²θ, θ → π/2 limits 0 and 1/2.
    near = np.abs(co) < 1e-8
    co_safe = np.where(near, 1.0, co)
    q1 = np.where(near, 0.0, (1.0 - s) / co_safe)
    q2 = np.where(near, 0.5, (1.0 - s) / (co_safe * co_safe))
    return {
        "IrhoV": c1 * c3 * k1s * q1,
        "IzV": np.full_like(q1, c1 * c3 * k1s, dtype=np.complex128),
        "IrhoH": c1 * k2s * (c2 - c3 + c3 * q2),
        "IphiH": -c1 * k2s * (c2 - c3 * q2),
    }


def iv_surfaces_direct(
    eps_t, k2, R1, theta, rtol=1e-9, omega=None, mu=_MU0, cancel_flag=0
):
    """Direct (no-grid) evaluation of the four NEC interpolation surfaces
    I_ρ^V, I_z^V, I_ρ^H, I_φ^H (eqs 156–159) at points (R₁, θ).

    R₁ in the length unit of 1/k₂; θ = atan2(z+z′, ρ) in radians,
    0 ≤ θ ≤ π/2. Returns a dict of complex arrays shaped like R₁.
    Unit dipole moment; ω defaults to k₂·c (SI).

    This is the Phase 2 grid's fill function and the tests' oracle
    hook — O(ms) per point, not for per-pair use in assembly.
    """
    if omega is None:
        omega = k2 * _C_LIGHT
    R1 = np.asarray(R1, dtype=float)
    theta = np.asarray(theta, dtype=float)
    R1b, thb = np.broadcast_arrays(R1, theta)
    out_shape = R1b.shape
    R1f = R1b.ravel()
    thf = thb.ravel()

    eps_t = complex(eps_t)
    k1s = k2 * k2 * eps_t
    k2s = k2 * k2
    c1 = _c1(k2, omega, mu)

    keys = ("IrhoV", "IzV", "IrhoH", "IphiH")
    out = {kk: np.zeros(R1f.shape, dtype=np.complex128) for kk in keys}

    zero = R1f == 0.0
    if np.any(zero):
        lim = _limits_r1_zero(eps_t, k2, thf[zero], omega, mu)
        for kk in keys:
            out[kk][zero] = lim[kk]

    nz = np.nonzero(~zero)[0]
    if nz.size:
        r1 = R1f[nz]
        rho = np.maximum(r1 * np.cos(thf[nz]), 0.0)
        h = np.maximum(r1 * np.sin(thf[nz]), 0.0)
        six = _six_integrals_batch(eps_t, k2, rho, h, rtol, cancel_flag=cancel_flag)
        v_rr, v_zz, v_rz, v_r1, v, u = six.T
        phase = r1 * np.exp(1j * k2 * r1)
        out["IrhoV"][nz] = c1 * phase * k1s * v_rz
        out["IzV"][nz] = c1 * phase * k1s * (v_zz + k2s * v)
        out["IrhoH"][nz] = c1 * phase * k2s * (v_rr + u)
        out["IphiH"][nz] = -c1 * phase * k2s * (v_r1 + u)

    return {kk: out[kk].reshape(out_shape) for kk in keys}


def greens_free_space_check(k2, rho, h, form, rtol=1e-9):
    """Contour/branch self-test: ∫₀^∞ (λ/γ₂) e^{−γ₂h} J₀(λρ) dλ over the
    module's own contours must equal the Sommerfeld identity value
    e^{−jk₂R}/R. `form` picks the fig-13 ("J") or fig-14 ("H") path
    regardless of the ρ < h/2 production rule, so both machines are
    testable on overlapping points. Returns (numeric, exact).
    """
    from scipy.special import hankel2

    k2 = float(k2)
    rho = float(rho)
    h = float(h)
    r = np.hypot(rho, h)

    def f6(lam):
        lam = np.asarray(lam, dtype=np.complex128)
        g2 = _gamma(lam, k2)
        x = lam * rho
        if form == "J":
            b0, _ = _bessel_j0_j1x(x)
        else:
            b0 = 0.5 * hankel2(0, x)
        val = (lam / g2) * np.exp(-g2 * h) * b0
        return np.stack([val] * 6)

    scale = max(rho, h)
    panel = 0.2 * np.pi / scale
    if form == "J":
        p = min(1.0 / rho if rho > 0 else np.inf, 1.0 / h, 10.0 * k2)
        brk = p * (1.0 + 1.0j)
        end_adapt = 1.3 * k2 + 3.0 * p + 1.0j * p
        total = _adaptive_segment(f6, 0.0 + 0.0j, brk, rtol)
        if end_adapt.real > brk.real:
            total = total + _adaptive_segment(f6, brk, end_adapt, rtol)
            start = end_adapt
        else:
            start = brk
        total = total + _tail(f6, start, 1.0 + 0.0j, panel, rtol, np.max(np.abs(total)))
    else:
        dir_right = (h - 1.0j * rho) / r
        dir_left = (-h - 1.0j * rho) / r
        a = -0.4j * k2
        b = (0.6 + 0.2j) * k2
        c = (1.02 + 0.2j) * k2
        d = 1.3 * k2 + 0.0j
        total = _adaptive_segment(f6, a, b, rtol)
        total = total + _adaptive_segment(f6, b, c, rtol)
        total = total + _adaptive_segment(f6, c, d, rtol)
        ref = np.max(np.abs(total))
        total = total + _tail(f6, d, dir_right, panel, rtol, ref, panel0=0.5 * k2)
        total = total - _tail(f6, a, dir_left, panel, rtol, ref, panel0=0.5 * k2)

    exact = np.exp(-1j * k2 * r) / r
    return complex(total[0]), complex(exact)


# ---------------------------------------------------------------------------
# Past the grid: the large-R1 ground remainder (momwire#1258)
# ---------------------------------------------------------------------------
#
# The grid stops at `r1_max` (at most `_SOMM_R1_CAP_LAMBDA` wavelengths, #157),
# and until momwire#1258 a query past it read the surfaces FROZEN at the edge.
# That is harmless at steep angles, where each surface has already settled to
# its geometric-optics value by 15 lambda, and wrong near grazing, where it
# has not: along the horizon the reflected space wave cancels the direct one
# and what is left is the ground wave, which the frozen edge overstates by
# a factor growing like R1 (56x at 1000 m on the #1257 test bed). Raising the
# cap does not help -- the fill cost grows like the radius squared, and the
# Hankel-form contour of `_six_integrals` loses the answer to cancellation
# past ~20 lambda (its waypoints sit at Im(lambda) = 0.2 k2, and
# |H0(2)(lambda rho)| grows like e^{0.2 k2 rho}).
#
# Past the edge the surfaces are therefore evaluated asymptotically, from the
# same integrals, by the modified saddle-point method (Felsen & Marcuvitz,
# "Radiation and Scattering of Waves", 1973, sec. 4.4; Banos, "Dipole
# Radiation in the Presence of a Conducting Half-Space", 1966, ch. 3). Write
# the six eqs 148-153 integrands' spectral factors through the plane-wave
# Fresnel coefficients (e^{+jwt}, gamma = (lambda^2 - k^2)^{1/2}):
#
#     D1 * gamma2 = R_TE + C2,        R_TE = (g2 - g1) / (g2 + g1)
#     D2 * gamma2 = (R_TM - C2) / k1^2,
#                   R_TM = (k1^2 g2 - k2^2 g1) / (k1^2 g2 + k2^2 g1)
#
# and change variable to the complex angle alpha, lambda = k2 cos(alpha),
# gamma2 = j k2 sin(alpha). The exponent -gamma2 h - j lambda rho becomes
# -j k2 R1 cos(alpha - theta): one saddle, at alpha = theta. Three pieces,
# each with its limit stated:
#
#  1. The saddle (geometric optics): each integral -> f(theta) e^{-jkR1}/R1,
#     f the spectral factor times its derivative multiplier (d/drho -> -j
#     lambda, d/dz -> -gamma2) at the saddle. Exact to O(1/(k2 R1)), and the
#     Sommerfeld identity makes it exact for a constant f.
#  2. The pole of R_TM (the Sommerfeld/Zenneck pole, sin(alpha_p) =
#     -1/sqrt(eps+1)), which approaches the saddle at grazing. Subtracting it
#     before the saddle-point step and integrating it exactly adds, to each
#     V-type integral,
#         f_res * sqrt(cos(alpha_p)/cos(theta)) / alpha'(0)
#               * [1/s_p + j sqrt(pi) w(s_p)]
#     where s_p = sqrt(2 k2 R1) e^{-j pi/4} sin((alpha_p - theta)/2) is the
#     pole's image in the steepest-descent variable, alpha'(0) =
#     sqrt(2/(k2 R1)) e^{j pi/4}, f_res the spectral factor's residue at the
#     pole and w the Faddeeva function. This is the uniform (Banos) form of
#     Norton's surface wave: [..] -> 0 like 1/s_p^3 away from grazing, and at
#     grazing it carries the 1/R1^2 ground wave. Norton's own closed form
#     (R_TM + (1 - R_TM) F(w) with w from the observation-angle Delta) was
#     measured first and is 7 % off the ground wave here at 1000 lambda --
#     its O(1/eps) approximations -- where this form is 0.2 %.
#  3. The branch point of gamma1 at lambda = k1, which the deformation to the
#     steepest-descent path wraps: the lateral wave through the ground,
#         (dD/dgamma1) * P(k1) * (-j) e^{-j k1 rho - gamma2(k1) h}
#               / (sqrt(rho) * (rho - j h k1/gamma2(k1))^{3/2}),
#     from the gamma1-odd part of D1/D2 and the Hankel asymptotic. Dead for a
#     lossy soil or any appreciable height (e^{-gamma2(k1) h}); on a low-loss
#     one it is the R1-periodic ripple (period lambda/(sqrt(eps)-1)) that the
#     table itself shows near grazing.
#
# What remains is O(1/(k2 R1)) and smooth: the saddle's second-order term.
# It is taken from the table itself -- the asymptotic form is MATCHED to the
# interpolated edge value, and the mismatch is carried forward decaying like
# the term it stands for:
#
#     S(R1, theta) = S_asym(R1, theta)
#                    + [S_grid(r1_max, theta) - S_asym(r1_max, theta)] r1_max/R1
#
# so the remainder is continuous at the edge by construction and tends to the
# exact geometric-optics limit as R1 -> inf. The pole and lateral terms lean
# on the Hankel asymptotic (large lambda*rho) and are tapered out between
# `_FAR_TAPER_DEG` = 50 and 70 degrees, where both are regular 1/R1 pieces
# (the pole's) or e^{-gamma2(k1) h}-dead (the lateral's), i.e. what the
# matching carries anyway.
#
# Measured against an independent evaluation of the same integrals (the real
# axis, Bessel form, brute-force Gauss-Legendre: tests/somm_far_oracle_1258.py)
# over eight grounds, R1 = 16 .. 1000 lambda, theta = 0.05 .. 89 deg: at most
# 7e-4 of the image-field scale |C1 k2^2|, and 1e-4 on every lossy ground,
# where the frozen edge was off by up to 0.83 of it. Clean-room: every step
# above is the public-domain theory manual's integrals and textbook
# asymptotics; no NEC code was consulted.

_FAR_TAPER_DEG = (50.0, 70.0)
# |s_p| past which the pole bracket is summed from the asymptotic series of
# w (it cancels 1/s_p to O(1/s_p^3), which the direct form would lose).
_FAR_BRACKET_SERIES = 10.0


def _pole_bracket(s):
    """1/s + j sqrt(pi) w(s), w the Faddeeva function (vectorized)."""
    from scipy.special import wofz

    s = np.asarray(s, dtype=np.complex128)
    out = np.empty_like(s)
    big = np.abs(s) > _FAR_BRACKET_SERIES
    small = ~big
    if np.any(small):
        ss = s[small]
        out[small] = 1.0 / ss + 1j * np.sqrt(np.pi) * wofz(ss)
    if np.any(big):
        # w(s) ~ (j/sqrt(pi)) sum_n (2n-1)!!/(2^n s^{2n+1}) for Im s >= 0:
        # the bracket is minus that sum from n = 1.
        sb = s[big]
        inv2 = 1.0 / (sb * sb)
        term = 0.5 * inv2 / sb
        acc = term.copy()
        for n in range(2, 10):
            term = term * (2 * n - 1) * 0.5 * inv2
            acc = acc + term
        # Below the real axis w picks up 2 e^{-s^2} (never reached for a
        # passive ground, whose pole image sits in the closed upper half).
        lower = sb.imag < 0.0
        corr = np.where(lower, 2j * np.sqrt(np.pi) * np.exp(-sb * sb), 0.0)
        out[big] = -acc + corr
    return out


def _far_taper(theta):
    lo, hi = np.radians(_FAR_TAPER_DEG[0]), np.radians(_FAR_TAPER_DEG[1])
    x = np.clip((theta - lo) / (hi - lo), 0.0, 1.0)
    return 0.5 * (1.0 + np.cos(np.pi * x))


def _far_constants(eps_t, k2, omega, mu):
    """The per-grid constants of `far_surfaces`, or None for free space
    (whose surfaces are identically zero). `far_cpp_pack` hands the same
    numbers to the C++ twin, so the two cannot drift apart."""
    eps = complex(eps_t)
    if eps == 1.0:
        return None
    k = float(k2)
    ks = k * k
    k1 = k * np.sqrt(eps)
    if k1.imag > 0:
        k1 = np.conj(k1)
    k1s = k1 * k1
    # The pole of R_TM, sin(alpha_p) = -1/sqrt(eps+1), and the residue of
    # f_V = (R_TM - C2)/k1^2 there, in alpha.
    sap = -1.0 / np.sqrt(eps + 1.0)
    ap = np.arcsin(sap)
    cap_ = np.cos(ap)
    g1p = np.sqrt(ks * cap_ * cap_ - k1s + 0j)
    dden = k1s * 1j * k * cap_ - ks * ks * cap_ * sap / g1p
    res_fv = 2.0 * (1j * k * sap) / dden
    g2k1 = np.sqrt(k1s - ks + 0j)  # gamma2 at the k1 branch point
    if g2k1.real < 0:
        g2k1 = -g2k1
    return {
        "eps": eps,
        "k1": complex(k1),
        "c2": (eps - 1.0) / (eps + 1.0),
        "c1k": -1j * float(omega) * float(mu) / (4.0 * np.pi),  # C1 * k2^2
        "ap": complex(ap),
        "res_fv": complex(res_fv),
        "g2k1": complex(g2k1),
        "k2": k,
    }


_FAR_PACK_ORDER = ("eps", "k1", "c2", "c1k", "ap", "res_fv", "g2k1", "k2")


def far_cpp_pack(grid):
    """`_far_constants` for `grid` as the complex array the C++ kernels take
    after the region tables (`somm_proj::set_far`); empty for free space."""
    fc = _far_constants(grid.eps_t, grid.k2, grid.omega, grid.mu)
    if fc is None:
        return np.zeros(0, dtype=np.complex128)
    return np.array([fc[key] for key in _FAR_PACK_ORDER], dtype=np.complex128)


def far_surfaces(eps_t, k2, R1, theta, omega=None, mu=_MU0):
    """The four surfaces I_rho^V, I_z^V, I_rho^H, I_phi^H at large R1 from
    the saddle, pole and lateral-wave asymptotics (the block comment above,
    momwire#1258) -- WITHOUT the edge matching, which `SommerfeldGrid.eval`
    applies. Same normalization as `iv_surfaces_direct`: the surfaces
    multiply g = e^{-jkR1}/R1. R1 and theta broadcast; theta in [0, pi/2].
    """
    if omega is None:
        omega = k2 * _C_LIGHT
    R1 = np.asarray(R1, dtype=float)
    theta = np.asarray(theta, dtype=float)
    R1b, thb = np.broadcast_arrays(R1, theta)
    shape = R1b.shape
    r1 = R1b.ravel()
    th = thb.ravel()
    keys = _SURF_KEYS
    fc = _far_constants(eps_t, k2, omega, mu)
    if fc is None:
        return {kk: np.zeros(shape, dtype=np.complex128) for kk in keys}
    k = fc["k2"]
    ks = k * k
    k1 = fc["k1"]
    k1s = k1 * k1
    c2 = fc["c2"]

    c = np.cos(th)
    s = np.sin(th)
    # 1. the saddle (geometric optics), as normalized integrals n_* =
    # (integral) * R1 e^{jkR1} of eqs 148-153 at the saddle.
    g2 = 1j * k * s
    g1 = np.sqrt(ks * c * c - k1s + 0j)
    rtm = (k1s * g2 - ks * g1) / (k1s * g2 + ks * g1)
    rte = (g2 - g1) / (g2 + g1)
    fv = (rtm - c2) / k1s
    n_rz = -ks * c * s * fv
    n_zzv = ks * c * c * fv  # (d2/dz2 + k2^2) V
    n_rr = -ks * c * c * fv
    n_r1 = -1j * k / r1 * fv
    n_u = rte + c2

    wt = _far_taper(th)
    live = wt > 0.0
    if np.any(live):
        idx = np.nonzero(live)[0]
        rl, tl, cl, sl, wl = r1[idx], th[idx], c[idx], s[idx], wt[idx]
        om = k * rl
        # 2. the pole of R_TM.
        ap = fc["ap"]
        sap = np.sin(ap)
        cap_ = np.cos(ap)
        res_fv = fc["res_fv"]
        sp = np.sqrt(2.0 * om) * np.exp(-0.25j * np.pi) * np.sin(0.5 * (ap - tl))
        inv_a0 = np.sqrt(0.5 * om) * np.exp(-0.25j * np.pi)  # 1/alpha'(0)
        amp = wl * res_fv * np.sqrt(cap_ / cl + 0j) * inv_a0 * _pole_bracket(sp)
        n_rz[idx] += -ks * cap_ * sap * amp
        n_zzv[idx] += ks * cap_ * cap_ * amp
        n_rr[idx] += -ks * cap_ * cap_ * amp
        n_r1[idx] += -1j * k * cap_ / (rl * cl) * amp

        # 3. the lateral wave (gamma1's branch point at k1).
        g2k1 = fc["g2k1"]
        rho = rl * cl
        h = rl * sl
        # |e^{-j k1 rho - gamma2(k1) h}| below e^{-50}: nothing to add.
        lat = (g2k1.real * h - k1.imag * rho < 50.0) & (rho > 0.0)
        if np.any(lat):
            j2 = np.nonzero(lat)[0]
            rho, h, rr_, w2 = rho[j2], h[j2], rl[j2], wl[j2]
            rp = rho - 1j * h * k1 / g2k1
            base = (
                -1j
                * w2
                * np.exp(-1j * k1 * rho - g2k1 * h + 1j * k * rr_)
                * rr_
                / (np.sqrt(rho) * (rp * np.sqrt(rp)))
            )
            dd2 = -2.0 * ks / (k1s * g2k1) ** 2
            dd1 = -2.0 / (g2k1 * g2k1)
            sel = idx[j2]
            n_rr[sel] += dd2 * (-k1 * k1s) * base
            n_rz[sel] += dd2 * (1j * g2k1 * k1s) * base
            n_zzv[sel] += dd2 * (g2k1 * g2k1 * k1 + ks * k1) * base
            n_r1[sel] += dd2 * (-1j * k1s / rho) * base
            n_u[sel] += dd1 * k1 * base

    c1 = fc["c1k"] / ks
    out = {
        "IrhoV": c1 * k1s * n_rz,
        "IzV": c1 * k1s * n_zzv,
        "IrhoH": c1 * ks * (n_rr + n_u),
        "IphiH": -c1 * ks * (n_r1 + n_u),
    }
    return {kk: out[kk].reshape(shape) for kk in keys}


# ---------------------------------------------------------------------------
# Interpolation grid (Phase 2)
# ---------------------------------------------------------------------------

_SURF_KEYS = ("IrhoV", "IzV", "IrhoH", "IphiH")


class SommerfeldGrid:
    """NEC-style bivariate interpolation grid over `iv_surfaces_direct`.

    Uniform (R₁, θ) near regions per theory-manual fig 12, spacings in
    wavelengths of k₂ (Δθ in degrees), with `r_near` = min(r1_max,
    `_SOMM_R1_NEAR_LAMBDA`·λ) and every zone split at `_SOMM_TH_SPLIT_DEG`
    = 30° so the inner zone's two bands can carry different R₁ lattices
    (momwire#443):

      1: R₁ ∈ [0, 0.2λ],      θ ∈ [0°, 30°],  ΔR₁ = 0.01λ‡, Δθ = 10°
      2: R₁ ∈ [0, 0.2λ],      θ ∈ [30°, 90°], ΔR₁ = 0.01λ‡, Δθ = 10°
      3: R₁ ∈ [0.2λ, r_near], θ ∈ [0°, 30°],  ΔR₁ = 0.05λ†, Δθ = 5°
      4: R₁ ∈ [0.2λ, r_near], θ ∈ [30°, 90°], ΔR₁ = 0.1λ†,  Δθ = 2.5°§

    († capped at one sixth of the lateral-wave beat length 2π/|k₁ − k₂| —
    the manual's own caveat that grid 2 needs finer ΔR₁ for high-εr
    low-loss grounds, applied to both outer near regions.)
    (‡ keyed down to the near-interface boundary layer width 1/(4|k₁|),
    floored at 0.2λ/(`_SOMM_N0_CAP` − 1) — the momwire#443 contact fix,
    see the layout comment in `__init__`. Since momwire#2298 region 1
    takes the same keyed spacing, floored at 0.01λ/16, on a layer thinner
    than 0.01λ or a ground wave undamped across the band, and its Δθ follows
    the undamped wave;
    every other ground keeps 0.01λ and 10° there, `_SOMM_NEAR_GRAZE_KEYED`.)

    When the geometry extends past `r_near`, two coarse far regions cover
    the rest (issue #159 — the surfaces' fine lateral-wave structure has
    decayed out there, see the `_SOMM_R1_NEAR_LAMBDA` note):

      5: R₁ ∈ [r_near, r1_max], θ ∈ [0°, 30°],  ΔR₁ = 0.2λ, Δθ = 1.25°§
      6: R₁ ∈ [r_near, r1_max], θ ∈ [30°, 90°], ΔR₁ = 0.2λ, Δθ = 5°§

    (§ momwire#2525, Steve 12-30; they were 10°, 2.5° and 10°. The
    `_SOMM_DTH_NEAR_STEEP_DEG` comment has the measurements.)

    Two modernizations vs NEC: `r1_max` is sized to the geometry that
    will query the grid (instead of a hard 1λ plus Norton asymptotics
    beyond), and the spacing keying above. Values at R₁ = 0 come from
    the analytic eqs 169–172 limits via `iv_surfaces_direct`.

    `eval(R1, theta)` interpolates all four surfaces with a 4×4 Lagrange
    (bivariate cubic) stencil, vectorized over query batches. Its error
    against direct evaluation, as the worst |Δ| over a zone's largest
    surface value (momwire#2525: random points, grounds from 5/0.001 to sea
    water, 7 to 28.57 MHz) is ≤ 5e−5 in zone 5 and ≤ 3e−4 in zone 6 (sea
    water; ≤ 1.4e−4 on soil); in zones 3 and 4 it is ≤ 1.1e−4 past R₁ = 1λ
    but reaches 4.5e−3 at R₁ < 0.5λ, where ΔR₁, not Δθ, limits it. The
    unit tests hold 2e−3 to 4e−3 of scale; the near field over a known
    current is held to 1e−4 rel L2 against a direct Sommerfeld integral
    (tests/test_near_field_direct_sommerfeld_2525.py). Queries need R₁ ≥ 0
    and 0 ≤ θ ≤ π/2; past r1_max the table is continued by the matched
    large-R₁ asymptotic (momwire#1258, `far_surfaces`), which is continuous
    with it at the edge.
    """

    def __init__(
        self,
        eps_t,
        k2,
        r1_max,
        rtol=1e-6,
        omega=None,
        mu=_MU0,
        cancel_flag=0,
        lattice_eps=None,
        lazy=False,
    ):
        self.eps_t = complex(eps_t)
        # The eps the LATTICE is keyed to (spacings via |k1|); the surfaces are
        # filled at `eps_t` regardless. A rung pair (momwire#902) fills both
        # masters on the lattice of its more demanding rung so the blend is
        # elementwise; a lattice keyed to a larger |k1| than the fill's own is
        # always at least as fine, never coarser. None: the fill's own eps.
        self.lattice_eps = self.eps_t if lattice_eps is None else complex(lattice_eps)
        self.k2 = float(k2)
        self.omega = k2 * _C_LIGHT if omega is None else float(omega)
        self.mu = float(mu)
        lam = 2.0 * np.pi / self.k2
        # Clamp to [0.35 lambda, cap]: never smaller than the near grid, never
        # larger than the far-pair cap (issue #157) that bounds fill cost.
        self.r1_max = min(max(float(r1_max), 0.35 * lam), _SOMM_R1_CAP_LAMBDA * lam)

        k1 = self.k2 * np.sqrt(self.lattice_eps)
        if k1.imag > 0:
            k1 = np.conj(k1)
        # Lateral-wave beat keying only matters while the interface wave
        # is a visible feature: for |k1|/k2 beyond any physical ground
        # (PEC-limit tests, |eps| ~ 1e16) the surfaces are ~1/sqrt(eps)
        # small and the keying would explode the node count — skip it.
        if abs(k1) <= 12.0 * self.k2:
            beat = 2.0 * np.pi / max(abs(k1 - self.k2), 1e-30)
        else:
            beat = np.inf

        # The near/far split (issue #159): the fine tabulation stops at
        # r_near; for grids that small it equals r1_max and the layout is
        # bit-identical to the pre-split one.
        self.r_near = min(self.r1_max, _SOMM_R1_NEAR_LAMBDA * lam)

        # Region 2's θ spacing is keyed to the NEAR extent: near grazing
        # the surfaces vary on the height scale h = R₁·sinθ, so a fixed
        # Δθ grows ever coarser in h as R₁ grows (NEC never met this —
        # its grid stopped at 1λ). Keep r_near·Δθ ≲ 0.07λ. Beyond r_near
        # the lateral-wave structure has decayed and the far regions'
        # fixed 2.5° suffices — keying to the full extent (pre-#159) grew
        # the node count ~quadratically with geometry size.
        dth2_target = min(5.0, np.degrees(0.07 * lam / self.r_near))
        n_th2 = int(np.ceil(_SOMM_TH_SPLIT_DEG / dth2_target)) + 1
        dth2 = _SOMM_TH_SPLIT_DEG / (n_th2 - 1)

        self.r_break = 0.2 * lam

        # The near zone is split at th_split like the outer zones, because
        # its two bands need different R1 lattices (momwire#443). Ground
        # contact queries the surfaces at R1 = z + z' << lambda and theta
        # near 90 deg, where they carry a boundary layer of width
        # ~1/|k1| = lambda/(2 pi sqrt|eps~|): on sea water that is 2e-3
        # lambda — entirely inside the first 0.01-lambda cell — and
        # interpolating across it cost 0.13 ohm on every shipped contact
        # answer (#282 stage 2's measurement). The steep band (region 1)
        # resolves it at ~4 nodes per layer width, capped so the
        # eps~ -> infinity decks (|k1|/k2 ~ 1e5, layer 4e-7 lambda) cannot
        # explode the node count. The grazing band (region 0) keeps the
        # 0.01-lambda spacing: there the layer variable h = R1 sin(theta)
        # stretches it out in R1, no physical deck queries small R1 at
        # grazing (two points at grazing-small R1 means both are ON the
        # plane — radial screens, which are refused), and its rows are
        # where the direct evaluator is ~100x slower, so keying them would
        # multiply the fill cost for queries nothing makes. The split
        # sits at 30 deg, not the outer zones' historical 20, because the
        # evaluator's slow contours reach past 20 deg: at 30 the steep
        # band's keyed rows are all on the fast path (sea water fills in
        # ~0.7 s against 3.6 s per slow row), and the band the slow rows
        # do cover keeps exactly its pre-#443 node budget. Grounds whose
        # layer the 0.01-lambda spacing already resolves (poor/average
        # soil, the lossless dielectric) key to 0.01 lambda exactly.
        layer = 1.0 / max(abs(k1), 1e-300)
        dr0 = min(0.01 * lam, max(layer / 4.0, self.r_break / (_SOMM_N0_CAP - 1)))
        # When the layer is unresolvable even at the cap, the R1 = 0 node
        # (the analytic eqs 169-172 limit, O(1)) poisons the first cells,
        # whose true values are the smooth small tail the layer decays to.
        # Fill that node at half a cell instead: every real query sits far
        # past the layer there, so the interpolant should follow the tail,
        # not bleed the layer top across the cells the queries do hit.
        self._r0_fill = 0.5 * dr0 if layer < 0.25 * dr0 else 0.0

        split = _SOMM_TH_SPLIT_DEG
        # momwire#2298: the grazing band keyed to the soil where its fixed
        # lattice cannot follow the ground (the `_SOMM_NEAR_GRAZE_KEYED`
        # comment has which grounds). This reverses the layout comment above
        # on one point: wires a few cm up (surface radials) DO query small R1
        # at grazing, so a thin layer is keyed in both bands.
        undamped = abs(k1.imag) * self.r_break < 1.0
        thin = layer < 0.01 * lam
        keyed = _SOMM_NEAR_GRAZE_KEYED and (thin or undamped)
        dr_graze = max(dr0, _SOMM_GRAZE_DR_FLOOR_LAMBDA * lam) if keyed else 0.01 * lam
        dth_graze = 10.0
        if _SOMM_NEAR_GRAZE_KEYED and undamped:
            target = min(10.0, np.degrees(1.0 / (self.r_break * k1.real)))
            n_th0 = min(int(np.ceil(_SOMM_TH_SPLIT_DEG / target)) + 1, _SOMM_NTH0_CAP)
            dth_graze = _SOMM_TH_SPLIT_DEG / (n_th0 - 1)
        layout = [
            (0.0, self.r_break, dr_graze, 0.0, split, dth_graze),
            (0.0, self.r_break, dr0, split, 90.0, 10.0),
            (self.r_break, self.r_near, min(0.05 * lam, beat / 6.0), 0.0, split, dth2),
            (
                self.r_break,
                self.r_near,
                min(0.1 * lam, beat / 6.0),
                split,
                90.0,
                _SOMM_DTH_NEAR_STEEP_DEG,
            ),
        ]
        if self.r1_max > self.r_near * (1.0 + 1e-9):
            dr_far = _SOMM_DR_FAR_LAMBDA * lam
            layout += [
                (self.r_near, self.r1_max, dr_far, 0.0, split, _SOMM_DTH_FAR_DEG),
                (
                    self.r_near,
                    self.r1_max,
                    dr_far,
                    split,
                    90.0,
                    _SOMM_DTH_FAR_STEEP_DEG,
                ),
            ]

        self._regions = []
        if lazy:
            # momwire#1512: the lattice with no node filled. `fill_nodes`
            # evaluates the nodes a census names, at this rtol.
            self._rtol = rtol
        for reg_idx, (r0, r1, dr, th0, th1, dth) in enumerate(layout):
            n_r = max(int(np.ceil((r1 - r0) / dr)) + 1, 4)
            n_th = int(round((th1 - th0) / dth)) + 1
            r_nodes = r0 + dr * np.arange(n_r)  # last row may pad past r1
            th_nodes = np.radians(th0 + dth * np.arange(n_th))
            rr, tt = np.meshgrid(r_nodes, th_nodes, indexing="ij")
            if reg_idx == 1 and self._r0_fill > 0.0:
                # The unresolvable-layer case: node 0 keeps lattice
                # position R1 = 0 but is FILLED at half a cell (see the
                # layout comment).
                rr = rr.copy()
                rr[0, :] = self._r0_fill
            if lazy:
                self._regions.append(
                    {
                        "r0": r0,
                        "dr": dr,
                        "n_r": n_r,
                        "th0": np.radians(th0),
                        "dth": np.radians(dth),
                        "n_th": n_th,
                        "vals": np.full(
                            (len(_SURF_KEYS), n_r, n_th), np.nan, dtype=np.complex128
                        ),
                        # Each node's (R1, theta) as the eager fill evaluates
                        # it, and which nodes hold their value.
                        "node_r": rr,
                        "node_th": tt,
                        "have": np.zeros((n_r, n_th), dtype=bool),
                    }
                )
                continue
            surf = iv_surfaces_direct(
                self.eps_t,
                self.k2,
                rr,
                tt,
                rtol=rtol,
                omega=self.omega,
                mu=self.mu,
                cancel_flag=cancel_flag,
            )
            vals = np.stack([surf[key] for key in _SURF_KEYS])
            self._regions.append(
                {
                    "r0": r0,
                    "dr": dr,
                    "n_r": n_r,
                    "th0": np.radians(th0),
                    "dth": np.radians(dth),
                    "n_th": n_th,
                    "vals": vals,
                }
            )

    @staticmethod
    def _lagrange4(u):
        """Cubic Lagrange weights for nodes at 0, 1, 2, 3 evaluated at u."""
        u0 = u
        u1 = u - 1.0
        u2 = u - 2.0
        u3 = u - 3.0
        return np.stack(
            [
                -u1 * u2 * u3 / 6.0,
                u0 * u2 * u3 / 2.0,
                -u0 * u1 * u3 / 2.0,
                u0 * u1 * u2 / 6.0,
            ],
            axis=-1,
        )

    def eval(self, R1, theta):
        """Interpolate the four surfaces at (R1, theta); returns a dict of
        complex arrays shaped like the broadcast inputs."""
        R1 = np.asarray(R1, dtype=float)
        theta = np.asarray(theta, dtype=float)
        r_b, th_b = np.broadcast_arrays(R1, theta)
        shape = r_b.shape
        r_f = r_b.ravel()
        th_f = np.clip(th_b.ravel(), 0.0, 0.5 * np.pi)

        # A negative R1 is a genuine bug; an R1 past r1_max is expected — a
        # far pair beyond the grid cap (issue #157). The table is read at the
        # edge and, since momwire#1258, continued past it by the matched
        # large-R1 asymptotic (`far_surfaces` and the block comment above
        # it), exactly as the C++ proj_one path does. Before, the edge value
        # was served frozen.
        if np.any(r_f < 0.0):
            raise ValueError("query R1 must be non-negative")
        past = np.nonzero(r_f > self.r1_max)[0]
        r_true = r_f[past]
        r_f = np.minimum(r_f, self.r1_max)

        th_split = np.radians(_SOMM_TH_SPLIT_DEG)
        # Near/far select: for 4-region grids r_near == r1_max, so the
        # clamped queries all land near and this reduces to the old routing.
        grazing = th_f <= th_split
        inner = np.where(grazing, 0, 1)
        near = np.where(grazing, 2, 3)
        far = np.where(grazing, 4, 5)
        region_of = np.where(
            r_f <= self.r_break, inner, np.where(r_f <= self.r_near, near, far)
        )

        out = np.empty((len(_SURF_KEYS), r_f.size), dtype=np.complex128)
        for idx, reg in enumerate(self._regions):
            sel = np.nonzero(region_of == idx)[0]
            if sel.size == 0:
                continue
            fr = (r_f[sel] - reg["r0"]) / reg["dr"]
            ft = (th_f[sel] - reg["th0"]) / reg["dth"]
            i0 = np.clip(np.floor(fr).astype(int) - 1, 0, reg["n_r"] - 4)
            j0 = np.clip(np.floor(ft).astype(int) - 1, 0, reg["n_th"] - 4)
            wr = self._lagrange4(fr - i0)  # (n, 4)
            wt = self._lagrange4(ft - j0)
            # gather the 4x4 stencils: vals (4, nR, nTh)
            ii = i0[:, None] + np.arange(4)[None, :]  # (n, 4)
            jj = j0[:, None] + np.arange(4)[None, :]
            block = reg["vals"][:, ii[:, :, None], jj[:, None, :]]  # (4, n, 4, 4)
            out[:, sel] = np.einsum("snij,ni,nj->sn", block, wr, wt)

        if past.size:
            out[:, past] = self._continue_past_edge(out[:, past], r_true, th_f[past])

        return {key: out[s].reshape(shape) for s, key in enumerate(_SURF_KEYS)}

    def _continue_past_edge(self, edge, r1, theta):
        """(4, n) surfaces at R1 = `r1` > r1_max from their interpolated
        `edge` values at r1_max: the asymptotic form plus the edge mismatch
        carried forward as r1_max/R1 (momwire#1258)."""
        kw = dict(omega=self.omega, mu=self.mu)
        far = far_surfaces(self.eps_t, self.k2, r1, theta, **kw)
        at_edge = far_surfaces(self.eps_t, self.k2, self.r1_max, theta, **kw)
        w = self.r1_max / r1
        return np.stack(
            [
                far[key] + (edge[s] - at_edge[key]) * w
                for s, key in enumerate(_SURF_KEYS)
            ]
        )

    # --- the lazy master (momwire#1512) --------------------------------

    def missing(self, need):
        """Per region, the nodes of `need` (bool (n_r, n_th) masks, None
        for a region asked nothing) this grid does not hold yet; None when it
        holds them all. A grid built eagerly holds every node."""
        out, any_missing = [], False
        for reg, nd in zip(self._regions, need, strict=True):
            have = reg.get("have")
            if nd is None or have is None:
                out.append(None)
                continue
            m = np.asarray(nd, dtype=bool) & ~have
            any_missing = any_missing or bool(m.any())
            out.append(m)
        return out if any_missing else None

    def fill_nodes(self, need, cancel_flag=0):
        """Fill the nodes of `need` this lazy grid does not hold, in place:
        `iv_surfaces_direct` at each node's own (R1, theta), the eager fill's
        values bit for bit (a node's value is its own arithmetic, so which
        nodes share the call moves nothing). Returns how many were filled."""
        miss = self.missing(need)
        if miss is None:
            return 0
        at, rr, tt = [], [], []
        for idx, (reg, m) in enumerate(zip(self._regions, miss, strict=True)):
            if m is None or not m.any():
                continue
            ii, jj = np.nonzero(m)
            at.append((idx, ii, jj))
            rr.append(reg["node_r"][ii, jj])
            tt.append(reg["node_th"][ii, jj])
        surf = iv_surfaces_direct(
            self.eps_t,
            self.k2,
            np.concatenate(rr),
            np.concatenate(tt),
            rtol=self._rtol,
            omega=self.omega,
            mu=self.mu,
            cancel_flag=cancel_flag,
        )
        o = 0
        for idx, ii, jj in at:
            reg = self._regions[idx]
            n = ii.size
            for s_i, key in enumerate(_SURF_KEYS):
                reg["vals"][s_i, ii, jj] = surf[key][o : o + n]
            reg["have"][ii, jj] = True
            o += n
        return o

    def take_nodes(self, other):
        """The nodes `other` (the same lattice, e.g. this master as another
        process stored it) holds and this grid does not, copied in. Returns
        how many; 0 when `other` is not this lattice."""
        if other is None or len(other._regions) != len(self._regions):
            return 0
        n = 0
        for a, b in zip(self._regions, other._regions, strict=True):
            if a["vals"].shape != b["vals"].shape:
                return 0
            # The same lattice, not only the same node count (momwire#2298:
            # the disk key carries the layout too; this is the second check).
            if any(a[k] != b[k] for k in ("r0", "dr", "th0", "dth")):
                return 0
        for a, b in zip(self._regions, other._regions, strict=True):
            have_b = b.get("have")
            if have_b is None:
                have_b = np.ones(b["vals"].shape[1:], dtype=bool)
            m = have_b & ~a["have"]
            if m.any():
                a["vals"][:, m] = b["vals"][:, m]
                a["have"] |= m
                n += int(m.sum())
        return n

    def scaled_to(self, k2, omega, mu):
        """A physical-units copy of this grid rescaled to another
        (k2, omega, mu) — the frequency-reuse view (issue #159 phase 2).

        Valid because S = ω·μ·G(ε̃; R₁/λ, θ) (ω and μ enter only through
        the linear eq-123 normalization C₁; the k₂-scaling at ω = k₂c is
        exactly linear, verified numerically) and the lattice is
        λ-proportional: lengths scale by λ_new/λ_old, values by
        (ω·μ)/(ω_old·μ_old), angles and node counts are untouched. The
        value tables are fresh scaled copies, so the source grid (a cached
        normalized master) is never mutated.
        """
        k2 = float(k2)
        scale = self.k2 / k2  # = lambda_new / lambda_old
        factor = (float(omega) * float(mu)) / (self.omega * self.mu)
        g = object.__new__(SommerfeldGrid)
        g.eps_t = self.eps_t
        g.lattice_eps = self.lattice_eps
        g.k2 = k2
        g.omega = float(omega)
        g.mu = float(mu)
        g.r1_max = self.r1_max * scale
        g.r_break = self.r_break * scale
        g.r_near = self.r_near * scale
        g._r0_fill = self._r0_fill * scale
        g._regions = [
            {
                "r0": reg["r0"] * scale,
                "dr": reg["dr"] * scale,
                "n_r": reg["n_r"],
                "th0": reg["th0"],
                "dth": reg["dth"],
                "n_th": reg["n_th"],
                "vals": reg["vals"] * factor,
            }
            for reg in self._regions
        ]
        return g

    def blend(self, other, t, eps_t):
        """(1 − t)·self + t·other on the SHARED lattice: the rung pair's
        member for the exact `eps_t` between the two rungs (momwire#902).

        Elementwise on the value tables, so the two grids must be the same
        lattice — same regions, node counts and spacings — which is what
        filling both members of a pair with `lattice_eps` set to the pair's
        demanding rung guarantees. A mismatch is refused rather than
        resampled: resampling would put a second interpolation under the
        blend. The blend carries the exact eps_t it stands for, and the
        lattice eps it was built on.
        """
        if len(self._regions) != len(other._regions):
            raise ValueError("blend: the two grids are not one lattice")
        for a, b in zip(self._regions, other._regions):
            if (
                a["n_r"] != b["n_r"]
                or a["n_th"] != b["n_th"]
                or a["r0"] != b["r0"]
                or a["dr"] != b["dr"]
                or a["th0"] != b["th0"]
                or a["dth"] != b["dth"]
            ):
                raise ValueError("blend: the two grids are not one lattice")
        t = float(t)
        g = object.__new__(SommerfeldGrid)
        g.eps_t = complex(eps_t)
        g.lattice_eps = self.lattice_eps
        g.k2 = self.k2
        g.omega = self.omega
        g.mu = self.mu
        g.r1_max = self.r1_max
        g.r_break = self.r_break
        g.r_near = self.r_near
        g._r0_fill = self._r0_fill
        g._regions = [
            {
                "r0": a["r0"],
                "dr": a["dr"],
                "n_r": a["n_r"],
                "th0": a["th0"],
                "dth": a["dth"],
                "n_th": a["n_th"],
                "vals": (1.0 - t) * a["vals"] + t * b["vals"],
            }
            for a, b in zip(self._regions, other._regions)
        ]
        return g


def grid_cpp_args(grid):
    """Flatten a `SommerfeldGrid` into the positional args the C++ remainder
    kernels take after (ground_z, k): (r1_max, r_break, th_split, r_near,
    reg_r0, reg_dr, reg_th0, reg_dth, reg_vals) and, for the above/above
    family, `far` — the momwire#1258 continuation past the edge
    (`far_cpp_pack`). The four (near-only grids) or six (with the #159 far
    zone) region value tables are made C-contiguous complex128 once; callers
    that sample the same grid many times (the ACA path) should hoist this out
    of their loop.

    The below/below grid (`SommerfeldGridBelow`, a subclass) reads its own
    past-cap rule (#1053: zero) and its kernel takes no `far`, which is why
    the pack is keyed on the exact type rather than on isinstance.
    """
    regs = grid._regions
    reg_vals = [np.ascontiguousarray(r["vals"], dtype=np.complex128) for r in regs]
    args = (
        float(grid.r1_max),
        float(grid.r_break),
        float(math.radians(_SOMM_TH_SPLIT_DEG)),
        float(grid.r_near),
        np.array([r["r0"] for r in regs], dtype=float),
        np.array([r["dr"] for r in regs], dtype=float),
        np.array([r["th0"] for r in regs], dtype=float),
        np.array([r["dth"] for r in regs], dtype=float),
        reg_vals,
    )
    if type(grid) is SommerfeldGrid:
        args += (far_cpp_pack(grid),)
    return args


# The accelerated projection's AVX2 lanes (perf item 9): bit-identical to its
# per-pair loop, which `False` selects (tests/test_somm_proj_lanes_1290.py).
_PROJ_LANES = True


def remainder_field_proj(obs, t_obs, src, t_src, ground_z, k, grid, cancel_flag=0):
    """Projected smooth-remainder field table t_m · F(r_m, r_n) · t_n.

    The theory-manual eqs 143-147 azimuth combination of the four grid
    surfaces: per (observer point m, source point n), decompose the
    source tangent into vertical + horizontal parts, combine the
    interpolated surfaces with the incidence-azimuth factors, and
    project the resulting E-field on the observer tangent. F is the
    field of a unit current MOMENT (Il = 1, eq 123 normalization), so
    quadrature callers weight rows/columns by their own basis shapes
    and dz measures. Shared by the bspline Galerkin remainder block,
    the sinusoidal remainder tensor, and the fast solvers' rectangular
    remainder sampler — one home for the dyad algebra.

    obs (M, 3) / t_obs (M, 3), src (S, 3) / t_src (S, 3); returns
    (M, S) complex. Callers chunk the observer axis to bound the
    working set (four surfaces x M x S complexes live at once).

    Routes through the C++ accelerator (`remainder_field_proj_batch`,
    the Phase-4b fused interpolate+project kernel, OpenMP over observer
    rows) when it is loaded — this assembly is ~90% of a Sommerfeld
    solve — and falls back to the vectorized numpy body otherwise. Both
    paths poll `cancel_flag` (raw int32 address; 0 = no cancellation).
    """
    if _acc is not None and hasattr(_acc, "remainder_field_proj_batch"):
        return _acc.remainder_field_proj_batch(
            obs,
            t_obs,
            src,
            t_src,
            float(ground_z),
            float(k),
            *grid_cpp_args(grid),
            int(cancel_flag),
            lanes=_PROJ_LANES,
        )

    th_src = np.hypot(t_src[:, 0], t_src[:, 1])
    safe_t = th_src > 1e-12
    ux = np.where(safe_t, t_src[:, 0] / np.where(safe_t, th_src, 1.0), 1.0)
    uy = np.where(safe_t, t_src[:, 1] / np.where(safe_t, th_src, 1.0), 0.0)
    tz_src = t_src[:, 2]

    dx = obs[:, 0][:, None] - src[:, 0][None, :]
    dy = obs[:, 1][:, None] - src[:, 1][None, :]
    rho = np.hypot(dx, dy)
    hh = (obs[:, 2] - ground_z)[:, None] + (src[:, 2] - ground_z)[None, :]
    r1 = np.sqrt(rho * rho + hh * hh)
    surf = grid.eval(r1, np.arctan2(hh, rho))
    g = np.exp(-1j * k * r1) / r1

    tiny = 1e-12 * grid.r1_max
    safe_r = rho > tiny
    inv_rho = np.where(safe_r, 1.0 / np.where(safe_r, rho, 1.0), 0.0)
    # rho -> 0: the incidence azimuth degenerates; I_rho^H(90 deg)
    # = -I_phi^H there (unit-tested in the engine suite), so any
    # d-hat works — use the source horizontal direction.
    dhx = np.where(safe_r, dx * inv_rho, ux[None, :])
    dhy = np.where(safe_r, dy * inv_rho, uy[None, :])
    cphi = ux[None, :] * dhx + uy[None, :] * dhy
    sphi = ux[None, :] * dhy - uy[None, :] * dhx

    e_rho = g * (
        tz_src[None, :] * surf["IrhoV"] + th_src[None, :] * cphi * surf["IrhoH"]
    )
    e_phi = g * th_src[None, :] * sphi * surf["IphiH"]
    e_z = g * (tz_src[None, :] * surf["IzV"] - th_src[None, :] * cphi * surf["IrhoV"])
    return (
        t_obs[:, 0][:, None] * (dhx * e_rho - dhy * e_phi)
        + t_obs[:, 1][:, None] * (dhy * e_rho + dhx * e_phi)
        + t_obs[:, 2][:, None] * e_z
    )


def remainder_field_proj_owned(
    obs, t_obs, src, t_src, owner, ground_z, k, grid, cancel_flag=0
):
    """`remainder_field_proj` at listed pairs rather than over a table.

    momwire#1201: returns `(S,)` complex, entry n being
    `t_obs[owner[n]] · F(obs[owner[n]], src[n]) · t_src[n]` — each source
    point paired with ONE observer, which is what a graded rule needs (every
    observer node carries its own source nodes, so the full `(M, S)` table
    would be almost entirely waste). Same arithmetic as the table form, entry
    for entry; C++ (`remainder_field_proj_owned`, OpenMP over sources) when
    the accelerator is loaded, the numpy body below otherwise.
    """
    obs = np.ascontiguousarray(obs, dtype=np.float64)
    t_obs = np.ascontiguousarray(t_obs, dtype=np.float64)
    src = np.ascontiguousarray(src, dtype=np.float64)
    t_src = np.ascontiguousarray(t_src, dtype=np.float64)
    owner = np.ascontiguousarray(owner, dtype=np.int64)
    if _acc is not None and hasattr(_acc, "remainder_field_proj_owned"):
        return _acc.remainder_field_proj_owned(
            obs,
            t_obs,
            src,
            t_src,
            owner,
            float(ground_z),
            float(k),
            *grid_cpp_args(grid),
            int(cancel_flag),
        )

    o = obs[owner]
    to = t_obs[owner]
    th_src = np.hypot(t_src[:, 0], t_src[:, 1])
    safe_t = th_src > 1e-12
    ux = np.where(safe_t, t_src[:, 0] / np.where(safe_t, th_src, 1.0), 1.0)
    uy = np.where(safe_t, t_src[:, 1] / np.where(safe_t, th_src, 1.0), 0.0)
    tz_src = t_src[:, 2]

    dx = o[:, 0] - src[:, 0]
    dy = o[:, 1] - src[:, 1]
    rho = np.hypot(dx, dy)
    hh = (o[:, 2] - ground_z) + (src[:, 2] - ground_z)
    r1 = np.sqrt(rho * rho + hh * hh)
    surf = grid.eval(r1, np.arctan2(hh, rho))
    g = np.exp(-1j * k * r1) / r1

    tiny = 1e-12 * grid.r1_max
    safe_r = rho > tiny
    inv_rho = np.where(safe_r, 1.0 / np.where(safe_r, rho, 1.0), 0.0)
    dhx = np.where(safe_r, dx * inv_rho, ux)
    dhy = np.where(safe_r, dy * inv_rho, uy)
    cphi = ux * dhx + uy * dhy
    sphi = ux * dhy - uy * dhx

    e_rho = g * (tz_src * surf["IrhoV"] + th_src * cphi * surf["IrhoH"])
    e_phi = g * th_src * sphi * surf["IphiH"]
    e_z = g * (tz_src * surf["IzV"] - th_src * cphi * surf["IrhoV"])
    return (
        to[:, 0] * (dhx * e_rho - dhy * e_phi)
        + to[:, 1] * (dhy * e_rho + dhx * e_phi)
        + to[:, 2] * e_z
    )


# ---------------------------------------------------------------------------
# Module-level grid caches (shared by every solver that consumes the grid)
# ---------------------------------------------------------------------------
#
# Grid fills cost seconds while the grids themselves are a few hundred kB,
# and the engine wrappers build a fresh solver per impedance() call — an
# instance cache never survives an interactive knob-turn. Two levels
# (issue #159 phase 2):
#
#   _NORM_CACHE — the expensive artifacts: normalized masters filled at
#     k2 = _K2_REF (lambda_ref = 1), keyed (ladder rung, r1_wl_bucket,
#     lattice rung). Frequency-independent: one rung PAIR serves a whole
#     band sweep (momwire#902).
#   _GRID_CACHE — cheap physical-units views (the pair's blend at the exact
#     eps_t, then `SommerfeldGrid.scaled_to`: an elementwise blend, a
#     coordinate scale and one scalar multiply, ~sub-ms), keyed
#     (eps_t, k2, r1_wl_bucket, omega, mu) so repeat solves at one
#     frequency return the identical object, as before.
#
# `r1_max` is bucketed UP in ~25% geometric steps (in wavelengths) before
# keying: a grid tabulated to a larger radius is valid (and marginally
# finer in theta) for any smaller one, so nearby geometries (knob turns)
# share one fill. Im(eps_t) is quantized onto the _SOMM_EPS_IM_BUCKET
# geometric ladder — see the calibration note at the constant. Hoisted
# here from bspline.py so SinusoidalSolver and the fast solvers hit the
# same caches (docs/sommerfeld-everywhere-plan.md Phase 1).
_GRID_CACHE: dict = {}
_GRID_CACHE_MAX = 128
_NORM_CACHE: dict = {}
_NORM_CACHE_MAX = 32


def _evict_fifo(cache: dict, limit: int) -> None:
    while len(cache) >= limit:
        cache.pop(next(iter(cache)))


def _somm_r1_bucket_wl(r1_wl: float) -> float:
    """Round a radius in wavelengths up to the next 1.25^n (floor 0.1)."""
    x = max(float(r1_wl), 0.1)
    n = math.ceil(math.log(x, 1.25) - 1e-12)
    bucket = 1.25**n
    if bucket < r1_wl:  # float fuzz at an exact bucket edge
        bucket *= 1.25
    return float(bucket)


def _somm_r1_bucket(r1_max: float, k: float) -> float:
    """Round `r1_max` up to the next 1.25^n wavelengths (floor 0.1 wl)."""
    lam = 2.0 * np.pi / k
    return lam * _somm_r1_bucket_wl(r1_max / lam)


def _somm_eps_bucket(eps_t: complex) -> complex:
    """Quantize Im(eps_t) onto the _SOMM_EPS_IM_BUCKET geometric ladder.

    Re is keyed exactly (it does not move with frequency and is ~8x more
    sensitive). Nonstandard values — free space, nonpassive Im > 0,
    Re <= 0, or a disabled ladder — pass through exactly.
    """
    step = 1.0 + _SOMM_EPS_IM_BUCKET
    if step <= 1.0:
        return eps_t
    re, im = eps_t.real, eps_t.imag
    if not (re > 0.0) or im >= 0.0:  # lossless (im == 0) included: exact
        return eps_t
    n = round(math.log(-im, step))
    return complex(re, -(step**n))


def _somm_eps_rungs(eps_t: complex):
    """The ladder rungs bracketing Im(eps_t) and the blend weight: (lo, hi, t)
    with Im(lo) ≤ Im(eps_t) ≤ Im(hi) in magnitude and
    eps_t = (1 − t)·lo + t·hi in Im. On a rung, for a disabled ladder, or
    for the nonstandard values `_somm_eps_bucket` passes through, lo == hi
    == the exact value and t = 0: one master, no blend (momwire#902).
    """
    eps_t = complex(eps_t)
    step = 1.0 + _SOMM_EPS_IM_BUCKET
    re, im = eps_t.real, eps_t.imag
    if step <= 1.0 or not (re > 0.0) or im >= 0.0:
        return eps_t, eps_t, 0.0
    x = math.log(-im, step)
    n = math.floor(x)
    lo_im, hi_im = step**n, step ** (n + 1)
    # Float fuzz at an exact rung: read it as the rung, from either side.
    if abs(-im - lo_im) <= 1e-12 * lo_im:
        return complex(re, -lo_im), complex(re, -lo_im), 0.0
    if abs(-im - hi_im) <= 1e-12 * hi_im:
        return complex(re, -hi_im), complex(re, -hi_im), 0.0
    t = (-im - lo_im) / (hi_im - lo_im)
    return complex(re, -lo_im), complex(re, -hi_im), float(t)


def lazy_grids() -> bool:
    """`MOMWIRE_SOMM_LAZY` (momwire#1512): on unless 0 / off / false / no.
    Off, a lazy request is served the whole grid (the eager fill's work; the
    values are the same either way)."""
    return os.environ.get("MOMWIRE_SOMM_LAZY", "").strip().lower() not in _LAZY_OFF


_LAZY_OFF = ("0", "off", "false", "no")


def lazy_check() -> bool:
    """`MOMWIRE_SOMM_LAZY_CHECK` set (not 0): every lazy read is checked
    finite after the read (`check_read`). With every node not filled reading
    NaN, a node a census missed cannot go unseen: the proof that a census is
    complete. Off in normal runs."""
    v = os.environ.get("MOMWIRE_SOMM_LAZY_CHECK", "").strip()
    return v not in ("", "0")


# What `check_read` checked, per reader: (reads, values). Reported at exit in
# the check mode (a check that ran over nothing proves nothing), and read by
# the tests.
LAZY_CHECKED: dict = {}


def _report_checked():
    import sys

    for who, (reads, n) in sorted(LAZY_CHECKED.items()):
        print(
            f"MOMWIRE_SOMM_LAZY_CHECK ok: {who}: {reads} reads, {n} values finite",
            file=sys.stderr,
        )


def check_read(values, who):
    """`lazy_check`'s test: raise if a lazy read produced a non-finite value."""
    if not LAZY_CHECKED:
        import atexit

        atexit.register(_report_checked)
    reads, n = LAZY_CHECKED.get(who, (0, 0))
    LAZY_CHECKED[who] = (reads + 1, n + int(np.size(values)))
    if not np.all(np.isfinite(values)):
        raise RuntimeError(
            f"MOMWIRE_SOMM_LAZY_CHECK: {who} read a non-finite value "
            "(a node its census did not name)"
        )


def _layout_key():
    """The lattice's identity in the above masters' disk key (momwire#2298):
    a table stored on another layout is another file, never read as this
    one. Read at call time, as `_somm_disk_cache.state_tag` is."""
    return ("layout", _SOMM_GRID_LAYOUT, _SOMM_NEAR_GRAZE_KEYED)


def _norm_master(rung, r1b_wl, lattice_eps, cancel_flag=0):
    """The normalized master for one ladder rung on one lattice, cached in
    `_NORM_CACHE` under (rung, r1 bucket, lattice rung).

    Lazy (momwire#1512): the master is its lattice, and its nodes are filled
    as views ask for them (`_ensure_master`). The disk level (momwire#1224)
    sits under this one: a fresh process starts from every node another
    process stored, bit for bit."""
    nkey = ("above", rung, r1b_wl, lattice_eps)
    master = _NORM_CACHE.get(nkey)
    if master is None:
        _evict_fifo(_NORM_CACHE, _NORM_CACHE_MAX)
        master = SommerfeldGrid(
            rung,
            _K2_REF,
            r1b_wl,  # lambda_ref = 1: wavelengths ARE physical units
            omega=_K2_REF * _C_LIGHT,
            mu=_MU0,
            cancel_flag=cancel_flag,
            lattice_eps=lattice_eps,
            lazy=True,
        )
        stored = _somm_disk_cache.fetch(nkey, extra=_layout_key())
        if stored is not None:
            master.take_nodes(stored)
            _times.count("disk")
        else:
            _somm_disk_cache.STATS["misses"] += _somm_disk_cache.enabled()
        _NORM_CACHE[nkey] = master
    return master


def _ensure_master(nkey, master, need, cancel_flag=0):
    """The nodes of `need` the master does not hold: first from the store
    (another process may have filled them since this one read it), then
    filled, then the file written back with the union (merge-on-write: a
    node's value is the fill's whoever filled it). A write is a unique
    temporary renamed into place, so racing writers can lose each other's
    newest nodes from the file -- refilled on demand -- and never mix bytes."""
    if master.missing(need) is None:
        return
    stored = _somm_disk_cache.fetch(nkey, extra=_layout_key())
    if master.take_nodes(stored) and master.missing(need) is None:
        _times.count("disk")
        return
    master.fill_nodes(need, cancel_flag)
    _times.count("built")
    if _somm_disk_cache.enabled():
        master.take_nodes(_somm_disk_cache.fetch(nkey, extra=_layout_key()))
        _somm_disk_cache.store(nkey, master, extra=_layout_key())


def _all_nodes(grid):
    return [np.ones(r["vals"].shape[1:], dtype=bool) for r in grid._regions]


def _view_of(lo, hi, t, eps_t, k2, omega, mu):
    """`get_grid`'s view: the pair's blend at the exact eps_t (or the one
    rung), then `scaled_to` -- whole tables, elementwise, so a node's value
    is the same whatever the masters held around it."""
    master = lo if hi is None else lo.blend(hi, t, eps_t)
    return master.scaled_to(k2, omega, mu)


@_times.staged("ground")
def ensure_nodes(grid, need, cancel_flag=0):
    """Fill a lazy view's nodes of `need` (`get_grid(..., lazy=True)`): the
    two rung masters' same nodes (`_ensure_master`), then the view's blend
    and scale, recomputed into its tables IN PLACE (a reader may hold them).
    A grid that is not a lazy view holds every node already."""
    src = getattr(grid, "_lazy_src", None)
    if src is None:
        return
    miss = grid.missing(need)
    if miss is None:
        return
    keys, masters, t, eps_t = src
    for nkey, m in zip(keys, masters, strict=True):
        _ensure_master(nkey, m, miss, cancel_flag)
    lo = masters[0]
    hi = masters[1] if len(masters) > 1 else None
    fresh = _view_of(lo, hi, t, eps_t, grid.k2, grid.omega, grid.mu)
    for reg, new in zip(grid._regions, fresh._regions, strict=True):
        reg["vals"][...] = new["vals"]
    for idx, reg in enumerate(grid._regions):
        have = lo._regions[idx]["have"].copy()
        if hi is not None:
            have &= hi._regions[idx]["have"]
        reg["have"] = have


@_times.staged("ground")
def get_grid(eps_t, k2, r1_max, omega, mu=_MU0, cancel_flag=0, lazy=False):
    """Cached `SommerfeldGrid` for (eps_t, k2, r1_max, omega, mu).

    Two-level FIFO-bounded module cache: frequency-independent normalized
    masters (one per (ladder rung, r1-bucket, lattice rung)) and a cheap
    per-(eps_t, k2, omega, mu) view — the rung pair's blend at the exact
    eps_t, rescaled — see the cache note above. A cancelled fill raises
    SolveAborted before the view is cached, so no partial view is ever
    served.

    `lazy` (momwire#1512): the view holds only the nodes asked so far (the
    rest read NaN) and the caller names the nodes its reads take
    (`proj_census`, `reflected_census`) to `ensure_nodes` before reading.
    A lazy view is its own cache entry; every other caller gets the whole
    grid, as before. The masters are shared: filled node by node, so what a
    lazy reader filled is not filled again for the whole grid.
    """
    # Cap (in wavelengths, #157) before bucketing so every geometry beyond
    # the cap keys to the same capped grid instead of minting a distinct
    # oversized cache entry; the sweep slack (#902) goes on before the cap.
    k2 = float(k2)
    lam = 2.0 * np.pi / k2
    r1_wl = float(r1_max) / lam * (1.0 + _SOMM_R1_SWEEP_SLACK)
    r1b_wl = _somm_r1_bucket_wl(min(r1_wl, _SOMM_R1_CAP_LAMBDA))
    eps_t = complex(eps_t)
    lo, hi, t = _somm_eps_rungs(eps_t)
    lazy = bool(lazy) and lazy_grids()
    # The leading regime discriminator (momwire#553 U2): the below/below
    # family tabulates a DIFFERENT surface family, over a different
    # divide-out, on a lattice keyed to a different wavelength — and it
    # keys on the same (eps_t, k2, r1, omega, mu). Without the tag the two
    # regimes collide in this dict and whichever asked first would serve
    # both. `_sommerfeld_below.get_grid_below` writes ("below", ...) keys
    # into this same cache rather than forking it, so there is one FIFO
    # bound and one eviction rule. The view is keyed on the EXACT eps_t
    # when it is a blend and on the rung when it is one (momwire#902).
    key = ("above", lo if lo == hi else eps_t, k2, r1b_wl, float(omega), float(mu))
    if lazy:
        key = key + ("lazy",)
    grid = _GRID_CACHE.get(key)
    if grid is None:
        # The pair's lattice is its demanding rung's (the larger |Im|).
        keys = [("above", lo, r1b_wl, hi)]
        masters = [_norm_master(lo, r1b_wl, hi, cancel_flag)]
        if lo != hi:
            keys.append(("above", hi, r1b_wl, hi))
            masters.append(_norm_master(hi, r1b_wl, hi, cancel_flag))
            _times.count("blended")  # two ladder rungs, blended to eps_t
        if not lazy:
            for nkey, m in zip(keys, masters, strict=True):
                _ensure_master(nkey, m, _all_nodes(m), cancel_flag)
        grid = _view_of(
            masters[0], masters[1] if lo != hi else None, t, eps_t, k2, omega, mu
        )
        if lazy:
            grid._lazy_src = (tuple(keys), tuple(masters), t, eps_t)
            for idx, reg in enumerate(grid._regions):
                have = masters[0]._regions[idx]["have"].copy()
                if lo != hi:
                    have &= masters[1]._regions[idx]["have"]
                reg["have"] = have
        _evict_fifo(_GRID_CACHE, _GRID_CACHE_MAX)
        _GRID_CACHE[key] = grid
    return grid


def _census_args(grid):
    """`grid_cpp_args` without the far pack: what a census takes."""
    args = grid_cpp_args(grid)
    return args[:9]


# Whether a reader's census is worth taking (the 0.79.0 pre-tag sweep: on a
# ground screen, a surface radial fan and a whip over Sommerfeld ground, the
# census of tens of millions of pairs cost more than the fill it saved, and
# up to 1.85x the v0.78.1 wall). A census costs per pair it reads (~25 ns:
# the pair geometry and the stencil address, measured on Skylake and
# Rocketlake) and saves at most the fill of the nodes the view's masters do
# not hold (0.14 ms a node at the cheapest measured, 2.7 ms at the dearest).
# Where it would cost over half of that, the reader asks every node instead:
# the eager fill, the same values. `somm_core::census_pays` is the same rule.
_CENSUS_S_PER_PAIR = 2.5e-8
_FILL_S_PER_NODE_MIN = 1.5e-4
_CENSUS_SHARE = 0.5


def unfilled_nodes(grid):
    """The nodes a lazy view's masters do not hold yet, counted per master
    (0 for a grid that is not a lazy view: it holds them all)."""
    src = getattr(grid, "_lazy_src", None)
    if src is None:
        return 0
    return sum(
        int((~reg["have"]).sum())
        for m in src[1]
        for reg in m._regions
        if reg.get("have") is not None
    )


def census_pays(n_pairs, unfilled):
    return (
        float(n_pairs) * _CENSUS_S_PER_PAIR
        < _CENSUS_SHARE * float(unfilled) * _FILL_S_PER_NODE_MIN
    )


def master_nodes(grid):
    """Every node of a lazy view's masters, held or not, counted per master
    (0 for a grid that is not a lazy view)."""
    src = getattr(grid, "_lazy_src", None)
    if src is None:
        return 0
    return sum(
        int(reg["have"].size)
        for m in src[1]
        for reg in m._regions
        if reg.get("have") is not None
    )


def census_pays_view(grid, n_pairs):
    """The readers' test (momwire#1860's ground reuse): `census_pays` set
    against EVERY node of the view's masters, not the ones still unfilled,
    and no census when none is unfilled. What a census saves is the nodes no
    point of a sweep reads, and that does not shrink as the masters fill (on
    efhw_hi a razor2p census reads ~77 % of each master on a rung pair's
    first point and 1-9 nodes more on each later one); set against the
    unfilled nodes, the test flipped on the pair's second point and filled
    every node left. A pair whose census does not pay fresh fills every node
    at once, as before; the values are the fill's whichever nodes are
    filled. `somm_core::census_pays_view` is the same rule."""
    return unfilled_nodes(grid) > 0 and census_pays(n_pairs, master_nodes(grid))


def proj_census(grid, obs, src, ground_z):
    """The nodes `remainder_field_proj` reads over obs x src take, as a bool
    mask per region (momwire#1512), from the accelerator's census
    (`remainder_field_proj_nodes`: the kernel's own pair geometry and stencil
    address). Observers repeated to the bit are taken once (a read does not
    depend on the observer's tangent). None without the accelerator."""
    if _acc is None or not hasattr(_acc, "remainder_field_proj_nodes"):
        return None
    obs = np.ascontiguousarray(obs, dtype=np.float64)
    if obs.shape[0] > 1:
        obs = np.unique(obs.view(np.dtype((np.void, 24))), axis=0).view(np.float64)
        obs = np.ascontiguousarray(obs.reshape(-1, 3))
    if not census_pays_view(grid, obs.shape[0] * np.shape(src)[0]):
        return _all_nodes(grid)  # the census would cost more than it saves
    masks = _acc.remainder_field_proj_nodes(
        obs,
        np.ascontiguousarray(src, dtype=np.float64),
        float(ground_z),
        *_census_args(grid),
    )
    return [np.asarray(m, dtype=bool) for m in masks]


def reflected_census(grid, points, src_mid, ground_z, magnetic, step):
    """The nodes `reflected_field_batch`'s reads at `points` take (H: its six
    offset points), a bool mask per region (momwire#1512). None without the
    accelerator."""
    if _acc is None or not hasattr(_acc, "reflected_field_nodes"):
        return None
    n_pairs = np.shape(points)[0] * np.shape(src_mid)[0] * (6 if magnetic else 1)
    if not census_pays_view(grid, n_pairs):
        return _all_nodes(grid)  # the census would cost more than it saves
    masks = _acc.reflected_field_nodes(
        np.ascontiguousarray(points, dtype=np.float64),
        np.ascontiguousarray(src_mid, dtype=np.float64),
        float(ground_z),
        bool(magnetic),
        float(step),
        *_census_args(grid),
    )
    return [np.asarray(m, dtype=bool) for m in masks]
