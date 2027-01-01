"""A point-gap feed on thick wire: the answer is the gap convention's (momwire#2496).

A zero-width ("point", delta or node) gap feed has a gap capacitance that is
log-divergent in every thin-wire engine: each e-fold the segments at the gap
shrink adds about ``4 w eps a`` of susceptance across it (``a`` the wire
radius, ``eps`` the permittivity around the gap). So on thick wire no point-gap
answer converges with mesh, and engines whose gaps differ only in convention
differ by a fixed amount at the same mesh. The 12-25 study on the issue
measured it on an invented 0.5 m dipole at 300 MHz:

* nec5-bs2's node gap sits a constant ``4.77 w eps0 a`` of susceptance from
  NEC-5 and razor2p (whose gaps agree), once the segments are no longer than
  about a radius: an effective gap about 3.3 times narrower;
* its effect on Z is about ``|Z| * dB`` relative: 9.6 % at a = 1 cm
  (Z ~ 120 ohm), 0.8 % at a = 1 mm;
* with a DRAWN finite gap (k sources of V/k each across a fixed width) every
  engine converges to the same answer, so the remedy is to draw the gap.

The coefficient depends on where the gap sits (the issue's running summary):

    free space, or above a ground, equal radii   4 w eps0 a
    base of a wire on a perfect ground plane     8 w eps0 a  (gap + image)
    buried in a medium                           4 w eps a   (eps the soil's)

Decision (Steve, 12-30): option 2, a named advisory. Warn on a point-gap feed
where the gap-convention drift matters on thick wire, and name the
finite-gap remedy. Nothing is changed or refused, and no answer moves.

## The rule

For every driven point-gap port, after the solve, on its own driving-point
impedance ``Z = V/I``:

    effect = |Z| * kappa * w * eps0 * |eps_r| * a

``kappa`` 4, or 8 for a base feed on a perfect ground (the gap within one
segment of the plane), and ``eps_r`` the soil's complex relative permittivity
for a buried gap, 1 otherwise. It is the relative change of Z for one e-fold
of segment length at the gap, and also about the spread between gap
conventions at a fixed mesh (bs2 to NEC-5 is 4.77/4 = 1.2 of it). The
advisory fires when the largest effect is at least ``BAR`` = 2 %.

Why 2 %. With ``w eps0 = k / eta0`` the effect of a free-space feed is
``4 |Z| / eta0 * ka``. The issue's two cases are 8.0 % (a = 1 cm, |Z| 120,
ka 0.063) and 0.8 % (a = 1 mm, ka 0.0063), a decade apart; 2 % fires on the
first with a factor of 4 to spare and is silent on the second with 2.5. For a
120 ohm feed it fires from ka ~ 0.016, the issue's sketch of "k a above about
0.01". A bar of 1 % would sit just above the 1 mm case (0.8 %), so the
same dipole a little off resonance would fire, as would a 1 mm end-fed
half-wave at 28 MHz (|Z| ~ 2 kohm reads about 1.2 %), where the issue found
the log term not yet in charge of the mesh drift (h/a >= 3).

A drawn finite gap needs no exemption. Each of its k sources carries V/k and
reads ``Z/k``, so each one's effect is the whole gap's divided by k, which is
the size of the convention's share of a gap k segments wide. The issue's
1.515 cm gap on the 1 cm dipole reads about 0.9 % per source at k = 9 (silent)
and 2.7 % at k = 3 (fires, and bs2 was still 4.6 % from NEC-5 there).

Not covered, on purpose: a gap at a radius step (no log term there; the issue's
case E converges plainly), the end-port feed (two facing wire ends, a gap of
fixed width: `junction_ports` on a one-member junction), and the
sinusoidal-Galerkin node ports. A feed in a jacket or on the plane over a
FINITE ground reads the free-space 4: neither has a measured coefficient.

One warning per solve, sweep or deck, naming the worst port; it reads only,
after the answer is computed, and cannot move a number.
"""

from __future__ import annotations

import math
import os
import sys
import warnings
from typing import NamedTuple

import numpy as np

EPS0 = 8.8541878188e-12
C0 = 299792458.0
# Susceptance per e-fold of segment length, in w eps a (the issue's table).
KAPPA_FREE = 4.0
KAPPA_PEC_BASE = 8.0
# The smallest relative effect on Z that fires (module docstring).
BAR = 0.02

# Point the warning at the caller, past momwire's own frames, as
# `_near_surface` does.
_WARN_TARGET = (
    {"skip_file_prefixes": (os.path.dirname(os.path.abspath(__file__)),)}
    if sys.version_info >= (3, 12)
    else {"stacklevel": 4}
)


class PointGapConvention(UserWarning):
    """A zero-width gap feed on wire thick enough that its answer depends on
    the gap convention and does not converge with mesh (momwire#2496).
    Advisory only: nothing is changed or refused, and no answer moves."""


class Gap(NamedTuple):
    """One driven point-gap port, as the rule reads it."""

    label: str  # how the message names it
    radius: float  # metres
    impedance: complex  # its own V/I, ohm
    situation: str  # "free" | "base" | "buried"
    eps_r: complex = 1.0  # the medium's relative permittivity (buried)


def situation(height, seg_length, ground):
    """``(situation, eps_r)`` for a gap ``height`` metres above the ground
    plane (None: no ground) on a segment ``seg_length`` long.

    ``ground`` is None (free space), ``"pec"``, or the finite ground's complex
    relative permittivity at this frequency."""
    if height is None or ground is None:
        return "free", 1.0
    if isinstance(ground, str):
        # A perfect plane: the image gap joins the gap while it is within
        # about a segment of the plane (a NEC base feed sits half a segment
        # up), and the two act as one gap of twice the coefficient.
        if -1e-9 <= height <= 1.0001 * seg_length:
            return "base", 1.0
        return "free", 1.0
    if height < 0.0:
        return "buried", complex(ground)
    return "free", 1.0


def coefficient(gap):
    """kappa * |eps_r|: the gap's susceptance per e-fold, in w eps0 a."""
    kappa = KAPPA_PEC_BASE if gap.situation == "base" else KAPPA_FREE
    return kappa * abs(complex(gap.eps_r))


def effect(gap, omega):
    """The relative change of the gap's Z per e-fold of its segment length."""
    return abs(complex(gap.impedance)) * coefficient(gap) * omega * EPS0 * gap.radius


def worst(gaps, omega):
    """``(effect, gap, how many fire)`` for the largest effect, or None when
    none reaches `BAR`."""
    scored = [(effect(g, omega), g) for g in gaps if np.isfinite(g.impedance)]
    firing = [s for s in scored if s[0] >= BAR]
    if not firing:
        return None
    best = max(firing, key=lambda s: s[0])
    return best[0], best[1], len(firing)


_WHERE = {
    "free": "",
    "base": (
        " It is a base feed on a perfect ground, where the gap and its image "
        "act as one gap, so the coefficient is 8 w eps0 a."
    ),
    "buried": (
        " It is buried, so the coefficient carries the soil's permittivity: "
        "4 w eps a, |eps_r| {eps:.3g}."
    ),
}


def message(effect_value, gap, freq_mhz, n_firing):
    """The advisory's text. Its opening words ("point-gap feed on thick
    wire") are what the tests match on."""
    z = complex(gap.impedance)
    where = _WHERE[gap.situation].format(eps=abs(complex(gap.eps_r)))
    others = ""
    if n_firing > 1:
        others = (
            f" {n_firing - 1} other point-gap feed"
            f"{'s do' if n_firing > 2 else ' does'} the same."
        )
    return (
        f"point-gap feed on thick wire: {gap.label}, radius "
        f"{gap.radius * 1e3:.3g} mm, reads Z = {z.real:.5g}{z.imag:+.5g}j ohm "
        f"at {freq_mhz:.6g} MHz. A zero-width gap's capacitance grows by about "
        f"{coefficient(gap):.3g} w eps0 a for each e-fold the segments at it "
        f"shrink, which here moves Z by about {100.0 * effect_value:.2g} %."
        f"{where}{others} On wire this thick the point-gap answer depends on "
        f"the engine's gap convention (engines differ by about that much at "
        f"the same mesh) and does not converge as the mesh is refined. For an "
        f"answer that converges, and that every engine agrees on, model a "
        f"finite drawn gap: sources on several adjacent segments across a gap "
        f"of fixed width, each driven with its share of the voltage, the "
        f"gap's Z being the total voltage over the current; or compare "
        f"engines at the same drawn gap. Advisory only: nothing is changed or "
        f"refused (momwire#2496)."
    )


def warn(gaps, omega, freq_mhz, memo=None):
    """Warn `PointGapConvention` for the worst gap that reaches the bar;
    return its text, else None. ``memo``: a dict shared by one deck's or one
    solver's solves; once it has warned, later calls are silent."""
    if memo is not None and memo.get("point_gap"):
        return None
    found = worst(gaps, omega)
    if found is None:
        return None
    text = message(found[0], found[1], freq_mhz, found[2])
    if memo is not None:
        memo["point_gap"] = True
    warnings.warn(text, PointGapConvention, **_WARN_TARGET)
    return text


# --------------------------------------------------------------------------
# A solver's ports
# --------------------------------------------------------------------------


def _wire_point(polyline, npe, where):
    """``(point, length of the segment the gap sits on)`` on one wire:
    ``where`` an arclength from the first vertex (None: the midpoint) or
    "start"/"end". At a knot, the shorter of the two segments."""
    pl = np.asarray(polyline, dtype=float)
    edges = np.diff(pl, axis=0)
    edge_len = np.sqrt(np.sum(edges * edges, axis=1))
    h = np.repeat(edge_len / np.asarray(npe, dtype=float), np.asarray(npe))
    if where == "start":
        return pl[0], float(h[0])
    if where == "end":
        return pl[-1], float(h[-1])
    total = float(edge_len.sum())
    t = total / 2.0 if where is None else float(where)
    cum = np.concatenate([[0.0], np.cumsum(edge_len)])
    e = int(np.clip(np.searchsorted(cum, t, side="right") - 1, 0, len(edges) - 1))
    frac = 0.0 if edge_len[e] == 0 else (t - cum[e]) / edge_len[e]
    point = pl[e] + frac * edges[e]
    knots = np.concatenate([[0.0], np.cumsum(h)])
    k = int(np.clip(np.searchsorted(knots, t, side="right") - 1, 0, h.size - 1))
    seg = float(h[k])
    tol = 1e-9 * max(total, 1e-30)
    if k > 0 and abs(t - knots[k]) <= tol:
        seg = min(seg, float(h[k - 1]))
    elif k + 1 < h.size and abs(t - knots[k + 1]) <= tol:
        seg = min(seg, float(h[k + 1]))
    return point, seg


def _solver_ground(solver, omega):
    """None, "pec", or the finite ground's complex relative permittivity."""
    if getattr(solver, "ground_z", None) is None:
        return None
    ground_eps = getattr(solver, "ground_eps", None)
    if ground_eps is None:
        return "pec"
    if isinstance(ground_eps, (tuple, list)):
        eps_r, sigma = ground_eps
        return complex(float(eps_r), -float(sigma) / (omega * EPS0))
    return complex(ground_eps)


def _wire_label(solver, w):
    from ._wire_spec import wire_name

    return wire_name(getattr(solver, "_wire_labels", None), w)


def _port_sites(solver, order):
    """One ``(label, wire, where)`` per port in the family's port order, or
    None for a port that is not a point gap (an end-port feed, a node port)."""
    sites = []
    for kind in order:
        if kind == "feeds":
            for i, (w, arc, _v) in enumerate(getattr(solver, "feeds", None) or []):
                pos = "its midpoint" if arc is None else f"{float(arc):.4g} m"
                sites.append(
                    (f"source {i} ({_wire_label(solver, int(w))} at {pos})", w, arc)
                )
        elif kind == "node_gaps":
            for i, (w, end, _v) in enumerate(getattr(solver, "node_gaps", None) or []):
                sites.append(
                    (f"node gap {i} ({_wire_label(solver, int(w))} {end})", w, end)
                )
        elif kind == "junction_ports":
            junctions = getattr(solver, "junctions", None) or []
            for i, entry in enumerate(getattr(solver, "junction_ports", None) or []):
                j = int(entry[0])
                members = junctions[j] if 0 <= j < len(junctions) else []
                if len(members) == 2:
                    w, end = members[0]
                    sites.append((f"junction port {i} (junction {j})", w, end))
                else:
                    # a lone wire end (the end-port feed, a gap of fixed
                    # width) or a K >= 3 junction: not this rule's
                    sites.append(None)
        else:  # a port kind the rule does not read; it keeps its place
            sites.extend([None] * len(getattr(solver, kind, None) or []))
    return sites


def solver_gaps(solver, impedances, omega, order=("feeds",)):
    """Every driven point-gap port of `solver`, given the per-port
    `impedances` one solve returned in the family's port `order`."""
    z = np.atleast_1d(np.asarray(impedances, dtype=np.complex128))
    sites = _port_sites(solver, order)
    if z.size != len(sites):
        # A port list this rule does not know: read the gap feeds alone,
        # which every family puts first.
        n = len(getattr(solver, "feeds", None) or [])
        if z.size < n:
            return []
        sites = sites[:n] + [None] * (z.size - n)
    ground = _solver_ground(solver, omega)
    ground_z = getattr(solver, "ground_z", None)
    polylines = solver.wires_polylines
    npe = solver.n_per_edge_per_wire
    radii = solver._radius_per_wire
    gaps = []
    # A port that stands for a gap of a stated width (`feed_gap`, momwire#2407)
    # has no convention to warn about.
    stated = getattr(solver, "_feed_gap_offsets", list)()
    stated = {port for port, *_rest in stated}
    for i, (site, value) in enumerate(zip(sites, z, strict=True)):
        if site is None or value == 0 or i in stated:
            continue
        label, w, where = site
        w = int(w)
        a = float(np.max(np.atleast_1d(radii[w])))
        if a <= 0.0:
            continue
        point, seg = _wire_point(polylines[w], npe[w], where)
        height = None if ground_z is None else float(point[2]) - float(ground_z)
        kind, eps_r = situation(height, seg, ground)
        gaps.append(Gap(label, a, complex(value), kind, eps_r))
    return gaps


def advise_solver(solver, impedances, wavelengths, order=("feeds",)):
    """Warn once per solver for the worst port over every wavelength solved.

    `impedances` is ``(n_ports,)`` / scalar for one solve or ``(n_k, ...)``
    for a sweep, `wavelengths` the matching free-space wavelengths (metres)."""
    lams = np.atleast_1d(np.asarray(wavelengths, dtype=float))
    z = np.asarray(impedances, dtype=np.complex128)
    if lams.size == 0 or z.size == 0:  # an empty sweep solves nothing
        return None
    rows = z.reshape(lams.size, -1) if lams.size > 1 else z.reshape(1, -1)
    best = None
    for lam, row in zip(lams, rows, strict=True):
        omega = 2.0 * math.pi * C0 / float(lam)
        found = worst(solver_gaps(solver, row, omega, order), omega)
        if found is not None and (best is None or found[0] > best[0][0]):
            best = (found, lam)
    if best is None:
        return None
    memo = solver.__dict__.setdefault("_point_gap_memo", {})
    if memo.get("point_gap"):
        return None
    memo["point_gap"] = True
    (value, gap, n_firing), lam = best
    text = message(value, gap, C0 / float(lam) / 1e6, n_firing)
    warnings.warn(text, PointGapConvention, **_WARN_TARGET)
    return text


# The two methods `advised` / `advised_swept` stand at the return of. A solve
# made inside another one on the same solver (a sweep's per-k loop, a
# subclass delegating to super()) is left to the outer one.
_ADVISED_METHODS = frozenset({"compute_impedance", "compute_impedance_swept"})


def _nested(solver):
    """True when the method returning through `advised` runs inside another
    advised method of the same solver.

    Read off the call stack rather than kept in a flag, so a solve that
    raised leaves nothing behind, and so the methods need no wrapper: a
    wrapper is a frame, and the warnings these methods raise with a
    `stacklevel` aimed at the user's call site would land on it instead."""
    frame = sys._getframe(3)  # _nested <- advised <- the method <- its caller
    while frame is not None:
        if (
            frame.f_code.co_name in _ADVISED_METHODS
            and frame.f_locals.get("self") is solver
        ):
            return True
        frame = frame.f_back
    return False


def advised(solver, out, order=("feeds",)):
    """`out`, a family's ``compute_impedance`` answer ``(Z, coeffs)``, after
    `advise_solver` has read it. Called in the method's own return
    statement, so it adds no frame to the solve's warnings."""
    if not _nested(solver):
        advise_solver(solver, out[0], solver.wavelength, order)
    return out


def advised_swept(solver, z, k_array, order=("feeds",)):
    """`z`, a family's ``compute_impedance_swept(k_array)`` answer, after
    `advise_solver` has read it, once for the whole sweep."""
    if not _nested(solver):
        k = np.real(np.atleast_1d(np.asarray(k_array, dtype=complex)))
        advise_solver(solver, z, 2.0 * math.pi / k, order)
    return z
